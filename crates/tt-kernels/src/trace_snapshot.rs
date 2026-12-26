//! Trace snapshots kept on disk across processes, so that a restart puts back what its last build made
//! (`Session::put_snapshot`) where nothing it depends on has changed, in place of building it again.
//!
//! One file a setup, `snapshots/<name>.traces` under [`crate::cache::root`]: a new snapshot of a setup
//! takes the last one's place, so what is kept does not grow with builds. What it was made by is inside
//! it, as text ([`key`]: this program's bytes, every knob, the caller's words for its model files). A
//! reader whose own is another's finds nothing. Like every cache there, a file that is missing, torn or
//! altered is a miss, never an error.
//!
//! Off unless `TT_TRACE_SNAPSHOTS=1`: a snapshot is as large as a model's traces, and is held in host
//! memory while it is written.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::codec::{sum, Reader, Writer};

const MAGIC: &[u8; 8] = b"ttsnap\0\x01";
/// The bytes read, written and summed at once.
const PIECE: usize = 32 << 20;
/// The bytes left out of a file together where all are zero.
const BLOCK: usize = 1 << 20;
/// The readers a snapshot is read by: one reads a drive of this kind at a quarter of its rate.
const READERS: usize = 8;

/// Whether snapshots are made and used: `TT_TRACE_SNAPSHOTS=1`, and caches on.
pub fn enabled() -> bool {
    let on = std::env::var("TT_TRACE_SNAPSHOTS");
    matches!(on.as_deref(), Ok("1") | Ok("on") | Ok("true")) && crate::cache::enabled()
}

/// What a snapshot is only good for: this very program (the graph a model runs is in any of its crates,
/// so its sources are all of it), the format, every knob, and two that are none to the other caches: whether
/// the card is a dummy, which holds no values, and which file pins the products' blocks.
pub fn key() -> Option<String> {
    static PROGRAM: OnceLock<Option<u64>> = OnceLock::new();
    let program = PROGRAM.get_or_init(|| {
        let bytes = std::fs::read(std::env::current_exe().ok()?).ok()?;
        Some(sum(&bytes))
    });
    let named = ["TT_DUMMY", "TT_BLOCK_CHOICES"].map(std::env::var_os);
    Some(format!(
        "program {:016x}, format {}, knobs {:?}, {named:?}",
        (*program)?,
        crate::session::SNAPSHOT_VERSION,
        crate::cache::knobs()
    ))
}

/// This program's name without the hash cargo gives a test's: part of a setup's name.
pub fn program() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    let stem = exe.file_stem().unwrap_or_default().to_string_lossy();
    match stem.rsplit_once('-') {
        Some((name, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => {
            name.into()
        }
        _ => stem.into_owned(),
    }
}

/// Hold `file` against other processes until it is closed; an error where one holds it.
fn lock(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor is `file`'s, open for the call.
    match unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

/// The file of one setup's snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotFile {
    path: PathBuf,
}

/// A snapshot as a file holds it: what it was made by, what a reader needs before it is used, and the
/// tensors' bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stored {
    pub head: Vec<u8>,
    pub contents: Vec<u8>,
}

impl SnapshotFile {
    /// The file of the setup `name`, or `None` with caches off.
    pub fn of(name: &str) -> Option<Self> {
        let file = crate::cache::Fingerprint::new("snapshot", 1).with_str(name);
        let dir = crate::cache::root()?.join("snapshots");
        Some(Self::at(dir.join(format!("{}.traces", file.hex()))))
    }

    pub fn at(path: impl Into<PathBuf>) -> Self {
        SnapshotFile { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What is kept, made by `key`; `Ok(None)` where nothing is, `Err` says why what is there is of no
    /// use.
    pub fn read(&self, key: &str) -> Result<Option<Stored>, String> {
        let Ok(file) = File::open(&self.path) else {
            return Ok(None);
        };
        let torn = || "it is not one whole snapshot".to_string();
        let mut fixed = [0u8; 24];
        (&file).read_exact(&mut fixed).map_err(|_| torn())?;
        let word = |i: usize| u64::from_le_bytes(fixed[i..i + 8].try_into().expect("eight bytes"));
        let len = file.metadata().map_err(|_| torn())?.len();
        if fixed[..8] != MAGIC[..] || word(8) > len {
            return Err(torn());
        }
        let mut head = vec![0u8; word(8) as usize];
        (&file).read_exact(&mut head).map_err(|_| torn())?;
        if sum(&head) != word(16) {
            return Err(torn());
        }
        let from = fixed.len() as u64 + head.len() as u64;
        let mut r = Reader(&head);
        if r.text().ok_or_else(torn)? != key {
            return Err("another program, other knobs or other model files made it".into());
        }
        let bytes = r.size().filter(|&n| from + n as u64 == len);
        let bytes = bytes.ok_or_else(torn)?;
        let sums = r.all(Reader::u64).ok_or_else(torn)?;
        if sums.len() != bytes.div_ceil(PIECE) {
            return Err(torn());
        }
        let mut contents = vec![0u8; bytes];
        let pieces: Vec<_> = contents.chunks_mut(PIECE).zip(&sums).enumerate().collect();
        let queue = std::sync::Mutex::new(pieces.into_iter());
        let whole = std::thread::scope(|scope| {
            let readers = (0..READERS).map(|_| {
                scope.spawn(|| loop {
                    let next = queue.lock().unwrap_or_else(|p| p.into_inner()).next();
                    let Some((i, (piece, &want))) = next else {
                        return true;
                    };
                    let at = from + (i * PIECE) as u64;
                    if file.read_exact_at(piece, at).is_err() || sum(piece) != want {
                        return false;
                    }
                })
            });
            let readers: Vec<_> = readers.collect();
            readers.into_iter().all(|r| r.join().unwrap_or(false))
        });
        match whole {
            true => Ok(Some(Stored {
                head: r.0.to_vec(),
                contents,
            })),
            false => Err(torn()),
        }
    }

    /// Keep `stored`, made by `key`, in place of what was there. Written beside it and renamed, so a
    /// reader finds one whole file or the other; another process writing the same is left to it.
    pub fn write(&self, key: &str, stored: &Stored) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // One name, so that a process stopped while it writes leaves one file, which the next takes.
        let beside = self.path.with_extension("tmp");
        let mut open = OpenOptions::new();
        let mut file = open
            .create(true)
            .truncate(false)
            .write(true)
            .open(&beside)?;
        lock(&file)?;
        file.set_len(0)?;
        let written = (|| {
            let every: Vec<&[u8]> = stored.contents.chunks(PIECE).collect();
            let of = every.len().div_ceil(READERS).max(1);
            let sums: Vec<u64> = std::thread::scope(|scope| {
                let parts: Vec<_> = every
                    .chunks(of)
                    .map(|p| scope.spawn(move || p.iter().map(|p| sum(p)).collect::<Vec<_>>()))
                    .collect();
                let parts = parts.into_iter();
                parts.flat_map(|p| p.join().expect("a sum")).collect()
            });
            let mut head = Writer::default();
            head.text(key);
            head.len(stored.contents.len());
            head.all(&sums, |w, &s| w.u64(s));
            head.0.extend_from_slice(&stored.head);
            file.write_all(MAGIC)?;
            file.write_all(&(head.0.len() as u64).to_le_bytes())?;
            file.write_all(&sum(&head.0).to_le_bytes())?;
            file.write_all(&head.0)?;
            // A block of zeros (most of an empty cache) is left out of the file, which reads as zeros there.
            for block in stored.contents.chunks(BLOCK) {
                match block.iter().all(|&b| b == 0) {
                    true => file.seek_relative(block.len() as i64)?,
                    false => file.write_all(block)?,
                }
            }
            let end = file.stream_position()?;
            file.set_len(end)?;
            // Whole on the drive before it takes the last one's place.
            file.sync_all()?;
            std::fs::rename(&beside, &self.path)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&beside);
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str) -> SnapshotFile {
        let dir = std::env::temp_dir().join(format!("tt-snapshots-{}", std::process::id()));
        SnapshotFile::at(dir.join(name))
    }

    fn stored(n: usize) -> Stored {
        Stored {
            head: vec![7; 100],
            contents: (0..n).map(|i| ((i * 31) >> 3) as u8).collect(),
        }
    }

    #[test]
    fn a_snapshot_is_read_back_whole_and_only_by_its_key() {
        let f = file("read");
        assert_eq!(f.read("k"), Ok(None), "none kept");
        for n in [0, 5, PIECE, 2 * PIECE + 9] {
            let s = stored(n);
            f.write("k", &s).unwrap();
            assert_eq!(f.read("k"), Ok(Some(s)), "{n} bytes");
            assert!(f.read("other").unwrap_err().contains("another program"));
        }
        let left: Vec<_> = std::fs::read_dir(f.path().parent().unwrap())
            .unwrap()
            .collect();
        let of = left.iter().flatten().filter(|e| {
            let name = e.file_name();
            name.to_string_lossy().starts_with("read")
        });
        assert_eq!(
            of.count(),
            1,
            "each took the last one's place, and nothing is beside it"
        );
        std::fs::remove_file(f.path()).unwrap();
    }

    #[test]
    fn zeros_take_no_room_on_the_drive() {
        use std::os::unix::fs::MetadataExt;
        let f = file("zeros");
        let mut s = stored(100);
        s.contents.resize(8 * BLOCK, 0);
        s.contents[5 * BLOCK + 7] = 1;
        f.write("k", &s).unwrap();
        let on_drive = std::fs::metadata(f.path()).unwrap().blocks() * 512;
        assert!(on_drive < 4 * BLOCK as u64, "{on_drive} bytes");
        assert_eq!(f.read("k"), Ok(Some(s)));
        std::fs::remove_file(f.path()).unwrap();
    }

    /// The control: one byte altered anywhere, or the end missing, and the file is of no use.
    #[test]
    fn a_torn_or_altered_snapshot_is_refused() {
        let f = file("torn");
        f.write("k", &stored(PIECE + 100)).unwrap();
        let good = std::fs::read(f.path()).unwrap();
        for at in [0, 9, 20, 40, 200, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            std::fs::write(f.path(), bad).unwrap();
            assert!(f.read("k").is_err(), "byte {at}");
        }
        for n in [0, 23, 60, good.len() - 1] {
            std::fs::write(f.path(), &good[..n]).unwrap();
            assert!(f.read("k").is_err(), "{n} bytes");
        }
        std::fs::write(f.path(), good).unwrap();
        assert!(f.read("k").unwrap().is_some());
        std::fs::remove_file(f.path()).unwrap();
    }

    #[test]
    fn a_file_another_process_writes_is_left_to_it() {
        let f = file("locked");
        f.write("k", &stored(10)).unwrap();
        let beside = File::create(f.path().with_extension("tmp")).unwrap();
        lock(&beside).unwrap();
        assert!(f.write("k", &stored(20)).is_err());
        assert_eq!(f.read("k"), Ok(Some(stored(10))));
        std::fs::remove_file(f.path().with_extension("tmp")).unwrap();
        std::fs::remove_file(f.path()).unwrap();
    }
}
