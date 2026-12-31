//! A host reference's logit rows kept on disk between runs of a model gate, so the gate does not
//! recompute an unchanged reference each time (Qwen4's emulated model is ~690 s of a ~1,150 s
//! gate, `silicon_tp_qwen4`, run 1797601192).
//!
//! It must never stand in for a reference that would come out differently, so it is used only
//! when both of these hold:
//! - **The key matches.** The key hashes everything the reference is computed from: the gate's
//!   own inputs (its prompts, the model's shape and contract), the source of every workspace crate
//!   the host computation can reach, the lock file (burn-flex and every other dependency, pinned
//!   by version), and the weight files' names, sizes and modification times. A change in any of
//!   them is another key.
//! - **A fresh spot check agrees bit for bit.** On a hit, the caller recomputes a cheap part of the
//!   reference (a prompt's first row) and compares it with the stored row. A change the key did not
//!   see (code outside the hashed crates, a nondeterministic reduction) recomputes everything.
//!
//! The rows are under `tt_kernels::cache::root()` (`reference/<name>-<key>.bin`), and nothing is
//! kept or read with caches off (`TT_CACHE=0`).

use std::path::{Path, PathBuf};

/// A 64-bit FNV-1a hash: stable across toolchains and runs, so a key names the same inputs every
/// time.
#[derive(Clone, Debug)]
pub struct Key {
    h: u64,
}

impl Key {
    /// The key of reference `name`, nothing hashed yet.
    pub fn new(name: &str) -> Key {
        Key {
            h: 0xcbf2_9ce4_8422_2325,
        }
        .bytes(name.as_bytes())
    }

    /// The key with `bytes` (length-prefixed, so adjacent parts do not run together).
    pub fn bytes(mut self, bytes: &[u8]) -> Key {
        for &b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            self.h ^= u64::from(b);
            self.h = self.h.wrapping_mul(0x0100_0000_01b3);
        }
        self
    }

    /// The key with the contents of every file under `paths` (a file, or a directory searched
    /// recursively), in sorted order, each with its path relative to `root`. A missing path is
    /// hashed as missing.
    pub fn sources(mut self, root: &Path, paths: &[&str]) -> Key {
        for p in paths {
            let mut files = Vec::new();
            walk(&root.join(p), &mut files);
            files.sort();
            self = self
                .bytes(p.as_bytes())
                .bytes(&(files.len() as u64).to_le_bytes());
            for f in files {
                let rel = f
                    .strip_prefix(root)
                    .unwrap_or(&f)
                    .to_string_lossy()
                    .into_owned();
                let data = std::fs::read(&f).unwrap_or_default();
                self = self.bytes(rel.as_bytes()).bytes(&data);
            }
        }
        self
    }

    /// The key with each file's name, length and modification time under `dir` (weights: too
    /// large to read every run, and replaced rather than edited in place).
    pub fn file_stamps(mut self, dir: &Path) -> Key {
        let mut files = Vec::new();
        walk(dir, &mut files);
        files.sort();
        self = self.bytes(&(files.len() as u64).to_le_bytes());
        for f in files {
            let m = std::fs::metadata(&f).ok();
            let len = m.as_ref().map_or(0, std::fs::Metadata::len);
            let mtime = m
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            let name = f.file_name().map(|n| n.to_string_lossy().into_owned());
            self = self
                .bytes(name.unwrap_or_default().as_bytes())
                .bytes(&len.to_le_bytes())
                .bytes(&mtime.to_le_bytes());
        }
        self
    }

    /// The hash, as the file name shows it.
    pub fn hex(&self) -> String {
        format!("{:016x}", self.h)
    }
}

fn walk(p: &Path, out: &mut Vec<PathBuf>) {
    match std::fs::read_dir(p) {
        Ok(entries) => {
            for e in entries.flatten() {
                walk(&e.path(), out);
            }
        }
        Err(_) if p.is_file() => out.push(p.to_path_buf()),
        Err(_) => {}
    }
}

/// Rows: a case's logit rows, each a vocabulary's logits.
pub type Rows = Vec<Vec<Vec<f32>>>;

/// The reference rows for `key`: read from the cache when there and `check` (given the stored
/// rows; it recomputes a part of them and compares bit for bit) accepts them, otherwise
/// `compute()`d and stored. Says on stderr which it was and why.
pub fn rows(
    key: &Key,
    name: &str,
    compute: impl FnOnce() -> Rows,
    check: impl FnOnce(&Rows) -> bool,
) -> Rows {
    let path = tt_kernels::cache::root().map(|r| {
        r.join("reference")
            .join(format!("{name}-{}.bin", key.hex()))
    });
    if let Some(p) = &path {
        if let Some(stored) = read(p) {
            let t0 = std::time::Instant::now();
            if check(&stored) {
                eprintln!(
                    "reference {name}: cached ({}), spot check bit for bit in {:.1} s",
                    p.display(),
                    t0.elapsed().as_secs_f64()
                );
                return stored;
            }
            eprintln!("reference {name}: the cached rows failed the spot check; recomputing");
        } else {
            eprintln!(
                "reference {name}: not cached under key {}; computing",
                key.hex()
            );
        }
    }
    let fresh = compute();
    if let Some(p) = &path {
        if let Err(e) = write(p, &fresh) {
            eprintln!("reference {name}: not kept ({e})");
        }
    }
    fresh
}

const MAGIC: &[u8; 8] = b"TTREF001";

fn write(p: &Path, rows: &Rows) -> std::io::Result<()> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    for case in rows {
        b.extend_from_slice(&(case.len() as u64).to_le_bytes());
        for row in case {
            b.extend_from_slice(&(row.len() as u64).to_le_bytes());
            for v in row {
                b.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Written aside, then renamed: a reader never sees half a file.
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, &b)?;
    std::fs::rename(&tmp, p)
}

fn read(p: &Path) -> Option<Rows> {
    let b = std::fs::read(p).ok()?;
    let mut at = 0usize;
    let take = |at: &mut usize, n: usize| -> Option<&[u8]> {
        let s = b.get(*at..*at + n)?;
        *at += n;
        Some(s)
    };
    let count = |at: &mut usize| -> Option<usize> {
        Some(u64::from_le_bytes(take(at, 8)?.try_into().ok()?) as usize)
    };
    if take(&mut at, 8)? != MAGIC {
        return None;
    }
    let cases = count(&mut at)?;
    let mut rows = Vec::with_capacity(cases.min(1 << 16));
    for _ in 0..cases {
        let n = count(&mut at)?;
        let mut case = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            let len = count(&mut at)?;
            let raw = take(&mut at, len.checked_mul(4)?)?;
            case.push(
                raw.chunks_exact(4)
                    .map(|c| {
                        f32::from_bits(u32::from_le_bytes(c.try_into().expect("four bytes a word")))
                    })
                    .collect(),
            );
        }
        rows.push(case);
    }
    (at == b.len()).then_some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_round_trip_bit_for_bit() {
        let dir = std::env::temp_dir().join(format!("tt-ref-{}", std::process::id()));
        let p = dir.join("x.bin");
        let rows: Rows = vec![
            vec![vec![1.5, -0.0, f32::NAN, f32::INFINITY], vec![]],
            vec![vec![f32::MIN_POSITIVE / 2.0]],
        ];
        write(&p, &rows).unwrap();
        let back = read(&p).unwrap();
        let bits = |r: &Rows| -> Vec<Vec<Vec<u32>>> {
            r.iter()
                .map(|c| {
                    c.iter()
                        .map(|row| row.iter().map(|v| v.to_bits()).collect())
                        .collect()
                })
                .collect()
        };
        assert_eq!(bits(&back), bits(&rows));
        // A truncated file is no rows at all.
        let b = std::fs::read(&p).unwrap();
        std::fs::write(&p, &b[..b.len() - 1]).unwrap();
        assert!(read(&p).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_changed_input_is_another_key() {
        let a = Key::new("r").bytes(b"prompt");
        assert_eq!(a.hex(), Key::new("r").bytes(b"prompt").hex());
        assert_ne!(a.hex(), Key::new("r").bytes(b"prompu").hex());
        // Length prefixes: "ab" + "c" is not "a" + "bc".
        assert_ne!(
            Key::new("r").bytes(b"ab").bytes(b"c").hex(),
            Key::new("r").bytes(b"a").bytes(b"bc").hex()
        );
    }
}
