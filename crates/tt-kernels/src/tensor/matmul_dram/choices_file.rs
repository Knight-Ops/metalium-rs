//! The measured choices kept on disk across processes.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;

use super::measured::{choices, BlockAnswer, BlockChoice};
use super::reads::Reuse;
use super::thin::ThinChoice;

/// The measured choices kept on disk across processes ([`use_block_cache`]), keyed by each
/// question's `Debug` form: a question whose fields change is another question.
pub(in crate::tensor) struct ChoicesFile {
    pub(super) path: PathBuf,
    pub(in crate::tensor) blocks: HashMap<String, BlockAnswer>,
    pub(in crate::tensor) thin: HashMap<String, Option<ThinChoice>>,
    /// Lines read from earlier processes, and appended by this one.
    read: usize,
    kept: usize,
}

impl ChoicesFile {
    /// What `path` holds: nothing where there is no such file yet. A line that does not parse is
    /// skipped.
    pub(in crate::tensor) fn open(path: PathBuf) -> Self {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut file = ChoicesFile {
            path,
            blocks: HashMap::new(),
            thin: HashMap::new(),
            read: 0,
            kept: 0,
        };
        file.read = text.lines().filter_map(|line| file.take(line)).count();
        file
    }

    /// The choice of `line`, one of [`block_line`] or [`thin_line`], if it parses.
    fn take(&mut self, line: &str) -> Option<()> {
        match *line.split('\t').collect::<Vec<_>>() {
            ["B", q, choice, times] => {
                let answer = (decode_choice(choice).ok()?, decode_times(times).ok()?);
                self.blocks.insert(q.to_string(), answer);
            }
            ["T", q, choice] => {
                self.thin.insert(q.to_string(), decode_thin(choice).ok()?);
            }
            _ => return None,
        }
        Some(())
    }

    /// Append `line`.
    pub(in crate::tensor) fn append(&mut self, line: &str) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        // One write a line, so lines from processes appending at once do not interleave.
        f.write_all(format!("{line}\n").as_bytes())?;
        self.kept += 1;
        Ok(())
    }
}

/// The line of a blocked product's choice, `question` its question's `Debug` form.
pub(in crate::tensor) fn block_line(question: &str, (choice, times): BlockAnswer) -> String {
    let (choice, times) = (encode_choice(choice), encode_times(times));
    format!("B\t{question}\t{choice}\t{times}")
}

/// The line of a one-tile-row product's choice.
pub(in crate::tensor) fn thin_line(question: &str, choice: Option<ThinChoice>) -> String {
    format!("T\t{question}\t{}", encode_thin(choice))
}

/// The measured-choice file in use ([`use_block_cache`]): what a measurement printed beside it
/// was chosen by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCache {
    /// The file's fingerprint (`crate::cache::build`, with the firmware images): its name.
    pub fingerprint: String,
    /// Pinned by `TT_BLOCK_CHOICES`, not chosen by this build's fingerprint.
    pub pinned: bool,
    pub path: PathBuf,
    /// Choices read from earlier processes, and measured and kept by this one.
    pub read: usize,
    pub kept: usize,
}

/// The measured-choice file in use, if any (none on the simulator, or with `TT_CACHE=0`).
pub fn block_cache() -> Option<BlockCache> {
    let choices = choices();
    let file = choices.file.as_ref()?;
    Some(BlockCache {
        fingerprint: (file.path.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        path: file.path.clone(),
        pinned: crate::config::block_choices().is_some(),
        read: file.read,
        kept: file.kept,
    })
}

/// Read and keep the measured choices ([`BlockStream::Measured`](super::BlockStream::Measured)) that earlier processes
/// made under `fingerprint` (`crate::cache::build`: this build's source, every knob, and the firmware), and
/// append this process's to the same file: a product measured once is not measured again by the
/// next build. Every choice is among bit-equivalent schedules (ADR 0005) and is checked to fit
/// where it is asked, so a stale one costs speed, never bits. `Session` calls this on silicon
/// when GDDR is enabled; nothing is read or written with caches off (`TT_CACHE=0`). Returns the
/// file, or `None` without one.
///
/// `TT_BLOCK_CHOICES=<file>` pins the file instead, whatever the fingerprint: an A/B of a code
/// change compares trace words made with the same choices (measuring again picks among near-ties
/// anew: 3 of Qwen4's 18 one-row choices moved between two measurements by one build, runs
/// `1796695350` and `1796695590`). A pinned file may be another build's; the startup report says so.
pub fn use_block_cache(fingerprint: crate::cache::Fingerprint) -> Option<PathBuf> {
    let path = match crate::config::block_choices() {
        Some(pinned) => PathBuf::from(pinned),
        None => crate::cache::root()?
            .join("blocks")
            .join(format!("{}.tsv", fingerprint.hex())),
    };
    let mut choices = choices();
    if choices.file.as_ref().is_none_or(|file| file.path != path) {
        choices.file = Some(ChoicesFile::open(path.clone()));
    }
    Some(path)
}

pub(in crate::tensor) fn encode_reuse(r: Reuse) -> String {
    match r {
        Reuse::Off => "off".into(),
        Reuse::Auto => "auto".into(),
        Reuse::Pull {
            holders,
            b_holders: None,
        } => format!("pull:{holders}"),
        Reuse::Pull {
            holders,
            b_holders: Some(b),
        } => format!("pull:{holders},{b}"),
        Reuse::Multicast { a, b } => {
            format!(
                "mcast:{}{}",
                if a { "a" } else { "" },
                if b { "b" } else { "" }
            )
        }
    }
}

pub(in crate::tensor) fn decode_reuse(s: &str) -> Option<Reuse> {
    Some(match s {
        "off" => Reuse::Off,
        "auto" => Reuse::Auto,
        _ => {
            if let Some(h) = s.strip_prefix("pull:") {
                let mut it = h.split(',');
                let holders = it.next()?.parse().ok()?;
                let b_holders = it.next().map(str::parse).transpose().ok()?;
                if it.next().is_some() {
                    return None;
                }
                Reuse::Pull { holders, b_holders }
            } else {
                let m = s.strip_prefix("mcast:")?;
                if !matches!(m, "" | "a" | "b" | "ab") {
                    return None;
                }
                Reuse::Multicast {
                    a: m.contains('a'),
                    b: m.contains('b'),
                }
            }
        }
    })
}

fn decode_triple(s: &str) -> Option<[usize; 3]> {
    let v: Vec<usize> = s
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .ok()?;
    v.try_into().ok()
}

pub(in crate::tensor) fn encode_choice(c: Option<BlockChoice>) -> String {
    match c {
        None => "none".into(),
        Some(BlockChoice {
            block: [m, k, n],
            reuse,
        }) => {
            format!("{m},{k},{n};{}", encode_reuse(reuse))
        }
    }
}

/// A field of a line that does not parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tensor) struct Damaged;

pub(in crate::tensor) fn decode_choice(
    s: &str,
) -> std::result::Result<Option<BlockChoice>, Damaged> {
    if s == "none" {
        return Ok(None);
    }
    let choice = || {
        let (block, reuse) = s.split_once(';')?;
        Some(BlockChoice {
            block: decode_triple(block)?,
            reuse: decode_reuse(reuse)?,
        })
    };
    choice().map(Some).ok_or(Damaged)
}

pub(in crate::tensor) fn encode_times(t: Option<[f64; 2]>) -> String {
    match t {
        None => "-".into(),
        Some([a, b]) => format!("{a:?},{b:?}"),
    }
}

pub(in crate::tensor) fn decode_times(s: &str) -> std::result::Result<Option<[f64; 2]>, Damaged> {
    if s == "-" {
        return Ok(None);
    }
    let times = || {
        let (a, b) = s.split_once(',')?;
        Some([a.parse().ok()?, b.parse().ok()?])
    };
    times().map(Some).ok_or(Damaged)
}

pub(in crate::tensor) fn encode_thin(c: Option<ThinChoice>) -> String {
    match c {
        None => "none".into(),
        Some(ThinChoice::Pull(h)) => format!("pull:{h}"),
        Some(ThinChoice::Block([a, b, c])) => format!("block:{a},{b},{c}"),
        Some(ThinChoice::PulledBlock([a, b, c], h)) => format!("pulled-block:{h}:{a},{b},{c}"),
    }
}

pub(in crate::tensor) fn decode_thin(s: &str) -> std::result::Result<Option<ThinChoice>, Damaged> {
    if s == "none" {
        return Ok(None);
    }
    let choice = || {
        if let Some(h) = s.strip_prefix("pull:") {
            return Some(ThinChoice::Pull(h.parse().ok()?));
        }
        if let Some(s) = s.strip_prefix("pulled-block:") {
            let (h, block) = s.split_once(':')?;
            let block = decode_triple(block)?;
            return Some(ThinChoice::PulledBlock(block, h.parse().ok()?));
        }
        decode_triple(s.strip_prefix("block:")?).map(ThinChoice::Block)
    };
    choice().map(Some).ok_or(Damaged)
}
