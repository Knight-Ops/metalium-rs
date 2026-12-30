//! A run's log, `fsync`'d a line at a time, and what identifies the run: its stamp and the host's boot.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::util::unix_secs;

pub(crate) struct Log(File);

impl Log {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map(Log)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Append and `fsync`: a line that is not on disk when the host dies is a line
    /// that was never written.
    pub(crate) fn line(&mut self, s: &str) -> Result<(), String> {
        writeln!(self.0, "{s}").map_err(|e| e.to_string())?;
        self.0.sync_all().map_err(|e| e.to_string())
    }
}

pub(crate) fn boot_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".into())
}

/// A run ID no other run has: the clock, bumped past any `<stamp>.log` that already exists. The
/// file is created exclusively, so two runs that finish building in the same second (one job per
/// card, in parallel) take different IDs instead of sharing a log and overwriting each other's
/// collected benchmark files.
pub(crate) fn claim_stamp(dir: &Path) -> Result<u64, String> {
    let mut stamp = unix_secs();
    loop {
        let path = dir.join(format!("{stamp}.log"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => return Ok(stamp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => stamp += 1,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two runs that start in the same second have a log each.
    #[test]
    fn a_stamp_is_claimed_once() {
        let dir = std::env::temp_dir().join(format!("xtask-stamp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let [a, b] = [claim_stamp(&dir).unwrap(), claim_stamp(&dir).unwrap()];
        assert!(a < b);
        Log::open(&dir.join(format!("{b}.log")))
            .unwrap()
            .line("START")
            .unwrap();
        let first = std::fs::read_to_string(dir.join(format!("{a}.log"))).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(first, "", "the other run's line");
    }
}
