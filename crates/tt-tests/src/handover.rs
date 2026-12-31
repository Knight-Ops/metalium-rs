//! Words a test's child process leaves for the test.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::data::words;

/// A file of its own, named before the child that fills it is made: `fork_scope` returns nothing of what its
/// closure computed.
pub struct Handover(PathBuf);

impl Default for Handover {
    fn default() -> Self {
        Self::new()
    }
}

impl Handover {
    /// Make it in the test, before the fork.
    pub fn new() -> Self {
        static MADE: AtomicU32 = AtomicU32::new(0);
        let n = MADE.fetch_add(1, Ordering::Relaxed);
        let name = format!("tt-tests-{}-{n}.bin", std::process::id());
        Self(std::env::temp_dir().join(name))
    }

    /// Leave `rows`, in place of what an earlier child left.
    pub fn save(&self, rows: &[Vec<u32>]) {
        let row = |r: &Vec<u32>| [&[r.len() as u32], &r[..]].concat();
        let bytes: Vec<u8> = rows
            .iter()
            .flat_map(row)
            .flat_map(u32::to_le_bytes)
            .collect();
        std::fs::write(&self.0, bytes)
            .unwrap_or_else(|e| panic!("could not write {}: {e}", self.0.display()));
    }

    /// Take what the last child left.
    pub fn load(&self) -> Vec<Vec<u32>> {
        let read = std::fs::read(&self.0)
            .unwrap_or_else(|e| panic!("no child left {}: {e}", self.0.display()));
        let _ = std::fs::remove_file(&self.0);
        let mut left = &words(&read)[..];
        let mut rows = Vec::new();
        while let Some((&n, rest)) = left.split_first() {
            let (row, rest) = rest.split_at(n as usize);
            rows.push(row.to_vec());
            left = rest;
        }
        rows
    }

    /// [`Handover::save`] one row.
    pub fn save_row(&self, row: &[u32]) {
        self.save(&[row.to_vec()]);
    }

    /// [`Handover::load`] what [`Handover::save_row`] left.
    pub fn load_row(&self) -> Vec<u32> {
        self.load().concat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_s_rows_are_its_test_s() {
        let (one, other) = (Handover::new(), Handover::new());
        let rows = vec![vec![1, u32::MAX], vec![], vec![7]];
        tt_ttsim::fork_scope(|| {
            one.save(&rows);
            other.save_row(&[5, 6]);
        })
        .unwrap();
        assert_eq!(one.load(), rows);
        assert_eq!(other.load_row(), [5, 6]);
    }
}
