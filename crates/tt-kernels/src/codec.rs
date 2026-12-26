//! The bytes of what a process keeps on disk for the next one (`crate::plan_store`,
//! `crate::trace_snapshot`): integers as LEB128 and what is made of them, and a sum that tells a
//! torn or altered file.

use std::collections::{BTreeMap, BTreeSet};

/// Integers as LEB128, everything else made of them.
#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u64(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }

    pub fn len(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub fn flag(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }

    pub fn text(&mut self, s: &str) {
        self.len(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }

    pub fn option(&mut self, v: Option<usize>) {
        self.len(v.map_or(0, |v| v + 1));
    }

    pub fn all<T>(&mut self, items: &[T], mut each: impl FnMut(&mut Self, &T)) {
        self.len(items.len());
        for i in items {
            each(self, i);
        }
    }

    /// `bytes` as they are, their count first.
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.len(bytes.len());
        self.0.extend_from_slice(bytes);
    }

    /// `words`, their count first, four bytes each.
    pub fn words(&mut self, words: &[u32]) {
        self.len(words.len());
        self.0.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    }

    /// A tile set, as runs of evenly spaced tiles: a unit's share of a tensor dealt by the page.
    pub fn tiles(&mut self, set: &BTreeSet<u32>) {
        let tiles: Vec<u32> = set.iter().copied().collect();
        let mut runs: Vec<[u32; 3]> = Vec::new();
        let mut i = 0;
        while i < tiles.len() {
            let step = tiles.get(i + 1).map_or(1, |n| n - tiles[i]);
            let mut n = 1;
            while tiles
                .get(i + n)
                .is_some_and(|&t| t - tiles[i + n - 1] == step)
            {
                n += 1;
            }
            runs.push([tiles[i], step, n as u32]);
            i += n;
        }
        self.all(&runs, |w, r| r.iter().for_each(|&v| w.u64(v.into())));
    }

    pub fn by_unit(&mut self, m: &BTreeMap<usize, BTreeSet<u32>>) {
        self.len(m.len());
        for (&u, tiles) in m {
            self.len(u);
            self.tiles(tiles);
        }
    }
}

/// Reads what [`Writer`] wrote; `None` past the end or where a value is not one.
pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn byte(&mut self) -> Option<u8> {
        let (&b, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(b)
    }

    pub fn u64(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            v |= u64::from(b & 0x7f).checked_shl(shift)?;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }

    pub fn u32(&mut self) -> Option<u32> {
        self.u64()?.try_into().ok()
    }

    pub fn size(&mut self) -> Option<usize> {
        self.u64()?.try_into().ok()
    }

    pub fn flag(&mut self) -> Option<bool> {
        match self.byte()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.size()?;
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b)
    }

    pub fn words(&mut self) -> Option<Vec<u32>> {
        let n = self.size()?.checked_mul(4)?;
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        let words = b.chunks_exact(4);
        Some(
            words
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect(),
        )
    }

    pub fn text(&mut self) -> Option<&'a str> {
        let n = self.size()?;
        let (s, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        std::str::from_utf8(s).ok()
    }

    pub fn option(&mut self) -> Option<Option<usize>> {
        Some(self.size()?.checked_sub(1))
    }

    pub fn all<T>(&mut self, mut each: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        // Every item takes a byte or more: a count past what is left is not one.
        let n = self.size().filter(|&n| n <= self.0.len())?;
        (0..n).map(|_| each(self)).collect()
    }

    pub fn tiles(&mut self) -> Option<BTreeSet<u32>> {
        let mut out = BTreeSet::new();
        for [at, step, n] in self.all(|r| Some([r.u32()?, r.u32()?, r.u32()?]))? {
            for i in 0..n {
                out.insert(at.checked_add(step.checked_mul(i)?)?);
            }
        }
        Some(out)
    }

    pub fn by_unit(&mut self) -> Option<BTreeMap<usize, BTreeSet<u32>>> {
        let pairs = self.all(|r| Some((r.size()?, r.tiles()?)))?;
        Some(pairs.into_iter().collect())
    }
}

/// FNV-1a over eight bytes at a time: a torn or altered file is not read.
pub fn sum(bytes: &[u8]) -> u64 {
    bytes
        .chunks(8)
        .fold(0xcbf2_9ce4_8422_2325 ^ bytes.len() as u64, |h, c| {
            let mut word = [0; 8];
            word[..c.len()].copy_from_slice(c);
            (h ^ u64::from_le_bytes(word))
                .wrapping_mul(0x0000_0100_0000_01b3)
                .rotate_left(29)
        })
}
