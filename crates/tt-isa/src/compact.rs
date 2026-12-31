//! A dense row's chosen datums slid together, in L1 ([`crate::dm::op::COMPACT`]).
//!
//! A kernel can say which places of a row it chooses, a flag a place, but not bring them together:
//! where a datum goes depends on every flag before it. The writing mover does that between the
//! kernel's pack and its own writes, so that what leaves the tile is as long as what was chosen.
//! It is what lets a choice be made in levels (`tt_kernels::sfpu::choose`): each unit's survivors are
//! a short row again.
//!
//! **Dense places.** A dense row is consecutive tile slots; place `c` is datum `(c / 32 % 32, c % 32)`
//! of tile `c / 1024`, the form `tt_kernels::tensor::pack_rows` writes. Sixteen consecutive places
//! are one face row, consecutive in memory ([`run_at`]).
//!
//! **In place.** The `q`th kept datum comes from a place at or past `q`, and a place is read before it
//! is written, so each region is its own output.

use crate::dm::{face_index, MoverError, TILE_DATA, TILE_SLOT};

/// What fills the keys' places past the kept: the least in the hardware's order, no score's key
/// (`tt_kernels::sfpu::choose`).
pub const NONE: u32 = 0xffff_ffff;

/// The most places one entry walks: the tiles a kernel holds.
pub const PLACES_MAX: u32 = 8 * 1024;

/// Places in one run of consecutive words.
const RUN: u32 = 16;

/// [`crate::dm::op::COMPACT`], checked.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Compact {
    /// The flags' first slot, where the ids go.
    pub flags: u32,
    /// The keys' first slot, or 0.
    pub keys: u32,
    /// The ids' first slot, or 0 for `first` and on.
    pub ids: u32,
    pub count: u32,
    pub first: u32,
    pub keep: u32,
    /// What the ids' places past the kept hold.
    pub fill: u32,
}

/// The byte offset, from a dense row's first slot, of run `r`'s first datum.
pub const fn run_at(r: u32) -> u32 {
    let (row, half) = (r / 2 % 32, r % 2);
    r / 64 * TILE_SLOT as u32
        + TILE_DATA as u32
        + face_index(row as usize, (half * RUN) as usize) as u32 * 4
}

impl Compact {
    /// The entry's words.
    pub const fn encode(self) -> [u32; 8] {
        [
            crate::dm::op::COMPACT,
            self.flags,
            self.keys,
            self.ids,
            self.count,
            self.first,
            self.keep,
            self.fill,
        ]
    }

    /// The entry `w` spells, its three regions within what a list may name in L1.
    pub fn decode(w: [u32; 8]) -> Result<Self, MoverError> {
        let c = Compact {
            flags: w[1],
            keys: w[2],
            ids: w[3],
            count: w[4],
            first: w[5],
            keep: w[6],
            fill: w[7],
        };
        if c.count == 0
            || c.count > PLACES_MAX
            || c.keep == 0
            || c.keep > PLACES_MAX
            || c.keep % RUN != 0
        {
            return Err(MoverError::LENGTH);
        }
        let places = if c.count > c.keep { c.count } else { c.keep };
        let bytes = u64::from(places.div_ceil(1024)) * TILE_SLOT;
        for (at, optional) in [(c.flags, false), (c.keys, true), (c.ids, true)] {
            if optional && at == 0 {
                continue;
            }
            if at % 16 != 0
                || u64::from(at) < crate::l1::LISTED.base
                || u64::from(at) + bytes > crate::l1::LISTED.end
            {
                return Err(MoverError::ALIGNMENT);
            }
        }
        Ok(c)
    }

    /// Run it over L1 as `read` and `write` reach it, a word at an address. How many were kept, or
    /// DOMAIN at the first past `keep`.
    #[inline(always)]
    pub fn run(
        &self,
        read: impl Fn(u32) -> u32,
        mut write: impl FnMut(u32, u32),
    ) -> Result<u32, MoverError> {
        let (mut kept, mut to) = (0, run_at(0));
        let mut place = 0;
        while place < self.count {
            let from = run_at(place / RUN);
            let here = if self.count - place < RUN {
                self.count - place
            } else {
                RUN
            };
            let mut four = [0; 4];
            let mut i = 0;
            while i < here {
                let at = from + i * 4;
                // Four at a time, so no load waits for the one before it and an unchosen four is
                // one test. No place read here has been written: the kept so far are fewer.
                if i % 4 == 0 {
                    let base = self.flags + at;
                    four = [read(base), read(base + 4), read(base + 8), read(base + 12)];
                    if four[0] | four[1] | four[2] | four[3] == 0 {
                        i += 4;
                        continue;
                    }
                }
                if four[(i % 4) as usize] == 1 {
                    if kept == self.keep {
                        return Err(MoverError::DOMAIN);
                    }
                    let id = match self.ids {
                        0 => self.first.wrapping_add(place + i),
                        ids => read(ids + at),
                    };
                    if self.keys != 0 {
                        write(self.keys + to, read(self.keys + at));
                    }
                    write(self.flags + to, id);
                    kept += 1;
                    to = if kept % RUN == 0 {
                        run_at(kept / RUN)
                    } else {
                        to + 4
                    };
                }
                i += 1;
            }
            place += RUN;
        }
        let mut q = kept;
        while q < self.keep {
            if self.keys != 0 {
                write(self.keys + to, NONE);
            }
            write(self.flags + to, self.fill);
            q += 1;
            to = if q % RUN == 0 {
                run_at(q / RUN)
            } else {
                to + 4
            };
        }
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::vec::Vec;

    const FLAGS: u32 = 0x3_0000;
    const KEYS: u32 = 0x4_0000;
    const IDS: u32 = 0x5_0000;

    fn at(c: u32) -> u32 {
        run_at(c / 16) + c % 16 * 4
    }

    fn run(
        c: Compact,
        flags: &[u32],
        ids: Option<&[u32]>,
    ) -> (Result<u32, MoverError>, Vec<[u32; 2]>) {
        let l1 = RefCell::new(BTreeMap::new());
        for (i, &f) in flags.iter().enumerate() {
            let i = i as u32;
            l1.borrow_mut().insert(FLAGS + at(i), f);
            l1.borrow_mut().insert(KEYS + at(i), 1000 + i);
            if let Some(ids) = ids {
                l1.borrow_mut().insert(IDS + at(i), ids[i as usize]);
            }
        }
        let kept = c.run(
            |a| l1.borrow()[&a],
            |a, v| {
                l1.borrow_mut().insert(a, v);
            },
        );
        let l1 = l1.borrow();
        let get = |base: u32, q| l1.get(&(base + at(q))).copied().unwrap_or(0xdead);
        (
            kept,
            (0..c.keep).map(|q| [get(KEYS, q), get(FLAGS, q)]).collect(),
        )
    }

    fn entry(count: u32, keep: u32) -> Compact {
        Compact {
            flags: FLAGS,
            keys: KEYS,
            ids: 0,
            count,
            first: 5000,
            keep,
            fill: 77,
        }
    }

    #[test]
    fn a_place_is_where_a_packed_row_has_it() {
        for c in [0u32, 1, 15, 16, 31, 32, 511, 512, 1023, 1024, 6143] {
            let (t, r, j) = (c / 1024, c / 32 % 32, c % 32);
            let want = t * TILE_SLOT as u32
                + TILE_DATA as u32
                + face_index(r as usize, j as usize) as u32 * 4;
            assert_eq!(at(c), want, "{c}");
        }
    }

    #[test]
    fn the_kept_come_together_in_order_and_the_rest_is_filled() {
        for (count, every, keep) in [
            (6144, 13, 512),
            (2048, 1, 2048),
            (100, 7, 16),
            (40, 50, 512),
        ] {
            // A flag that is neither 0 nor 1 keeps nothing.
            let flags: Vec<u32> = (0..count)
                .map(|c| match c % every {
                    0 => 1,
                    1 => 2,
                    _ => 0,
                })
                .collect();
            let kept: Vec<u32> = (0..count).filter(|c| c % every == 0).collect();
            let ids: Vec<u32> = (0..count).map(|c| 7 * c).collect();
            for ids in [None, Some(&ids[..])] {
                let c = Compact {
                    ids: if ids.is_some() { IDS } else { 0 },
                    ..entry(count, keep)
                };
                let (n, got) = run(c, &flags, ids);
                assert_eq!(n, Ok(kept.len() as u32));
                for (q, [key, id]) in got.into_iter().enumerate() {
                    let want = kept.get(q).map_or([NONE, 77], |&c| {
                        [1000 + c, ids.map_or(5000 + c, |ids| ids[c as usize])]
                    });
                    assert_eq!([key, id], want, "{count} places, every {every}, {q}");
                }
            }
        }
    }

    #[test]
    fn more_than_fit_is_refused_and_without_keys_none_are_touched() {
        assert_eq!(
            run(entry(64, 16), &[1; 64], None).0,
            Err(MoverError::DOMAIN)
        );
        let c = Compact {
            keys: 0,
            ..entry(64, 64)
        };
        let (n, got) = run(c, &[1; 64], None);
        assert_eq!(n, Ok(64));
        assert_eq!(got[3], [1003, 5003]);
    }

    #[test]
    fn an_entry_round_trips_and_a_bad_one_is_refused() {
        let good = entry(6144, 512);
        assert_eq!(Compact::decode(good.encode()), Ok(good));
        let bad = |f: &dyn Fn(&mut Compact)| {
            let mut c = good;
            f(&mut c);
            Compact::decode(c.encode())
        };
        assert_eq!(bad(&|c| c.count = 0), Err(MoverError::LENGTH));
        assert_eq!(bad(&|c| c.count = PLACES_MAX + 1), Err(MoverError::LENGTH));
        assert_eq!(bad(&|c| c.keep = 0), Err(MoverError::LENGTH));
        assert_eq!(bad(&|c| c.keep = 24), Err(MoverError::LENGTH));
        assert_eq!(bad(&|c| c.flags = 0), Err(MoverError::ALIGNMENT));
        assert_eq!(bad(&|c| c.keys += 4), Err(MoverError::ALIGNMENT));
        // A region's last slot must fit too.
        let end = crate::l1::LISTED.end as u32;
        assert_eq!(bad(&|c| c.ids = end - 0x1040), Err(MoverError::ALIGNMENT));
    }
}
