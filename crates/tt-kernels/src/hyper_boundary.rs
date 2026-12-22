//! A hyper-connection boundary (a block's write `x' = x + cat_s(y w_s)`, then the next block's
//! read of `x'`: the streams' grouped norm, `down`, `up`, the gated mean and `inject`) as one
//! launch a unit: L1 dataflow plan, Phase 4.0 (`docs/learnings/performance-log.md`, the L1
//! region probes of 2026-12-22).
//!
//! A unit owns one tile row and one column block of every stream, so the write, the gating and
//! the streams' mean stay on the unit; only the norm's statistic (handed down a group, unit to
//! unit) and the products' contraction over all `S H` columns (read from the group's other units'
//! L1) cross units. A group is `k` units of one grid column: the probes measured four units each
//! reading the other three's 256 KiB in 34.1 us down a column against 58.5 us along a row (a
//! row's reads share NoC 0's links), in 16 KiB reads (4 KiB ones 2.7x slower), each unit reading
//! its holders in a staggered order.
//!
//! This module places the boundary: its groups come from the session's units, which are the
//! chip's discovered grid (ARC; harvesting differs between chips), never a fixed one. A column
//! with fewer than `k` units gives no group from what is left, and with no group at all the
//! boundary is not placed (the caller composes it).

/// Most units in a group: a group's units hand the statistic on one at a time.
pub const MAX_K: usize = 8;

/// The largest peer read (`tt_isa::dm::MAX_REQUEST_BYTES`): a reader's rate falls ~4x at 4 KiB.
pub const PEER_READ: u32 = 16 * 1024;

/// Where a boundary runs: its groups of units and the tile row each group takes in each wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// Units a group.
    pub k: usize,
    /// Each group's units (indices into the session's units), top to bottom of one grid column.
    pub groups: Vec<Vec<usize>>,
    /// Each tile row's group: row `r` on group `r % groups`, wave `r / groups`.
    pub rows: usize,
}

impl Placement {
    /// The group tile row `r` runs on.
    pub fn group_of(&self, r: usize) -> usize {
        r % self.groups.len()
    }

    /// The tile rows of group `g`, in the order it runs them.
    pub fn rows_of(&self, g: usize) -> impl Iterator<Item = usize> + '_ {
        (g..self.rows).step_by(self.groups.len())
    }

    /// Waves: the most tile rows any group runs.
    pub fn waves(&self) -> usize {
        self.rows.div_ceil(self.groups.len())
    }

    /// Units that run nothing: neither in a group, nor in a group with a row.
    pub fn idle(&self, units: usize) -> usize {
        let busy = self.groups.len().min(self.rows) * self.k;
        units - busy
    }
}

/// Groups of `k` units down each grid column of `tiles` (the session's units' `(x, y)`, in unit
/// order): each column's units top to bottom, cut into runs of `k` from the top; what is left of
/// a column below its last whole run joins no group. Ordered by column, then down it.
pub fn column_groups(tiles: &[(u8, u8)], k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return Vec::new();
    }
    let mut columns: std::collections::BTreeMap<u8, Vec<(u8, usize)>> = Default::default();
    for (i, &(x, y)) in tiles.iter().enumerate() {
        columns.entry(x).or_default().push((y, i));
    }
    let mut groups = Vec::new();
    for units in columns.values_mut() {
        units.sort_unstable();
        for run in units.chunks_exact(k) {
            groups.push(run.iter().map(|&(_, i)| i).collect());
        }
    }
    groups
}

/// The boundary of `rows` tile rows over `tiles` (the session's units' `(x, y)`) in groups of
/// `k`, or `None` where no grid column has `k` units (or `k` is outside `2..=MAX_K`).
pub fn place(tiles: &[(u8, u8)], k: usize, rows: usize) -> Option<Placement> {
    if !(2..=MAX_K).contains(&k) || rows == 0 {
        return None;
    }
    let groups = column_groups(tiles, k);
    (!groups.is_empty()).then_some(Placement { k, groups, rows })
}

/// A stream's `tiles` column tiles in `k` blocks, the larger first (`[13, 13, 13, 13, 12]` for 64
/// in 5): member `c` of a group owns block `c` of every stream.
pub fn blocks(tiles: usize, k: usize) -> Vec<std::ops::Range<usize>> {
    let (q, r) = (tiles / k, tiles % k);
    let mut at = 0;
    (0..k)
        .map(|c| {
            let n = q + usize::from(c < r);
            at += n;
            at - n..at
        })
        .collect()
}

/// The order member `c` of a group of `k` reads its holders: `c + 1`, `c + 2`, ... around the
/// group, so no holder starts with every reader (the probes: 3-11% over one order for all).
pub fn holders(c: usize, k: usize) -> impl Iterator<Item = usize> {
    (1..k).map(move |i| (c + i) % k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A p150a's Tensix grid with columns `xs` enabled: rows 2-11 of each, in the session's order
    /// (row by row), as discovery gives it.
    fn grid(xs: &[u8]) -> Vec<(u8, u8)> {
        (2..12u8)
            .flat_map(|y| xs.iter().map(move |&x| (x, y)))
            .collect()
    }

    const CARD_0: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14];

    #[test]
    fn card_0s_grid_in_columns_of_4_and_5() {
        let tiles = grid(&CARD_0);
        let p = place(&tiles, 4, 32).unwrap();
        assert_eq!(p.groups.len(), 24, "two groups of 4 a column of 10");
        assert_eq!(p.idle(tiles.len()), 24);
        assert_eq!(p.waves(), 2);
        let p = place(&tiles, 5, 32).unwrap();
        assert_eq!(p.groups.len(), 24);
        assert_eq!(p.idle(tiles.len()), 0);
        for g in &p.groups {
            let x = tiles[g[0]].0;
            let ys: Vec<u8> = g.iter().map(|&u| tiles[u].1).collect();
            assert!(g.iter().all(|&u| tiles[u].0 == x), "one column: {g:?}");
            assert!(
                ys.windows(2).all(|w| w[1] == w[0] + 1),
                "top to bottom: {ys:?}"
            );
        }
    }

    /// Another chip's harvesting: fewer columns, other `x`; and a session of fewer units than the
    /// grid, whose last row is short. Groups come only from whole runs of a column.
    #[test]
    fn a_smaller_or_ragged_grid_gives_fewer_groups() {
        let tiles = grid(&[1, 2, 3, 5, 6, 7, 10, 11, 12, 13]);
        assert_eq!(place(&tiles, 4, 32).unwrap().groups.len(), 20);
        // 37 units: rows 2-4 whole (12 a row), one unit of row 5.
        let tiles: Vec<_> = grid(&CARD_0).into_iter().take(37).collect();
        assert!(place(&tiles, 4, 32).is_some_and(|p| p.groups.len() == 1));
        assert_eq!(place(&tiles, 5, 32), None);
        let tiles: Vec<_> = grid(&CARD_0).into_iter().take(36).collect();
        assert_eq!(place(&tiles, 4, 32), None, "no column has 4 units");
        assert_eq!(place(&grid(&CARD_0), 1, 32), None);
        assert_eq!(place(&grid(&CARD_0), 4, 0), None);
    }

    #[test]
    fn rows_go_round_the_groups_in_waves() {
        let p = place(&grid(&CARD_0), 4, 32).unwrap();
        let mut seen = [0; 32];
        for g in 0..p.groups.len() {
            for r in p.rows_of(g) {
                assert_eq!(p.group_of(r), g);
                seen[r] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
        assert_eq!(p.rows_of(0).count(), 2);
        assert_eq!(p.rows_of(8).count(), 1);
    }

    #[test]
    fn blocks_and_holders() {
        let b = blocks(64, 5);
        assert_eq!(
            b.iter().map(|r| r.len()).collect::<Vec<_>>(),
            [13, 13, 13, 13, 12]
        );
        assert_eq!(b.last().unwrap().end, 64);
        assert_eq!(blocks(64, 4)[2], 32..48);
        for k in 2..=MAX_K {
            for c in 0..k {
                let mut h: Vec<_> = holders(c, k).collect();
                assert_eq!(h[0], (c + 1) % k);
                h.push(c);
                h.sort_unstable();
                assert_eq!(h, (0..k).collect::<Vec<_>>());
            }
        }
    }
}
