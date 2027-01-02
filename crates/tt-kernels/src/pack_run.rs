//! Runs of tiles packed from `Dst`: the packer is configured at the first one, and a tile after it is
//! one replayed body ([`crate::datapath::pack_tile_body`]), with nothing written or drained between
//! two. A run longer than the packer's counters reach is configured again where they end
//! ([`pack_run_tiles`]: 64 slots). A single tile, or tiles with no one distance between them in L1 and in `Dst`, are
//! [`crate::datapath::pack_tile_from_dst`]'s.

use tt_isa::backend::{Before, ConfigWords};
use tt_isa::frontend;
use tt_isa::isa::Instruction;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};
use tt_isa::sync::{self, Semaphore, Unit};
use tt_isa::tile::L1Format;

use crate::code::{Code, Loop};
use crate::datapath::{
    pack_run_tiles, pack_tile_body, pack_tile_from_dst_as, pack_tiles_config,
    pack_tiles_from_first_row, pack_tiles_setup, pack_with_config, TILE_DST_ROWS,
};
use crate::emit;

/// Tiles one distance apart in L1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackRun {
    /// The first tile's datums.
    pub(crate) to: u32,
    /// Bytes from one tile to the next.
    pub(crate) stride: u32,
    pub(crate) tiles: usize,
    /// The first tile's `Dst` row.
    pub(crate) row: u32,
    /// FP32, or BF16 of what [`crate::bf16`]'s quantize has rounded.
    pub(crate) format: L1Format,
}

impl PackRun {
    /// `tiles` FP32 tiles to slots one after another from the one at `at`, from `Dst` row `row`.
    pub(crate) fn slots(at: u32, tiles: usize, row: u32) -> Self {
        PackRun {
            to: at + SLOT_DATA,
            stride: SLOT_BYTES,
            tiles,
            row,
            format: L1Format::Fp32,
        }
    }

    /// The run in parts that one configuration packs each; `dst_rows` from a tile to the next in `Dst`.
    fn parts(self, dst_rows: u32) -> impl Iterator<Item = PackRun> {
        let most = pack_run_tiles(self.stride);
        (0..self.tiles).step_by(most).map(move |first| PackRun {
            to: self.to + first as u32 * self.stride,
            row: self.row + first as u32 * dst_rows,
            tiles: most.min(self.tiles - first),
            ..self
        })
    }

    /// Each tile from the one place in `Dst`, once `computed` is posted, with `free` posted after it.
    /// The packer is configured under a part's first tile's `computed`: no other role writes `Config` then.
    pub(crate) fn handed_over(&self, computed: Semaphore, free: Semaphore) -> Code {
        let mut code = Code::default();
        for part in self.parts(0) {
            code.append(&part.part_handed_over(computed, free));
        }
        code
    }

    /// [`Self::handed_over`] of a part.
    fn part_handed_over(&self, computed: Semaphore, free: Semaphore) -> Code {
        let mut code = Code::default();
        let pack = &mut code.ins;
        pack.extend(sync::take(computed, Before::PACKER));
        if self.tiles == 1 {
            pack.extend(pack_tile_from_dst_as(self.to, self.row, self.format));
            pack.extend(sync::post_after(Unit::Packer, free));
            return code;
        }
        let mut tile = pack_tile_body();
        tile.push(pack_tiles_from_first_row());
        pack.extend(self.first(&tile));
        pack.extend(sync::post_after(Unit::Packer, free));
        let rest = pack.len();
        pack.extend(sync::take(computed, Before::PACKER));
        pack.push(replay(&tile));
        pack.extend(sync::post_after(Unit::Packer, free));
        let rest = Loop::since(rest, pack, self.tiles - 1);
        code.loops.push(rest);
        code
    }

    /// The tiles of `Dst` from [`Self::row`] on, one after another.
    pub(crate) fn in_a_row(&self) -> Vec<Instruction> {
        let parts = self.parts(TILE_DST_ROWS);
        parts.flat_map(|part| part.part_in_a_row()).collect()
    }

    /// [`Self::in_a_row`] of a part.
    fn part_in_a_row(&self) -> Vec<Instruction> {
        if self.tiles < 2 {
            return pack_tile_from_dst_as(self.to, self.row, self.format);
        }
        let tile = pack_tile_body();
        let mut pack = self.first(&tile);
        pack.extend(std::iter::repeat_n(replay(&tile), self.tiles - 1));
        pack
    }

    /// The packer configured for the run, and the first tile packed as its `body` is recorded.
    fn first(&self, body: &[Instruction]) -> Vec<Instruction> {
        let mut words = ConfigWords::new();
        pack_tiles_config(
            &mut words,
            self.to.into(),
            self.row,
            self.tiles as u32,
            self.stride,
            self.format,
        )
        .expect("a layout's slots are aligned and in L1");
        let mut pack = pack_with_config(&words, &pack_tiles_setup());
        emit::built(frontend::record(0, body, true, &mut pack));
        pack
    }
}

/// `body` again, as [`PackRun::first`] recorded it.
fn replay(body: &[Instruction]) -> Instruction {
    emit::built(frontend::replay(0, body.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::transfers;

    fn run(tiles: usize, format: L1Format) -> PackRun {
        PackRun {
            format,
            ..PackRun::slots(0x2_0000, tiles, 128)
        }
    }

    /// What the packer does at every `PACR`, and the handovers around them, are a whole pack's of
    /// each tile: its configuration, its `Dst` rows and its place in L1. **Negative control:** the
    /// same runs a `Dst` tile on, and a step short in L1.
    #[test]
    fn a_run_packs_what_whole_packs_do() {
        let (computed, free) = (Semaphore::ALL[0], Semaphore::ALL[1]);
        let whole = |run: PackRun, dst_step: u32| {
            let mut each = Vec::new();
            for k in 0..run.tiles as u32 {
                let (to, row) = (run.to + k * run.stride, run.row + k * dst_step);
                each.push(pack_tile_from_dst_as(to, row, run.format));
            }
            each
        };
        for format in [L1Format::Fp32, L1Format::Bf16] {
            // 64 slots are all that the packer's counters reach, 65 and 130 are not.
            for tiles in [0, 1, 2, 3, 33, 64, 65, 130] {
                let run = run(tiles, format);
                let handed: Vec<_> = (whole(run, 0).into_iter())
                    .flat_map(|tile| {
                        let taken = sync::take(computed, Before::PACKER);
                        let given = sync::post_after(Unit::Packer, free);
                        [Vec::from(taken), tile, Vec::from(given)].concat()
                    })
                    .collect();
                let got = transfers(&run.handed_over(computed, free).expand());
                assert_eq!(got, transfers(&handed), "{tiles} tiles handed over");
                if tiles > 1 {
                    let other = PackRun {
                        stride: 4096,
                        ..run
                    };
                    let other = transfers(&other.handed_over(computed, free).expand());
                    assert_ne!(other, got, "{tiles} tiles, a shorter step");
                }
            }
            for tiles in [1, 2, 6] {
                let run = run(tiles, format);
                let got = transfers(&run.in_a_row());
                assert_eq!(got, transfers(&whole(run, 64).concat()), "{tiles} in a row");
                if tiles > 1 {
                    assert_ne!(got, transfers(&whole(run, 0).concat()), "{tiles}, one row");
                }
            }
        }
    }
}
