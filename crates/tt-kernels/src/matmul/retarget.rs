//! How the unpack role moves both unpackers on to the next tile pair: a whole retarget, or bases
//! stepped in GPRs where the pairs are evenly spaced.

use super::src_route::SrcFormats;
use crate::datapath::config_program;
use crate::emit;
use tt_isa::backend::{Before, ConfigWord, ConfigWords, Gpr};
use tt_isa::cfg::generated::thcon;
use tt_isa::constant;
use tt_isa::isa::Instruction;
use tt_isa::tile::TileImage;

/// GPRs the matmul's unpack role steps its tiles with: each operand's base
/// address (in `tile_base_units`) and its stride from one pair to the next.
/// Clear of `datapath::SCRATCH_GPR`, the only other GPR a kernel uses.
pub(crate) const A_BASE_GPR: Gpr = Gpr::R24;
pub(crate) const B_BASE_GPR: Gpr = Gpr::R25;
pub(crate) const A_STRIDE_GPR: Gpr = Gpr::R26;
pub(crate) const B_STRIDE_GPR: Gpr = Gpr::R27;

/// The constant step from each tile pair to the next, in bytes, if there is
/// one: `(da, db)`, both non-negative multiples of the tile alignment. One
/// pair has none to need.
pub(super) fn even_strides(pairs: &[(u32, u32)]) -> Option<(u32, u32)> {
    if pairs.len() < 2 {
        return None;
    }
    let step = |i: usize| {
        let (a0, b0) = pairs[i];
        let (a1, b1) = pairs[i + 1];
        Some((a1.checked_sub(a0)?, b1.checked_sub(b0)?))
    };
    let first = step(0)?;
    let align = TileImage::ALIGNMENT as u32;
    if first.0 % align != 0 || first.1 % align != 0 {
        return None;
    }
    (1..pairs.len() - 1)
        .all(|i| step(i) == Some(first))
        .then_some(first)
}

/// Fewest pairs a run of [`even_runs`] may hold for a kernel to step by runs rather than
/// retarget every pair.
pub(super) const MIN_EVEN_RUN: usize = 4;

/// `pairs` cut into maximal runs each evenly spaced as [`even_strides`] needs: `(first, length,
/// (da, db))`, a run of one taking a zero step.
pub(super) fn even_runs(pairs: &[(u32, u32)]) -> Vec<(usize, usize, (u32, u32))> {
    let mut runs = Vec::new();
    let mut start = 0;
    while start < pairs.len() {
        let mut end = start + 1;
        let mut stride = (0, 0);
        if end < pairs.len() {
            if let Some(s) = even_strides(&pairs[start..=end]) {
                stride = s;
                while end + 1 < pairs.len() && even_strides(&pairs[end..=end + 1]) == Some(s) {
                    end += 1;
                }
                end += 1;
            }
        }
        runs.push((start, end - start, stride));
        start = end;
    }
    runs
}

/// [`retarget`] to the pair in the slots at `(a_tile, b_tile)`, with each base and its stride
/// left in the GPRs [`gpr_step`] adds: `SETDMAREG`s, then the bases written
/// to the unpackers.
pub(super) fn gpr_retarget(
    fmts: SrcFormats,
    (a_tile, b_tile): (u32, u32),
    (da, db): (u32, u32),
) -> Vec<Instruction> {
    let units = |x: u32| crate::datapath::tile_base_units(x);
    let mut p = vec![
        emit::wait_for_unpacker0(Before::CONFIG),
        emit::wait_for_unpacker1(Before::CONFIG),
    ];
    for (gpr, v) in [
        (A_BASE_GPR, fmts.a_base(a_tile)),
        (B_BASE_GPR, fmts.b_base(b_tile)),
        (A_STRIDE_GPR, units(da)),
        (B_STRIDE_GPR, units(db)),
    ] {
        p.extend(emit::set_gpr(gpr, v));
    }
    p.extend(write_bases());
    p
}

/// Both bases from their GPRs into the unpackers' configuration, and the
/// separation `WRCFG.md` asks for before an unpack reads it. `A` is in0 and
/// goes to `SrcB` (unpacker 1, `THCON_SEC1`); `B` to `SrcA` (`THCON_SEC0`).
pub(crate) fn write_bases() -> [Instruction; 4] {
    [
        emit::write_word(
            A_BASE_GPR,
            constant!(ConfigWord::of(thcon::THCON_SEC1_REG3_Base_address)),
        ),
        emit::write_word(
            B_BASE_GPR,
            constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address)),
        ),
        tt_isa::sfpu::nop(),
        emit::wait_for_config(Before::UNPACKER),
    ]
}

/// Both bases from their GPRs while the unpackers still run, between tiles of one format. An `UNPACR`
/// takes its configuration as it leaves the Wait Gate, even one still queued behind others
/// (`UNPACR_Regular.md`, instruction scheduling), so a write behind it moves only the unpacks after
/// it; one instruction lets the write land (`WRCFG.md`).
pub(crate) fn moved_bases() -> [Instruction; 3] {
    let [a, b, nop, _] = write_bases();
    [a, b, nop]
}

/// On to the next tile pair: once both unpackers have drained, each base
/// plus its stride (`ADDDMAREG`, `step38_gpr_add`), settled and written back. The same
/// nine words every pair.
pub(crate) fn gpr_step() -> Vec<Instruction> {
    let mut p = vec![
        emit::wait_for_unpacker0(Before::CONFIG),
        emit::wait_for_unpacker1(Before::CONFIG),
        emit::add_gprs(A_BASE_GPR, A_STRIDE_GPR, A_BASE_GPR),
        emit::add_gprs(B_BASE_GPR, B_STRIDE_GPR, B_BASE_GPR),
        // A `WRCFG` may read a GPR's old value while the sum is still being made (`ScalarUnit.md`).
        crate::datapath::gpr_settled(),
    ];
    p.extend(write_bases());
    p
}

/// Point both unpackers at a new pair of tiles, in the slots at `a_tile` and `b_tile`, between `UNPACR`s.
///
/// The next unpack must not start before the write has landed (`WRCFG` is not visible for two
/// cycles, `ConfigurationUnit.md`). This form also drains both unpackers, which a base alone does
/// not need ([`moved_bases`]).
pub(super) fn retarget(fmts: SrcFormats, a_tile: u32, b_tile: u32) -> Vec<Instruction> {
    let mut p = vec![
        emit::wait_for_unpacker0(Before::CONFIG),
        emit::wait_for_unpacker1(Before::CONFIG),
    ];
    let mut words = ConfigWords::new();
    // `A` is in0 and goes to `SrcB`; `B` is in1 and goes to `SrcA`, as in LLK.
    emit::built(words.set_all(&[
        (thcon::THCON_SEC1_REG3_Base_address, fmts.a_base(a_tile)),
        (thcon::THCON_SEC0_REG3_Base_address, fmts.b_base(b_tile)),
    ]));
    p.extend(config_program(&words));
    p.push(emit::wait_for_config(Before::UNPACKER));
    p
}
