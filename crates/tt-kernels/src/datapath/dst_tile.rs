//! Whole tiles between L1 and `Dst`, at a fixed address or one stepped in a GPR.

use super::pack::{pack_config, pack_rows, PackStages};
use super::unpack::{
    clear_unpacker0_adcs, set_adc_x_unpack, thread_config, tile_base_units, unpack_config,
    unpack_instruction,
};
use super::{config_program, flat_descriptor, SCRATCH_GPR};
use crate::emit;
use tt_isa::backend::{self, Before, ConfigWord, ConfigWords, Gpr, Until};
use tt_isa::cfg::generated::{global, thcon};
use tt_isa::constant;
use tt_isa::isa::generated::{encode, typed};
use tt_isa::isa::{Bits, Instruction};
use tt_isa::tile::{L1Format, TileDescriptor};

/// Datums in a 32x32 FP32 tile.
pub const TILE_DATUMS: u32 = 1024;
/// `Dst` rows one FP32 tile fills, sixteen datums to a row: its four faces in
/// order, each sixteen rows of one face row apiece.
pub const TILE_DST_ROWS: u32 = TILE_DATUMS / 16;

/// `ZEROACC` of all of `Dst`: mode 3, `CLR_ALL` in LLK's encoding too (divergence row 40).
pub const CLEAR_DST: Instruction =
    typed::zeroacc(Bits::of::<3>(), Bits::ZERO, Bits::ZERO, Bits::ZERO);

/// `ZEROACC` of block `block` of `Dst`: sixteen 16-bit rows, which are eight of FP32's.
pub fn clear_dst_block(block: u32) -> Instruction {
    let block = Bits::new(block).expect("a block of `Dst` is named by ten bits");
    typed::zeroacc(Bits::ONE, Bits::ZERO, Bits::ZERO, block)
}

/// `SETRWC` taking the issuing thread's `Dst` row counter back to zero.
pub const CLEAR_DST_RWC: Instruction = constant!(encode::Setrwc::ZERO.dst(1).encode());

/// The `REG5_Dest_cntx0_address` that lands an unpack's first datum in `Dst`
/// row `row`: `Dst` row is `OutAddr / 16 - 4` (`UNPACR_Regular.md`),
/// so [`DST_BASE`] is row 0.
pub const fn dst_address(row: u32) -> u32 {
    (row + 4) * 16
}

/// A tile image's descriptor for a whole-tile unpack into `Dst`: its 1024
/// datums as one flat run. The image is `tt_layout`'s face order, so the flat
/// run lays the four faces down `Dst` one after another -- `Dst` row `16f + r`
/// is face `f`'s row `r` -- which is the order the packer writes back and the
/// SFPU's row groups walk (`tt_isa::sfpu::program`).
pub fn tile_descriptor() -> TileDescriptor {
    flat_descriptor(TILE_DATUMS)
}

/// Unpacker 0's configuration for whole FP32 tiles into `Dst`, starting with
/// the tile at `l1` into row 0 (`ThreadConfig` from [`thread_config`]).
pub fn tile_unpack_config(words: &mut ConfigWords, l1: impl Into<u64>) {
    unpack_config(words, tile_descriptor(), l1);
}

/// The start of an unpack role that puts whole FP32 tiles in `Dst`: its thread configuration, the
/// address counters at zero, and the unpacker configured on the slot at `at`.
pub(crate) fn tile_unpack_prelude(at: u32) -> Vec<Instruction> {
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, at);
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    unpack.extend(config_program(&words));
    unpack
}

/// Unpack the FP32 tile image at `l1` (header included, 16-byte aligned) into
/// `Dst` rows `row..row + 64`, after whatever unpack came before: the
/// previous one drains before the base and destination are rewritten, and
/// the rewrite lands before this one starts (`ConfigurationUnit.md`).
pub fn unpack_tile_to_dst(l1: impl Into<u64>, row: u32) -> Vec<Instruction> {
    unpack_datums_to_dst(l1, 0, TILE_DATUMS, row)
}

/// Unpack `count` datums of the FP32 tile image at `l1`, from datum `first`
/// (a multiple of four, so the run starts on a 16-byte unit), into `Dst` from
/// row `row`. An uncompressed unpack always starts at the image's first datum
/// (`UNPACR_Regular.md`: `XPos = 0`), so the run is reached by moving the base
/// instead: the unpacker reads from `(Base_address + 1) * 16`, one header on.
pub fn unpack_datums_to_dst(
    l1: impl Into<u64>,
    first: u32,
    count: u32,
    row: u32,
) -> Vec<Instruction> {
    assert!(first % 4 == 0 && count > 0 && first + count <= TILE_DATUMS);
    let mut p = vec![emit::wait_for_unpacker0(Before::CONFIG)];
    let mut words = ConfigWords::new();
    emit::built(words.set_all(&[
        (
            thcon::THCON_SEC0_REG3_Base_address,
            tile_base_units(l1.into() + 4 * u64::from(first)),
        ),
        (thcon::THCON_SEC0_REG5_Dest_cntx0_address, dst_address(row)),
    ]));
    p.extend(config_program(&words));
    p.push(emit::wait_for_config(Before::UNPACKER));
    p.push(set_adc_x_unpack(0, count - 1));
    p.push(unpack_instruction());
    p
}

/// [`unpack_datums_to_dst`] with the base taken from `base_gpr` (in
/// [`tile_base_units`], as the header-skipping base of the first datum), not
/// an immediate: the same words for every tile, so a run of tiles is one block
/// the runner repeats (`crate::code::Loop`). With `step`, the GPR holding the
/// distance to the next tile is added to the base first, so the caller sets
/// the base one step back. The unpacker sees the same base and destination,
/// written in the same drained window, as [`unpack_datums_to_dst`] writes them.
pub fn unpack_datums_to_dst_gpr(
    base_gpr: Gpr,
    step: Option<Gpr>,
    count: u32,
    row: u32,
) -> Vec<Instruction> {
    assert!(count > 0 && count <= TILE_DATUMS);
    let mut p = vec![emit::wait_for_unpacker0(Before::CONFIG)];
    if let Some(stride) = step {
        // `step38_gpr_add`, as the matmul's `gpr_step`.
        p.push(emit::add_gprs(base_gpr, stride, base_gpr));
    }
    p.push(gpr_settled());
    p.push(emit::write_word(
        base_gpr,
        constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address)),
    ));
    let mut words = ConfigWords::new();
    emit::built(words.set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, dst_address(row)));
    p.extend(config_program(&words));
    p.push(emit::wait_for_config(Before::UNPACKER));
    p.push(set_adc_x_unpack(0, count - 1));
    p.push(unpack_instruction());
    p
}

/// Hold the Configuration Unit until this thread's Scalar Unit work is done
/// (C0): a `WRCFG` after it reads what the `ADDDMAREG`s before it wrote. Without
/// it silicon unpacked from a GPR's old value where ttsim did not (card 0,
/// `1792793167`); tt-metal's Blackhole LLK puts the same wait between its GPR
/// writes and the `WRCFG`s that read them (`STALLWAIT(STALL_CFG, THCON)`).
pub fn gpr_settled() -> Instruction {
    backend::stallwait(Before::CONFIG, Until::SCALAR_OUTSTANDING)
}

/// What `l1_dest` is in `THCON_SEC0_REG1_L1_Dest_addr` ([`pack_config`]): for
/// [`pack_tile_from_dst_gpr`]'s GPR.
pub fn pack_dest_units(l1_dest: impl Into<u64>) -> u32 {
    crate::l1::address(l1_dest.into() / 16 - 1)
}

/// [`pack_tile_from_dst`] with the destination taken from `dest_gpr` (in
/// [`pack_dest_units`]), stepped first by `step`'s GPR as in
/// [`unpack_datums_to_dst_gpr`]: every word [`pack_tile_from_dst`] writes,
/// that one from the GPR.
pub fn pack_tile_from_dst_gpr(dest_gpr: Gpr, step: Option<Gpr>, row: u32) -> Vec<Instruction> {
    pack_tile_from_dst_gpr_as(dest_gpr, step, row, L1Format::Fp32)
}

/// [`pack_tile_from_dst_gpr`] writing `out` to L1: FP32, or BF16 (1,024 two-byte datums, the
/// high half of each `Dst` datum, which [`crate::bf16`]'s quantize has already rounded; as
/// `bf16::compress` packs). ttsim refuses the BF16 pack (`PACR` mode 0x105).
pub fn pack_tile_from_dst_gpr_as(
    dest_gpr: Gpr,
    step: Option<Gpr>,
    row: u32,
    out: L1Format,
) -> Vec<Instruction> {
    let mut p = vec![emit::wait_for_packer(Before::CONFIG)];
    if let Some(stride) = step {
        p.push(emit::add_gprs(dest_gpr, stride, dest_gpr));
    }
    p.push(gpr_settled());
    let dest = thcon::THCON_SEC0_REG1_L1_Dest_addr;
    p.push(emit::write_word(
        dest_gpr,
        constant!(ConfigWord::of(thcon::THCON_SEC0_REG1_L1_Dest_addr)),
    ));
    let mut words = ConfigWords::new();
    // Any address: its word is left out below, the GPR's written instead.
    pack_config(&mut words, 16u32);
    emit::built(words.set_all(&[
        (global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row),
        (thcon::THCON_SEC0_REG1_Out_data_format, pack_out_code(out)),
    ]));
    for &(addr32, value) in words.words() {
        if addr32 != dest.addr32() {
            p.extend(emit::set_gpr(SCRATCH_GPR, value));
            p.push(emit::write_word(
                SCRATCH_GPR,
                emit::built(ConfigWord::new(addr32)),
            ));
        }
    }
    p.push(tt_isa::sfpu::nop());
    p.push(emit::wait_for_config(Before::PACKER));
    p.extend(pack_rows(TILE_DST_ROWS));
    p
}

/// Pack `Dst` rows `row..row + 64` -- one FP32 tile's datums, faces in order,
/// no header -- to `l1_dest`, after whatever pack came before. The packer's
/// configuration is rewritten whole (as the matmul's pack role does per
/// tile), with the `Dst` read offset at `row`: the input address generator
/// adds `DEST_TARGET_REG_CFG_PACK_SEC0_Offset << 4` datums, a row each
/// (`Packers/InputAddressGenerator.md`).
pub fn pack_tile_from_dst(l1_dest: impl Into<u64>, row: u32) -> Vec<Instruction> {
    pack_tile_from_dst_as(l1_dest, row, L1Format::Fp32)
}

/// [`pack_tile_from_dst`] writing `out` to L1 ([`pack_tile_from_dst_gpr_as`]).
pub fn pack_tile_from_dst_as(l1_dest: impl Into<u64>, row: u32, out: L1Format) -> Vec<Instruction> {
    let mut p = vec![emit::wait_for_packer(Before::CONFIG)];
    let mut words = ConfigWords::new();
    pack_config(&mut words, l1_dest);
    emit::built(words.set_all(&[
        (global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row),
        (thcon::THCON_SEC0_REG1_Out_data_format, pack_out_code(out)),
    ]));
    p.extend(config_program(&words));
    p.push(emit::wait_for_config(Before::PACKER));
    p.extend(pack_rows(TILE_DST_ROWS));
    p
}

/// `THCON_SEC0_REG1_Out_data_format` for a pack of 32-bit `Dst` to `out`: FP32 or BF16 only.
pub(super) fn pack_out_code(out: L1Format) -> u32 {
    assert!(
        matches!(out, L1Format::Fp32 | L1Format::Bf16),
        "a pack from 32-bit Dst writes FP32 or BF16, not {out:?}"
    );
    out.code().expect("FP32's and BF16's codes are measured")
}

/// [`pack_tile_from_dst`] with `stages` on: the packer's configuration is
/// rewritten whole, so the stages ride in the same `WRCFG` run.
pub fn pack_tile_from_dst_staged(
    l1_dest: impl Into<u64>,
    row: u32,
    stages: &PackStages,
) -> Result<Vec<Instruction>, tt_isa::packer::PackModeError> {
    let mut p = vec![emit::wait_for_packer(Before::CONFIG)];
    let mut words = ConfigWords::new();
    pack_config(&mut words, l1_dest);
    emit::built(words.set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row));
    stages.apply(&mut words)?;
    p.extend(config_program(&words));
    p.push(emit::wait_for_config(Before::PACKER));
    p.extend(pack_rows(TILE_DST_ROWS));
    Ok(p)
}
