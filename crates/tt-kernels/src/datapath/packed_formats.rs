//! BF16 and BFP8 tiles: chunks into `SrcA`.

use super::dst_tile::{gpr_settled, TILE_DATUMS};
use super::unpack::{set_adc_x, tile_base_units, unpack_src_config, Unpacker};
use super::{config_program, flat_descriptor};
use crate::emit;
use tt_isa::backend::{Before, ConfigWord, ConfigWords, Gpr};
use tt_isa::cfg::generated::{alu, thcon};
use tt_isa::constant;
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;

/// Datums of a BF16 tile each `SrcA` chunk of a widening carries: eight rows of sixteen, which
/// one `MOVA2D` moves (`bf16::expand`'s sequence, roadmap W1).
pub const BF16_CHUNK_DATUMS: u32 = 128;

/// Unpacker 0's configuration for the chunks of BF16 tiles into `SrcA` ([`unpack_src_chunk`]):
/// `bf16::expand`'s, the first chunk at `l1`, with the Matrix Unit's `Dst` FP32 and its zero
/// flags off (`MOVA2D` then writes every BF16 pattern widened, as the expand does). The thread
/// takes [`src_thread_config`](super::src_thread_config).
pub fn bf16_chunk_config(words: &mut ConfigWords, l1: impl Into<u64>) {
    unpack_src_config(
        words,
        Unpacker::SrcA,
        flat_descriptor(BF16_CHUNK_DATUMS).with_in_data_format_raw(bf16_code()),
        l1,
        bf16_code(),
    );
    emit::built(words.set_all(&[
        (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
        (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1),
    ]));
}

/// [`bf16_chunk_config`] for whole BFP8 tiles, the first in the slot at `l1`: `SrcA` holds a tile's 64 rows, and
/// takes the datums in the format they have, as `bfp::expand` does.
pub fn bfp8_tile_config(words: &mut ConfigWords, l1: impl Into<u64>) {
    let code = L1Format::Bfp8.code().expect("BFP8's code is measured");
    unpack_src_config(
        words,
        Unpacker::SrcA,
        flat_descriptor(TILE_DATUMS).with_in_data_format_raw(code),
        TileFormat::BFP8.image_at(l1.into()),
        code,
    );
    emit::built(words.set_all(&[
        (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
        (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1),
    ]));
}

/// Unpack `datums` of a packed tile image at `l1`: a chunk of a BF16 one ([`bf16_chunk_config`]) or a
/// whole BFP8 one ([`bfp8_tile_config`]); `l1` is the image's start ([`TileFormat::image_at`])
/// plus 256 bytes a chunk, the header stepped over as for a whole tile) into `SrcA`, handing the
/// bank to the Matrix Unit: `unpack` is the `UNPACR` [`tt_isa::matrix::Banks::unpack_a`] gave.
pub fn unpack_src_chunk(l1: impl Into<u64>, datums: u32, unpack: Instruction) -> Vec<Instruction> {
    let mut p = vec![emit::wait_for_unpacker0(Before::CONFIG)];
    let mut words = ConfigWords::new();
    emit::built(words.set(thcon::THCON_SEC0_REG3_Base_address, tile_base_units(l1)));
    p.extend(config_program(&words));
    p.extend(src_chunk_tail(datums, unpack));
    p
}

/// [`unpack_src_chunk`] with the base from `cur_gpr` (in [`tile_base_units`]), after `adds` --
/// each `(result, right, left)`, `result = left + right` over GPRs, in order -- have set it: the
/// same words for every chunk and tile, as [`unpack_datums_to_dst_gpr`](super::unpack_datums_to_dst_gpr) steps a tile's
/// base.
pub fn unpack_src_chunk_gpr(
    adds: &[(Gpr, Gpr, Gpr)],
    cur_gpr: Gpr,
    datums: u32,
    unpack: Instruction,
) -> Vec<Instruction> {
    let mut p = vec![emit::wait_for_unpacker0(Before::CONFIG)];
    for &(result, right, left) in adds {
        p.push(emit::add_gprs(result, right, left));
    }
    p.push(gpr_settled());
    p.push(emit::write_word(
        cur_gpr,
        constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address)),
    ));
    p.extend(src_chunk_tail(datums, unpack));
    p
}

fn src_chunk_tail(datums: u32, unpack: Instruction) -> Vec<Instruction> {
    vec![
        emit::wait_for_config(Before::UNPACKER),
        set_adc_x(Unpacker::SrcA, 0, datums - 1),
        unpack,
    ]
}

/// The `THCON_SEC*_REG*_*_data_format` code of BF16 (`L1Format::Bf16.code()`).
pub const fn bf16_code() -> u32 {
    L1Format::Bf16.code().expect("BF16's code is measured")
}
