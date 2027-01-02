//! Configuring the unpacker and the packer, and the programs that move tiles between L1 and `Dst`.
//!
//! The configuration is long, fiddly and entirely determined by the functional models, so every
//! kernel and every gate shares this copy of it: a second one would have to be kept in step with
//! `UNPACR_Regular.md` and the `Packers/` pages too.
//!
//! Most of it describes **one flat run**: `XDim` datums in one row of one plane, small enough to check
//! against the specification by hand. A tile is such a run of 1024 datums ([`tile_descriptor`]), its
//! faces one after another as `tt_layout` lays them.

// Addresses and lengths of card memory become words here: a cast that could cut one is checked.
#![cfg_attr(not(test), warn(clippy::cast_possible_truncation))]

mod dst_tile;
#[cfg(any(test, feature = "test-probes"))]
mod gates;
mod pack;
mod packed_formats;
mod reset;
mod row_pack;
mod tileize;
mod unpack;

use crate::emit;
use tt_isa::backend::{self, ConfigWords, Gpr};
use tt_isa::cfg::generated::thread;
use tt_isa::constant;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor};

#[cfg(any(test, feature = "test-probes"))]
pub use dst_tile::dst_address;
pub(crate) use dst_tile::tile_unpack_prelude;
pub use dst_tile::{
    clear_dst_block, gpr_settled, pack_dest_units, pack_tile_from_dst, pack_tile_from_dst_as,
    pack_tile_from_dst_gpr, pack_tile_from_dst_gpr_as, tile_descriptor, tile_unpack_config,
    unpack_datums_to_dst, unpack_datums_to_dst_gpr, unpack_tile_to_dst, CLEAR_DST, CLEAR_DST_RWC,
    TILE_DATUMS, TILE_DST_ROWS,
};
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub use gates::*;
pub use pack::{pack_config, pack_rows, pack_rows_items, round_to_bf16};
pub use packed_formats::{
    bf16_chunk_config, bf16_code, bfp8_tile_config, unpack_src_chunk, unpack_src_chunk_gpr,
    BF16_CHUNK_DATUMS,
};
#[cfg(any(test, feature = "test-probes"))]
pub use reset::{empty_flag_stack, vector_unit_registers};
pub use reset::{release_semaphores, src_feeder, thread_state_reset, vector_unit_reset};
pub(crate) use row_pack::pack_adcs_from_zero;
pub use row_pack::{
    pack_face_order_body, pack_face_order_config, pack_face_order_config_as,
    pack_rows_untilized_body, pack_rows_untilized_config, pack_run_tiles, pack_tile_body,
    pack_tiles_config, pack_tiles_from_first_row, pack_tiles_setup, pack_with_config,
    MAX_PACK_OUT_STRIDE_BYTES, TILE_BYTES, TILE_ROW_BYTES,
};
#[cfg(any(test, feature = "test-probes"))]
pub use row_pack::{
    pack_face_order_from_row_major, pack_rows_untilized, PackRowsError, PACK_CHUNK_MAX_TILES,
    PACK_OUT_REACH_BYTES,
};
#[cfg(any(test, feature = "test-probes"))]
pub use tileize::TILEIZE_BLOCK_DATUMS;
pub use tileize::{
    unpack_tileize_block_config, unpack_tileize_block_to_dst, unpack_tileize_block_to_srca,
    TileizeError, TileizeInto,
};
#[cfg(any(test, feature = "test-probes"))]
pub use unpack::unpack_src_instruction;
pub use unpack::{
    clear_adcs, clear_unpacker0_adcs, clear_unpackers_adcs, set_adc_x, set_adc_x_unpack,
    slot_base_units, src_thread_config, thread_config, tile_base_units, unpack_config,
    unpack_instruction, unpack_src_config, unpack_src_transposed_config, Unpacker, UNPACK,
};

/// Where an input tile image is staged: clear of the firmware at `0x6000` and the mailboxes past the
/// data arena, and 16-byte aligned, as a tile base must be (`UNPACR_Regular.md:126`).
pub const STAGE: u64 = 0x2_0000;

pub const SCRATCH_GPR: Gpr = Gpr::R8;
/// See `probe_unpack.rs`: the smallest `REG5_Dest_cntx0_address` the unpacker
/// accepts, which is `Dst` row 0.
pub const DST_BASE: u32 = 64;

pub fn flat_descriptor(datums: u32) -> TileDescriptor {
    TileDescriptor::zeroed()
        .with_x_dim(datums)
        .with_y_dim(1)
        // Zero means one (`UNPACR_Regular.md`), and it keeps words 2 and 3 of
        // the descriptor zero -- which ttsim will not let us write at all.
        .with_z_dim(0)
        .with_w_dim(0)
        .with_is_uncompressed(true)
        .with_in_data_format_raw(fp32_code())
}

/// The `THCON_SEC*_REG*_*_data_format` code of FP32.
fn fp32_code() -> u32 {
    L1Format::Fp32.code().expect("FP32's code is measured")
}

/// The first `ThreadConfig` write any thread must make (`SETC16.md`): its
/// configuration state ID. Every role program starts with it, because each
/// thread has its own.
pub fn state_id() -> Instruction {
    constant!(backend::thread_entry(&[(thread::CFG_STATE_ID_StateID, 0)]))
}

/// The `ThreadConfig` increments of address modifier `entry` (0..8): what an
/// instruction's `AddrMod` selects. Blackhole has eight entries and a three-bit
/// `AddrMod` to reach them (divergence row 42).
pub struct AddrModEntry {
    pub dst_incr: tt_isa::cfg::ThreadConfigField,
}

pub fn addr_mod_entry(entry: usize) -> AddrModEntry {
    use thread::*;
    let dst = [
        ADDR_MOD_DST_SEC0_DestIncr,
        ADDR_MOD_DST_SEC1_DestIncr,
        ADDR_MOD_DST_SEC2_DestIncr,
        ADDR_MOD_DST_SEC3_DestIncr,
        ADDR_MOD_DST_SEC4_DestIncr,
        ADDR_MOD_DST_SEC5_DestIncr,
        ADDR_MOD_DST_SEC6_DestIncr,
        ADDR_MOD_DST_SEC7_DestIncr,
    ];
    AddrModEntry {
        dst_incr: dst[entry],
    }
}

/// A `SETC16` giving one `ThreadConfig` field `value`, every other field of its
/// word zero.
pub fn thread_entry(field: tt_isa::cfg::ThreadConfigField, value: u16) -> Instruction {
    emit::thread_entry(&[(field, value)])
}

/// The instructions that write `words` into `Config`, sized to fit.
pub fn config_program(words: &ConfigWords) -> Vec<Instruction> {
    let mut buf = vec![tt_isa::sfpu::nop(); words.program_len()];
    let n = emit::built(words.program(SCRATCH_GPR, &mut buf));
    buf.truncate(n);
    buf
}
