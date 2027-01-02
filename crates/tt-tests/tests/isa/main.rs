//! Gates of single instructions and their encodings: each runs a program of its own on one tile, or on none.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

mod step100_scalar_config;
mod step103_source_banks;
mod step104_unpacker_handover;
mod step105_mutex;
mod step106_l1_atomics;
mod step107_mmio_regs;
mod step108_pacr_setreg;
mod step110_sfploadmacro;
mod step112_packer_relu_edge;
mod step113_unpacker_modes;
mod step114_bf16_unpack_to_dst;
mod step120_tag_search;
mod step121_wait_planner;
mod step232_mixed_src_formats;
mod step25_dst_tile;
mod step26_sfpu_isa;
mod step33_barrier;
mod step367_unpack_tilize;
mod step369_pack_rows;
mod step36_mop;
mod step37_loops;
mod step38_gpr_add;
mod step513_packer_rounding;
mod step73_fpu_transpose;
mod step74_bf16_storage;
mod step81_hardware_rounding;
mod step91_seeded_prng;
mod step92_bfp_formats;
mod step93_exponent_history;
mod step97_matrix_register_moves;
mod step99_adc_planes;
