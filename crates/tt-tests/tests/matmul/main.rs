//! Gates of a `Session`'s matrix products.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

#[path = "../fp16_support/mod.rs"]
mod fp16_support;

mod step158_matmul_accumulation;
mod step159_exact_matmul;
mod step163_accurate_matmul;
mod step184_ragged_batched_matmul;
mod step18_dram_matmul;
mod step190_thin_matmul;
mod step201_unpacker_transposed_b;
mod step202_repack_reads;
mod step203_live_rows;
mod step204_packed_thin_a;
mod step205_weight_prefetch;
mod step207_packed_twin;
mod step229_block_stream_product;
mod step231_ttinsn_push;
mod step233_bf16_weight_products;
mod step238_exact_fidelity;
mod step239_packed_weight_products;
mod step241_one_matmul_builder;
mod step244_operand_reuse;
mod step246_dst_subblocks;
mod step270_native_bf16;
mod step272_transposed_bf16_b;
mod step274_operand_multicast;
mod step280_routed_matmul;
mod step350_grouped_matmul;
mod step351_route_pages;
mod step381_skipped_pages;
mod step383_grouped_by_column;
mod step410_one_card_skipped_pages;
mod step498_transposed_bfp_b;
mod step499_kernel_transposed_a;
#[cfg(feature = "silicon")]
mod step514_packer_rounded_products;
mod step68_k_block_matmul;
mod step77_bf16_matmul;
mod step87_src_transpose;
mod step90_matrix_eltwise;
mod step9_matmul;
