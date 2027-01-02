//! Gates of Burn operations, each on its own, against burn-flex.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

#[path = "../fp16_support/mod.rs"]
mod fp16_support;
#[path = "../prng_support/mod.rs"]
mod prng_support;

mod step125_int_bool_views;
mod step126_int_mask_abs;
mod step127_nd_indexing;
mod step128_cross_int_matmul;
mod step129_prelu_residency;
mod step130_float_extremum_scans;
mod step131_int_scans;
mod step132_int_arg;
mod step134_burn_remainder;
mod step136_burn_sort;
mod step142_burn_random;
mod step144_burn_fp16;
mod step146_burn_approx;
mod step149_softmax_nd;
mod step150_int_bool_reshape;
mod step151_broadcast_mask_pow;
mod step152_empty_tensors;
mod step153_argwhere;
mod step154_conv_transpose_padding_out;
mod step155_interpolate;
mod step156_scatter_nd_reduce;
mod step157_conv3d;
mod step160_deform_conv2d;
mod step161_fusion_scalar_guard;
mod step162_f16_arithmetic;
mod step164_grid_sample_bf16;
mod step179_nhwc_conv_pool;
mod step180_native_cat;
mod step181_region_assign;
mod step182_region_views;
mod step183_attention_jobs;
mod step186_kept_transpose;
mod step192_block_views;
mod step27_burn_eltwise;
mod step32_burn_softmax;
mod step35_burn_rank_n;
mod step47_burn_activations;
mod step494_conv_backward;
mod step495_pool_tables;
mod step497_trained_ops;
#[cfg(feature = "silicon")]
mod step515_contract_rounding;
mod step61_burn_gather;
mod step63_burn_full_reduce;
mod step64_burn_native_broadcast;
mod step65_burn_mesh_and_argmax;
mod step66_burn_small_ops;
mod step67_general_reduce;
mod step69_reduction_primitives;
mod step70_native_norms;
mod step71_integer_alu;
mod step72_round_cast;
mod step76_burn_bf16;
mod step78_burn_pooling;
mod step80_integer_reductions;
mod step82_integer_division;
mod step83_attention;
mod step84_slice_assignment;
mod step85_convolution;
mod step86_resident_indices;
mod step95_burn_bfp;
