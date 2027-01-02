//! Gates of a `Session`'s other tensor operations and of the formats tensors are stored in.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

#[path = "../fp16_support/mod.rs"]
mod fp16_support;
#[path = "../prng_support/mod.rs"]
mod prng_support;

mod step101_l1_movement;
mod step102_xmov_tensor;
mod step133_remainder;
mod step135_sort;
mod step140_prng_model;
mod step141_random_kernel;
mod step143_fp16_storage;
mod step171_select_rows;
mod step178_select_taps;
mod step189_scatter_rows;
mod step196_row_limited_rms;
mod step19_eltwise;
mod step200_row_limited_eltwise;
mod step206_sfpu_col_broadcast;
mod step20_many_tiles;
mod step210_rms_divide;
mod step21_one_launch;
mod step230_softmax_rows;
mod step24_padding;
mod step28_division;
mod step29_exp_log;
mod step30_broadcast;
mod step311_row_stat_apply;
mod step31_reduce;
mod step357_face_row_issue;
mod step361_rows_combine;
mod step368_dense_select;
mod step370_grouped_rms_norm;
mod step387_unordered_row_scatter;
mod step390_split_row_statistic;
mod step399_sum_norm_add;
mod step400_unit_lower_solve;
mod step406_stacked_rows;
mod step413_combine_dense;
mod step42_int_bool_storage;
mod step43_compare_select;
mod step44_algebraic;
mod step45_exp_family;
mod step46_trig;
mod step472_vector_unit_reset;
mod step473_eight_bit_formats;
mod step520_hub_sums;
mod step55_pipeline_sfpu;
mod step62_gather_rows;
mod step75_fpu_pooling;
mod step79_extremum_scans;
mod step94_bfp_storage;
mod step98_adc_copy;
