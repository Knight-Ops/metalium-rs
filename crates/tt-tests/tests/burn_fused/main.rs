//! Gates of Burn operations that stand for a composition: attention, routers, fused chains, a training step.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

#[path = "../sink_support/mod.rs"]
mod sink_support;
mod traced_training;

mod step147_mesh_trace;
mod step194_fused_sigmoid_silu;
mod step195_fused_rms_norm;
mod step199_in_place_cache_write;
mod step209_attention_rows;
mod step211_argmax_row;
mod step213_rope;
mod step227_block_broadcast;
mod step236_select_add_rows;
mod step237_column_picks;
mod step271_wide_expand;
mod step273_bf16_kv_cache;
mod step279_topk;
mod step281_attention_sinks;
mod step282_l2_clip;
mod step285_element_wise_chains;
mod step300_resident_batch;
mod step303_flat_gather;
mod step304_fold_row;
mod step306_packed_upload;
mod step309_kv_write_segments;
mod step310_joined_ops;
mod step312_split_row;
mod step313_row_twins;
mod step316_gather_pad_zero;
mod step321_softmax_short;
mod step322_channel_runs;
mod step323_pick_normalize;
mod step324_route;
mod step325_delta_rule;
mod step332_attention_flash;
mod step341_chunkwise_delta_rule;
mod step352_grouped_experts;
mod step358_broadcast_views;
mod step359_qsa_mask_expand;
mod step366_attention_online;
mod step366_partials_rounds;
mod step380_attention_fallback_named;
mod step384_grouped_experts_reuse;
mod step385_flash_any_length;
mod step389_split_reductions;
mod step391_unselected_positions;
mod step393_causal_conv;
mod step397_attention_bounded;
mod step401_delta_wy;
mod step40_burn_trace;
mod step412_deltanet_layer_paths;
mod step422_heads_read_in_place;
mod step425_tt_native_sigmoid;
mod step426_moe_fused;
mod step427_hyper_fused;
mod step428_delta_wy_raw;
mod step434_wide_top_k;
mod step435_select_blocks;
mod step438_burn_block_cache;
mod step483_grouped_filter;
mod step484_fusion_training;
mod step487_traced_training;
mod step490_traced_fused_training;
mod step89_mnist_cnn;
