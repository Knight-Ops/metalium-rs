//! Host-side Tensix kernels, and the runner that executes them.
//!
//! A kernel is three instruction streams, one per Tensix thread, split the way
//! tt-metal's LLK splits them: thread 0 unpacks, thread 1 does the math, thread
//! 2 packs ([`runtime`]). The streams are built here from `tt_isa`'s encoders
//! ([`datapath`], [`matmul`]); the role firmware on each baby RISC-V pushes
//! them word for word and knows nothing about what they do.
//!
//! Everything in this crate was established one gate at a time in `tt-tests`
//! (`step8_eltwise`, `step9_matmul`, `step10_matmul_tile`) against ttsim and
//! both p150a cards, and moved here once it was the thing a caller -- a Burn
//! backend -- would need. The gates still run through it.
//!
//! The instruction builders `unwrap` their encoders: every operand is a
//! constant or checked before it gets there, so an encode failure is a bug in
//! this crate, not a condition a caller could handle. The runner, which talks
//! to a device, returns [`runtime::RunError`] instead.

pub use tt_layout::source;

pub mod attention;
pub mod attention_bounded;
pub mod bf16;
pub mod bfp;
pub mod block_cache;
pub mod cache;
pub mod causal_conv;
pub mod choice_mask;
pub mod chosen_attention;
#[doc(hidden)]
pub mod codec;
pub mod compiled;
pub mod delta_blocks;
pub mod delta_rule;
pub mod dm;
pub mod fp16;
pub mod fpu;
pub mod grouped_filter;
pub mod hyper_fused;
pub mod index;
pub mod kind;
pub mod lease;
pub mod link;
pub mod matmul;
pub mod matrix_eltwise;
pub mod memo;
pub mod mesh;
pub mod mesh_trace;
pub mod moe_fused;
pub mod plan_store;
pub mod prng;
#[doc(hidden)]
pub mod probe;
pub mod profile;
pub mod profile_mode;
pub mod program_cache;
pub mod route;
pub mod runtime;
pub mod sandwich;
pub mod session;
pub mod sfpu;
pub mod shard;
pub mod softmax;
pub mod startup;
pub mod tensor;
pub mod trace;
pub mod trace_snapshot;

mod adc_copy;
mod between_units;
mod choice;
mod config;
mod emit;
mod free_list;
mod hub_sums;
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub use hub_sums::meter::Round as HubRound;
mod job;
mod laid;
mod local_movement;
mod pack_run;
mod parallel;
mod plan_context;
mod scratch;
mod sfpu_roles;
mod wide_top_k;

// What a build of this crate alone names unused is dead: these are public only where the gates, which
// check them directly, are built (the feature `test-probes`).
#[cfg(not(any(test, feature = "test-probes")))]
mod barriers;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod barriers;
#[cfg(not(any(test, feature = "test-probes")))]
mod channel;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod channel;
#[cfg(not(any(test, feature = "test-probes")))]
mod code;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod code;
#[cfg(not(any(test, feature = "test-probes")))]
mod datapath;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod datapath;
#[cfg(not(any(test, feature = "test-probes")))]
mod graph;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod graph;
#[cfg(not(any(test, feature = "test-probes")))]
mod l1;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod l1;
#[cfg(not(any(test, feature = "test-probes")))]
mod loops;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod loops;
#[cfg(not(any(test, feature = "test-probes")))]
mod residency;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod residency;
#[cfg(not(any(test, feature = "test-probes")))]
mod shortlist;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod shortlist;
#[cfg(not(any(test, feature = "test-probes")))]
mod tile_op;
#[cfg(any(test, feature = "test-probes"))]
#[doc(hidden)]
pub mod tile_op;

// Runners the gates check the hardware with. No op uses them.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub mod atomics;
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub mod source_banks;

#[cfg(test)]
mod hazard_corpus;
