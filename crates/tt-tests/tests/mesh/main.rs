//! Gates of operations over two cards or more, and of data-parallel training.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

#[path = "../dp_support/mod.rs"]
mod dp_support;

mod step291_mesh_gather;
mod step293_dp_all_reduce;
mod step295_dp_traced;
mod step296_dp_ethernet;
mod step302_tp_experts;
mod step308_moe_glue_chain;
mod step318_short_conv;
mod step477_ring_mesh;
mod step478_mesh_group;
mod step493_group_trace_inspection;
mod step88_mesh_module_reference;
