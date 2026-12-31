//! Gates of the NoC, the data movers, the TLB windows and the Ethernet links, below any tensor.
//!
//! One binary of many gates (`crates/tt-tests/README.md`, "What is in `tests/`").

#[path = "../matrix_debug_support/mod.rs"]
mod matrix_debug_support;
#[path = "../noc_support/mod.rs"]
mod noc_support;

mod step111_matrix_debug;
mod step115_noc_multicast;
mod step116_noc_atomics;
mod step117_niu_completion;
mod step118_mover_fast_path;
mod step119_device_write_fence;
mod step13_ethernet;
mod step15_dram;
mod step16_dm;
mod step175_poke_run;
mod step215_prefetch_txn;
mod step218_l1_write_records;
mod step242_channel_credits;
mod step290_eth_queue;
mod step297_eth_push;
mod step298_eth_ring;
mod step2_multichip;
mod step2_tlb;
mod step301_unit_read_meter;
mod step356_window_claims;
mod step360_strided_copies;
mod step386_read_loop_table;
mod step396_link_bringup;
mod step3_heartbeat;
mod step402_e1_receiver_hardening;
mod step403_mover_totals;
mod step429_repeated_copies;
mod step430_loop_record;
mod step431_role_runtime_args;
mod step447_attention_lists;
mod step48_eth_clock;
mod step49_in_flight;
mod step50_noc1;
mod step51_nc_probe;
mod step52_nc_mover;
mod step57_host_dma;
mod step5_corpus;
mod step6_local_ram;
mod step7_layout;
