//! The RISCV NC data mover: the same mover as RISCV B's (`src/mover.rs`), on
//! NC's mailbox, list ring and scratch (`tt_isa::dm::nc`). Loaded at the top
//! of L1 and reached through the stub at NC's reset PC
//! (`Device::load_and_start_nc`).

#![no_std]
#![no_main]

/// NC's mailbox, list ring and scratch.
const M: tt_isa::dm::Mover = tt_isa::dm::Mover::NC;

/// No gather probe here: a `profile` build carries it in `dm_b_probe` alone, so the movers' room
/// goes to what every profile reads.
const GATHER_PROBE: bool = false;

#[path = "../mover.rs"]
mod mover;
