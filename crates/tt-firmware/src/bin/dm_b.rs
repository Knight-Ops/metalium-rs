//! The RISCV B data mover: GDDR <-> this tile's L1, one descriptor at a time.
//!
//! Protocol and layout are `tt_isa::dm`, which the host shares. Resident: loaded
//! once and left running, so a kernel's operands and results move without the
//! host touching either. Keeps the heartbeat, so the host can tell a stuck
//! mover from a dead core. The mover itself is `src/mover.rs`, shared with
//! RISCV NC's (`dm_nc`).

#![no_std]
#![no_main]

/// B's mailbox, list ring and scratch.
const M: tt_isa::dm::Mover = tt_isa::dm::Mover::B;

/// No gather probe here: a `profile` build carries it in `dm_b_probe` alone, so the movers' room
/// goes to what every profile reads.
const GATHER_PROBE: bool = false;

#[path = "../mover.rs"]
mod mover;
