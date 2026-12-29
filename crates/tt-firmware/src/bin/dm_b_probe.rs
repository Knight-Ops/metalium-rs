//! RISCV B's data mover with the gather probe (`tt_isa::dm::PROBE_GATHER`): `dm_b` as a `profile`
//! build makes it, plus the probe, which makes a gather's tile reads skip their checks, their issue
//! or their request so `silicon_bench_memory::mover_gather_rate` can say what a tile read is made
//! of. Built only with the `profile` feature, loaded only by that bench: the probe's code would
//! otherwise take room in every profile's `dm_b`.

#![no_std]
#![no_main]

/// B's mailbox, list ring and scratch.
const M: tt_isa::dm::Mover = tt_isa::dm::Mover::B;

/// The probe's word is read at each gather (`dm::PROBE_GATHER`). The wait sums
/// (`dm::b_totals`) are left out, so the probe fits where the mover grows: its bench reads
/// stamps alone.
const GATHER_PROBE: bool = true;

#[path = "../mover.rs"]
mod mover;
