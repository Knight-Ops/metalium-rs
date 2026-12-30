//! Blackhole ISA definitions: coordinate spaces, register maps, instruction encoders.
//!
//! `no_std` with zero dependencies, because this crate is compiled twice: once for
//! the host, to *generate* instruction streams, and once for `riscv32im`, to *push*
//! them. Anything that cannot build for both belongs somewhere else.
//!
//! Every constant here cites the specification page it came from. A page of
//! the shared tree speaks for Blackhole except where it says otherwise. A fact stated for
//! Wormhole alone is a hypothesis until verified — such facts are marked `UNVERIFIED`.

#![no_std]
#![forbid(unsafe_code)]

pub mod adc;
pub mod arc;
pub mod backend;
pub mod cfg;
mod codes;
pub mod compact;
pub mod dataflow;
pub mod dm;
pub mod dram;
pub mod eth;
pub mod format;
pub mod frontend;
pub mod hazard;
pub mod isa;
pub mod l1;
pub mod mailbox;
pub mod matrix;
pub mod noc;
pub mod numerics;
pub mod packer;
pub mod perf;
/// Checked thread-local scalar register arithmetic.
pub mod scalar;
pub mod sfpu;
pub mod sync;
pub mod tag_search;
pub mod tensix;
pub mod tile;
pub mod ttinsn;
pub mod unpacker;
