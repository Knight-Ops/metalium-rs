//! Programs written whole for one piece of work: every unit's job laid out together by a generator of its own,
//! where an operation's builder lays out one job and deals copies of it.
//!
//! A generator hands over a [`CompiledProgram`], which nothing outside this crate can make or change, and
//! [`Session::submit_compiled`] runs it. Before any tile does a thing, the lists it would send are checked
//! (`checks`): each entry against the card's own tiles and the program's L1, each GDDR move against the
//! tensors declared, and all units' credits by running them (`flow`), so a program that would wait for ever is
//! refused on the host. From there it is an operation like any other: queued behind a barrier, captured in
//! a trace, named in a profile.
//!
//! [`Session::submit_compiled`]: crate::session::Session::submit_compiled

mod checks;
mod flow;
#[cfg(any(test, feature = "test-probes"))]
mod forge;
mod gemm_mcast;
mod rotated;
#[cfg(test)]
mod tests;

use crate::between_units::At;
use crate::l1::Placed;
use crate::matmul::Fidelity;
use crate::tensor::{DramTensor, Pad, Work};
use tt_isa::dm::MoverError;

pub(crate) use checks::Card;
#[cfg(any(test, feature = "test-probes"))]
pub use forge::Forgery;
pub use gemm_mcast::Gemm;
pub use rotated::Rotated;
#[cfg(any(test, feature = "test-probes"))]
pub use rotated::{probe_without, Without};

/// A program for units of one session, and the tensor it writes.
pub struct CompiledProgram {
    /// Job `i` is the unit's at `tiles[i]`.
    work: Work,
    tiles: Vec<At>,
    /// The L1 that every unit's job was laid out in.
    l1: Placed,
    /// What the output's padding holds once it has run.
    pad: Pad,
    /// The arithmetic it stands for.
    flops: u64,
    fidelity: Fidelity,
}

impl CompiledProgram {
    /// The tensor it writes, not written yet.
    pub fn output(&self) -> &DramTensor {
        &self.work.out
    }

    /// How many units it runs on.
    pub fn units(&self) -> usize {
        self.work.jobs.len()
    }

    /// Whether it may run on `card`, by every check this module makes.
    pub(crate) fn check(&self, card: &Card<'_>) -> Result<(), CompiledError> {
        checks::check(self, card)
    }

    /// Its arithmetic, for the session's count, and its parts once it has been checked.
    pub(crate) fn into_parts(self) -> (Work, Pad, u64, Fidelity) {
        (self.work, self.pad, self.flops, self.fidelity)
    }
}

/// Why a compiled program was refused. Nothing of it has run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledError {
    /// Its jobs were laid out for other tiles than the session's units.
    OtherTiles { units: usize },
    /// Its L1 plan breaks its own requirements, or leaves the arena.
    Plan(String),
    /// An entry the mover would refuse, or one that is the session's to send.
    Entry {
        tile: (u8, u8),
        entry: [u32; 8],
        why: MoverError,
    },
    /// An entry names `tile`, which runs none of the program's jobs.
    Stranger { from: (u8, u8), tile: (u8, u8) },
    /// Two units' multicasts pass the same router, which can jam the NoC for good.
    CrossedMulticasts { one: (u8, u8), other: (u8, u8) },
    /// A GDDR move outside the tensors it declares.
    Undeclared {
        writes: bool,
        channel: u8,
        from: u64,
        to: u64,
    },
    /// The units would wait for ever: the one at `tile` for credit word `word` to reach `wants`.
    Stalls {
        tile: (u8, u8),
        word: u32,
        has: u32,
        wants: u32,
    },
    /// A credit word not back at zero, where the next operation expects it.
    Uncleared {
        tile: (u8, u8),
        word: u32,
        left: u32,
    },
    /// Jobs of a form that no list is made from.
    Form(String),
}

impl std::fmt::Display for CompiledError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "a compiled program: ")?;
        match self {
            CompiledError::OtherTiles { units } => {
                write!(
                    f,
                    "its {units} jobs are laid out for other tiles than this session's"
                )
            }
            CompiledError::Plan(why) | CompiledError::Form(why) => write!(f, "{why}"),
            CompiledError::Entry { tile, entry, why } => {
                write!(f, "{tile:?} may not run {entry:x?}: {why:?}")
            }
            CompiledError::Stranger { from, tile } => {
                write!(f, "{from:?} names {tile:?}, which has no part in it")
            }
            CompiledError::CrossedMulticasts { one, other } => {
                write!(f, "the multicasts of {one:?} and {other:?} share a router")
            }
            CompiledError::Undeclared {
                writes,
                channel,
                from,
                to,
            } => {
                let does = if *writes { "writes" } else { "reads" };
                write!(
                    f,
                    "it {does} {from:#x}..{to:#x} of channel {channel}, in no tensor it declares"
                )
            }
            CompiledError::Stalls {
                tile,
                word,
                has,
                wants,
            } => write!(
                f,
                "{tile:?} waits for ever: its credit word {word} stays at {has}, not {wants}"
            ),
            CompiledError::Uncleared { tile, word, left } => {
                write!(f, "{tile:?} leaves its credit word {word} at {left}, not 0")
            }
        }
    }
}

impl std::error::Error for CompiledError {}
