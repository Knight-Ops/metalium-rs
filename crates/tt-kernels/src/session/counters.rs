//! What the session has done so far, counted for gates and benches: nothing it does depends on these but a
//! measurement, which asks whether a recovery ran under it.

use tt_device::Transport;

use super::Session;

/// Each since the session opened.
#[derive(Default)]
pub(super) struct Counters {
    /// [`Session::pipelined_blocks`].
    pub(super) pipelined: u64,
    /// [`Session::drains`].
    pub(super) drains: u64,
    /// [`Session::restored_bytes`].
    pub(super) restored_bytes: u64,
    /// [`Session::mover_restored_bytes`].
    pub(super) mover_restored_bytes: u64,
    /// [`Session::kept_replays`].
    pub(super) kept_replays: u64,
    /// [`Session::moved_replays`].
    pub(super) moved_replays: u64,
    /// [`Session::stored_restores`].
    pub(super) stored_restores: u64,
    /// Units recovered after a failed queue (`Session::recover`): a measured candidate that
    /// moves it failed on the card.
    pub(super) recoveries: u64,
}

impl<T: Transport> Session<T> {
    /// How many blocks have run overlapped with their neighbours' moves
    /// (`Session::set_pipeline`), since the session opened.
    pub fn pipelined_blocks(&self) -> u64 {
        self.counters.pipelined
    }

    /// How many times the host has waited for a unit's queued lists to finish
    /// before it could go on enqueueing -- for programs to place, or role
    /// configuration to change -- since the session opened. Each one stops
    /// that unit's work overlapping the host's.
    pub fn drains(&self) -> u64 {
        self.counters.drains
    }

    /// Program bytes replays have put back in the program caches, where another trace's
    /// programs had taken the room (`ProgramCache::restore`): what paging the traces' programs
    /// costs, in uploads.
    pub fn restored_bytes(&self) -> u64 {
        self.counters.restored_bytes
    }

    /// Program bytes replays' B movers have copied back into the units' caches from GDDR
    /// ([`Session::set_mover_restore`]); [`Session::restored_bytes`] counts the host's.
    pub fn mover_restored_bytes(&self) -> u64 {
        self.counters.mover_restored_bytes
    }

    /// How many times a unit's records of a segmented trace's replay were put back whole, the trace's
    /// own last replay having left its cache, instead of walked
    /// ([`crate::program_cache::ProgramCache::settle`]).
    pub fn kept_replays(&self) -> u64 {
        self.counters.kept_replays
    }

    /// How many times a unit's programs of a trace were put back from where another trace's
    /// replay left its cache by what an earlier replay from the same cache did, instead of walked
    /// ([`crate::program_cache::ProgramCache::transition`]).
    pub fn moved_replays(&self) -> u64 {
        self.counters.moved_replays
    }

    /// Unit replays whose first programs were put back by the trace's own stored list of copies,
    /// one `CALL` queued ([`trace::UnitTrace::restore_calls`]), not by copies the host sent.
    ///
    /// [`trace::UnitTrace::restore_calls`]: crate::trace::UnitTrace::restore_calls
    pub fn stored_restores(&self) -> u64 {
        self.counters.stored_restores
    }
}
