//! Program caches cleared for a capture whose programs would not pack among those left there.

use std::collections::BTreeSet;

use tt_device::Transport;

use super::Session;
use crate::tensor::TensorError;
use crate::trace::TraceError;

/// The units whose program cache was cleared, and those that need it. A paused capture's are put back after what
/// ran meanwhile.
#[derive(Clone)]
pub(super) struct Clears {
    /// Units whose program cache was cleared for the capture in progress, or the next
    /// ([`Session::clear_unprotected_programs`], [`Session::clear_scattered_programs`]): its programs
    /// lie there as packed as they will get.
    units: BTreeSet<usize>,
    /// Why a unit is not among them, for a refusal that begins no segment.
    why_not: &'static str,
    /// Units that refused a capture as scattered since the last capture that was kept
    /// ([`Session::clear_scattered_programs`]).
    scattered: BTreeSet<usize>,
}

impl Default for Clears {
    fn default() -> Self {
        Clears {
            units: BTreeSet::new(),
            why_not: "no clear since the session opened",
            scattered: BTreeSet::new(),
        }
    }
}

impl Clears {
    /// Whether unit `u`'s cache was cleared for this capture, or why not.
    pub(super) fn cleared(&self, u: usize) -> Result<(), &'static str> {
        match self.units.contains(&u) {
            true => Ok(()),
            false => Err(self.why_not),
        }
    }

    /// Unit `u` refused the capture as scattered.
    pub(super) fn note_scattered(&mut self, u: usize) {
        self.scattered.insert(u);
    }

    /// The capture ended, its trace `kept` or refused: the next is cleared for on its own.
    pub(super) fn end_capture(&mut self, kept: bool) {
        self.units.clear();
        if kept {
            self.scattered.clear();
        }
        self.why_not = "a capture ended since the last clear";
    }
}

impl<T: Transport> Session<T> {
    /// Wait for everything queued, then evict from every unit's program cache all it holds, the
    /// programs live traces hold too: each trace's replay puts its own back where it names them
    /// (`ProgramCache::restore`). What a capture refused with [`TraceError::ProgramsScattered`]
    /// is taken again after, so its programs pack from the cache's base. Refused while a capture
    /// is open.
    pub fn clear_unprotected_programs(&mut self) -> Result<(), TensorError> {
        self.clear_programs_of((0..self.units.len()).collect())
    }

    /// [`Session::clear_unprotected_programs`] on the units alone that refused a capture as scattered
    /// since the last one that was kept; whether there were any. The capture taken again then finds
    /// on every other unit the programs it shares with live traces where they lie: cleared too, they
    /// were packed elsewhere, and two traces replayed in turn put them back at every replay, on 120
    /// units for one that had no room (Qwen4's round and guesses at 131,072 positions).
    pub fn clear_scattered_programs(&mut self) -> Result<bool, TensorError> {
        let units = self.clears.scattered.clone();
        let any = !units.is_empty();
        if any {
            self.clear_programs_of(units)?;
        }
        Ok(any)
    }

    fn clear_programs_of(&mut self, units: BTreeSet<usize>) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        for &u in &units {
            let programs = &mut self.units[u].programs;
            programs.unpin_all();
            programs.clear_unprotected();
        }
        self.clears.units = units;
        Ok(())
    }
}
