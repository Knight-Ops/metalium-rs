//! A sync left for later: while a mesh issues both cards' halves of an exchange, and what is then still owed.

use tt_device::Transport;

use super::Session;
use crate::tensor::TensorError;

/// What [`Session::finish_deferred`] owes ([`Session::defer_sync`]).
#[derive(Clone, Debug)]
pub(super) enum Deferred {
    /// A submission's sync (batching off, or the profile mode's bare profile).
    Sync,
    /// A profiled op's sync and collection.
    Op,
    /// A profiled replay's sync and timing.
    Replay {
        start: std::time::Instant,
        restored: (u64, u64),
        host: Box<crate::profile_mode::replays::ReplayHost>,
    },
}

#[derive(Default)]
pub(super) struct DeferredSync {
    /// While set ([`Session::defer_sync`]), a submission or replay that would sync at once (the
    /// profile mode, or batching off) leaves the sync to [`Session::finish_deferred`]: a mesh
    /// issues both cards' halves of an exchange before either waits, since each half waits for
    /// the other card's data.
    pub(super) on: bool,
    /// What [`Session::finish_deferred`] still owes.
    pub(super) owed: Option<Deferred>,
}

impl<T: Transport> Session<T> {
    /// Leave the sync a submission or replay would make at once (the profile mode, or batching
    /// off) to [`Session::finish_deferred`] while `on`. For `crate::mesh`: an exchange's halves on
    /// the two cards each wait for the other card's data, so neither card may wait for its own
    /// before both are issued. Without it a profiled mesh replay waited on card 0 for data card
    /// 1's unissued replay would send, until the list's deadline (runs `1795968219`, and the
    /// data-parallel lane's, 2026-11-29).
    pub(crate) fn defer_sync(&mut self, on: bool) {
        self.deferred.on = on;
    }

    /// Run what [`Session::defer_sync`] deferred: the sync, and a profiled op's or replay's
    /// collection. Nothing if nothing was deferred.
    pub(crate) fn finish_deferred(&mut self) -> Result<(), TensorError> {
        match self.deferred.owed.take() {
            None => Ok(()),
            Some(Deferred::Sync) => self.sync(),
            Some(Deferred::Op) => {
                let synced = self.sync();
                self.profile_collect();
                synced
            }
            Some(Deferred::Replay {
                start,
                restored,
                host,
            }) => self.finish_replay(start, restored, host),
        }
    }
}
