//! The session's finished traces, by the number their handles give.

use std::collections::HashMap;

use crate::tensor::Slots;
use crate::trace::{Trace, TraceError, TraceId, UnitTrace};

#[derive(Default)]
pub(crate) struct Traces {
    all: HashMap<u64, Trace>,
    /// The number the next one kept has.
    next: u64,
    /// Captures begun, refused ones included, each its [`crate::trace::Capture::serial`].
    begun: u64,
}

impl Traces {
    /// A capture begins: its serial.
    pub(super) fn begin_capture(&mut self) -> u64 {
        self.begun += 1;
        self.begun
    }

    /// How many captures began.
    #[cfg(any(test, feature = "test-probes"))]
    pub(super) fn begun(&self) -> u64 {
        self.begun
    }

    /// Keep `trace`.
    pub(super) fn keep(&mut self, trace: Trace) -> TraceId {
        let id = self.next;
        self.next += 1;
        self.all.insert(id, trace);
        TraceId(id)
    }

    pub(crate) fn get(&self, id: &u64) -> Option<&Trace> {
        self.all.get(id)
    }

    pub(super) fn find(&self, id: TraceId) -> Result<&Trace, TraceError> {
        self.get(&id.0).ok_or(TraceError::Unknown(id.0))
    }

    pub(super) fn find_mut(&mut self, id: TraceId) -> Result<&mut Trace, TraceError> {
        self.all.get_mut(&id.0).ok_or(TraceError::Unknown(id.0))
    }

    /// Trace `id`'s share of unit `u`, if it runs there.
    pub(super) fn unit(&self, id: TraceId, u: usize) -> Option<&UnitTrace> {
        self.get(&id.0)?.units.get(u)?.as_ref()
    }

    pub(super) fn unit_mut(&mut self, id: TraceId, u: usize) -> Option<&mut UnitTrace> {
        self.all.get_mut(&id.0)?.units.get_mut(u)?.as_mut()
    }

    /// Trace `id`, the session's no longer.
    pub(super) fn take(&mut self, id: TraceId) -> Result<Trace, TraceError> {
        self.all.remove(&id.0).ok_or(TraceError::Unknown(id.0))
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &Trace> {
        self.all.values()
    }

    /// All but trace `id`, each with its number.
    pub(super) fn others(&self, id: TraceId) -> impl Iterator<Item = (u64, &Trace)> {
        let all = self.all.iter().map(|(&n, t)| (n, t));
        all.filter(move |&(n, _)| n != id.0)
    }

    /// Those a replay may run: captured in `epoch`, which nothing on the card was lost since.
    pub(super) fn live(&self, epoch: u64) -> impl Iterator<Item = &Trace> {
        self.iter().filter(move |t| t.epoch == epoch)
    }

    /// The trace whose replays read or write what lies at `p`.
    pub(super) fn holding(&mut self, p: &Slots) -> Option<&mut Trace> {
        self.all.values_mut().find(|t| t.holds(p))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.all.len()
    }

    /// Their numbers, in order.
    pub(super) fn ids(&self) -> Vec<TraceId> {
        let mut ids: Vec<u64> = self.all.keys().copied().collect();
        ids.sort_unstable();
        ids.into_iter().map(TraceId).collect()
    }

    /// What a snapshot says of them beside the traces. The captures begun stand twice.
    pub(super) fn counts(&self) -> [u64; 3] {
        [self.next, self.begun, self.begun]
    }

    /// The traces of a snapshot, with its [`Traces::counts`].
    pub(super) fn restore(
        [next, begun, _]: [u64; 3],
        all: impl IntoIterator<Item = (u64, Trace)>,
    ) -> Self {
        Traces {
            all: all.into_iter().collect(),
            next,
            begun,
        }
    }
}
