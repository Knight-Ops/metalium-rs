//! Traces that hold their scratch between them ([`Session::set_scratch_sharing`]): what a capture may take of the
//! others', and what is given back when.

use std::collections::HashSet;
use std::sync::atomic::Ordering;

use tt_device::Transport;

use super::probes::PROBE_SHARE_OUTPUTS;
use super::Session;
use crate::scratch::Ranges;
use crate::tensor::TensorError;
use crate::trace::{self, TraceError, TraceId};

/// How many captures in turn may be refused for what outlived them ([`TraceError::Outlived`]) before one
/// shares nothing.
const OUTLIVED_CAPTURES: u32 = 3;

/// What the session's traces and the capture in progress share of each other's scratch.
#[derive(Default)]
pub(super) struct ScratchSharing {
    /// What the next capture shares other traces' scratch for: all its tensors but these, by their place in
    /// its allocations. `None` where nothing says which outlive it: it shares nothing.
    lend: Option<HashSet<usize>>,
    /// The tensors that lay there when captures were refused for it ([`TraceError::Outlived`]), and how many
    /// captures in turn.
    outlived: HashSet<usize>,
    refusals: u32,
    /// What refused captures left there and is still held, by serial: those traces', not to be freed. Until the
    /// last is, no trace is replayed, no capture shares and no scratch is given back: each would write over it.
    left: HashSet<u64>,
    /// Whether the open capture, or the paused one, took other traces' scratch to share.
    pub(super) lent: bool,
    /// Scratch of traces released while a capture that may have taken it was open: given back at its end.
    due: Ranges,
}

impl ScratchSharing {
    /// The next capture applies a plan of `graph`: with sharing `on` it shares for all of the graph's tensors
    /// but those the plan says outlive it, and those that did before.
    pub(super) fn plan(&mut self, on: bool, graph: &crate::residency::Graph) {
        self.lend = None;
        if on && self.refusals < OUTLIVED_CAPTURES {
            let tensors = graph.tensors.iter().enumerate();
            let told = PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) == 0;
            // What the other card reads or writes as well: it may still when the capture ends.
            let outlive = tensors.filter(|(_, t)| told && (!t.internal || t.agent));
            let outlive = outlive.map(|(i, _)| i);
            self.lend = Some(outlive.chain(self.outlived.iter().copied()).collect());
        }
    }

    /// The tensors the capture that begins keeps apart, if it shares: `may` it, and none left in the scratch.
    pub(super) fn take_lend(&mut self, may: bool) -> Option<HashSet<usize>> {
        self.lend.take().filter(|_| may && self.left.is_empty())
    }

    /// Tensors of a capture that ends, by serial, lie in other traces' scratch and are still held.
    pub(super) fn leave(&mut self, serials: impl Iterator<Item = u64>) {
        self.left.extend(serials);
    }

    /// How many of them still are.
    pub(super) fn left(&self) -> usize {
        self.left.len()
    }

    /// The tensor `serial` is held no longer: whether it was one of those.
    pub(super) fn dropped(&mut self, serial: u64) -> bool {
        self.left.remove(&serial)
    }

    /// A capture was refused for `tensors`, by their place in its allocations: taken again, it keeps these
    /// apart as well.
    pub(super) fn refused(&mut self, tensors: impl Iterator<Item = usize>) {
        self.outlived.extend(tensors);
        self.refusals += 1;
    }

    /// A capture ended with nothing of it left there: the next graph starts afresh.
    pub(super) fn held(&mut self) {
        self.outlived.clear();
        self.refusals = 0;
    }

    /// `scratch`, a released trace's, is to be given back ([`Session::free_scratch_due`]).
    pub(super) fn owe(&mut self, scratch: &Ranges) {
        scratch.iter().for_each(|r| self.due.add(r));
    }

    /// Whether some is.
    pub(super) fn owes(&self) -> bool {
        self.due.bytes() > 0
    }
}

impl<T: Transport> Session<T> {
    /// The live traces' scratch: what a capture may take beside its own.
    pub(super) fn shared_scratch(&self) -> crate::scratch::Ranges {
        let of = |t: &trace::Trace| t.scratch.clone();
        let traces = self
            .traces
            .values()
            .filter(|t| t.epoch == self.epoch && !t.within);
        crate::scratch::Ranges::of(traces.map(of).flat_map(|r| r.iter().collect::<Vec<_>>()))
    }

    /// Give back the released traces' scratch, but for what another's covers: that one's to give back.
    /// None while a refused capture's tensor lies there.
    pub(super) fn free_scratch_due(&mut self) {
        if self.sharing.left() > 0 {
            return;
        }
        let due = std::mem::take(&mut self.sharing.due);
        let held = self.traces.values().flat_map(|t| t.scratch.iter());
        let free = due.minus(&crate::scratch::Ranges::of(held));
        if let Some(d) = self.dram.as_mut() {
            d.alloc.free_ranges(free.iter());
        }
    }

    /// The capture that may have shared other traces' scratch is over: give back what waited for its end.
    pub(super) fn end_sharing(&mut self) {
        self.sharing.lent = false;
        self.free_scratch_due();
    }

    /// Let captures from here on that reuse their own GDDR ([`Session::set_capture_reuse`]) and apply a plan
    /// take the live traces' scratch as well, so that a session's traces hold their largest's scratch between
    /// them, not each its own. Traces run one after another, and each writes its scratch before reading it.
    ///
    /// What outlives a capture (its outputs, whatever its caller keeps, what another card reads or writes) may
    /// not lie there. The plan says which tensors do ([`crate::residency::Tensor::internal`],
    /// [`crate::residency::Tensor::agent`]), so a capture with none shares nothing. One that
    /// keeps a tensor its plan does not name is refused ([`TraceError::Outlived`]) with its plan kept; the next
    /// under that plan keeps the tensor apart too, or after [`OUTLIVED_CAPTURES`] refusals in turn shares
    /// nothing. Off by default: the caller must capture again then.
    pub fn set_scratch_sharing(&mut self, on: bool) {
        self.settings.scratch_sharing = on;
    }

    /// [`Session::set_scratch_sharing`].
    pub fn scratch_sharing(&self) -> bool {
        self.settings.scratch_sharing
    }

    /// The GDDR bytes of trace `id`'s scratch, and of all the live traces' together: what they would hold
    /// apart is the sum of the first over them.
    pub fn trace_scratch_bytes(&self, id: TraceId) -> Result<(u64, u64), TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok((t.scratch.bytes(), self.shared_scratch().bytes()))
    }
}
