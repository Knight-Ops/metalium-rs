//! What is said of the op being queued beside its jobs: its caller's name for it, what it computes, and how it
//! is dealt.

use tt_device::Transport;

use super::Session;
use crate::matmul::Fidelity;
use crate::trace;

/// What the next op queued takes with it. A name stays until its caller sets another; the rest is one op's,
/// or one capture's.
#[derive(Default)]
pub(super) struct NextOp {
    /// The caller's name for the ops it queues now ([`Session::set_op_label`]),
    /// kept in a capture's [`trace::OpRecord`]s.
    pub(super) label: &'static str,
    /// The model code's section for the ops queued now ([`Session::set_op_section`]), kept in a
    /// capture's [`trace::OpRecord`]s.
    pub(super) section: &'static str,
    /// The op's shape ([`trace::OpRecord::shape`]).
    pub(super) shape: u64,
    /// The capture's tensors allocated when the op was queued ([`trace::OpRecord::allocs`]).
    pub(super) allocs: usize,
    /// While set, queued work takes no barrier: a host DMA transfer, which
    /// the session syncs on at once, so nothing can run past it.
    pub(super) unbarriered: bool,
    /// The op must start at unit 0 (`Session::submit_jobs_on_first`: the mesh's ring-and-wait
    /// reads unit 0's words), whatever `Session::deal_start` would choose.
    pub(super) pin_first: bool,
    /// The segment's seed for `Session::deal_start`: a hash of the last op kept at unit 0 (a
    /// product, mostly) in the capture, so the ops between two such ops share one start.
    pub(super) deal_seed: Option<u64>,
    /// FLOPs the products queued since the last captured op was recorded build
    /// ([`trace::OpCost::flops`]), those times each product's phases
    /// ([`trace::OpCost::flop_phases`]), and those on the SFPU ([`trace::OpCost::sfpu_flops`]).
    flops: u64,
    flop_phases: u64,
    sfpu_flops: u64,
}

impl NextOp {
    /// A capture begins: what was counted, and the deal's seed, are no captured op's.
    pub(super) fn begin_capture(&mut self) {
        self.take_flops(trace::OpCost::default());
        self.deal_seed = None;
    }

    /// `cost` with the FLOPs counted since the last call.
    pub(super) fn take_flops(&mut self, cost: trace::OpCost) -> trace::OpCost {
        trace::OpCost {
            flops: std::mem::take(&mut self.flops),
            flop_phases: std::mem::take(&mut self.flop_phases),
            sfpu_flops: std::mem::take(&mut self.sfpu_flops),
            ..cost
        }
    }
}

impl<T: Transport> Session<T> {
    /// Count `flops` against the op being queued ([`trace::OpCost::flops`]): what a product path
    /// calls as it builds a product. `fidelity` is the matrix unit's, `None` for arithmetic on the
    /// SFPU.
    pub(crate) fn note_flops(&mut self, flops: u64, fidelity: Option<Fidelity>) {
        let op = &mut self.next_op;
        op.flops = op.flops.saturating_add(flops);
        if fidelity.is_none() {
            op.sfpu_flops = op.sfpu_flops.saturating_add(flops);
        }
        let phases = fidelity.map_or(0, |f| u64::from(f.phases()));
        op.flop_phases = op.flop_phases.saturating_add(flops.saturating_mul(phases));
    }

    /// Name the ops queued from here on, for a capture's records
    /// ([`trace::OpRecord::label`]): a caller's own name for what it is running
    /// (burn-tt sets the Burn op whose job it is), so a replay's device time can be
    /// charged back to it. Nothing else reads it.
    pub fn set_op_label(&mut self, label: &'static str) {
        self.next_op.label = label;
    }

    /// The label [`Session::set_op_label`] last set (`""` before any).
    pub fn op_label(&self) -> &'static str {
        self.next_op.label
    }

    /// Name the model code's section the ops queued from here on belong to, for a capture's
    /// records ([`trace::OpRecord::section`]): `burn_tt::profile::section`'s scope, so a
    /// replay's device time, entries and GDDR bytes can be charged to the code that asked for
    /// them. Nothing else reads it.
    pub fn set_op_section(&mut self, section: &'static str) {
        self.next_op.section = section;
    }

    /// The section [`Session::set_op_section`] last set (`""` before any).
    pub fn op_section(&self) -> &'static str {
        self.next_op.section
    }
}
