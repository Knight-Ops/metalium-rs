//! Which session a thread's layouts are planned for: sessions share threads, and threads a session.

use tt_device::Transport;

use super::Session;
use crate::plan_context::{CapturePlan, Place};

impl<T: Transport> Session<T> {
    /// Make this thread's layouts this session's. Where an open capture's ops plan (the arena's
    /// end) and which op of its plan comes next are the thread's, not the session's
    /// (`crate::plan_context`), so a thread that serves two sessions calls this before each one's
    /// work: otherwise a capture opened or ended on one card moves the arena under the other's, whose
    /// ops then plan into their own persistent region, or unlike their plan. Where the session has it
    /// already, nothing changes. Between two ops only.
    ///
    /// A session worked on by several threads in turn (a mesh card's own, and the one that runs
    /// what both cards take part in) is claimed again by each: what another thread queued or
    /// opened since is not in this one's.
    pub fn claim_thread(&mut self) {
        if self.claim.take() {
            crate::l1::take_planned();
            self.plan_here();
        }
    }

    /// Plan this thread's layouts, which are this session's, by its open capture, as far as that is.
    pub(super) fn plan_here(&self) {
        let data = tt_isa::l1::DATA.end;
        let plan = self.capture.as_ref().map(|c| CapturePlan {
            arena_end: c.region_base.map_or(data, |base| base.min(data)),
            place: (c.applied.as_ref())
                .filter(|_| c.planned)
                .map(|a| Place::at_op(a.decisions.clone(), c.ops.len())),
            counts_products: self.profiling.mode.is_some() || self.settings.count_trace_bytes,
        });
        self.claim.install(plan.unwrap_or(CapturePlan::NONE));
    }

    /// This session was worked on without being claimed: whichever thread claims it next takes its
    /// layouts anew ([`Session::claim_thread`]).
    pub fn unclaim(&mut self) {
        self.claim.give_up();
    }
}
