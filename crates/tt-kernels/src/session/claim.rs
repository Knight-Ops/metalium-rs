//! Which session a thread's layouts are planned for: sessions share threads, and threads a session.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::ThreadId;

use tt_device::Transport;

use super::Session;

std::thread_local! {
    /// The session whose open capture this thread's layouts are planned for
    /// ([`Session::claim_thread`]); zero: none yet.
    static CLAIMED: Cell<u64> = const { Cell::new(0) };
}

/// A session's side of [`Session::claim_thread`].
pub(super) struct Claim {
    /// The session's number, unique in the process and never zero.
    serial: u64,
    /// The thread that last claimed it, unless another has worked on it since
    /// ([`Session::unclaim`]).
    thread: Option<ThreadId>,
}

impl Claim {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Claim {
            serial: NEXT.fetch_add(1, Ordering::Relaxed),
            thread: None,
        }
    }

    /// Claim the session for this thread: whether it was not this thread's already.
    fn take(&mut self) -> bool {
        let here = Some(std::thread::current().id());
        let ours = std::mem::replace(&mut self.thread, here) == here;
        CLAIMED.with(|c| c.replace(self.serial)) != self.serial || !ours
    }
}

impl<T: Transport> Session<T> {
    /// Make this thread's layouts this session's. Where an open capture's ops plan (the arena's
    /// end, a ring's) and which op of its plan comes next are the thread's, not the session's, so a
    /// thread that serves two sessions calls this before each one's work: otherwise a capture
    /// opened or ended on one card moves the arena under the other's, whose ops then plan into
    /// their own persistent region, or unlike their plan. Where the session has it already,
    /// nothing changes. Between two ops only.
    ///
    /// A session worked on by several threads in turn (a mesh card's own, and the one that runs
    /// what both cards take part in) is claimed again by each: what another thread queued or
    /// opened since is not in this one's.
    pub fn claim_thread(&mut self) {
        if !self.claim.take() {
            return;
        }
        crate::l1::take_planned();
        crate::l1::set_ring_end(None);
        crate::graph::leave_planned();
        let data = tt_isa::l1::DATA.end;
        let capture = self.capture.as_ref();
        crate::l1::set_arena_end(
            capture
                .and_then(|c| c.region_base)
                .unwrap_or(data)
                .min(data),
        );
        if let Some(c) = capture.filter(|c| c.planned) {
            if let Some(applied) = &c.applied {
                crate::graph::enter_planned(applied.decisions.clone());
                crate::graph::op_queued(c.ops.len());
            }
        }
    }

    /// This session was worked on without being claimed: whichever thread claims it next takes its
    /// layouts anew ([`Session::claim_thread`]).
    pub fn unclaim(&mut self) {
        self.claim.thread = None;
    }
}
