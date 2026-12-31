//! What a thread's layouts are planned by: one [`PlanContext`] a thread, read deep inside the builders
//! ([`crate::l1::arena`], [`decision_for`]) and by every memo of a layout.
//!
//! It is the thread's and no argument because some sixty files' builders and the memos under them read
//! it. Nothing sets a part of it and has to remember to set it back. Each part goes with what it
//! belongs to:
//!
//! - **An open capture's** ([`CapturePlan`]) with the session's [`Claim`] of the thread: the session
//!   installs it ([`Claim::install`]) from its own capture, so whichever thread claims the session next
//!   has it whole, and it is gone here when the capture ends, when the session is dropped, and, where
//!   that happens on another thread, by the time this one claims or opens a session.
//! - **A builder's**, narrower for a while, with a guard on its stack ([`narrowed`]).
//! - **A paused capture's** with the guard that holds it meanwhile ([`set_aside`]).
//!
//! The guards put back what they found however their scope ends, and are not [`Send`]: what they hold is
//! this thread's.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use tt_isa::l1::DATA;

use crate::graph::{Decision, Decisions, StaleDecision};
use crate::l1::Planned;

std::thread_local! {
    static HERE: RefCell<PlanContext> = const { RefCell::new(PlanContext::WHOLE) };
}

struct PlanContext {
    /// The session whose layouts these are, if one claimed the thread.
    claim: Option<Held>,
    /// What its open capture plans by; none open, [`CapturePlan::NONE`].
    capture: CapturePlan,
    /// Where the arena ends for the builder running, at most ([`narrowed`]).
    narrowed: u64,
    /// What was planned since the last op took it ([`crate::l1::take_planned`]).
    noted: Planned,
}

/// Where the ops of an open capture plan, and what a planned one applies to them.
pub(crate) struct CapturePlan {
    /// Where the arena ends for them: the base of the region the capture keeps in `DATA`, or `DATA`'s
    /// end.
    pub arena_end: u64,
    /// Which op of its plan comes next, while it applies one.
    pub place: Option<Place>,
    /// Whether its products are to say how they were planned ([`crate::tensor::ProductPlan`]): it
    /// counts its ops, in the profile mode or for a plan.
    pub counts_products: bool,
}

impl CapturePlan {
    pub const NONE: CapturePlan = CapturePlan {
        arena_end: DATA.end,
        place: None,
        counts_products: false,
    };
}

/// A planned capture's place in its plan: its decisions, the op being built, and how many of its tile
/// ops were lowered so far.
pub(crate) struct Place {
    decisions: Arc<Decisions>,
    op: usize,
    tile: usize,
}

impl Place {
    /// Before the first tile op of op `op`.
    pub fn at_op(decisions: Arc<Decisions>, op: usize) -> Self {
        Place {
            decisions,
            op,
            tile: 0,
        }
    }
}

impl PlanContext {
    const WHOLE: PlanContext = PlanContext {
        claim: None,
        capture: CapturePlan::NONE,
        narrowed: DATA.end,
        noted: Planned { top: 0, need: 0 },
    };

    fn arena_end(&self) -> u64 {
        self.capture.arena_end.min(self.narrowed)
    }
}

fn with<R>(f: impl FnOnce(&mut PlanContext) -> R) -> R {
    HERE.with_borrow_mut(f)
}

/// Where the arena ends on this thread ([`crate::l1::arena`]).
pub(crate) fn arena_end() -> u64 {
    HERE.with_borrow(PlanContext::arena_end)
}

/// Change what was noted since the last op took it.
pub(crate) fn noted<R>(f: impl FnOnce(&mut Planned) -> R) -> R {
    with(|c| f(&mut c.noted))
}

/// The planned capture queued its op `next - 1`: the tile ops lowered from now on are op `next`'s.
pub(crate) fn op_queued(next: usize) {
    with(|c| {
        if let Some(p) = &mut c.capture.place {
            p.op = next;
            p.tile = 0;
        }
    });
}

/// The decision for the tile op being lowered, laid out as `layout`, in a planned capture; `None`
/// outside one, or where none was made. Counts the tile op.
pub(crate) fn decision_for(layout: u64) -> Result<Option<Decision>, StaleDecision> {
    with(|c| {
        let Some(p) = &mut c.capture.place else {
            return Ok(None);
        };
        let at = (p.op, p.tile);
        p.tile += 1;
        p.decisions.get(at, layout).map(Option::<&_>::cloned)
    })
}

/// Whether the open capture's products are to say how they were planned.
pub(crate) fn counts_products() -> bool {
    HERE.with_borrow(|c| c.capture.counts_products)
}

/// A session's claim of the thread its layouts are planned on: one thread's at a time, the last that
/// took it. Dropped with its session, it leaves nothing of it on this thread.
#[derive(Default)]
pub(crate) struct Claim {
    /// The number of the claim that holds, raised by each: a thread's [`Held`] of another is over.
    ///
    /// A session goes from thread to thread by a `&mut`, which orders the two threads' accesses.
    now: Arc<AtomicU64>,
}

/// A thread's side of a [`Claim`].
#[derive(Clone)]
struct Held {
    now: Arc<AtomicU64>,
    number: u64,
}

impl Held {
    fn holds(&self) -> bool {
        self.now.load(Ordering::Relaxed) == self.number
    }
}

impl Claim {
    /// A new session's, of no thread yet. What a session that has left this thread had here, its
    /// capture ended or claimed on another, is not the new one's.
    pub fn new() -> Self {
        with(|c| {
            if c.claim.as_ref().is_some_and(|held| !held.holds()) {
                c.claim = None;
                c.capture = CapturePlan::NONE;
            }
        });
        Claim::default()
    }

    /// Claim this thread: whether it was not the session's already, and `capture`, what its open capture
    /// plans by, has yet to be installed.
    pub fn take(&self) -> bool {
        with(|c| {
            let ours =
                (c.claim.as_ref()).is_some_and(|h| Arc::ptr_eq(&h.now, &self.now) && h.holds());
            if !ours {
                c.claim = Some(Held {
                    now: self.now.clone(),
                    number: self.now.fetch_add(1, Ordering::Relaxed) + 1,
                });
            }
            !ours
        })
    }

    /// Plan this thread's layouts by `capture`, the session's open one ([`CapturePlan::NONE`]: none is).
    /// For the thread that claimed the session.
    pub fn install(&self, capture: CapturePlan) {
        with(|c| c.capture = capture);
    }

    /// No thread's claim holds any more.
    pub fn give_up(&self) {
        self.now.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        // Not where the thread itself is ending, its context gone before the session.
        let _ = HERE.try_with(|here| {
            let mut c = here.borrow_mut();
            if (c.claim.as_ref()).is_some_and(|h| Arc::ptr_eq(&h.now, &self.now)) {
                c.claim = None;
                c.capture = CapturePlan::NONE;
            }
        });
        self.give_up();
    }
}

/// The arena narrowed on this thread, until dropped ([`narrowed`]).
#[must_use = "the arena is narrowed only while this lives"]
pub(crate) struct Narrowed {
    was: u64,
    here: PhantomData<*const ()>,
}

/// Make the arena end at `end`, or where it does if that is lower, on this thread until the guard is
/// dropped (`DATA.base <= end <= DATA.end`).
pub(crate) fn narrowed(end: u64) -> Narrowed {
    assert!(
        (DATA.base..=DATA.end).contains(&end),
        "an arena end {end:#x} outside DATA"
    );
    Narrowed {
        was: with(|c| {
            let within = end.min(c.narrowed);
            std::mem::replace(&mut c.narrowed, within)
        }),
        here: PhantomData,
    }
}

impl Drop for Narrowed {
    fn drop(&mut self) {
        with(|c| c.narrowed = self.was);
    }
}

/// What was noted before [`apart`], noted again when dropped.
pub(crate) struct Apart {
    was: Planned,
    here: PhantomData<*const ()>,
}

/// Note afresh on this thread until the guard is dropped, which forgets what was noted meanwhile.
pub(crate) fn apart() -> Apart {
    Apart {
        was: noted(std::mem::take),
        here: PhantomData,
    }
}

impl Drop for Apart {
    fn drop(&mut self) {
        noted(|n| *n = self.was);
    }
}

/// This thread's context while another stands in for it ([`set_aside`]), put back when dropped.
#[must_use = "the context is aside only while this lives"]
pub(crate) struct Aside {
    was: PlanContext,
    here: PhantomData<*const ()>,
}

/// Set this thread's context aside until the guard is dropped, while the open capture is paused
/// (`Session::paused_as`): what runs meanwhile plans in the arena the capture's op was planning in,
/// notes nothing for that op, and is not in its plan.
pub(crate) fn set_aside() -> Aside {
    let was = with(|c| {
        let meanwhile = PlanContext {
            // The session still has the thread: a capture that begins meanwhile is its own.
            claim: c.claim.clone(),
            narrowed: c.arena_end(),
            ..PlanContext::WHOLE
        };
        std::mem::replace(c, meanwhile)
    });
    Aside {
        was,
        here: PhantomData,
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        with(|c| std::mem::swap(c, &mut self.was));
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::*;

    const BASE: u64 = DATA.end - (64 << 10);

    fn mark(at: &[(usize, usize)]) -> Arc<Decisions> {
        let mut d = Decisions::default();
        for &at in at {
            d.insert(at, 7, Decision::Mark);
        }
        Arc::new(d)
    }

    /// A capture whose ops plan below `BASE`, and whose op 0's first tile op is decided.
    fn planned() -> CapturePlan {
        CapturePlan {
            arena_end: BASE,
            place: Some(Place::at_op(mark(&[(0, 0)]), 0)),
            counts_products: true,
        }
    }

    /// Whether the thread has nothing of any capture or builder.
    fn whole() -> bool {
        arena_end() == DATA.end && decision_for(7) == Ok(None) && !counts_products()
    }

    /// A planned capture's decisions reach the tile op they name, counted by op and by tile op
    /// within it, and nothing outside a planned capture.
    #[test]
    fn a_planned_capture_s_decision_reaches_its_tile_op() {
        let session = Claim::new();
        let applying = |at: &[(usize, usize)]| {
            session.install(CapturePlan {
                place: Some(Place::at_op(mark(at), 0)),
                ..CapturePlan::NONE
            });
        };
        assert_eq!(decision_for(7), Ok(None), "outside a planned capture");
        assert!(session.take());
        applying(&[(1, 1)]);
        assert_eq!(decision_for(7), Ok(None), "op 0's first");
        op_queued(1);
        assert_eq!(decision_for(7), Ok(None), "op 1's first");
        let paused = set_aside();
        assert_eq!(decision_for(7), Ok(None), "an op while it is paused");
        op_queued(9);
        drop(paused);
        assert_eq!(decision_for(7), Ok(Some(Decision::Mark)), "op 1's second");
        op_queued(2);
        assert_eq!(decision_for(7), Ok(None));
        applying(&[(0, 0)]);
        assert!(decision_for(8).is_err(), "a moved layout is refused");
        session.install(CapturePlan::NONE);
        assert_eq!(decision_for(8), Ok(None));
    }

    /// A builder's narrower arena is within the capture's, nests, and ends with its scope, a panic's
    /// too.
    #[test]
    fn a_narrowed_arena_ends_with_its_scope() {
        let session = Claim::new();
        session.take();
        session.install(planned());
        let outer = narrowed(BASE - 0x1000);
        {
            let _wider = narrowed(DATA.end);
            assert_eq!(arena_end(), BASE - 0x1000, "no wider than around it");
            let _inner = narrowed(BASE - 0x2000);
            assert_eq!(arena_end(), BASE - 0x2000);
        }
        let panicked = catch_unwind(|| {
            let _inner = narrowed(BASE - 0x2000);
            panic!("in a builder");
        });
        assert!(panicked.is_err());
        assert_eq!(arena_end(), BASE - 0x1000);
        drop(outer);
        assert_eq!(arena_end(), BASE);
    }

    /// A capture that begins and ends while another is paused leaves the arena the paused one's op
    /// was planning in, and what that op had noted; resumed, all is as it was.
    #[test]
    fn a_capture_within_a_paused_one_leaves_it_as_it_was() {
        let session = Claim::new();
        session.take();
        session.install(planned());
        noted(|n| n.top = 5);
        let _kept = narrowed(BASE - 0x1000);
        let paused = set_aside();
        for _ in 0..2 {
            assert!(!session.take(), "the thread is still its own");
            session.install(CapturePlan::NONE);
            assert_eq!(arena_end(), BASE - 0x1000);
            assert!(!counts_products(), "the paused one's");
            noted(|n| n.top = 9);
            session.install(CapturePlan::NONE);
        }
        drop(paused);
        assert!(counts_products());
        assert_eq!(noted(std::mem::take).top, 5);
        assert_eq!(arena_end(), BASE - 0x1000);
        assert_eq!(decision_for(7), Ok(Some(Decision::Mark)));
    }

    /// A panic while a capture is paused, in a capture of its own, leaves the paused one's context.
    #[test]
    fn a_panic_while_paused_leaves_the_context_as_it_was() {
        let session = Claim::new();
        session.take();
        session.install(planned());
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _paused = set_aside();
            let _kept = narrowed(BASE - 0x1000);
            session.install(CapturePlan::NONE);
            panic!("in a measurement");
        }));
        assert!(panicked.is_err());
        assert_eq!(arena_end(), BASE);
        assert_eq!(decision_for(7), Ok(Some(Decision::Mark)));
    }

    /// What was noted before a scope is noted after it, with nothing of the scope's, a panic's too.
    #[test]
    fn notes_apart_are_forgotten_with_their_scope() {
        noted(|n| n.need = 3);
        let panicked = catch_unwind(|| {
            let _before = apart();
            assert_eq!(noted(|n| *n), Planned::default());
            noted(|n| n.need = 8);
            panic!("in a plan");
        });
        assert!(panicked.is_err());
        assert_eq!(noted(std::mem::take), Planned { top: 0, need: 3 });
    }

    /// Two sessions on a thread: each has it whole when it claims it, and one dropped takes its
    /// capture along, and no other's.
    #[test]
    fn a_session_s_capture_goes_with_its_claim() {
        let (a, b) = (Claim::new(), Claim::new());
        assert!(a.take());
        a.install(planned());
        drop(Claim::new());
        assert_eq!(arena_end(), BASE, "another's coming and going");
        assert!(b.take());
        b.install(CapturePlan::NONE);
        assert!(whole());
        assert!(a.take(), "the thread was the other's since");
        a.install(planned());
        drop(b);
        assert!(!a.take());
        assert_eq!(arena_end(), BASE);
        a.give_up();
        assert!(a.take(), "worked on by another");
        drop(a);
        assert!(whole());
    }

    /// A session that another thread claimed, ends or drops leaves this thread's context to this
    /// thread: another session's stays, and its own is gone for the next one opened here.
    #[test]
    fn a_session_gone_from_the_thread_leaves_nothing_for_the_next() {
        for claimed_there in [false, true] {
            let (gone, here) = (Claim::new(), Claim::new());
            gone.take();
            gone.install(planned());
            std::thread::spawn(move || {
                if claimed_there {
                    assert!(gone.take());
                    gone.install(planned());
                }
                drop(gone);
                assert!(whole());
            })
            .join()
            .unwrap();
            let _next = Claim::new();
            assert!(whole());
            here.take();
            here.install(planned());
            let _next = Claim::new();
            assert_eq!(arena_end(), BASE, "an open capture's");
        }
    }
}
