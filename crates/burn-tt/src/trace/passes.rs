//! The captures a step's trace takes: planned for L1 residency, and taken again where one is refused for a
//! reason that a second capture can mend. One card's step ([`super::TracedInference`]), a training step
//! ([`super::TracedTrainingStep`]) and a group's step ([`crate::mesh_group::GroupStateTraces`]) take the same
//! ones.

use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use burn_backend::TensorMetadata;
use tt_kernels::mesh::Begin;

use crate::error::TtError;
use crate::server;
use crate::startup;
use crate::tensor::TtTensor;
use crate::TtDevice;

/// How often a capture refused as scattered is taken again with only the units that refused it
/// cleared (`Session::clear_scattered_programs`), one more a time, before every unit is.
const SCATTERED_ALONE: u32 = 3;

/// How often a capture is taken again because a tensor outlived it.
const OUTLIVED: u32 = 4;

/// A step to capture, on one card or on several: one capture of it, and what the captures after a refused one
/// need of its cards, as [`Captures::device`] alone gives it where nothing else is said.
pub(crate) trait Captures {
    /// The trace, with what its capture's run left.
    type Taken;
    /// The card that an error about the step names.
    fn device(&self) -> TtDevice;
    /// One capture, opened as `begin` says; `None` where `begin` has no plan to apply. A refused one leaves
    /// nothing, the failures it recorded included.
    fn take(&mut self, begin: Begin) -> Result<Option<Self::Taken>, TtError>;
    /// Whether the last capture made a plan ([`Begin::Planning`]).
    fn has_pending_plan(&self) -> Result<bool, TtError> {
        server::try_run(self.device(), |e, _| e.has_pending_plan())?
    }
    /// Let captures from here on lie in the scratch of the cards' other traces, or not
    /// (`Session::set_scratch_sharing`).
    fn share_scratch(&self, on: bool) -> Result<(), TtError> {
        server::try_run(self.device(), move |e, _| e.set_scratch_sharing(on))
    }
    /// Deal the ops between products of captures from here on over all the units, or not
    /// (`Session::set_spread_capture`). [`TtError::Unsupported`] on an engine without program caches.
    fn spread(&self, on: bool) -> Result<(), TtError> {
        server::try_run(self.device(), move |e, _| e.set_spread_capture(on))?
    }
    /// Clear the program caches of the units that refused the last capture as scattered, and of no other.
    /// `false` where that cannot be told: nothing was cleared.
    fn clear_scattered_programs(&self) -> Result<bool, TtError> {
        server::try_run(self.device(), |e, _| e.clear_scattered_programs())?
    }
    /// Clear every unit's program cache. The traces kept put theirs back when they are replayed.
    fn clear_programs(&self) -> Result<(), TtError> {
        server::try_run(self.device(), |e, _| e.clear_unprotected_programs())?
    }
}

/// The keys of graphs whose capture was refused with [`TtError::ProgramsCrowded`]: captured spread since, from
/// their first pass.
fn crowded_graphs() -> MutexGuard<'static, HashSet<u64>> {
    static CROWDED: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Default::default);
    CROWDED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The key of a step's graph in this process: whose steps they are, which one, the contract it is built under
/// (a plan made under one is never applied to a graph built under the other, whose ops may differ), and the shape
/// and dtype of each of `tensors`, its inputs and state.
pub(crate) fn graph_key<'a>(
    whose: impl Hash,
    key: &impl Debug,
    numerics: crate::Numerics,
    tensors: impl Iterator<Item = &'a TtTensor>,
) -> u64 {
    let mut h = DefaultHasher::new();
    (whose, format!("{key:?}"), numerics).hash(&mut h);
    for t in tensors {
        (t.shape(), format!("{:?}", t.dtype())).hash(&mut h);
    }
    h.finish()
}

/// The name later processes find the residency plan of `name`'s step `key` under
/// ([`super::SharedStateTraces::set_plan_name`]): with it the contract, and the shape and dtype of each of
/// `tensors`, the step's inputs and state.
pub(crate) fn kept_plan_name<'a>(
    name: &str,
    key: &impl Debug,
    numerics: crate::Numerics,
    tensors: impl Iterator<Item = &'a TtTensor>,
) -> String {
    let named = tt_kernels::cache::Fingerprint::new("graph", 1)
        .with_str(name)
        .with_str(&format!("{key:?} {numerics:?}"));
    tensors
        .fold(named, |n, t| {
            n.with_str(&format!("{:?} {:?}", t.shape(), t.dtype()))
        })
        .hex()
}

/// A capture refused: `what` in the startup report.
fn refused(what: &'static str, why: &TtError) {
    startup::note(what, Duration::ZERO, why.to_string());
}

/// `step` captured twice where its cards plan captures for L1 residency (`crate::set_residency`,
/// `docs/guide/l1-residency.md`): the first capture plans, and the second applies the plan, its trace kept in
/// the first one's place. The step runs twice, so it must be one whose second run leaves what its first did: it
/// writes its state, as a decoder's cache row, and does not accumulate into it. A planned capture that is not
/// its plan's is refused by the session, its reason printed, and the step captured plainly once more: that trace
/// is kept, and the state is what a plain run leaves.
///
/// `key` names the graph: a plan kept under it from an earlier capture is applied in one capture, with no plan
/// pass; if the session refuses it (the graph is not the plan's), it is forgotten and the step captured twice as
/// without one.
pub(crate) fn capture_planned<C: Captures>(step: &mut C, key: u64) -> Result<C::Taken, TtError> {
    spread_if_crowded(step, key, |step| {
        let shares = crate::config::BurnTtConfig::get().scratch_sharing;
        let taken = step.share_scratch(shares).and_then(|()| passes(step, key));
        let unshared = step.share_scratch(false);
        let taken = taken?;
        unshared.and(Ok(taken))
    })
}

/// `step` captured with no plan, and taken again as [`take`] does where it is refused for room.
pub(crate) fn capture_plain<C: Captures>(step: &mut C, key: u64) -> Result<C::Taken, TtError> {
    spread_if_crowded(step, key, |step| {
        Ok(take(step, Begin::Plain, key)?.expect("a plain capture always begins"))
    })
}

/// `captures` of the graph `key`, spread from the first if that is known to need it.
fn spread_if_crowded<C: Captures>(
    step: &mut C,
    key: u64,
    captures: impl FnOnce(&mut C) -> Result<C::Taken, TtError>,
) -> Result<C::Taken, TtError> {
    // A graph once refused for crowded programs is captured spread from its first pass (its cached plan was
    // made so); the session is left unspread for whatever is captured next.
    if crowded_graphs().contains(&key) {
        step.spread(true)?;
        startup::note(
            "capture spread",
            Duration::ZERO,
            "a graph once refused as crowded, captured spread from its first pass",
        );
    }
    let taken = captures(step);
    let unspread = match step.spread(false) {
        Err(TtError::Unsupported { .. }) => Ok(()),
        other => other,
    };
    let taken = taken?;
    unspread.and(Ok(taken))
}

fn passes<C: Captures>(step: &mut C, key: u64) -> Result<C::Taken, TtError> {
    match take(step, Begin::Cached(key), key) {
        Ok(Some(taken)) => return Ok(taken),
        Ok(None) => {}
        Err(e) => {
            eprintln!("burn-tt: the cached residency plan was refused; planning again: {e}");
            refused("capture refused: cached plan", &e);
        }
    }
    let plain = take(step, Begin::Planning, key)?.expect("a plan pass always begins");
    if !step.has_pending_plan()? {
        return Ok(plain);
    }
    // The plain trace is released before the planned capture: its programs name addresses planned in the whole
    // arena, the planned capture's in a smaller one, and both held at once filled the program cache of a model
    // on 12 tiles. A refused planned capture is captured plainly again: the step runs a third time, as it may
    // run twice.
    drop(plain);
    match take(step, Begin::Planned(key), key) {
        Ok(Some(taken)) => return Ok(taken),
        Ok(None) => {}
        Err(e) => {
            eprintln!("burn-tt: the residency-planned capture was refused; capturing plainly: {e}");
            refused("capture refused: planned", &e);
        }
    }
    Ok(take(step, Begin::Plain, key)?.expect("a plain capture always begins"))
}

/// One capture of `step`, taken again if refused for room in a unit's program cache:
/// - its programs lay scattered there ([`TtError::ProgramsScattered`]): the refusing unit's cache cleared first,
///   so its programs pack from the base; the traces kept put theirs back when replayed. That unit alone, so that
///   the others' programs stay where those traces hold them; every unit's once [`SCATTERED_ALONE`] such captures
///   were refused too. Seen building the 1.7B's batch-32 traces: a chunk's capture beside four steps' refused a
///   13 KB list with 95 KB free in runs of at most 11 KB (runs `1795456764`, `1795474286`).
/// - its own programs fill the unit ([`TtError::ProgramsCrowded`]): with the session's spread capture on, the
///   ops between products dealt from other units than the first, which held a part of every op; kept on for the
///   graph's later passes and captures ([`crowded_graphs`]). Seen on Qwen4's traced selection past 2,051 tokens:
///   refused at 245,504 of unit 0's 245,760 bytes, it fits spread (`docs/guide/traced-execution.md`, Programs).
///   Captures that fit stay unspread: spread, Qwen4's decode step is 0.58% slower.
/// - tensors that outlive it lay in the scratch it shared with the device's other traces
///   ([`TtError::Outlived`]): the next capture keeps them out of it.
fn take<C: Captures>(
    step: &mut C,
    mut begin: Begin,
    key: u64,
) -> Result<Option<C::Taken>, TtError> {
    let (mut cleared, mut spread, mut outlived) = (0, false, 0);
    loop {
        // Typed at the capture's end, or under a later op that read the failure.
        let e = match step.take(begin) {
            Err(e) => e,
            taken => return taken,
        };
        match e.root() {
            TtError::ProgramsScattered { .. } if cleared <= SCATTERED_ALONE => {
                eprintln!("burn-tt: {e}; its program cache cleared, capturing again");
                refused("capture refused: scattered", &e);
                cleared += 1;
                if cleared > SCATTERED_ALONE || !step.clear_scattered_programs()? {
                    step.clear_programs()?;
                    cleared = SCATTERED_ALONE + 1;
                }
            }
            TtError::ProgramsCrowded { .. } if !spread => {
                spread = true;
                match step.spread(true).and_then(|()| step.clear_programs()) {
                    Err(TtError::Unsupported { .. }) => return Err(e),
                    room => room?,
                }
                eprintln!("burn-tt: {e}; capturing again with small ops spread");
                refused("capture refused: crowded, spread", &e);
                crowded_graphs().insert(key);
            }
            TtError::Outlived { .. } if outlived < OUTLIVED => {
                outlived += 1;
                refused("capture refused: outlived", &e);
                // Its plan held, and is kept under its key.
                if let Begin::Planned(key) = begin {
                    begin = Begin::Cached(key);
                }
            }
            // Refused for good: by name, with what can be done, whoever unwraps it.
            TtError::ProgramsScattered { .. } | TtError::ProgramsCrowded { .. } => {
                return Err(TtError::Op {
                    what: "a trace capture refused again for room in a unit's program cache (the \
                           op named below; capture a smaller chunk or fewer layers, or pin its \
                           products' blocks: TT_MATMUL_BLOCK=auto)"
                        .into(),
                    device: step.device(),
                    cause: Arc::new(e),
                });
            }
            _ => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    /// A step whose captures end as told, and what was asked of its cards between them.
    #[derive(Default)]
    struct Told {
        ends: VecDeque<Result<Option<u32>, TtError>>,
        pending: bool,
        /// Whether the refusing units can be told.
        told_apart: bool,
        asked: RefCell<Vec<String>>,
    }

    impl Told {
        fn ends(ends: impl IntoIterator<Item = Result<Option<u32>, TtError>>) -> Self {
            Self {
                ends: ends.into_iter().collect(),
                told_apart: true,
                ..Self::default()
            }
        }

        fn say(&self, what: impl Into<String>) {
            self.asked.borrow_mut().push(what.into());
        }

        fn asked(&self) -> Vec<String> {
            self.asked.borrow().clone()
        }
    }

    impl Captures for Told {
        type Taken = u32;
        fn device(&self) -> TtDevice {
            TtDevice::default()
        }
        fn take(&mut self, begin: Begin) -> Result<Option<u32>, TtError> {
            self.say(format!("{begin:?}"));
            self.ends.pop_front().expect("one capture more than told")
        }
        fn has_pending_plan(&self) -> Result<bool, TtError> {
            Ok(self.pending)
        }
        fn share_scratch(&self, _on: bool) -> Result<(), TtError> {
            Ok(())
        }
        fn spread(&self, on: bool) -> Result<(), TtError> {
            self.say(format!("spread {on}"));
            Ok(())
        }
        fn clear_scattered_programs(&self) -> Result<bool, TtError> {
            self.say("clear one");
            Ok(self.told_apart)
        }
        fn clear_programs(&self) -> Result<(), TtError> {
            self.say("clear all");
            Ok(())
        }
    }

    fn scattered() -> Result<Option<u32>, TtError> {
        Err(TtError::ProgramsScattered {
            detail: "scattered".into(),
        })
    }

    fn crowded() -> Result<Option<u32>, TtError> {
        Err(TtError::ProgramsCrowded {
            detail: "crowded".into(),
        })
    }

    fn outlived() -> Result<Option<u32>, TtError> {
        Err(TtError::Outlived {
            detail: "outlived".into(),
        })
    }

    #[test]
    fn a_step_is_captured_once_under_a_kept_plan_and_twice_to_make_one() {
        let mut kept = Told::ends([Ok(Some(1))]);
        assert_eq!(capture_planned(&mut kept, 1).unwrap(), 1);
        assert_eq!(kept.asked(), ["Cached(1)", "spread false"]);

        let mut planless = Told::ends([Ok(None), Ok(Some(2))]);
        assert_eq!(capture_planned(&mut planless, 2).unwrap(), 2);
        assert_eq!(planless.asked(), ["Cached(2)", "Planning", "spread false"]);

        let mut planned = Told::ends([Ok(None), Ok(Some(3)), Ok(Some(4))]);
        planned.pending = true;
        assert_eq!(capture_planned(&mut planned, 3).unwrap(), 4);
        let asked = ["Cached(3)", "Planning", "Planned(3)", "spread false"];
        assert_eq!(planned.asked(), asked);
    }

    #[test]
    fn a_plain_capture_has_one_pass_and_the_same_retries() {
        let key = 0xc0de_0002;
        let mut step = Told::ends([scattered(), crowded(), Ok(Some(1))]);
        assert_eq!(capture_plain(&mut step, key).unwrap(), 1);
        let asked = [
            "Plain",
            "clear one",
            "Plain",
            "spread true",
            "clear all",
            "Plain",
            "spread false",
        ];
        assert_eq!(step.asked(), asked);

        let mut later = Told::ends([Ok(Some(2))]);
        assert_eq!(capture_plain(&mut later, key).unwrap(), 2);
        assert_eq!(later.asked(), ["spread true", "Plain", "spread false"]);
    }

    #[test]
    fn a_refused_plan_is_planned_again_or_captured_plainly() {
        let other = || Err(TtError::Device("the plan is another graph's".into()));
        let mut step = Told::ends([other(), Ok(Some(1)), other(), Ok(Some(2))]);
        step.pending = true;
        assert_eq!(capture_planned(&mut step, 4).unwrap(), 2);
        let asked = [
            "Cached(4)",
            "Planning",
            "Planned(4)",
            "Plain",
            "spread false",
        ];
        assert_eq!(step.asked(), asked);
    }

    #[test]
    fn scattered_programs_are_cleared_a_unit_at_a_time_then_all() {
        let ends = std::iter::repeat_with(scattered).take(5);
        let mut step = Told::ends(ends);
        let e = take(&mut step, Begin::Plain, 5).unwrap_err();
        assert!(matches!(e.root(), TtError::ProgramsScattered { .. }));
        assert!(e.to_string().contains("TT_MATMUL_BLOCK=auto"), "{e}");
        let one = ["Plain", "clear one"];
        let asked = [&one[..], &one, &one, &["Plain", "clear all", "Plain"]].concat();
        assert_eq!(step.asked(), asked);

        // Where the refusing units cannot be told, every one at once and one time.
        let mut step = Told::ends([scattered(), scattered()]);
        step.told_apart = false;
        assert!(take(&mut step, Begin::Plain, 5).is_err());
        assert_eq!(step.asked(), ["Plain", "clear one", "clear all", "Plain"]);
    }

    #[test]
    fn a_crowded_graph_is_captured_spread_and_from_then_on_at_once() {
        let key = 0xc0de_0001;
        let mut step = Told::ends([crowded(), Ok(Some(1))]);
        assert_eq!(capture_planned(&mut step, key).unwrap(), 1);
        let again = "Cached(3235774465)";
        let asked = [again, "spread true", "clear all", again, "spread false"];
        assert_eq!(step.asked(), asked);

        let mut later = Told::ends([Ok(Some(2))]);
        assert_eq!(capture_planned(&mut later, key).unwrap(), 2);
        assert_eq!(later.asked(), ["spread true", again, "spread false"]);
    }

    #[test]
    fn a_plan_whose_capture_a_tensor_outlived_is_applied_as_kept() {
        let mut step = Told::ends([outlived(), Ok(Some(1))]);
        assert_eq!(take(&mut step, Begin::Planned(6), 6).unwrap(), Some(1));
        assert_eq!(step.asked(), ["Planned(6)", "Cached(6)"]);

        let mut step = Told::ends(std::iter::repeat_with(outlived).take(5));
        let e = take(&mut step, Begin::Plain, 6).unwrap_err();
        assert!(matches!(e, TtError::Outlived { .. }));
        assert_eq!(step.asked().len(), 5);
    }
}
