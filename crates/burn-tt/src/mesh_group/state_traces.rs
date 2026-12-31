//! [`GroupStateTraces`]: a group's traces at several shapes over one state.

use std::sync::Arc;

use super::trace::GroupTrace;
use super::{Begin, Members};
use crate::error::TtError;
use crate::server::OutputPayload;
use crate::trace::capture::{replacing, Step, Updates};
use crate::trace::passes::{capture_planned, graph_key, kept_plan_name, Captures};
use crate::{TtDevice, TtTensor};

/// Traces over a group's cards that share one state on each, written back in place by every replay:
/// [`crate::SharedStateTraces`] of a group. A step that exchanges between its cards is one trace of
/// them all ([`GroupTrace`]), and the state its replays read is each card's own.
pub struct GroupStateTraces<K: Ord + Copy + std::fmt::Debug> {
    on: Members,
    state: Vec<Vec<TtTensor>>,
    /// Each card's state as a set of its own, without traces.
    own: Vec<crate::SharedStateTraces<K>>,
    traces: std::collections::BTreeMap<K, GroupTrace>,
    /// [`GroupStateTraces::set_plan_name`].
    plan_name: Option<String>,
}

/// Each card's outputs, and each card's new state in the order of its state.
pub type GroupStep = (Vec<Vec<TtTensor>>, Vec<Vec<TtTensor>>);

impl<K: Ord + Copy + std::fmt::Debug> GroupStateTraces<K> {
    /// A set over `devices`, all the cards of a mesh or some, and each card's state, `state[c]` card
    /// `c`'s, each tensor resident and owning its buffer.
    pub fn new(
        devices: impl Into<Vec<TtDevice>>,
        state: impl Into<Vec<Vec<TtTensor>>>,
    ) -> Result<Self, TtError> {
        let (devices, state) = (devices.into(), state.into());
        if state.len() != devices.len() {
            return Err(TtError::Device(format!(
                "the state of {} cards for a set over {}",
                state.len(),
                devices.len()
            )));
        }
        let mut each = Vec::with_capacity(state.len());
        for (c, state) in state.iter().enumerate() {
            // The checks of a card's own set, which this one's state must pass as well.
            let own = crate::SharedStateTraces::<K>::new(state.clone())?;
            if own.device() != devices[c] {
                return Err(TtError::Device(format!(
                    "card {c}'s state on {}, not {}",
                    own.device(),
                    devices[c]
                )));
            }
            each.push(own);
        }
        Ok(Self {
            on: Members::of(&devices, "a group's traces")?,
            state,
            own: each,
            traces: Default::default(),
            plan_name: None,
        })
    }

    pub fn state(&self) -> &[Vec<TtTensor>] {
        &self.state
    }

    /// Card `c`'s state as a set of that card alone, which has none of the traces: to copy parts of it
    /// (`crate::SharedStateTraces::save_state`).
    pub fn card(&self, c: usize) -> &crate::SharedStateTraces<K> {
        &self.own[c]
    }

    /// The steps `traces`, put back from a snapshot (`crate::snapshot`) with the state they were
    /// captured over.
    pub fn with_traces(
        mut self,
        traces: impl IntoIterator<Item = (K, GroupTrace)>,
    ) -> Result<Self, TtError> {
        for (key, trace) in traces {
            if trace.on.devices != self.on.devices {
                return Err(TtError::Device(format!(
                    "the trace of {key:?} is on other devices than its state"
                )));
            }
            self.traces.insert(key, trace);
        }
        Ok(self)
    }

    /// Every step captured and its trace, in the order of their keys.
    pub fn traces(&self) -> impl Iterator<Item = (&K, &GroupTrace)> {
        self.traces.iter()
    }

    /// Keep these steps' residency plans for later processes, each card its own
    /// (`crate::SharedStateTraces::set_plan_name`).
    pub fn set_plan_name(&mut self, name: impl Into<String>) {
        self.plan_name = Some(name.into());
    }

    pub fn get(&self, key: K) -> Option<&GroupTrace> {
        self.traces.get(&key)
    }

    /// Block `index` of each card's state overwritten with that card's `values`
    /// (`crate::SharedStateTraces::write_state_block`).
    pub fn write_state_block(&self, index: usize, values: &[Vec<TtTensor>]) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.write_state_block(index, values)?;
        }
        Ok(())
    }

    /// Each card's `values` overwritten with block `index` of its state
    /// (`crate::SharedStateTraces::read_state_block`).
    pub fn read_state_block(&self, index: usize, values: &[Vec<TtTensor>]) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.read_state_block(index, values)?;
        }
        Ok(())
    }

    /// Capture the step keyed `key`: `f` reads the state and returns each card's outputs and new
    /// state. As a card's own set captures ([`crate::SharedStateTraces::capture`]): `f` runs once to
    /// plan which tensors live in L1 and again under the plan where residency is on, and a capture
    /// refused for room in a unit's program cache is taken again repacked, then spread.
    pub fn capture<I, O, S>(
        &mut self,
        key: K,
        inputs: impl IntoIterator<Item = I>,
        mut f: impl FnMut() -> (O, S),
    ) -> Result<Vec<Vec<OutputPayload>>, TtError>
    where
        I: AsRef<[TtTensor]>,
        O: Into<Vec<Vec<TtTensor>>>,
        S: Into<Vec<Vec<TtTensor>>>,
    {
        let inputs: Vec<I> = inputs.into_iter().collect();
        let inputs: Vec<&[TtTensor]> = inputs.iter().map(I::as_ref).collect();
        let inputs = &inputs[..];
        let mut f = || {
            let (outs, state) = f();
            (outs.into(), state.into())
        };
        if self.traces.contains_key(&key) {
            return Err(TtError::Device(format!(
                "a trace keyed {key:?} is already in the set"
            )));
        }
        let devices = &self.on.devices[..];
        let numerics = crate::numerics(devices[0])?;
        let tensors = || {
            let inputs = inputs.iter().copied().flatten();
            inputs.chain(self.state.iter().flatten())
        };
        let plan = graph_key("group", &key, numerics, tensors());
        if let Some(name) = &self.plan_name {
            let named = kept_plan_name(name, &key, numerics, tensors());
            self.on.run(move |g, cards| {
                g.keep_plan_as(cards, plan, &named);
                Ok(())
            })?;
        }
        let donated: Vec<TtTensor> = self.state.iter().flatten().cloned().collect();
        let mut mismatch = None;
        let mut step = OnCards {
            on: &self.on,
            inputs,
            state: &donated,
            f: || {
                let (outs, new) = f();
                let updates = updates_of(new, &self.state).unwrap_or_else(|why| {
                    // Nothing written back: the trace is dropped below.
                    mismatch = Some(why);
                    Vec::new()
                });
                (outs, updates)
            },
        };
        let taken = capture_planned(&mut step, plan);
        let (trace, first) = taken.map_err(|cause| TtError::Op {
            what: format!("the capture of {key:?} on {} cards", devices.len()),
            device: devices[0],
            cause: Arc::new(cause),
        })?;
        if let Some(why) = mismatch {
            return Err(TtError::Device(why));
        }
        self.traces.insert(key, trace);
        Ok(first)
    }
}

/// Each card's `new` state as what replaces its `state`, or why it does not.
fn updates_of(new: Vec<Vec<TtTensor>>, state: &[Vec<TtTensor>]) -> Result<Updates, String> {
    if new.len() != state.len() {
        return Err(format!(
            "the step returned the state of {} cards for {}",
            new.len(),
            state.len()
        ));
    }
    let mut updates = Vec::new();
    for (c, (new, state)) in new.into_iter().zip(state).enumerate() {
        updates.extend(replacing(new, state).map_err(|why| format!("card {c}: {why}"))?);
    }
    Ok(updates)
}

/// An inference step to capture on several cards of a mesh ([`GroupStateTraces::capture`]).
struct OnCards<'a, F> {
    on: &'a Members,
    inputs: &'a [&'a [TtTensor]],
    state: &'a [TtTensor],
    f: F,
}

impl<F: FnMut() -> (Vec<Vec<TtTensor>>, Updates)> Captures for OnCards<'_, F> {
    type Taken = super::trace::Taken;

    fn device(&self) -> TtDevice {
        self.on.devices[0]
    }
    fn take(&mut self, begin: Begin) -> Result<Option<Self::Taken>, TtError> {
        let (devices, step) = (&self.on.devices[..], Step::Inference);
        GroupTrace::capture_once(devices, self.inputs, self.state, begin, step, &mut self.f)
    }
    fn has_pending_plan(&self) -> Result<bool, TtError> {
        self.on.run(|g, cards| Ok(g.has_pending_plan(cards)))
    }
    fn share_scratch(&self, on: bool) -> Result<(), TtError> {
        self.on.run(move |g, cards| {
            g.set_scratch_sharing(cards, on);
            Ok(())
        })
    }
    fn spread(&self, on: bool) -> Result<(), TtError> {
        self.on.run(move |g, cards| {
            g.set_spread_capture(cards, on);
            Ok(())
        })
    }
    fn clear_scattered_programs(&self) -> Result<bool, TtError> {
        self.on.run(|g, cards| g.clear_scattered_programs(cards))
    }
    fn clear_programs(&self) -> Result<(), TtError> {
        self.on.run(|g, cards| g.clear_programs(cards))
    }
}
