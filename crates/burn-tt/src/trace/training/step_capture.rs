//! The captures of a training step ([`StepCapture`]), as a decoder's step is captured
//! ([`crate::trace::passes`]): twice where the card plans captures for L1 residency, the second under the first's
//! plan, and again where one is refused for a reason that another can mend.
//!
//! **A capture runs the step, and a training step must run once.** A decoder's step writes the same cache row
//! however often it runs; a training step that runs twice has taken two steps. So what the step changes is copied
//! on the card before its first capture ([`Before`]), and a capture after one that may have written the state puts
//! the copies back first. So does a step that is refused for good: the state is then what it was.
//!
//! The copies live until the step is captured. Where they would take more than a part of the free GDDR
//! ([`ROOM`]), there are none: the step is captured once, and not again.

use std::sync::Arc;

use burn_backend::TensorMetadata;
use tt_kernels::mesh::Begin;

use crate::error::TtError;
use crate::server::note::{self, Noted};
use crate::server::{self, BufferName, EngineTrace};
use crate::tensor::{Buffer, TtTensor};
use crate::trace::capture::forgetting_failures;
use crate::trace::passes::{capture_planned, Captures};
use crate::trace::{gddr_free_bytes, may_build, Capturing};
use crate::TtDevice;

/// The state's copies may take one part in this many of the free GDDR: the step's intermediates need the rest.
const ROOM: u64 = 4;

/// What a step changes of its state, as it was before the step.
pub(super) struct Before {
    device: TtDevice,
    /// Each copy, and the capture's name for the buffer it is of.
    copies: Vec<(TtTensor, Arc<Buffer>)>,
}

impl Before {
    /// Copies of the tensors `changed` of `state`, which holds its padding at zero from here on. `None` where there is
    /// no room for them, or the card makes no tensor stored as one of them is.
    ///
    /// A capture's write-backs leave the padding of a tensor undefined for good, unless an op took it to be zero: the
    /// ops of the next capture would repair it where the first one's did not, and no plan would be theirs. So it is
    /// zero before the first: the copies, made with theirs zero, keep it so, and are put back at once.
    pub(super) fn of(
        state: &[TtTensor],
        changed: &[(usize, Arc<Buffer>)],
    ) -> Result<Option<Self>, TtError> {
        let Some(device) = changed.first().map(|(_, b)| b.device) else {
            return Ok(None);
        };
        let tiles = |b: &Buffer| (b.rows.div_ceil(32) * b.cols.div_ceil(32)) as u64;
        // As if every tile were F32's: no format of a state takes more.
        let bytes = changed.iter().map(|(_, b)| 4096 * tiles(b)).sum::<u64>();
        if bytes > gddr_free_bytes(device)?.1 / ROOM {
            return Ok(None);
        }
        let copy = |(i, held): &(usize, Arc<Buffer>)| {
            let t = state.get(*i)?;
            let copy = crate::ops::native_zeros(t.shape(), &device, t.dtype())?;
            let of = &copy.on_card()?.buffer;
            let alike = [of.rows, of.cols] == [held.rows, held.cols]
                && copy.storage_format() == t.storage_format();
            alike.then(|| (copy, held.clone()))
        };
        let copies = changed.iter().map(copy).collect::<Option<Vec<_>>>();
        let Some(before) = copies.map(|copies| Before { device, copies }) else {
            return Ok(None);
        };
        let pairs: Vec<_> = before.pairs().map(|(copy, held)| (held, copy)).collect();
        let (held, copies) = pairs.iter().copied().unzip();
        let made = forgetting_failures(&[device], || {
            server::keep_zero_padding(device, copies)?;
            server::copy_all_into(device, pairs)?;
            before.put_back()?;
            server::keep_zero_padding(device, held)
        });
        match made {
            Ok(()) => Ok(Some(before)),
            Err(e) if matches!(e.root(), TtError::OutOfMemory { .. }) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn pairs(&self) -> impl Iterator<Item = (BufferName, BufferName)> + '_ {
        let pair =
            |(copy, held): &(TtTensor, Arc<Buffer>)| Some((copy.on_card()?.buffer.id, held.id));
        self.copies.iter().filter_map(pair)
    }

    fn put_back(&self) -> Result<(), TtError> {
        server::copy_all_into(self.device, self.pairs().collect())
    }
}

/// A training step to capture, held to its note in each capture.
pub(super) struct StepCapture<'a, F> {
    pub(super) device: TtDevice,
    /// A step is captured under one contract (ADR 0006): it may not switch to another.
    pub(super) numerics: crate::Numerics,
    pub(super) noted: &'a Arc<Noted>,
    /// The note's ([`note::note`]).
    pub(super) apart: &'a Arc<[bool]>,
    pub(super) slots: &'a [Option<usize>],
    /// The tensor that holds the slots.
    pub(super) numbers: Option<BufferName>,
    /// The state's tensors that the step changes, by index, each with the capture's own name for its buffer.
    pub(super) changed: &'a [(usize, Arc<Buffer>)],
    pub(super) before: Option<Before>,
    /// Whether a capture may have written the state since `before` was made or put back.
    pub(super) written: bool,
    /// The step on a copy of the state as the host has it: the loss, and the tensors of the state after it.
    pub(super) run: F,
}

/// A capture's trace, and the loss its run left.
type Taken = (EngineTrace, TtTensor);

impl<F: FnMut() -> (TtTensor, Vec<TtTensor>)> StepCapture<'_, F> {
    /// The state as it was before the step, if a capture may have written it.
    pub(super) fn put_back(&mut self) -> Result<(), TtError> {
        if let (true, Some(before)) = (self.written, &self.before) {
            before.put_back()?;
            self.written = false;
        }
        Ok(())
    }

    /// The step captured, its graph's name `key`. Refused, the state is as it was before the step, unless there
    /// were no copies to put back ([`StepCapture::ran`]).
    pub(super) fn captured(&mut self, key: u64) -> Result<Taken, TtError> {
        let once = |step: &mut Self| {
            let taken = step.take(Begin::Plain)?;
            Ok(taken.expect("a plain capture always begins"))
        };
        if self.before.is_none() {
            return once(self);
        }
        let taken = capture_planned(self, key);
        let Err(e) = &taken else { return taken };
        self.put_back()?;
        match e.root() {
            // Without the copies there may be room.
            TtError::OutOfMemory { .. } | TtError::NoTraceRoom { .. } => {
                self.before = None;
                once(self)
            }
            _ => taken,
        }
    }

    /// Whether the state is that after the step.
    pub(super) fn ran(&self) -> bool {
        self.written
    }

    fn capture(&mut self, begin: Begin) -> Result<Option<Taken>, TtError> {
        let device = self.device;
        let _span = crate::startup::span(crate::startup::Stage::Capture);
        let opened = server::run(device, move |e, _| match begin {
            Begin::Plain => e.begin_trace().map(|()| true),
            Begin::Planning => e.begin_trace_planning().map(|()| true),
            Begin::Planned(key) => e.begin_trace_planned(key),
            Begin::Cached(key) => e.begin_trace_cached(key),
        })?;
        if !opened {
            return Ok(None);
        }
        let mut guard = Capturing::new(device, true);
        let contract = crate::numerics::Capture::open(device, self.numerics);
        let (noted, apart) = (self.noted.clone(), self.apart.clone());
        let open = note::follow(device, noted, apart, self.slots.to_vec(), self.numbers)?;
        let (loss, after) = (self.run)();
        open.followed()?;
        let copies = self.changed.iter().filter_map(|(i, held)| {
            let new = after[*i].on_card()?;
            Some((new.buffer.id, held.id))
        });
        self.written = true;
        server::copy_all_into(device, copies.collect())?;
        // Inside the capture, as the rest of what it made: the trace has their GDDR, for its replays.
        drop(after);
        note::settle();
        drop(contract);
        if crate::probe::refuses_this_capture() {
            return Err(TtError::ProgramsScattered {
                detail: "refused by a probe".into(),
            });
        }
        guard.open = false;
        let trace = server::run(device, |e, _| e.end_trace())?;
        Ok(Some((trace, loss)))
    }
}

impl<F: FnMut() -> (TtTensor, Vec<TtTensor>)> Captures for StepCapture<'_, F> {
    type Taken = Taken;

    fn device(&self) -> TtDevice {
        self.device
    }
    /// Never: the eager steps before a capture, and after a refused replay, run beside the trace.
    fn share_scratch(&self, _on: bool) -> Result<(), TtError> {
        Ok(())
    }
    fn take(&mut self, begin: Begin) -> Result<Option<Taken>, TtError> {
        may_build()?;
        self.put_back()?;
        forgetting_failures(&[self.device], || self.capture(begin))
    }
}
