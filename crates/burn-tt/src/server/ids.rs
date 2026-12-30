//! The callers' buffer numbers, and the engine's behind each ([`Ids`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::TtError;
use crate::server::{BufferId, Engine, RowGroup};
use crate::TtDevice;

/// Each buffer the callers have named, as the engine numbers it -- or why it
/// was never made. Kept on the server thread, one per attachment: a caller
/// names a result before it exists (asynchronous dispatch), and the
/// server, running jobs in order, makes it before any job reads it.
#[derive(Default)]
pub(crate) struct Ids {
    pub(super) map: HashMap<BufferId, Result<BufferId, Arc<TtError>>>,
    /// The first asynchronous op that failed on this attachment: reported by
    /// every wait from then on (a download, a trace's replay), whatever it
    /// reads, so a failure whose result nobody reads is not lost.
    pub(super) failed: Option<Arc<TtError>>,
    /// How many names each engine buffer has beside its first ([`Ids::named_again`]).
    more_names: HashMap<BufferId, usize>,
    /// Of a noted step (`server::note`): a buffer without a name here is one from outside the step.
    noting: bool,
}

impl Ids {
    /// `Err` with the attachment's first failure, if an op has failed.
    pub(crate) fn healthy(&self) -> Result<(), TtError> {
        match &self.failed {
            Some(why) => Err(TtError::EarlierFailure(why.clone())),
            None => Ok(()),
        }
    }

    /// The attachment's first failure, if an op has failed: what
    /// [`Ids::forget_failures_since`] puts back.
    pub(crate) fn first_failure(&self) -> Option<Arc<TtError>> {
        self.failed.clone()
    }

    /// Forget every failure recorded since `before` was read ([`Ids::first_failure`]). For a
    /// capture refused whole ([`TtError::ProgramsScattered`]): it kept nothing and its graph is
    /// taken again, so an op that failed inside it is not the attachment's failure. Kept, it
    /// failed the retry's first in-place write (the 1.7B's batch-32 step, whose argmax was
    /// refused after its layers' cache writes: run `1795537901`).
    pub(crate) fn forget_failures_since(&mut self, before: Option<Arc<TtError>>) {
        self.failed = before;
    }

    /// An op on this attachment failed: the error every buffer it was to make reports, `cause`
    /// while running `what`. The attachment's first is kept ([`Ids::healthy`]) and printed beside
    /// what the engine says about its devices.
    pub(super) fn fail(
        &mut self,
        engine: &mut dyn Engine,
        device: TtDevice,
        what: String,
        cause: TtError,
    ) -> Arc<TtError> {
        let why = Arc::new(TtError::Op {
            what,
            device,
            cause: Arc::new(cause),
        });
        if self.failed.is_none() {
            if let Some(context) = engine.failure_context() {
                eprintln!("burn-tt: the first failure ({why}), the devices: {context}");
            }
            self.failed = Some(why.clone());
        }
        why
    }

    /// The names of a step that is noted (`server::note`).
    pub(super) fn noting() -> Self {
        Ids {
            noting: true,
            ..Ids::default()
        }
    }

    /// Give the buffer that the caller names `of` the name `id` too. It is freed with its last name
    /// ([`Ids::let_go`]).
    pub(crate) fn named_again(&mut self, id: BufferId, of: BufferId) -> Result<(), TtError> {
        let engine = self.get(of)?;
        *self.more_names.entry(engine).or_default() += 1;
        self.map.insert(id, Ok(engine));
        Ok(())
    }

    /// The caller has no more use of the name `id`: the engine's buffer to free, if it was the last of one.
    pub(super) fn let_go(&mut self, id: BufferId) -> Option<BufferId> {
        // A buffer this attachment never made (a stale tensor's) is not anyone's here: nothing to free.
        let engine = self.map.remove(&id)?.ok()?;
        match self.more_names.get_mut(&engine) {
            Some(1) => self.more_names.remove(&engine).and(None),
            Some(n) => {
                *n -= 1;
                None
            }
            None => Some(engine),
        }
    }

    /// The state of a traced training step moves on in the buffers it lies in: each `(new, held)` names `held`'s
    /// buffer `new`, and a read by one of the names in `old` is refused from here on, as it would find the new
    /// values.
    pub(crate) fn renamed(
        &mut self,
        names: &[(BufferId, BufferId)],
        old: &[BufferId],
    ) -> Result<(), TtError> {
        for &(new, held) in names {
            self.named_again(new, held)?;
        }
        let gone = Arc::new(TtError::Device(
            "a tensor of a traced training step's state from before its last step, which wrote over it: read \
             the state after the step, and what is to last before it"
                .into(),
        ));
        for &id in old {
            // `held` names it still, so nothing is to be freed.
            self.let_go(id);
            self.map.insert(id, Err(gone.clone()));
        }
        Ok(())
    }

    /// A replay failed for `cause` with the state's buffers named for the step after it: what they hold is
    /// unknown, so every later wait on this attachment says so.
    pub(crate) fn state_lost(&mut self, cause: TtError) -> TtError {
        self.failed.get_or_insert_with(|| Arc::new(cause.clone()));
        cause
    }

    /// Record that the caller's `id` is the engine's buffer `engine` (`crate::mesh_group`, whose
    /// exchange makes buffers on both cards of a pair in one job).
    pub(crate) fn bind(&mut self, id: BufferId, engine: BufferId) {
        self.map.insert(id, Ok(engine));
    }

    /// The engine's number for the caller's `id`; an error if the op that was
    /// to make it failed (its message), or if this attachment never made it
    /// -- a tensor that outlived an earlier attachment of its device.
    pub(crate) fn get(&self, id: BufferId) -> Result<BufferId, TtError> {
        match self.map.get(&id) {
            Some(Ok(e)) => Ok(*e),
            Some(Err(why)) => Err(TtError::clone(why)),
            None if self.noting => Ok(crate::server::note::outside(id)),
            None => Err(TtError::StaleTensor { id }),
        }
    }
}

/// The next caller-side buffer number: process-wide and never reused, so a
/// stale tensor can never name another attachment's buffer.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Each caller-side buffer's `[rows, cols]`, known when it is named, so
/// asynchronous ops can say their results' shapes without waiting.
static DIMS: Mutex<Option<HashMap<BufferId, [usize; 2]>>> = Mutex::new(None);

pub(super) fn dims_of(id: BufferId) -> [usize; 2] {
    *DIMS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get_or_insert_with(HashMap::new)
        .get(&id)
        .unwrap_or_else(|| panic!("buffer {id} has no recorded shape"))
}

/// A new caller-side buffer number of shape `dims` ([`name`]), for `crate::mesh_group`.
pub(crate) fn name_buffer(dims: [usize; 2]) -> BufferId {
    name(dims)
}

pub(super) fn name(dims: [usize; 2]) -> BufferId {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    DIMS.lock()
        .unwrap_or_else(|p| p.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(id, dims);
    id
}

pub(super) fn forget(id: BufferId) {
    if let Some(m) = DIMS.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        m.remove(&id);
    }
}

/// `groups` with their buffers as the engine names them.
pub(crate) fn resolved(ids: &Ids, groups: &[RowGroup]) -> Result<Vec<RowGroup>, TtError> {
    let one = |&(id, at, rows): &(BufferId, usize, usize)| Ok((ids.get(id)?, at, rows));
    let of = groups.iter().map(|g| g.iter().map(one).collect());
    of.collect()
}

#[cfg(test)]
mod tests {
    /// A refused capture's failures are forgotten back to what the attachment had before it,
    /// not further: an earlier failure stays.
    #[test]
    fn a_refused_capture_s_failures_are_forgotten_and_no_earlier_one() {
        use super::*;
        let fail = |what: &str| Arc::new(TtError::Device(what.into()));
        let mut ids = Ids::default();
        let before = ids.first_failure();
        ids.failed = Some(fail("argmax refused"));
        assert!(ids.healthy().is_err());
        ids.forget_failures_since(before);
        assert!(ids.healthy().is_ok());

        ids.failed = Some(fail("an earlier op"));
        let before = ids.first_failure();
        ids.forget_failures_since(before);
        let Err(TtError::EarlierFailure(why)) = ids.healthy() else {
            panic!("the earlier failure was forgotten");
        };
        assert_eq!(why.to_string(), "an earlier op");
    }

    /// A buffer of two names is freed with the last, and a state that moves on leaves no old name to it.
    #[test]
    fn a_buffer_s_names_are_counted_and_the_state_s_old_ones_refused() {
        use super::*;
        const ENGINE: BufferId = 70;
        let mut ids = Ids::default();
        ids.bind(1, ENGINE);
        ids.named_again(2, 1).unwrap();
        // A step: what was 1 is 3.
        ids.renamed(&[(3, 2)], &[1]).unwrap();
        assert_eq!(ids.get(3).unwrap(), ENGINE);
        let said = ids.get(1).unwrap_err().to_string();
        assert!(said.contains("before its last step"), "{said}");
        assert_eq!(ids.let_go(1), None);
        ids.renamed(&[(4, 2)], &[3]).unwrap();
        assert_eq!(ids.let_go(3), None);
        // The trace goes, then the state; or the other way round.
        assert_eq!(ids.let_go(2), None);
        assert_eq!(ids.get(4).unwrap(), ENGINE);
        assert_eq!(ids.let_go(4), Some(ENGINE));
        assert_eq!(ids.let_go(4), None);
    }
}
