//! The callers' side of the queue: jobs sent to a device's server thread, waited for or not.

use std::sync::mpsc::{self, Sender};

use crate::error::TtError;
use crate::server::attachments::{ensure_attached, is_attached, with_attached};
#[cfg(doc)]
use crate::server::engine::CaptureOps;
use crate::server::ids::{name, Ids};
use crate::server::note;
use crate::server::serve::{guarded, Job, Poison};
use crate::server::{BufferId, BufferName, Engine};
use crate::TtDevice;

/// Run `job` on `device`'s engine and wait for it.
///
/// # Panics
///
/// If `device` has no engine and the registry cannot attach one, or its
/// server thread has gone: Burn's ops cannot return an error, and quietly
/// computing on the host instead would make the device path unobservable.
/// [`try_run`] returns the error.
pub(crate) fn run<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> R {
    try_run(device, job).unwrap_or_else(|e| panic!("{e}"))
}

/// The answer to a job that is queued ([`ask`]).
pub(crate) struct Reply<R> {
    answer: mpsc::Receiver<Result<R, TtError>>,
    device: TtDevice,
    poison: Poison,
}

impl<R> Reply<R> {
    /// Wait for the job: what it returned, or why the server cannot answer.
    pub(crate) fn wait(self) -> Result<R, TtError> {
        let _wait = crate::startup::span(crate::startup::Stage::Wait);
        match self.answer.recv() {
            Ok(reply) => reply,
            Err(_) => Err(stopped(self.device, &self.poison)),
        }
    }
}

/// The queue to `device`'s server and the cell its panic is recorded in, if a server runs.
fn live(device: TtDevice) -> Option<(Sender<Job>, Poison)> {
    with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| (d.jobs.clone(), d.poison.clone()))
    })
}

/// [`live`], attaching the device through the registry if nothing serves it yet.
fn handle(device: TtDevice) -> Result<(Sender<Job>, Poison), TtError> {
    if let Some(h) = live(device) {
        return Ok(h);
    }
    ensure_attached(device)?;
    live(device).ok_or(TtError::NotAttached { device })
}

/// Why `device`'s server cannot answer: its job panicked, or it is gone.
fn stopped(device: TtDevice, poison: &Poison) -> TtError {
    poison.get().cloned().unwrap_or_else(|| {
        TtError::Device(format!("{device}'s server thread stopped during a job"))
    })
}

/// [`run`], returning the error: the device is not attached, or its server
/// panicked (this job's or an earlier one's).
pub(crate) fn try_run<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Result<R, TtError> {
    if note::noting() {
        return Ok(note::asked(job));
    }
    ask(device, job)?.wait()
}

/// [`try_run`] without the wait.
pub(crate) fn ask<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Result<Reply<R>, TtError> {
    let (sender, poison) = handle(device)?;
    let (tx, answer) = mpsc::channel();
    let caught = poison.clone();
    sender
        .send(Job::new(move |engine, ids| {
            // Caught here, not only by the server loop, so the caller is
            // answered with the panic after it is recorded.
            let _ = tx.send(guarded(&caught, device, || job(engine, ids)));
        }))
        .map_err(|_| stopped(device, &poison))?;
    Ok(Reply {
        answer,
        device,
        poison,
    })
}

/// Queue `job` on `device`'s server, without waiting.
fn send(device: TtDevice, job: impl FnOnce(&mut dyn Engine, &mut Ids) + Send + 'static) {
    let (sender, poison) = handle(device).unwrap_or_else(|e| panic!("{e}"));
    sender
        .send(Job::new(job))
        .unwrap_or_else(|_| panic!("{}", stopped(device, &poison)));
}

/// [`run`] only if `device` already has an engine: `None` otherwise, and the
/// registry is not asked. For cleanup that must never open a card, and that happens in a noted step too.
pub(crate) fn run_if_attached<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Option<R> {
    if !is_attached(device) {
        return None;
    }
    ask(device, job).and_then(Reply::wait).ok()
}

/// [`CaptureOps::keep_past_capture`] in the queue's order, without waiting: `on` holds for what is
/// queued after it. Nothing for a device that is not attached or has stopped, whose next op says
/// so.
pub(crate) fn keep_past_capture(device: TtDevice, on: bool) {
    if note::noting() {
        return;
    }
    if let Some((sender, _)) = live(device) {
        let _ = sender.send(Job::new(move |e, _| e.keep_past_capture(on)));
    }
}

/// Queue the free of the caller's buffer `id`, without waiting; nothing to do if the device has
/// gone.
pub(super) fn send_free(device: TtDevice, id: BufferName) {
    if note::made_here(id) {
        return;
    }
    if let Some((sender, _)) = live(device) {
        let _ = sender.send(Job::charged(crate::report::FREE, move |engine, ids| {
            if let Some(e) = ids.let_go(id) {
                engine.free(e);
            }
        }));
    }
}

/// Wait for everything queued on `device`, and report the first failure, if
/// there was one. Nothing to do, and no error, for a device that is not
/// attached.
pub(crate) fn try_sync(device: TtDevice) -> Result<(), TtError> {
    if !is_attached(device) || note::noting() {
        return Ok(());
    }
    try_run(device, |e, ids| ids.healthy().and_then(|()| e.usable()))?
}

/// [`run`], timed by `kind` (`crate::traffic::device_time`).
pub(super) fn timed_run<R: Send + 'static>(
    kind: &'static str,
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> R {
    crate::traffic::timed(kind, || run(device, job))
}

/// An op that makes a buffer, without waiting for it: the result is
/// named now, `dims` its shape as the caller computes it; the server runs
/// `op` in order, translating the buffers it reads, and records what it made
/// -- or, if `op` fails, why, which the first wait on the result reports
/// (`what` says which op). An op on a buffer that was never made fails the
/// same way, naming the first failure.
pub(super) fn submit(
    kind: &'static str,
    device: TtDevice,
    dims: [usize; 2],
    what: impl FnOnce() -> String + Send + 'static,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<(BufferId, [usize; 2]), TtError> + Send + 'static,
) -> (BufferName, [usize; 2]) {
    if note::noting() {
        let noted = note::submitted(kind, device, &[dims], what, |e, ids| op(e, ids).map(drop));
        return (noted[0], dims);
    }
    note::sent(device, kind, &[dims]);
    let id = name(dims);
    let job = move |engine: &mut dyn Engine, ids: &mut Ids| {
        let made = op(engine, ids).and_then(|(e, got)| {
            if got == dims {
                Ok(e)
            } else {
                engine.free(e);
                Err(TtError::Device(format!(
                    "made [{}, {}] where [{}, {}] was expected",
                    got[0], got[1], dims[0], dims[1]
                )))
            }
        });
        let made = made.map_err(|e| ids.fail(engine, device, what(), e));
        ids.map.insert(id, made);
    };
    crate::traffic::timed(kind, || send(device, job));
    (id, dims)
}

/// [`submit`] for an op that makes several buffers (`dims` theirs, in order): each named now; if
/// the op fails, or makes another count or shape, every one of them reports it.
pub(super) fn submit_many(
    kind: &'static str,
    device: TtDevice,
    dims: Vec<[usize; 2]>,
    what: impl FnOnce() -> String + Send + 'static,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<Vec<(BufferId, [usize; 2])>, TtError>
        + Send
        + 'static,
) -> Vec<(BufferName, [usize; 2])> {
    if note::noting() {
        let noted = note::submitted(kind, device, &dims, what, |e, ids| op(e, ids).map(drop));
        return noted.into_iter().zip(dims).collect();
    }
    note::sent(device, kind, &dims);
    let named: Vec<(BufferName, [usize; 2])> = dims.iter().map(|&d| (name(d), d)).collect();
    let makes = named.clone();
    let job = move |engine: &mut dyn Engine, ids: &mut Ids| {
        let made = op(engine, ids).and_then(|got| {
            if got.iter().map(|g| g.1).eq(makes.iter().map(|m| m.1)) {
                return Ok(got);
            }
            let shapes: Vec<[usize; 2]> = got.iter().map(|g| g.1).collect();
            for (e, _) in got {
                engine.free(e);
            }
            Err(TtError::Device(format!(
                "made {shapes:?} where {dims:?} was expected"
            )))
        });
        match made {
            Ok(got) => {
                for (&(id, _), (e, _)) in makes.iter().zip(got) {
                    ids.map.insert(id, Ok(e));
                }
            }
            Err(e) => {
                let why = ids.fail(engine, device, what(), e);
                for &(id, _) in &makes {
                    ids.map.insert(id, Err(why.clone()));
                }
            }
        }
    };
    crate::traffic::timed(kind, || send(device, job));
    named
}

#[cfg(test)]
mod tests;
