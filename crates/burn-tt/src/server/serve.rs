//! The server thread's side: a device's queue of jobs, run on its engine ([`Serve`]).

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};

use crate::error::TtError;
use crate::server::ids::Ids;
use crate::server::Engine;
#[cfg(doc)]
use crate::server::{attach, AttachGuard};
use crate::{MatmulMode, TtDevice};
use tt_kernels::matrix_eltwise::ElementwiseMode;

/// What a job runs, on the server thread.
type Run = dyn FnOnce(&mut dyn Engine, &mut Ids) + Send;

/// A job on a device's queue: what to run, and what it is charged to.
pub(super) struct Job {
    /// The op that queued it: its time on the server thread (`report::server_report`) and the ops
    /// it queues on the card are charged to this name.
    op: &'static str,
    /// The model code's section ([`crate::profile::section`]), for a capture's records.
    section: &'static str,
    run: Box<Run>,
}

impl Job {
    /// `run`, counted against the innermost op on this thread (`OpStat::jobs`) and charged to it.
    pub(super) fn new(run: impl FnOnce(&mut dyn Engine, &mut Ids) + Send + 'static) -> Self {
        Self::charged(crate::report::queued(), run)
    }

    /// `run`, charged to `op` and counted against none.
    pub(super) fn charged(
        op: &'static str,
        run: impl FnOnce(&mut dyn Engine, &mut Ids) + Send + 'static,
    ) -> Self {
        Self {
            op,
            section: crate::profile::current_section(),
            run: Box::new(run),
        }
    }

    fn run(self, engine: &mut dyn Engine, ids: &mut Ids) {
        engine.set_op_label(self.op);
        engine.set_op_section(self.section);
        let started = crate::report::reporting().then(std::time::Instant::now);
        (self.run)(engine, ids);
        if let Some(started) = started {
            crate::report::served(self.op, started.elapsed());
        }
    }
}

/// Handed to an [`attach`] factory: call [`Serve::serve`] with the engine once
/// it exists, and it runs the device's jobs until the device is detached.
pub struct Serve {
    pub(super) ready: Sender<Result<(ElementwiseMode, MatmulMode, bool), TtError>>,
    pub(super) jobs: Receiver<Job>,
    pub(super) device: TtDevice,
    pub(super) poison: Poison,
}

/// Why a server thread stopped running jobs: the panic of the job that
/// killed it. Shared with the callers, who report it instead of "the thread
/// has stopped".
pub(super) type Poison = Arc<OnceLock<TtError>>;

/// Run `f`, turning a panic into [`TtError::ServerPanicked`] and recording it
/// in `poison`: the engine's state after a panic is not to be trusted, so no
/// later job runs on it.
pub(super) fn guarded<R>(
    poison: &Poison,
    device: TtDevice,
    f: impl FnOnce() -> R,
) -> Result<R, TtError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(std::string::ToString::to_string)
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic with no message".into());
        let e = TtError::ServerPanicked { device, message };
        let _ = poison.set(e.clone());
        poison.get().cloned().unwrap_or(e)
    })
}

impl Serve {
    /// Serve jobs on `engine` until the [`AttachGuard`] is dropped.
    ///
    /// A job that panics ends the engine's service, not the thread's: the
    /// queue is drained without running anything, so callers waiting on a
    /// reply get the panic's message ([`TtError::ServerPanicked`]) rather
    /// than a closed channel.
    pub fn serve(self, engine: &mut dyn Engine) {
        self.serve_in_turns(engine, |_| ());
    }

    /// The device whose jobs these are.
    pub(crate) fn device(&self) -> TtDevice {
        self.device
    }

    /// [`Serve::serve`], `engine` reached only while what `turn` returned is held, one for each job:
    /// how a card whose session another thread also reaches ([`crate::mesh_group`]) keeps it out.
    pub(crate) fn serve_in_turns<G>(
        self,
        engine: &mut dyn Engine,
        mut turn: impl FnMut(&mut dyn Engine) -> G,
    ) {
        // The engine is asked in a turn too: another card's job may already run.
        let computes = {
            let _turn = turn(engine);
            (
                engine.elementwise_mode(),
                engine.matmul_mode(),
                engine.supports_exact_matmul(),
            )
        };
        let _ = self.ready.send(Ok(computes));
        let mut ids = Ids::default();
        while let Ok(job) = self.jobs.recv() {
            if self.poison.get().is_some() {
                continue;
            }
            let _turn = turn(engine);
            let _ = guarded(&self.poison, self.device, || job.run(engine, &mut ids));
        }
    }

    /// Serve several devices on this one thread, each `Serve` on its own engine, until every
    /// one is detached: how one hardware owner that cannot leave its thread -- the simulator, a
    /// process-wide singleton presenting several chips -- serves a [`TtDevice`] a chip, so a
    /// gate can hold two Burn devices at once (data-parallel collectives, `step293`).
    ///
    /// Each device's jobs run in the order they were sent; different devices' jobs interleave
    /// in the order they arrive. A job that panics ends its own device's service, as in
    /// [`Serve::serve`], not the others'.
    pub fn serve_together<'a>(served: Vec<(Serve, &'a mut (dyn Engine + 'a))>) {
        let (tx, rx) = mpsc::channel::<(usize, Job)>();
        let mut forwarders = Vec::with_capacity(served.len());
        let mut engines = Vec::with_capacity(served.len());
        for (i, (serve, engine)) in served.into_iter().enumerate() {
            let _ = serve.ready.send(Ok((
                engine.elementwise_mode(),
                engine.matmul_mode(),
                engine.supports_exact_matmul(),
            )));
            let (jobs, tx) = (serve.jobs, tx.clone());
            forwarders.push(std::thread::spawn(move || {
                while let Ok(job) = jobs.recv() {
                    if tx.send((i, job)).is_err() {
                        break;
                    }
                }
            }));
            engines.push((engine, Ids::default(), serve.poison, serve.device));
        }
        drop(tx);
        while let Ok((i, job)) = rx.recv() {
            let (engine, ids, poison, device) = &mut engines[i];
            if poison.get().is_some() {
                continue;
            }
            let _ = guarded(poison, *device, || {
                engine.claim_thread();
                job.run(&mut **engine, ids);
            });
        }
        for f in forwarders {
            let _ = f.join();
        }
    }
}
