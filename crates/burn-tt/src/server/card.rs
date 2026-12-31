//! [`CardEngine`]: the engine of one card, and the factory that opens it.

mod engine;

use crate::config::{ProfileTo, SessionConfig};
use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::EngineInfo;
use crate::server::engine::ProfileOps;
use crate::server::{DramBuffers, Serve};
use crate::{MatmulMode, TtDevice};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::mesh::InTurns;
use tt_kernels::session::{Session, TileChoice};

// --- Silicon ------------------------------------------------------------------

/// The engine of one card: a [`Session`] on it, and the tensors kept in its GDDR.
pub struct CardEngine<S> {
    /// The card's session: owned ([`SessionBox`], [`KmdEngine`]), or one card of a two-card
    /// mesh shared by several engines served on one thread (`crate::mesh_group`).
    session: S,
    route: SrcRoute,
    fidelity: Fidelity,
    /// Per-role budget for each run; on silicon, a floor of one second applies
    /// (`tt_kernels::runtime::run`).
    budget: u64,
    /// Tensors kept in GDDR: this engine's, and its group's where the card is one of a mesh
    /// (`crate::mesh_group`).
    pub(crate) buffers: InTurns<DramBuffers>,
    /// How matmuls accumulate, fixed for the attachment.
    matmul: MatmulMode,
}

/// The silicon engine: one card's session, owned.
pub type KmdEngine = CardEngine<SessionBox<tt_kmd::Kmd>>;

/// A session a [`CardEngine`] owns.
pub struct SessionBox<T: tt_device::Transport>(pub Session<T>);

impl<T: tt_device::Transport> std::ops::Deref for SessionBox<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        &self.0
    }
}

impl<T: tt_device::Transport> std::ops::DerefMut for SessionBox<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        &mut self.0
    }
}

/// What a [`CardEngine`]'s session can do beyond its card: by default nothing (an owned
/// session); one card of a mesh reaches the mesh (`crate::mesh_group`).
pub trait SessionSlot {
    /// The two-card mesh this session is one card of, if any.
    fn mesh_group(&mut self) -> Option<&mut dyn crate::mesh_group::GroupOps> {
        None
    }
    /// Whether what the session is part of still works ([`EngineInfo::usable`]).
    fn usable(&mut self) -> Result<(), TtError> {
        Ok(())
    }
}

impl<T: tt_device::Transport> SessionSlot for SessionBox<T> {}

impl<S> CardEngine<S> {
    /// An engine on `session`, whose GDDR is enabled (`Session::enable_dram`): its products run on
    /// `route` at `fidelity`, each role within `budget`, and accumulate as `matmul` says.
    pub fn new(
        session: S,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        matmul: MatmulMode,
    ) -> Self {
        Self {
            session,
            route,
            fidelity,
            budget,
            buffers: InTurns::new(DramBuffers::default()),
            matmul,
        }
    }

    /// The engine with its element-wise arithmetic in `mode`, before it holds any tensor.
    pub fn with_elementwise_mode(mut self, mode: ElementwiseMode) -> Self {
        *self.buffers = std::mem::take(&mut *self.buffers).with_elementwise_mode(mode);
        self
    }
}

/// One card's engine ([`Topology::Single`](crate::Topology::Single)), its session opened by
/// `opener` (the kernel driver's, [`crate::opener::KmdOpener`], unless a development crate
/// supplies another).
pub(crate) fn card_engine_with_elementwise<O: crate::opener::CardOpener>(
    opener: O,
    device: TtDevice,
    tile: TileChoice,
    route: SrcRoute,
    fidelity: Fidelity,
    elementwise: ElementwiseMode,
    matmul: MatmulMode,
) -> impl FnOnce(Serve) -> Result<(), TtError> + Send + 'static {
    move |serve| {
        let mut session = opener
            .open(device.chip, tile)
            .map_err(|e| crate::error::open_error(device.chip, e))?;
        // Tensors live in GDDR. Bit-identical to the host-staged path
        // (`step18_dram_matmul`), so on by default.
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .map_err(TtError::from)?;
        let config = SessionConfig::from_env()?;
        config.apply(&mut session);
        let profile = ProfileTo::from_env();
        let profile_error = |e: &dyn std::fmt::Display| TtError::Device(format!("TT_PROFILE: {e}"));
        if let Some(ProfileTo::Timestamps(_)) = &profile {
            session.profile_start().map_err(|e| profile_error(&e))?;
        }
        let mut engine = CardEngine::new(SessionBox(session), route, fidelity, 400_000, matmul)
            .with_elementwise_mode(elementwise);
        if let Some(ProfileTo::Mode(_)) = &profile {
            engine
                .profile_mode(Some(crate::profile::options_from_env()?))
                .map_err(|e| profile_error(&e))?;
        }
        let served = std::time::Instant::now();
        serve.serve(&mut engine);
        // Where the server thread's time went queueing ops (`Session::host_times`), against the
        // whole attachment, and how many lists each tile took.
        if config.host_times {
            let total = served.elapsed();
            let h = engine.session.host_times();
            eprintln!(
                "burn-tt: host times, {} ops queued in {:.1} ms attached",
                h.ops,
                total.as_secs_f64() * 1e3
            );
            for (stage, t) in h.stages.iter().filter(|(_, t)| t.count > 0) {
                eprintln!(
                    "  {:<10} {:>9.1} ms  x{:<8} reads {:<8} writes {}",
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.read_calls,
                    t.traffic.write_calls
                );
            }
            let lists = engine.session.lists_per_tile();
            let used = lists.iter().filter(|&&l| l > 0).count();
            eprintln!(
                "  lists     {} on {used} of {} tiles; most on one tile {}",
                lists.iter().sum::<u64>(),
                lists.len(),
                lists.iter().max().copied().unwrap_or(0)
            );
            // What the process keeps of the kernels it built, every card's: a cache that is larger after a
            // longer run of the same work has a key that does not come back.
            let mut kept = tt_kernels::memo::counts();
            kept.sort_by_key(|&(_, entries)| std::cmp::Reverse(entries));
            eprintln!("  kept      {} caches", kept.len());
            for (cache, entries) in kept {
                eprintln!("    {entries:>6}  {cache}");
            }
        }
        match profile {
            Some(ProfileTo::Mode(dir)) => dir.write(device.chip, engine.profile_mode(None)),
            Some(ProfileTo::Timestamps(path)) => {
                let path = path.replace("{chip}", &device.chip.to_string());
                let written = engine
                    .session
                    .profile_stop()
                    .map_err(|e| e.to_string())
                    .and_then(|p| p.to_chrome_trace().map_err(|e| e.to_string()))
                    .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()));
                match written {
                    Ok(()) => eprintln!("burn-tt: device profile written to {path}"),
                    Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
                }
            }
            None => {}
        }
        Ok(())
    }
}
