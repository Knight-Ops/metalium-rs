//! Opening a chip for compute and handing it back: finding the tiles, starting each one's roles, and GDDR.

use tt_device::tlb::WindowKind;
use tt_device::{Device, Transport, TransportError};
use tt_isa::noc::grid::Tensix;
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tensix::{self, Core};

use super::barrier_wait::release_rects;
use super::recovery::restart_roles_or_wedged;
use super::settings::Settings;
use super::submit::std_hash;
use super::{
    reset_tile, restart_roles, unwedge_tile, DataflowStats, DramState, HostTimes, Session,
    SessionError, Unit,
};
use crate::config::KernelConfig;
use crate::plan_context::Claim;
use crate::program_cache::ProgramCache;
use crate::runtime::{RoleImages, RunError};
use crate::tensor::{self, DramAlloc, TensorError};
use crate::trace::TraceError;

/// Every baby RISC-V held in reset: what the cleanup write leaves behind, and
/// the resting state between runs.
///
/// Assembled from `Core`'s own bits so it cannot drift from `set_core_reset`.
pub const ALL_BABIES_HELD: u32 = Core::B.soft_reset_mask()
    | Core::T0.soft_reset_mask()
    | Core::T1.soft_reset_mask()
    | Core::T2.soft_reset_mask()
    | Core::NC.soft_reset_mask();

/// Which of this chip's Tensix tiles a session computes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileChoice {
    /// This one, or an error if the chip does not have it.
    Exactly(u8, u8),
    /// The first surviving tile in translated order (lowest column, then row).
    First,
    /// The first `n` surviving tiles, row by row (`grid::Tensix::tiles`), or
    /// an error if the chip has fewer.
    Count(usize),
    /// Every surviving tile.
    All,
    /// A rectangle of the grid: the first `cols` surviving tiles of each of the first `rows` tile
    /// rows, row by row, so the session's units are a `rows x cols` grid
    /// (`crate::tile_op::distribute::grid_of`; roadmap W2's multicast products). An error if the
    /// chip has fewer, or if any of them is wedged: a hole would break the grid.
    Rect { cols: usize, rows: usize },
}

/// What must live for a tile's cores to be held however the process ends ([`Session::open`]).
type Cleanup = Box<dyn std::any::Any + Send>;

/// A session that did not open ([`Session::open_or_return`]).
pub struct OpenFailed<T: Transport> {
    pub dev: Device<T>,
    pub error: SessionError,
}

/// The tiles a [`TileChoice`] is made from.
struct AskedTiles {
    /// In the order they are tried.
    candidates: Vec<(u8, u8)>,
    /// How many to keep, at most.
    want: usize,
    /// Is a wedged one an error (a tile named exactly, a rectangle's), or skipped with a warning?
    strict: bool,
}

/// The tiles of `grid` that `choice` asks for, all of which it has.
fn asked_tiles(grid: &Tensix, choice: TileChoice) -> Result<AskedTiles, SessionError> {
    let all = || grid.tiles::<Noc0>().map(|t| (t.x(), t.y()));
    let have = grid.tile_count();
    let (candidates, want, strict): (Vec<(u8, u8)>, usize, bool) = match choice {
        TileChoice::Exactly(x, y) if !grid.contains(x, y) => {
            return Err(SessionError::NoSuchTile {
                x,
                y,
                columns: grid.columns().collect(),
            });
        }
        TileChoice::Exactly(x, y) => (vec![(x, y)], 1, true),
        TileChoice::First => {
            let mut all: Vec<_> = all().collect();
            all.sort_unstable();
            (all, 1, false)
        }
        TileChoice::Count(n) if n == 0 || n > have => {
            return Err(SessionError::TooFewTiles { asked: n, have })
        }
        TileChoice::Count(n) => (all().collect(), n, false),
        TileChoice::All => (all().collect(), usize::MAX, false),
        TileChoice::Rect { cols, rows } => {
            let mut ys: Vec<u8> = all().map(|t| t.1).collect();
            ys.dedup();
            let picked: Vec<(u8, u8)> = ys
                .iter()
                .take(rows)
                .flat_map(|&y| all().filter(move |t| t.1 == y).take(cols))
                .collect();
            if cols == 0 || rows == 0 || picked.len() != cols * rows {
                return Err(SessionError::TooFewTiles {
                    asked: cols * rows,
                    have: picked.len(),
                });
            }
            (picked, cols * rows, true)
        }
    };
    Ok(AskedTiles {
        candidates,
        want,
        strict,
    })
}

/// Try `candidates` in order until `want` of them pass `probe`, returning
/// those that passed and those that did not. `probe` says whether a tile came
/// out of reset (`Ok(false)`: wedged, skipped); its error ends the search.
pub(super) fn healthy_tiles<C: Copy, E>(
    candidates: &[C],
    want: usize,
    mut probe: impl FnMut(C) -> Result<bool, E>,
) -> Result<(Vec<C>, Vec<C>), E> {
    let (mut good, mut bad) = (Vec::new(), Vec::new());
    for &c in candidates {
        if good.len() == want {
            break;
        }
        if probe(c)? {
            good.push(c);
        } else {
            bad.push(c);
        }
    }
    Ok((good, bad))
}

/// This chip's Tensix grid, asked of the ARC.
///
/// Touches only the ARC tile, whose coordinate means the same thing whether or
/// not translation is on, so it is safe before anything else is known. On the
/// simulator, [`Tensix::FULL`]: ttsim models an unharvested chip (row 35) and no
/// telemetry.
pub fn tensix_grid<T: Transport>(dev: &mut Device<T>) -> Result<Tensix, TransportError> {
    if dev.transport().is_simulated() {
        return Ok(Tensix::FULL);
    }
    let w = dev.alloc_window(WindowKind::TwoMib)?;
    dev.tensix_grid(&w)
}

impl Session<tt_kmd::Kmd> {
    /// Open `/dev/tenstorrent/{index}` for compute, holding the card's driver
    /// lock until the session drops ([`SessionError::CardBusy`] if another
    /// session has it), with the driver's cleanup write as step 3: the first tile's on this descriptor, every further
    /// tile's on a descriptor of its own, since the driver keeps one per
    /// descriptor.
    pub fn open_card(
        index: u16,
        images: RoleImages<'static>,
        choice: TileChoice,
    ) -> Result<Self, SessionError> {
        let kmd = tt_kmd::Kmd::open(index)?;
        // Before anything is written to the card: a second session resetting
        // tiles under a running one would corrupt both. The lock lives as long
        // as `kmd`'s descriptor, which the `Device` and so the session keep.
        if !kmd.lock_card()? {
            return Err(SessionError::CardBusy { card: index });
        }
        let dev = Device::open(kmd)?;
        let mut first = true;
        Self::open(dev, images, choice, |kmd, tile| {
            if std::mem::take(&mut first) {
                kmd.set_cleanup_write(tile, tensix::SOFT_RESET_0, ALL_BABIES_HELD)?;
                return Ok(None);
            }
            let extra =
                tt_kmd::CleanupWrite::register(index, tile, tensix::SOFT_RESET_0, ALL_BABIES_HELD)?;
            Ok(Some(Box::new(extra)))
        })
    }
}

impl<T: Transport> Session<T> {
    /// Bring `dev` up for compute on the tiles `choice` names.
    ///
    /// `register_cleanup` is step 3: given the transport and a chosen tile, it
    /// arranges for [`ALL_BABIES_HELD`] to be written to the tile's
    /// `SOFT_RESET_0` however the process ends, returning whatever must be
    /// kept alive for that to stay true. It is called once per tile, only once
    /// every tile is known to exist. [`Session::open_card`] supplies the
    /// driver's.
    ///
    /// A failure drops `dev`: [`Session::open_or_return`] gives it back.
    pub fn open(
        dev: Device<T>,
        images: RoleImages<'static>,
        choice: TileChoice,
        register_cleanup: impl FnMut(&mut T, NocCoord<Noc0>) -> Result<Option<Cleanup>, TransportError>,
    ) -> Result<Self, SessionError> {
        Self::open_or_return(dev, images, choice, register_cleanup).map_err(|failed| failed.error)
    }

    /// [`Session::open`] whose failure gives the device back, its role cores held: for a caller with more on
    /// the chip than the session, which only this device reaches.
    pub fn open_or_return(
        mut dev: Device<T>,
        images: RoleImages<'static>,
        choice: TileChoice,
        register_cleanup: impl FnMut(&mut T, NocCoord<Noc0>) -> Result<Option<Cleanup>, TransportError>,
    ) -> Result<Self, Box<OpenFailed<T>>> {
        let (config, settings, grid, asked) = match Self::plan_open(&mut dev, choice) {
            Ok(planned) => planned,
            Err(error) => return Err(Box::new(OpenFailed { dev, error })),
        };
        let mut session = Self::without_units(dev, images, grid, settings);
        if let Err(error) = session.start_units(choice, &asked, register_cleanup) {
            let dev = session.into_device();
            return Err(Box::new(OpenFailed { dev, error }));
        }
        // Host state only until a mover starts (`ensure_unit` hands it the window).
        if config.reuse != tensor::Reuse::Off {
            session
                .set_operand_reuse(config.reuse)
                .expect("no mover has started, so the window is the host's alone");
        }
        Ok(session)
    }

    /// What a session on `dev` is opened with, nothing written to the chip yet.
    fn plan_open(
        dev: &mut Device<T>,
        choice: TileChoice,
    ) -> Result<(KernelConfig, Settings, Tensix, AskedTiles), SessionError> {
        let config = KernelConfig::from_env()?;
        let grid = tensix_grid(dev)?;
        let asked = asked_tiles(&grid, choice)?;
        let math = crate::sfpu::approx::MathMode::from_env().map_err(SessionError::Math)?;
        let settings = Settings::new(&config, math);
        Ok((config, settings, grid, asked))
    }

    /// Bring up the tiles of `asked`, the wedged ones skipped where that may be.
    fn start_units(
        &mut self,
        choice: TileChoice,
        asked: &AskedTiles,
        mut register_cleanup: impl FnMut(
            &mut T,
            NocCoord<Noc0>,
        ) -> Result<Option<Cleanup>, TransportError>,
    ) -> Result<(), SessionError> {
        let (_, wedged) = healthy_tiles(&asked.candidates, asked.want, |(x, y)| {
            let tile = NocCoord::new(x, y).expect("a grid tile is a NoC coordinate");
            self._cleanup
                .extend(register_cleanup(self.dev.transport(), tile)?);
            self.units.push(Unit {
                tile,
                resident: None,
                mover: None,
                steps: 0,
                lists: 0,
                programs: ProgramCache::new(tt_isa::l1::PROGRAM_CACHE),
                queued: Default::default(),
                nc: None,
                barrier_seen: 0,
                recovered: false,
            });
            match self.prepare_unit(self.units.len() - 1) {
                Ok(()) => Ok(true),
                Err(e @ RunError::Wedged { .. }) if !asked.strict => {
                    eprintln!("session: {e}; skipped");
                    self.units.pop();
                    Ok(false)
                }
                Err(e) => Err(SessionError::Reset(e)),
            }
        })?;
        let tiles: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        self.barriers.release_rects = release_rects(&self.grid, &tiles);
        let least = match choice {
            TileChoice::All => 1,
            _ => asked.want,
        };
        if self.units.len() < least {
            return Err(SessionError::TooFewHealthy {
                asked: least,
                healthy: self.units.len(),
                wedged,
            });
        }
        Ok(())
    }

    /// A session that computes on no tile yet.
    fn without_units(
        dev: Device<T>,
        images: RoleImages<'static>,
        grid: Tensix,
        settings: Settings,
    ) -> Self {
        Session {
            dataflow: DataflowStats::default(),
            dev,
            units: Vec::new(),
            grid,
            images,
            profiling: Default::default(),
            settings,
            twins: Default::default(),
            barriers: Default::default(),
            next_op: Default::default(),
            read_ahead: Default::default(),
            sharing: Default::default(),
            clears: Default::default(),
            paused: Default::default(),
            counters: Default::default(),
            plans: Default::default(),
            claim: Claim::new(),
            traces: Default::default(),
            bounds: Default::default(),
            host: HostTimes::new(),
            last_dense_dealt: None,
            probe_scratch: None,
            staging: Default::default(),
            dram: None,
            deferred: Default::default(),
            pending_frees: Default::default(),
            capture: None,
            health: Default::default(),
            _cleanup: Vec::new(),
        }
    }

    /// Put every tile back to a known state: step 4 again, then the role
    /// images loaded and left resident.
    pub fn prepare(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        for u in 0..self.units.len() {
            self.prepare_unit(u)?;
        }
        Ok(())
    }

    pub(super) fn prepare_unit(&mut self, u: usize) -> Result<(), RunError> {
        let Session {
            dev,
            units,
            images,
            health,
            profiling,
            settings,
            ..
        } = self;
        let unit = &mut units[u];
        // The reset holds RISCV B too; GDDR contents survive, the mover does
        // not, and what L1 holds is no longer the host's to vouch for.
        health.epoch += 1;
        unit.mover = None;
        unit.nc = None;
        unit.programs.clear();
        if let Some(r) = unit.resident.take() {
            r.stop(dev, images)?;
        }
        if let Err(e) = reset_tile(dev, unit.tile) {
            // Its movers may run on.
            self.abandon_staging(&e.to_string());
            return Err(e.into());
        }
        let mut r = match restart_roles_or_wedged(dev, unit.tile, images) {
            // ttsim has no backend pulse (divergence row 16), the half of the
            // recovery that takes the fed banks back: there the tile would
            // compute from them, wrongly. It stays an error.
            Err(e @ RunError::Wedged { .. }) if dev.transport().is_simulated() => return Err(e),
            Err(RunError::Wedged { .. }) => {
                let (x, y) = (unit.tile.x(), unit.tile.y());
                let fed = unwedge_tile(dev, unit.tile, images)?;
                let again = restart_roles(dev, unit.tile, images);
                eprintln!(
                    "session: tile ({x},{y}) was wedged; fed its `Src` banks (the feeding run \
                     {}): {}",
                    if fed { "finished" } else { "did not finish" },
                    if again.is_ok() {
                        "recovered"
                    } else {
                        "still wedged"
                    }
                );
                again?
            }
            other => other?,
        };
        if profiling.streams.is_some() {
            // What the stream held since the last drain belonged to the run
            // that failed; the profile goes on from an empty one.
            profiling.stamp_roles(&mut r, settings.profile_roles);
            // The buffer the profile reads (`set_profile_buffer` may have moved it).
            let (buffer, bytes) = profiling.buffer;
            dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
        }
        unit.resident = Some(r);
        Ok(())
    }

    /// Enable GDDR with fixed resident B-reader / NC-writer compute ownership.
    /// Synchronizes queued work and rejects changes during capture. Both images must support
    /// the streaming protocol; NC is started lazily on participating tiles.
    pub fn enable_dram(
        &mut self,
        b_image: &'static [u8],
        nc_image: &'static [u8],
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        use crate::channel::Channel;
        use tt_isa::dataflow::Stream;
        let mut requirements = crate::l1::Requirements::new(1);
        // The streams' counters are the channels' words; their depth is each packet's.
        let input = requirements.channel(
            "input page counters",
            &Channel::local(0, Stream::Input, 1),
            0..1,
        );
        let output = requirements.channel(
            "output page counters",
            &Channel::local(0, Stream::Output, 1),
            0..1,
        );
        let state = requirements.scratch(
            "stream cancellation, progress and waits",
            tt_isa::dataflow::TRANSFER - tt_isa::dataflow::ABORT,
            4,
            0..1,
        );
        let transfer = requirements.channel(
            "transfer page counters",
            &Channel::local(0, Stream::Transfer, 1),
            0..1,
        );
        let arena = tt_isa::l1::Region {
            name: "stream control",
            base: tt_isa::dataflow::INPUT,
            end: tt_isa::dataflow::END,
        };
        let plan = requirements
            .plan(arena)
            .map_err(|error| TensorError::Shape(error.to_string()))?;
        crate::l1::check(&requirements, &plan, arena).map_err(TensorError::Shape)?;
        if plan.addr(input) != tt_isa::dataflow::INPUT
            || plan.addr(output) != tt_isa::dataflow::OUTPUT
            || plan.addr(state) != tt_isa::dataflow::ABORT
            || plan.addr(transfer) != tt_isa::dataflow::TRANSFER
        {
            return Err(TensorError::Shape(
                "stream-control plan disagrees with firmware".into(),
            ));
        }
        if let Some(dram) = &self.dram {
            if dram.image != b_image || dram.nc_image != nc_image {
                return Err(TensorError::Shape(
                    "GDDR firmware is already configured".into(),
                ));
            }
            return Ok(());
        }
        let w4 = self.dev.alloc_window(WindowKind::FourGib)?;
        let window = self.dev.alloc_window(WindowKind::TwoMib)?;
        let dram = self.dev.dram_grid(&window)?;
        self.dram = Some(DramState {
            alloc: DramAlloc::new(&dram),
            dram,
            image: b_image,
            nc_image,
            w4,
            zero_rows: Vec::new(),
            attention_constants: Vec::new(),
            softmax_masks: Vec::new(),
            capture_zero_rows: Vec::new(),
            capture_softmax_masks: Vec::new(),
            contiguous_b: std::collections::HashMap::new(),
        });
        // Measured block choices made by earlier processes of the same build, under the same
        // firmware and knobs (`crate::cache::build`): on silicon only, where they are measured.
        if !self.is_simulated() {
            let firmware = |mut fp: crate::cache::Fingerprint| {
                for (core, bytes, at) in &self.images {
                    fp = fp.with_str(&format!("{core:?}@{at:#x}")).with(bytes);
                }
                fp.with(b_image).with(nc_image)
            };
            let fp = firmware(crate::cache::build("blocks", crate::cache::BLOCKS_VERSION));
            crate::tensor::use_block_cache(fp);
            // And what other builds timed fastest, checked before it is used.
            let lists = crate::cache::product("shortlists", crate::cache::SHORTLISTS_VERSION);
            crate::shortlist::use_file(firmware(lists));
            // The residency plans of the traces captured by name (`Session::keep_plan_as`).
            let plans = crate::plan_store::PlanStore::of(
                crate::cache::build("plans", crate::plan_store::PLANS_VERSION)
                    .with_str(&fp.hex())
                    // What a dummy card planned is never a card's.
                    .with_str(if crate::config::dummy().is_some() {
                        "dummy"
                    } else {
                        "card"
                    })
                    .with(&std_hash().to_le_bytes()),
            );
            self.set_plan_store(plans);
        }
        Ok(())
    }

    /// The device, with every unit's role cores held again.
    pub fn into_device(mut self) -> Device<T> {
        let _ = self.sync();
        for u in &mut self.units {
            if let Some(r) = u.resident.take() {
                let _ = r.stop(&mut self.dev, &self.images);
            }
        }
        self.dev
    }
}
