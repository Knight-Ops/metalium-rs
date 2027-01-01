//! A `burn_tt::TtDevice` attached to whatever the suite runs against: ttsim by
//! default, the card `TT_SILICON_DEVICE` names with `--features silicon`.
//!
//! The simulator engine lives here rather than in `burn-tt` so the backend never
//! depends on the simulator (`check-no-sim-in-ship`). Like every gate, a Burn
//! gate runs in a fork: the simulator is a once-per-process singleton, and on
//! silicon the child's closing file descriptor fires the driver's cleanup write.

use std::collections::HashMap;

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
#[cfg(not(feature = "silicon"))]
use burn_tt::attach;
use burn_tt::{Fidelity, SrcRoute, TtBackend, TtDevice, TtTensor};

/// Core models may stage creation data and layouts, but all arithmetic stays resident.
pub fn assert_native_model(report: &burn_tt::Report) {
    assert!(
        report.0.iter().any(|s| s.on_device > 0),
        "model did not execute on the device"
    );
    for op in &report.0 {
        assert!(op.hand_written, "unsupported method was called: {}", op.op);
        assert_eq!(op.staged, 0, "{} staged model computation", op.op);
        assert!(
            op.on_host == 0
                || matches!(
                    op.op,
                    "float_from_data"
                        | "float_zeros"
                        | "float_ones"
                        | "float_random"
                        | "int_from_data"
                        | "int_random"
                        | "bool_from_data"
                        | "bool_zeros"
                        | "bool_ones"
                        | "float_reshape"
                        | "int_reshape"
                        | "bool_reshape"
                ),
            "{} computed a model result on the host",
            op.op
        );
        assert!(
            op.downloads == 0 || op.op.ends_with("_into_data") || op.op == "tr_execute",
            "{} downloaded a model operand",
            op.op
        );
    }
}

/// How the device multiplies.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub elementwise: burn_tt::ElementwiseMode,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Simulated cycles per role per run (`tt_kernels::runtime::run`).
    pub budget: u64,
    /// The Tensix tiles the device computes on; `None` is the gate tile
    /// (`harness::tensix_tile`), or on silicon what `TT_TILES` says.
    pub tiles: Option<burn_tt::TileChoice>,
    /// Matmuls accumulate in exact F32 (`burn_tt::MatmulMode::Exact`) instead of on the FPU.
    /// The default follows `TT_EXACT_MATMUL=1`, which is how `cargo xtask conformance --exact`
    /// selects its profile.
    pub exact_matmul: bool,
    /// Matmuls run as integer slices with shared exponents on the FPU at `Fidelity::Lo`
    /// (`burn_tt::MatmulMode::Accurate`). The default follows `TT_ACCURATE_MATMUL=1`
    /// (`cargo xtask conformance --accurate`). Setting both this and `exact_matmul` is refused.
    pub accurate_matmul: bool,
    /// The numeric contract the device is attached under; `None` is `burn_tt::TtConfig`'s default,
    /// which `TT_NUMERICS` sets. Silicon only: a simulator's attachment is under the reference
    /// contract, and one that asks for another is refused.
    pub numerics: Option<burn_tt::Numerics>,
}

impl Default for Config {
    /// What a training backend runs: TF32 operands, all four fidelity phases.
    fn default() -> Self {
        Config {
            elementwise: burn_tt::ElementwiseMode::Sfpu,
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            budget: 4_000_000,
            tiles: None,
            exact_matmul: std::env::var("TT_EXACT_MATMUL").as_deref() == Ok("1"),
            accurate_matmul: std::env::var("TT_ACCURATE_MATMUL").as_deref() == Ok("1"),
            numerics: None,
        }
    }
}

impl Config {
    pub(crate) fn matmul_mode(&self) -> burn_tt::MatmulMode {
        assert!(
            !(self.exact_matmul && self.accurate_matmul),
            "exact_matmul and accurate_matmul are both set: choose one matmul mode"
        );
        if self.exact_matmul {
            burn_tt::MatmulMode::Exact
        } else if self.accurate_matmul {
            burn_tt::MatmulMode::Accurate
        } else {
            burn_tt::MatmulMode::Fast
        }
    }
}

/// Refuse, before any card opens, a test of `cards` cards under a single-card lock
/// (`tt-lock.sh 0|1` exports `TT_LOCK_CARD`): on a shared host the other card may be running
/// another job. `cargo xtask silicon` refuses such a test by name first; this catches one its names
/// miss as a refusal, not a failure part way (tt-kmd's own check, `dev-lock`, refuses the open).
/// Nothing on the simulator.
#[track_caller]
pub fn need_cards(cards: usize) {
    let lock = std::env::var("TT_LOCK_CARD").ok();
    if let Some(refusal) = cards_refusal(cfg!(feature = "silicon"), cards, lock.as_deref()) {
        panic!("{refusal}");
    }
}

/// [`need_cards`]' decision: on silicon, more than one card under a lock of `0` or `1`.
fn cards_refusal(silicon: bool, cards: usize, lock: Option<&str>) -> Option<String> {
    match lock {
        Some(lock @ ("0" | "1")) if silicon && cards > 1 => Some(format!(
            "this test opens {cards} cards, but TT_LOCK_CARD={lock} holds card {lock} only: run it \
             under `tt-lock.sh all` (and name it in xtask's TWO_CARD_WORDS or TWO_CARD_BINARIES)"
        )),
        _ => None,
    }
}

/// The cards a silicon test of several opens, by number, comma-separated (`2,3`); the first of them
/// where it takes fewer. Unset: the cards from 0 on.
pub const CARDS_ENV: &str = "TT_SILICON_CARDS";

/// The cards a test of `count` opens: on the simulator its first chips; on silicon the one card
/// `cargo xtask silicon --device` names, or [`CARDS_ENV`]'s for a test of several.
#[track_caller]
fn test_cards(count: usize) -> Vec<u16> {
    #[cfg(feature = "silicon")]
    if count == 1 {
        return vec![crate::backend::device_index()];
    }
    let named = std::env::var(CARDS_ENV).ok();
    let named = named.as_deref().filter(|_| cfg!(feature = "silicon"));
    cards_of(count, named).unwrap_or_else(|why| panic!("{why}"))
}

/// [`test_cards`]' decision for several cards.
fn cards_of(count: usize, named: Option<&str>) -> Result<Vec<u16>, String> {
    let Some(named) = named else {
        return Ok((0..count as u16).collect());
    };
    let refuse = |why: &str| format!("{CARDS_ENV}={named}: {why}");
    let cards = named.split(',').map(|c| c.trim().parse::<u16>());
    let mut cards = cards
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| refuse("not card numbers with commas between"))?;
    if (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
        return Err(refuse("a card named twice"));
    }
    if cards.len() < count {
        return Err(refuse(&format!("this test opens {count} cards")));
    }
    cards.truncate(count);
    Ok(cards)
}

/// Run `f` in a fork with a device attached, as `f`'s argument.
///
/// Panics in `f` fail the calling test, with the child's message above.
#[track_caller]
pub fn with_device(config: Config, f: impl FnOnce(TtDevice)) {
    with_device_after(|| (), config, f);
}

/// [`with_device`] with the on-disk caches off (`TT_CACHE=0`): for a gate that counts captures or
/// reads the plans they make. Under a plan kept by an earlier process on the card a trace is
/// captured once, with no plan pass.
#[track_caller]
pub fn with_device_uncached(config: Config, f: impl FnOnce(TtDevice)) {
    // In the forked child, before its session reads the caches: the test's process keeps its own.
    with_device_after(|| std::env::set_var("TT_CACHE", "0"), config, f);
}

/// [`with_device`], `before` run in the fork before the device is attached.
#[track_caller]
fn with_device_after(before: impl FnOnce(), config: Config, f: impl FnOnce(TtDevice)) {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        before();
        let device = device();
        let _guard = attach_engine(device, config)
            .unwrap_or_else(|e| panic!("could not attach {device}: {e}"));
        f(device);
    }) {
        panic!("{e}");
    }
}

/// [`with_device`], but the device computes across `chips` chips joined by
/// Ethernet (`burn_tt::MeshEngine`): on the simulator the `bh_x2` or `bh_x4`
/// build, on silicon the cards [`CARDS_ENV`] names.
#[track_caller]
pub fn with_mesh_device(config: Config, chips: usize, f: impl FnOnce(TtDevice)) {
    assert_eq!(
        config.elementwise,
        burn_tt::ElementwiseMode::Sfpu,
        "matrix mode is unsupported on mesh engines"
    );
    assert!(
        !config.exact_matmul && !config.accurate_matmul,
        "exact and accurate matmul modes are unsupported on mesh engines"
    );
    need_cards(chips);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let device = TtDevice::new(0);
        let _guard = attach_mesh(device, config, chips)
            .unwrap_or_else(|e| panic!("could not attach a {chips}-chip {device}: {e}"));
        f(device);
    }) {
        panic!("{e}");
    }
}

/// [`with_device`] for `chips` Burn devices at once, one a chip, as
/// data-parallel training holds them: on the simulator the `bh_x2` or `bh_x4` build, every chip
/// served by the simulator's one thread (`burn_tt::attach_together`); on silicon the cards
/// [`CARDS_ENV`] names (the runner's one for one), each attached as [`with_device`] attaches one.
#[track_caller]
pub fn with_devices(config: Config, chips: usize, f: impl FnOnce(&[TtDevice])) {
    need_cards(chips);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let devices: Vec<TtDevice> = test_cards(chips).into_iter().map(TtDevice::new).collect();
        let _guards = attach_devices(&devices, config)
            .unwrap_or_else(|e| panic!("could not attach {chips} devices: {e}"));
        f(&devices);
    }) {
        panic!("{e}");
    }
}

/// Two Burn devices as the two cards of a mesh pair ([`with_mesh_group`]).
#[track_caller]
pub fn with_mesh_pair(config: Config, f: impl FnOnce([TtDevice; 2])) {
    with_mesh_group(config, 2, |d| f([d[0], d[1]]));
}

/// `cards` Burn devices, two or four, as the cards of one mesh (`burn_tt::mesh_group`): joined by
/// their Ethernet, so `burn_tt::mesh_group::Ethernet` and `GroupTrace` work between them. On the
/// simulator the `bh_x2` or `bh_x4` build (its links two a pair), each chip on the gate tile, of
/// four on two tiles (or `config.tiles`); on silicon the cards [`CARDS_ENV`] names,
/// their links discovered.
#[track_caller]
pub fn with_mesh_group(config: Config, cards: usize, f: impl FnOnce(&[TtDevice])) {
    need_cards(cards);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let devices: Vec<TtDevice> = test_cards(cards).into_iter().map(TtDevice::new).collect();
        let _guards = attach_mesh_group(&devices, config)
            .unwrap_or_else(|e| panic!("could not attach a mesh of {cards}: {e}"));
        f(&devices);
    }) {
        panic!("{e}");
    }
}

fn group_config(config: Config) -> burn_tt::mesh_group::GroupConfig {
    burn_tt::mesh_group::GroupConfig {
        route: config.route,
        fidelity: config.fidelity,
        budget: config.budget,
        matmul: config.matmul_mode(),
        elementwise: config.elementwise,
    }
}

#[cfg(not(feature = "silicon"))]
fn attach_mesh_group(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    use burn_tt::TtError;
    use tt_device::Device;
    use tt_kernels::mesh::{Mesh, RingTopology};
    let (lib, table): (_, &[_]) = match devices.len() {
        2 => (tt_ttsim::x2_lib_path(), &crate::topology::BH_X2_CABLES),
        4 => (tt_ttsim::x4_lib_path(), &crate::topology::BH_X4_CABLES),
        n => return Err(TtError::Device(format!("no {n}-chip simulator build"))),
    };
    let numbers: Vec<u16> = devices.iter().map(|d| d.chip).collect();
    burn_tt::attach_together(devices, move |serves| {
        let err = |e: &dyn std::fmt::Display| TtError::Device(e.to_string());
        let mut sim = tt_ttsim::Simulator::open_path(lib).map_err(|e| err(&e))?;
        let t = crate::harness::tensix_tile();
        let tiles = config.tiles.unwrap_or_else(|| match numbers.len() {
            2 => tt_kernels::session::TileChoice::Exactly(t.x(), t.y()),
            // A card between two others needs a tile a neighbour.
            _ => tt_kernels::session::TileChoice::Count(2),
        });
        let mut sessions = Vec::with_capacity(numbers.len());
        for transport in sim.transports() {
            let dev = Device::open(transport).map_err(|e| err(&e))?;
            let mut s = tt_kernels::session::Session::open(
                dev,
                tt_firmware_images::ROLES,
                tiles,
                |_, _| Ok(None),
            )
            .map_err(|e| err(&e))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| err(&e))?;
            sessions.push(s);
        }
        let topology = RingTopology::new(&numbers, &crate::topology::links(table));
        let topology = topology.map_err(|e| err(&e))?;
        let mesh = Mesh::new_ring(sessions, &topology, tt_firmware_images::ETH_E1);
        let mesh = mesh.map_err(|e| err(&e))?;
        burn_tt::mesh_group::serve(serves, mesh, group_config(config))
    })
}

#[cfg(feature = "silicon")]
fn attach_mesh_group(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    let (x, y) = crate::backend::GATE_TILE;
    let tiles = config
        .tiles
        .unwrap_or(tt_kernels::session::TileChoice::Exactly(x, y));
    burn_tt::mesh_group::attach_kmd(devices, tiles, group_config(config))
}

#[cfg(not(feature = "silicon"))]
fn attach_devices(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    let lib = match devices.len() {
        1 => None,
        2 => Some(tt_ttsim::x2_lib_path()),
        3 | 4 => Some(tt_ttsim::x4_lib_path()),
        n => {
            return Err(burn_tt::TtError::Device(format!(
                "no simulator build with {n} chips"
            )))
        }
    };
    burn_tt::attach_together(devices, sim_chips_factory(config, lib))
}

#[cfg(feature = "silicon")]
fn attach_devices(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    devices.iter().map(|&d| attach_engine(d, config)).collect()
}

#[cfg(not(feature = "silicon"))]
fn attach_mesh(
    device: TtDevice,
    config: Config,
    chips: usize,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    use burn_tt::{MeshEngine, TtError};
    use tt_device::Device;
    use tt_kernels::shard::{Chip, Fabric};
    let (lib, table): (_, &[_]) = match chips {
        2 => (tt_ttsim::x2_lib_path(), &crate::topology::BH_X2),
        4 => (tt_ttsim::x4_lib_path(), &crate::topology::BH_X4),
        n => return Err(TtError::Device(format!("no {n}-chip simulator build"))),
    };
    attach(device, move |serve| {
        let err = |e: &dyn std::fmt::Display| TtError::Device(e.to_string());
        let mut sim = tt_ttsim::Simulator::open_path(lib).map_err(|e| err(&e))?;
        let (compute, relay) = (crate::harness::tensix_tile(), crate::harness::relay_tile());
        let mut list = Vec::new();
        for t in sim.transports() {
            let dev = Device::open(t).map_err(|e| err(&e))?;
            list.push(Chip::new(dev, compute, relay).map_err(|e| err(&e))?);
        }
        let links = crate::topology::links(table);
        let fabric = Fabric::new(
            list,
            &links,
            tt_firmware_images::ROLES,
            tt_firmware_images::ETH_E1,
        )
        .map_err(|e| err(&e))?;
        let mut engine = MeshEngine::new(fabric, config.route, config.fidelity, config.budget)?;
        serve.serve(&mut engine);
        Ok(())
    })
}

#[cfg(feature = "silicon")]
fn attach_mesh(
    device: TtDevice,
    config: Config,
    chips: usize,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    burn_tt::attach_with(
        device,
        burn_tt::TtConfig::default()
            .topology(burn_tt::Topology::Cards {
                cards: test_cards(chips),
                compute: crate::backend::GATE_TILE,
                relay: crate::backend::RELAY_TILE,
            })
            .route(config.route)
            .fidelity(config.fidelity),
    )
}

#[cfg(not(feature = "silicon"))]
fn device() -> TtDevice {
    TtDevice::new(0)
}

#[cfg(feature = "silicon")]
fn device() -> TtDevice {
    TtDevice::new(crate::backend::device_index())
}

#[cfg(not(feature = "silicon"))]
fn attach_engine(
    device: TtDevice,
    config: Config,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    assert!(
        config.numerics.unwrap_or_default() == burn_tt::Numerics::Reference,
        "a simulator is attached under the reference contract: use burn_tt::with_numerics"
    );
    attach(device, sim_factory(config))
}

/// Make the simulator what `burn_tt` opens for a device nobody attached
/// (`burn_tt::set_default_engine`), so a gate can use `TtDevice::default()`
/// with no `attach`, as a user's code does. Call it inside the
/// `tt_ttsim::fork_scope` child that runs the gate: the simulator is a
/// once-per-process singleton, and a parent that attached it could not fork.
#[cfg(not(feature = "silicon"))]
pub fn register_simulator(config: Config) {
    burn_tt::set_default_engine(move |_device, _burn_config| Ok(Box::new(sim_factory(config))));
}

/// The simulator engine: the [`burn_tt::CardEngine`] silicon has, over the simulator's
/// transport, served by [`burn_tt::attach`] or the registry.
#[cfg(not(feature = "silicon"))]
fn sim_factory(
    config: Config,
) -> impl FnOnce(burn_tt::Serve) -> Result<(), burn_tt::TtError> + Send + 'static {
    let chips = sim_chips_factory(config, None);
    move |serve| chips(vec![serve])
}

/// [`sim_factory`] for one `Serve` a chip, lowest chip first, all served by the simulator's one
/// thread ([`burn_tt::Serve::serve_together`]): `lib` is a multi-chip build
/// (`tt_ttsim::x2_lib_path`, `x4_lib_path`); `None` opens the default one-chip build.
#[cfg(not(feature = "silicon"))]
fn sim_chips_factory(
    config: Config,
    lib: Option<std::path::PathBuf>,
) -> impl FnOnce(Vec<burn_tt::Serve>) -> Result<(), burn_tt::TtError> + Send + 'static {
    use burn_tt::{Engine, TtError};
    use tt_device::Device;

    move |mut serves| {
        let mut sim = match &lib {
            Some(path) => tt_ttsim::Simulator::open_path(path),
            None => tt_ttsim::Simulator::open(),
        }
        .map_err(|e| TtError::Device(format!("could not open the simulator: {e}")))?;
        let transports = sim.transports();
        if transports.len() < serves.len() {
            return Err(TtError::Device(format!(
                "{} devices asked of a {}-chip simulator build",
                serves.len(),
                transports.len()
            )));
        }
        let t = crate::harness::tensix_tile();
        let mut engines = Vec::with_capacity(serves.len());
        for transport in transports.into_iter().take(serves.len()) {
            let dev = Device::open(transport).map_err(|e| TtError::Device(e.to_string()))?;
            let session = tt_kernels::session::Session::open(
                dev,
                tt_firmware_images::ROLES,
                config
                    .tiles
                    .unwrap_or_else(|| tt_kernels::session::TileChoice::Exactly(t.x(), t.y())),
                |_, _| Ok(None),
            )
            .map_err(|e| TtError::Device(e.to_string()))?;
            let mut session = session;
            session
                .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| TtError::Device(e.to_string()))?;
            // The engine the silicon run has, over the simulator's transport.
            let engine = burn_tt::CardEngine::new(
                burn_tt::SessionBox(session),
                config.route,
                config.fidelity,
                config.budget,
                config.matmul_mode(),
            );
            engines.push(engine.with_elementwise_mode(config.elementwise));
        }
        if serves.len() == 1 {
            let serve = serves.pop().expect("one");
            serve.serve(&mut engines[0]);
        } else {
            burn_tt::Serve::serve_together(
                serves
                    .into_iter()
                    .zip(engines.iter_mut())
                    .map(|(s, e)| (s, e as &mut dyn Engine))
                    .collect(),
            );
        }
        Ok(())
    }
}

#[cfg(feature = "silicon")]
fn attach_engine(
    device: TtDevice,
    config: Config,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    // `TT_TOPOLOGY` ("0", "0,1") picks the cards, so one benchmark runs on one
    // card or several unchanged (`burn_tt::Topology`); unset, the card this
    // gate was pointed at, on the gate tile. The gate's own `tiles`, else
    // `TT_TILES` ("8", "all"), spreads one card's work over more tiles.
    let topology = match burn_tt::Topology::from_env() {
        Some(t) => t?,
        None => {
            let (x, y) = crate::backend::GATE_TILE;
            burn_tt::Topology::Single {
                card: device.chip,
                tile: burn_tt::TileChoice::Exactly(x, y),
            }
        }
    };
    let topology = match config.tiles.map(Ok).or_else(burn_tt::tiles_from_env) {
        Some(tiles) => topology.on_tiles(tiles?)?,
        None => topology,
    };
    eprintln!("topology: {topology:?}");
    let tt = burn_tt::TtConfig::default()
        .topology(topology)
        .route(config.route)
        .fidelity(config.fidelity)
        .elementwise(config.elementwise)
        .matmul(config.matmul_mode());
    let tt = match config.numerics {
        Some(numerics) => tt.numerics(numerics),
        None => tt,
    };
    burn_tt::attach_with(device, tt)
}

/// How many times this process's server ran a kind of op so far (`burn_tt::device_time`). A gate's fork is a
/// process of its own.
pub fn jobs_run(kind: &str) -> u64 {
    burn_tt::device_time()
        .iter()
        .find(|(k, _, _)| *k == kind)
        .map_or(0, |(_, n, _)| *n)
}

/// `(calls, jobs)` of each Burn op `f` ran, on every thread: burn-fusion runs its stream on the
/// thread that drains it. The table is the gate's alone when it runs in a fork.
pub fn reported<R>(f: impl FnOnce() -> R) -> (R, HashMap<&'static str, (u64, u64)>) {
    burn_tt::report_reset();
    let r = f();
    let ops = burn_tt::report()
        .0
        .iter()
        .map(|s| (s.op, (s.calls, s.jobs)))
        .collect();
    (r, ops)
}

/// `x` made resident on the card as it is: no arithmetic, which could quiet a NaN or flush a
/// subnormal.
pub fn on_card<const D: usize>(x: Tensor<TtBackend, D>) -> Tensor<TtBackend, D> {
    let TensorPrimitive::Float(p) = x.clone().into_primitive() else {
        unreachable!()
    };
    p.ensure_resident();
    x
}

/// `data` as a tensor that is on the card: an op has read it, so it was uploaded.
pub fn made_resident<const D: usize>(
    d: &burn_tt::TtDevice,
    shape: [usize; D],
    data: Vec<f32>,
) -> Tensor<TtBackend, D> {
    let x = Tensor::<TtBackend, D>::from_data(TensorData::new(data, shape), d);
    let _ = (x.clone() * 1.0).sum().into_data();
    x
}

/// The float tensor under `t`.
pub fn float_primitive(t: Tensor<TtBackend, 2>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!(),
    }
}

/// Whether `t`'s data came from an op on the device.
pub fn computed_on_device<const D: usize>(t: &Tensor<TtBackend, D>) -> bool {
    match t.clone().into_primitive() {
        TensorPrimitive::Float(p) => p.computed_on_device(),
        TensorPrimitive::QFloat(_) => false,
    }
}

#[cfg(test)]
mod lock_tests {
    use super::{cards_of, cards_refusal};

    #[test]
    fn a_test_of_several_cards_opens_those_named_or_the_first() {
        assert_eq!(cards_of(2, None), Ok(vec![0, 1]));
        assert_eq!(cards_of(2, Some("2,3")), Ok(vec![2, 3]));
        assert_eq!(cards_of(2, Some("1, 0,2")), Ok(vec![1, 0]));
        for (named, why) in [
            ("1", "opens 2 cards"),
            ("1,1", "named twice"),
            ("1,x", "not card numbers"),
            ("", "not card numbers"),
        ] {
            assert!(
                cards_of(2, Some(named)).is_err_and(|e| e.contains(why)),
                "{named}"
            );
        }
    }

    /// Two cards under a single-card lock are refused on silicon; one card, `all`, no lock or the
    /// simulator are not.
    #[test]
    fn a_two_card_test_is_refused_under_a_single_card_lock() {
        assert!(cards_refusal(true, 2, Some("1")).is_some_and(|r| r.contains("tt-lock.sh all")));
        assert!(cards_refusal(true, 4, Some("0")).is_some());
        assert_eq!(cards_refusal(true, 1, Some("0")), None);
        assert_eq!(cards_refusal(true, 2, Some("all")), None);
        assert_eq!(cards_refusal(true, 2, None), None);
        assert_eq!(cards_refusal(false, 2, Some("1")), None);
    }
}
