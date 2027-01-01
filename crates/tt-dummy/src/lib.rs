//! A dummy card: build a model's programs, lists and traces exactly as a card would, without one.
//!
//! [`DummyTransport`] is a `tt_device::Transport` that executes nothing. It keeps the words the
//! host writes, drops GDDR, and answers the protocol words the firmware would (`rules`), so the
//! host's control flow -- op stream, entries, programs, program-cache refusals, trace digests --
//! is the card's. Every tensor value is garbage: nothing computed is meaningful, so nothing
//! downloaded may steer what is built (see the crate README for the hazards).
//!
//! The card it pretends to be comes from a fixture of ARC telemetry ([`fixture`],
//! `TT_DUMMY_FIXTURE`): its harvesting, translation, DRAM and Ethernet. It says it is silicon
//! (`is_simulated() == false`), so the host takes the silicon path.
//!
//! Development only (`xtask/src/ship.rs`): nothing shipped depends on it.

pub mod fixture;
pub mod rules;
pub mod transport;

pub use fixture::{Fixture, FIXTURE_ENV};
use rules::eth::Wires;
pub use transport::{Counters, DummyTransport};

use tt_device::Device;
use tt_kernels::session::{Session, SessionError, TileChoice};

/// The environment switch that makes a run a plan: `TT_DUMMY=1` (`cargo xtask plan` sets it).
pub const DUMMY_ENV: &str = "TT_DUMMY";

/// Is this process planning on the dummy (`TT_DUMMY=1`)?
pub fn enabled() -> bool {
    std::env::var(DUMMY_ENV).is_ok_and(|v| v == "1")
}

/// Dummy card `card`'s transport, from `fixture`.
pub fn transport(fixture: &Fixture, card: u16) -> Result<DummyTransport, String> {
    wired(fixture, card, Wires::default())
}

/// [`transport()`], cabled to the cards opened with the same `wires`.
fn wired(fixture: &Fixture, card: u16, wires: Wires) -> Result<DummyTransport, String> {
    let c = fixture
        .card(card)
        .ok_or_else(|| format!("the dummy fixture has no card {card}"))?;
    Ok(DummyTransport::new(c.clone(), &fixture.cables, wires))
}

/// `Device::open` on dummy card `card`.
pub fn open_device(fixture: &Fixture, card: u16) -> Result<Device<DummyTransport>, SessionError> {
    open_wired(fixture, card, Wires::default())
}

fn open_wired(
    fixture: &Fixture,
    card: u16,
    wires: Wires,
) -> Result<Device<DummyTransport>, SessionError> {
    let t = wired(fixture, card, wires).map_err(|e| {
        SessionError::Transport(tt_device::TransportError::Io(std::io::Error::other(e)))
    })?;
    Ok(Device::open(t)?)
}

/// `Session::open_card` on the dummy: the same bring-up without the card's driver lock or cleanup
/// write, which a dummy has no driver for.
pub fn open_session(
    fixture: &Fixture,
    card: u16,
    images: tt_kernels::runtime::RoleImages<'static>,
    choice: TileChoice,
) -> Result<Session<DummyTransport>, SessionError> {
    let dev = open_device(fixture, card)?;
    Session::open(dev, images, choice, |_, _| Ok(None))
}

/// Opens dummy cards for `burn-tt`'s card engines ([`burn_tt::opener::CardOpener`]): each a
/// session as [`open_session`] brings it up, with measurement off
/// (`Session::set_measurement`): a dummy's times mean nothing, so a block-cache miss runs what a
/// failed measurement runs and is reported as unanswered. The cards one opener opens are cabled to
/// each other as the fixture says: what one sends arrives at the other ([`Wires`]).
#[derive(Clone)]
pub struct DummyOpener {
    fixture: std::sync::Arc<Fixture>,
    wires: Wires,
}

impl DummyOpener {
    pub fn new(fixture: Fixture) -> Self {
        DummyOpener {
            fixture: std::sync::Arc::new(fixture),
            wires: Wires::default(),
        }
    }

    pub fn fixture(&self) -> &Fixture {
        &self.fixture
    }
}

impl burn_tt::opener::CardOpener for DummyOpener {
    type Transport = DummyTransport;

    fn open(&self, card: u16, tiles: TileChoice) -> Result<Session<DummyTransport>, SessionError> {
        let dev = open_wired(&self.fixture, card, self.wires.clone())?;
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None))?;
        s.set_measurement(false);
        Ok(s)
    }
}

/// Make dummy cards what `burn-tt` opens for a device nobody attached
/// (`burn_tt::set_default_engine`), as `TT_TOPOLOGY` and the rest of the environment configure
/// it: one card, or two for tensor parallelism. Returns the fixture's source, for a report.
pub fn register(fixture: Fixture) -> String {
    let source = fixture.source.clone();
    let opener = DummyOpener::new(fixture);
    burn_tt::set_default_engine(move |device, config| {
        burn_tt::opener::factory_with(opener.clone(), device, config)
    });
    source
}

/// [`register`] with the fixture `TT_DUMMY_FIXTURE` names (or the development one).
pub fn register_from_env() -> Result<String, String> {
    Ok(register(Fixture::from_env()?))
}
