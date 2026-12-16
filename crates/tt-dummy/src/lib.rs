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
    let c = fixture
        .card(card)
        .ok_or_else(|| format!("the dummy fixture has no card {card}"))?;
    Ok(DummyTransport::new(c.clone(), &fixture.cables))
}

/// `Device::open` on dummy card `card`.
pub fn open_device(fixture: &Fixture, card: u16) -> Result<Device<DummyTransport>, SessionError> {
    let t = transport(fixture, card).map_err(|e| {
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
