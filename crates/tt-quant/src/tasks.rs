//! What the program does, a file a kind of task.

pub(crate) mod cards;
mod mixes;
pub(crate) mod prepare;
mod texts;
pub(crate) mod whole;

use burn_tt::{AttachGuard, TtConfig, TtDevice};

/// Card `card`, attached while the guard lives.
fn attach(card: u16) -> Result<(TtDevice, AttachGuard), String> {
    let device = TtDevice::new(card);
    let guard = burn_tt::attach_with(device, TtConfig::default());
    guard.map(|g| (device, g)).map_err(|e| e.to_string())
}
