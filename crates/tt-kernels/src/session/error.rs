//! Why a session does not open.

use tt_device::TransportError;

use crate::runtime::RunError;

/// Why a session could not be opened.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("{0}")]
    Transport(#[from] TransportError),
    /// The requested tile is fused off (or never existed) on this chip.
    #[error(
        "({x},{y}) is not a Tensix tile on this chip: it has {} Tensix columns, \
         so X must be one of {columns:?}",
        .columns.len()
    )]
    NoSuchTile { x: u8, y: u8, columns: Vec<u8> },
    /// More tiles were asked for than this chip has.
    #[error("{asked} Tensix tiles asked for, and this chip has {have}")]
    TooFewTiles { asked: usize, have: usize },
    /// The reset program did not run.
    #[error("resetting the tile: {0}")]
    Reset(RunError),
    /// Fewer tiles than asked for came out of reset; the rest are wedged
    /// ([`RunError::Wedged`]) and need a board reset.
    #[error(
        "{asked} Tensix tiles asked for, and only {healthy} came out of reset: \
         {wedged:?} are wedged, which software cannot clear; reset the board \
         (`tt-smi -r`, or a power cycle)"
    )]
    TooFewHealthy {
        asked: usize,
        healthy: usize,
        wedged: Vec<(u8, u8)>,
    },
    /// `TT_MATH` named no math mode (`sfpu::approx::MathMode`).
    #[error("{0}")]
    Math(String),
    /// A variable's value is outside its grammar (`crate::config`).
    #[error("{name}={value}: {why}")]
    Setting {
        name: &'static str,
        value: String,
        why: String,
    },
    /// Another descriptor -- another process, or another session in this one
    /// -- holds the card ([`tt_kmd::Kmd::lock_card`]).
    #[error("card {card} is in use by another process, or another session in this one")]
    CardBusy { card: u16 },
    /// A setting of a retired path is set ([`refuse_retired_settings`]): refused with what
    /// replaced it rather than ignored.
    ///
    /// [`refuse_retired_settings`]: super::refuse_retired_settings
    #[error("{0}")]
    Retired(String),
}
