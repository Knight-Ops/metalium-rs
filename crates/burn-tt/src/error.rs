//! The backend's error type.
//!
//! Burn's ops return tensors, not results, so most of these reach a caller as
//! a panic message, or as an `ExecutionError` from `try_into_data` and `sync`.
//! The variants exist so the message can carry the fix, and so a test or a
//! caller can tell "no card" from "the card hung" without matching text. A message holds its cause's,
//! so no error here has a `source`.

use std::sync::Arc;

use tt_device::core_control::WaitError;
use tt_device::TransportError;
use tt_kernels::dm::DmError;
use tt_kernels::runtime::RunError;
use tt_kernels::session::SessionError;
use tt_kernels::tensor::TensorError;

use crate::TtDevice;

/// Why the backend could not open a card or finish a job.
///
/// `Clone` because the first failure of an attachment is remembered and
/// reported again by every later wait (`server::Ids`); the lower-level errors
/// are not `Clone`, so they are classified here and kept as text.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TtError {
    /// `/dev/tenstorrent` does not exist: the kernel driver is not loaded.
    #[error("/dev/tenstorrent does not exist: is the tenstorrent kernel driver loaded?")]
    NoDriver,
    /// This card has no device node.
    #[error(
        "no card {card} (/dev/tenstorrent/{card} does not exist); cards present: {present:?}; \
         name one of them with burn_tt::init, or set TT_TOPOLOGY"
    )]
    NoSuchCard { card: u16, present: Vec<u16> },
    /// The device node exists but this user cannot open it.
    #[error("permission denied opening {path}: is the user in the group that owns it?")]
    Permission { path: String },
    /// Another process (or another session of this one) holds the card.
    #[error(
        "card {card} is in use by another process (or another session in this one); close it first"
    )]
    CardBusy { card: u16 },
    /// The requested tile is fused off (or never existed) on this chip.
    #[error(
        "tile ({x}, {y}) is fused off or does not exist on this chip; its tile columns are {columns:?}"
    )]
    NoSuchTile { x: u8, y: u8, columns: Vec<u8> },
    /// More tiles were asked for than the chip has.
    #[error("{asked} tiles asked for, the chip has {have}")]
    TooFewTiles { asked: usize, have: usize },
    /// A run or a data mover did not finish within its budget.
    #[error("{detail}")]
    Timeout { detail: String },
    /// No GDDR channel has room for a tensor: the channel that refused it had `free` bytes, the
    /// largest run of them `largest`.
    #[error(
        "no room in GDDR for {slots} tile slots per channel (the channel that refused them has {free} \
         bytes free, the largest run {largest}): free tensors, or use a smaller batch"
    )]
    OutOfMemory { slots: u64, free: u64, largest: u64 },
    /// A capture found no room in GDDR for its trace (`TensorError::NoTraceRoom`).
    #[error("{detail}")]
    NoTraceRoom { detail: String },
    /// The engine cannot do this (an engine without device storage, a trace on
    /// an engine that captures none, an op the mesh does not run).
    #[error("{what}")]
    Unsupported { what: String },
    /// Any other device or engine failure, with its text.
    #[error("{0}")]
    Device(String),
    /// No engine serves this device and none could be started.
    #[error("{device} is not attached and could not be: call burn_tt::init, or burn_tt::attach")]
    NotAttached { device: TtDevice },
    /// The device is already attached; `auto` says by the registry rather than
    /// by an explicit [`attach`](crate::attach).
    #[error(
        "{device} is already attached{}",
        match auto {
            true => " (it was attached on first use): call burn_tt::detach first, or configure it with \
                     burn_tt::init before any op",
            false => "",
        }
    )]
    AlreadyAttached { device: TtDevice, auto: bool },
    /// A tensor that outlived the attachment it was made in, or the note of a traced training step
    /// ([`TracedTrainingStep`](crate::TracedTrainingStep)), which computes nothing.
    #[error(
        "buffer {id} is not one of this attachment's: a tensor that outlived the attachment it was made \
         in, or one that a traced training step kept outside its state"
    )]
    StaleTensor { id: crate::server::BufferName },
    /// The device's server thread panicked while running a job.
    #[error("{device}'s server thread panicked: {message}")]
    ServerPanicked { device: TtDevice, message: String },
    /// `cause`, while running `what` on `device`: how an asynchronous op's
    /// failure is recorded.
    #[error("{what} on {device}: {cause}")]
    Op {
        what: String,
        device: TtDevice,
        cause: Arc<TtError>,
    },
    /// A wait that found an earlier asynchronous op had failed.
    #[error("an earlier device op failed: {0}")]
    EarlierFailure(Arc<TtError>),
    /// A capture refused because its programs lay scattered in a unit's program cache where other
    /// traces' had been, though their bytes fit (`TraceError::ProgramsScattered`): nothing was
    /// kept, and taken again once the cache is cleared it packs (`TracedInference`'s captures do).
    #[error("{detail}")]
    ProgramsScattered { detail: String },
    /// A capture refused because its own programs fill a unit's program cache
    /// (`TraceError::ProgramsCrowded`): nothing was kept, and taken again with the session's
    /// spread capture on (`Session::set_spread_capture`) its programs may fit
    /// (`TracedInference`'s captures do).
    #[error("{detail}")]
    ProgramsCrowded { detail: String },
    /// A capture refused because tensors that outlive it lie in other traces' scratch
    /// (`TraceError::Outlived`): nothing was kept, and taken again it keeps them out of it
    /// (`TracedInference`'s captures do).
    #[error("{detail}")]
    Outlived { detail: String },
    /// A traced training step refused before it ran: it is not the step that was captured, and a replay would
    /// have done what the captured one did. [`crate::TracedTrainingStep::capture_again`] takes it anew.
    #[error("a traced training step is not the one that was captured: {how}")]
    StepChanged { how: String },
}

impl TtError {
    /// An error for something the engine does not do.
    pub fn unsupported(what: impl Into<String>) -> Self {
        TtError::Unsupported { what: what.into() }
    }

    /// The failure underneath any [`TtError::Op`] / [`TtError::EarlierFailure`]
    /// wrapping.
    pub fn root(&self) -> &TtError {
        match self {
            TtError::Op { cause, .. } | TtError::EarlierFailure(cause) => cause.root(),
            other => other,
        }
    }
}

fn timed_out(e: &WaitError) -> bool {
    matches!(e, WaitError::TimedOut { .. })
}

impl From<WaitError> for TtError {
    fn from(e: WaitError) -> Self {
        if timed_out(&e) {
            TtError::Timeout {
                detail: e.to_string(),
            }
        } else {
            TtError::Device(e.to_string())
        }
    }
}

impl From<TransportError> for TtError {
    fn from(e: TransportError) -> Self {
        TtError::Device(e.to_string())
    }
}

impl From<DmError> for TtError {
    fn from(e: DmError) -> Self {
        match e {
            DmError::TimedOut { .. } => TtError::Timeout {
                detail: e.to_string(),
            },
            DmError::Transport(t) => t.into(),
            other => TtError::Device(other.to_string()),
        }
    }
}

impl From<RunError> for TtError {
    fn from(e: RunError) -> Self {
        let timeout = match &e {
            RunError::Setup(w) => timed_out(w),
            RunError::Roles(roles) => roles.iter().any(|(_, _, w)| timed_out(w)),
            _ => false,
        };
        match e {
            RunError::Transport(t) => t.into(),
            // A tile whose reset never finished is not a timeout: its text
            // carries the board-reset hint.
            other if timeout => TtError::Timeout {
                detail: other.to_string(),
            },
            other => TtError::Device(other.to_string()),
        }
    }
}

impl From<TensorError> for TtError {
    fn from(e: TensorError) -> Self {
        match e {
            TensorError::OutOfMemory {
                slots,
                free,
                largest,
            } => TtError::OutOfMemory {
                slots,
                free,
                largest,
            },
            TensorError::NoTraceRoom(detail) => TtError::NoTraceRoom { detail },
            TensorError::Transport(t) => t.into(),
            TensorError::Mover(m) => m.into(),
            TensorError::Run(r) => r.into(),
            TensorError::Trace(tt_kernels::trace::TraceError::ProgramsScattered(detail)) => {
                TtError::ProgramsScattered { detail }
            }
            TensorError::Trace(tt_kernels::trace::TraceError::ProgramsCrowded(detail)) => {
                TtError::ProgramsCrowded { detail }
            }
            TensorError::Trace(e @ tt_kernels::trace::TraceError::Outlived(_)) => {
                TtError::Outlived {
                    detail: e.to_string(),
                }
            }
            other => TtError::Device(other.to_string()),
        }
    }
}

impl From<SessionError> for TtError {
    fn from(e: SessionError) -> Self {
        match e {
            SessionError::CardBusy { card } => TtError::CardBusy { card },
            SessionError::NoSuchTile { x, y, columns } => TtError::NoSuchTile { x, y, columns },
            SessionError::TooFewTiles { asked, have } => TtError::TooFewTiles { asked, have },
            SessionError::Transport(t) => t.into(),
            SessionError::Reset(r) => r.into(),
            other => TtError::Device(other.to_string()),
        }
    }
}

/// A card's refusal inside a mesh, its text led by `at`: a refused capture stays typed, as one refused
/// for program room is taken again on every card as it is on one (`crate::trace::passes`), and a
/// caller can say what would leave a trace room; anything else is the device's text.
pub(crate) fn on_card(at: String, error: TensorError) -> TtError {
    use tt_kernels::trace::TraceError;
    match error {
        TensorError::NoTraceRoom(detail) => TtError::NoTraceRoom {
            detail: format!("{at}{detail}"),
        },
        TensorError::Trace(TraceError::ProgramsScattered(detail)) => TtError::ProgramsScattered {
            detail: format!("{at}{detail}"),
        },
        TensorError::Trace(TraceError::ProgramsCrowded(detail)) => TtError::ProgramsCrowded {
            detail: format!("{at}{detail}"),
        },
        TensorError::Trace(e @ TraceError::Outlived(_)) => TtError::Outlived {
            detail: format!("{at}{e}"),
        },
        other => TtError::Device(format!("{at}{other}")),
    }
}

impl From<tt_kernels::mesh_trace::MeshTraceError> for TtError {
    fn from(e: tt_kernels::mesh_trace::MeshTraceError) -> Self {
        match e {
            tt_kernels::mesh_trace::MeshTraceError::Session { chip, op, error } => {
                on_card(format!("mesh trace: chip {chip} {op}: "), error)
            }
            other => TtError::Device(other.to_string()),
        }
    }
}

impl From<tt_kernels::mesh::MeshError> for TtError {
    fn from(e: tt_kernels::mesh::MeshError) -> Self {
        match e {
            tt_kernels::mesh::MeshError::Tensor { card, error } => {
                on_card(format!("tensor-parallel mesh: card {card}: "), error)
            }
            other => TtError::Device(format!("tensor-parallel mesh: {other}")),
        }
    }
}

impl From<tt_kernels::link::LinkError> for TtError {
    fn from(e: tt_kernels::link::LinkError) -> Self {
        TtError::Device(e.to_string())
    }
}

impl From<tt_kernels::shard::ShardError> for TtError {
    fn from(e: tt_kernels::shard::ShardError) -> Self {
        TtError::Device(e.to_string())
    }
}

/// The error for failing to open `card`, with what the host can tell about
/// why: no driver, no such card, no permission, or the engine's own text.
pub(crate) fn open_error(card: u16, cause: SessionError) -> TtError {
    use std::io::ErrorKind;
    let kind = match &cause {
        SessionError::Transport(TransportError::Io(io)) => Some(io.kind()),
        _ => None,
    };
    let dir = std::path::Path::new("/dev/tenstorrent");
    match kind {
        Some(ErrorKind::NotFound) if !dir.exists() => TtError::NoDriver,
        Some(ErrorKind::NotFound) => TtError::NoSuchCard {
            card,
            present: tt_kmd::Kmd::enumerate().unwrap_or_default(),
        },
        Some(ErrorKind::PermissionDenied) => TtError::Permission {
            path: dir.join(card.to_string()).display().to_string(),
        },
        _ => cause.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn io(kind: std::io::ErrorKind) -> SessionError {
        SessionError::Transport(TransportError::Io(std::io::Error::from(kind)))
    }

    #[test]
    fn a_session_with_no_such_tile_keeps_the_coordinates() {
        let e: TtError = SessionError::NoSuchTile {
            x: 3,
            y: 4,
            columns: vec![1, 2],
        }
        .into();
        assert_eq!(
            e,
            TtError::NoSuchTile {
                x: 3,
                y: 4,
                columns: vec![1, 2]
            }
        );
    }

    #[test]
    fn running_out_of_gddr_is_out_of_memory() {
        let e: TtError = TensorError::OutOfMemory {
            slots: 7,
            free: 3,
            largest: 1,
        }
        .into();
        assert_eq!(
            e,
            TtError::OutOfMemory {
                slots: 7,
                free: 3,
                largest: 1
            }
        );
        let wrapped: TtError = TensorError::Run(RunError::Queued("x".into())).into();
        assert_eq!(wrapped, TtError::Device("x".into()));
        // A capture refused for scattered programs stays typed: its caller takes it again.
        let scattered: TtError =
            TensorError::Trace(tt_kernels::trace::TraceError::ProgramsScattered("x".into())).into();
        assert_eq!(scattered, TtError::ProgramsScattered { detail: "x".into() });
        let crowded: TtError =
            TensorError::Trace(tt_kernels::trace::TraceError::ProgramsCrowded("x".into())).into();
        assert_eq!(crowded, TtError::ProgramsCrowded { detail: "x".into() });
        // A card's refusal inside a mesh stays typed, led by the card.
        let on_card: TtError = tt_kernels::mesh::MeshError::Tensor {
            card: 1,
            error: TensorError::Trace(tt_kernels::trace::TraceError::ProgramsScattered("x".into())),
        }
        .into();
        assert_eq!(
            on_card,
            TtError::ProgramsScattered {
                detail: "tensor-parallel mesh: card 1: x".into()
            }
        );
        let in_trace: TtError = tt_kernels::mesh_trace::MeshTraceError::Session {
            chip: 0,
            op: "could not end a capture",
            error: TensorError::Trace(tt_kernels::trace::TraceError::ProgramsCrowded("x".into())),
        }
        .into();
        assert!(
            matches!(in_trace, TtError::ProgramsCrowded { .. }),
            "{in_trace}"
        );
        // So does a trace that finds no room, for whoever can ask for less.
        let full = || TensorError::NoTraceRoom("x".into());
        assert_eq!(
            TtError::from(full()),
            TtError::NoTraceRoom { detail: "x".into() }
        );
        let of_a_chip: TtError = tt_kernels::mesh_trace::MeshTraceError::Session {
            chip: 0,
            op: "could not end a capture",
            error: full(),
        }
        .into();
        assert_eq!(
            of_a_chip,
            TtError::NoTraceRoom {
                detail: "mesh trace: chip 0 could not end a capture: x".into()
            }
        );
    }

    #[test]
    fn a_wait_that_expired_is_a_timeout_and_a_panic_is_not() {
        let expired = WaitError::TimedOut {
            waited_cycles: 10,
            wall_clock: None,
            last_status: 0,
        };
        assert!(matches!(
            TtError::from(RunError::Setup(expired)),
            TtError::Timeout { .. }
        ));
        assert!(matches!(
            TtError::from(RunError::Setup(WaitError::Panicked { code: 3 })),
            TtError::Device(_)
        ));
        assert!(matches!(
            TtError::from(DmError::TimedOut {
                seq: 1,
                done: 0,
                stuck: String::new(),
            }),
            TtError::Timeout { .. }
        ));
    }

    #[test]
    fn an_op_failure_displays_its_cause_and_reports_it_as_the_root() {
        let cause = Arc::new(TtError::Device("the tile hung".into()));
        let op = TtError::Op {
            what: "matmul".into(),
            device: TtDevice::new(2),
            cause: cause.clone(),
        };
        assert_eq!(op.to_string(), "matmul on tt:2: the tile hung");
        let later = TtError::EarlierFailure(Arc::new(op));
        assert!(later
            .to_string()
            .starts_with("an earlier device op failed: matmul"));
        assert_eq!(later.root(), &*cause);
    }

    #[test]
    fn opening_a_missing_node_is_classified_by_what_the_host_has() {
        // `/dev/tenstorrent` may or may not exist where this runs; either way
        // a `NotFound` for card 0x7FFF is one of the two, never `Device`.
        match open_error(0x7FFF, io(std::io::ErrorKind::NotFound)) {
            TtError::NoDriver => assert!(!std::path::Path::new("/dev/tenstorrent").exists()),
            TtError::NoSuchCard { card, present } => {
                assert_eq!(card, 0x7FFF);
                assert!(!present.contains(&0x7FFF));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(
            open_error(0, io(std::io::ErrorKind::PermissionDenied)),
            TtError::Permission { .. }
        ));
        assert!(matches!(
            open_error(0, io(std::io::ErrorKind::Other)),
            TtError::Device(_)
        ));
    }
}
