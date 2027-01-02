//! Why a DRAM tensor operation failed.

use tt_device::TransportError;

use super::Elem;
use crate::dm::DmError;
use crate::runtime::RunError;

/// Why a DRAM tensor operation failed.
#[derive(Debug)]
pub enum TensorError {
    Transport(TransportError),
    Mover(DmError),
    Run(RunError),
    /// No channel has room for the tensor's share of slots: the channel that refused it had
    /// `free` bytes, the largest run of them `largest` (less than the share's, or it would fit).
    OutOfMemory {
        slots: u64,
        free: u64,
        largest: u64,
    },
    /// No room for one of a trace's stored regions, which lie each on one channel: what the channel
    /// that refused it has free.
    NoTraceRoom(String),
    /// Shapes that do not compose, or an op this path does not support.
    Shape(String),
    /// A product whose `K` must be cut in blocks, with a result that cannot hold the blocks' partials: only
    /// an FP32 result can. The same product computes into FP32.
    NarrowKBlocks(String),
    /// A trace refused (`crate::trace`).
    Trace(crate::trace::TraceError),
    /// A compiled program refused before any of it ran (`crate::compiled`).
    Compiled(crate::compiled::CompiledError),
    /// An op given a tensor of an element type it does not compute on: a
    /// matmul of booleans, a sum of integers -- refused, never computed on
    /// the bits as if they were FP32.
    Elem {
        op: String,
        got: Elem,
        wants: Elem,
    },
}

impl From<crate::trace::TraceError> for TensorError {
    fn from(e: crate::trace::TraceError) -> Self {
        TensorError::Trace(e)
    }
}

impl From<crate::compiled::CompiledError> for TensorError {
    fn from(e: crate::compiled::CompiledError) -> Self {
        TensorError::Compiled(e)
    }
}

impl From<TransportError> for TensorError {
    fn from(e: TransportError) -> Self {
        TensorError::Transport(e)
    }
}
impl From<DmError> for TensorError {
    fn from(e: DmError) -> Self {
        TensorError::Mover(e)
    }
}
impl From<RunError> for TensorError {
    fn from(e: RunError) -> Self {
        TensorError::Run(e)
    }
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorError::Transport(e) => write!(f, "{e}"),
            TensorError::Mover(e) => write!(f, "{e}"),
            TensorError::Run(e) => write!(f, "{e}"),
            TensorError::OutOfMemory {
                slots,
                free,
                largest,
            } => write!(
                f,
                "no room in GDDR for {slots} tile slots per channel: the channel that refused \
                 them has {free} bytes free, the largest run {largest}"
            ),
            TensorError::NoTraceRoom(s) | TensorError::Shape(s) | TensorError::NarrowKBlocks(s) => {
                write!(f, "{s}")
            }
            TensorError::Trace(e) => write!(f, "{e}"),
            TensorError::Compiled(e) => write!(f, "{e}"),
            TensorError::Elem { op, got, wants } => write!(
                f,
                "{op} takes {wants:?} tensors, not {got:?}: the device does not compute it on \
                 these, and treating their bits as {wants:?} would be wrong"
            ),
        }
    }
}

impl std::error::Error for TensorError {}

pub type Result<T> = std::result::Result<T, TensorError>;
