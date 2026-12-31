//! What the ops of an [`Engine`] take and return beside buffers.

mod attention;
mod choices;
mod moe;

pub use attention::{
    AttentionOperands, BoundedAttention, DeltaJobs, OnlineAttention, PartialsAttention,
    PartialsOperands, RowsAttention,
};

pub use choices::{Float, HalfCast, IndexShape, Rounding, Update};
pub use moe::{GroupedMoe, GroupedProduct, RoutedProduct};

#[cfg(doc)]
use crate::server::engine::{EltwiseOps, TopKOps};
use crate::server::BufferId;
#[cfg(doc)]
use crate::server::Engine;
use tt_kernels::session::BatchedLayout;
use tt_kernels::tensor::{Block, Elem};

/// What [`EltwiseOps::pow`] raises to: a buffer of the base's shape, a scalar, or
/// an `I32` buffer.
#[derive(Copy, Clone, Debug)]
pub enum PowArg<B = BufferId> {
    Tensor(B),
    Scalar(f32),
    Int(B),
}

/// An operand of a matrix product: a resident matrix, read as its transpose if `transposed`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatmulArg<B = BufferId> {
    pub id: B,
    pub transposed: bool,
}

impl<B> MatmulArg<B> {
    /// `id`'s transpose, the matrix read where it lies.
    pub fn transpose_of(id: B) -> Self {
        Self {
            id,
            transposed: true,
        }
    }
}

/// A matrix read as it is.
impl<B> From<B> for MatmulArg<B> {
    fn from(id: B) -> Self {
        Self {
            id,
            transposed: false,
        }
    }
}

/// A batched product: a product of dims `mkn` for each pair of blocks in `items`, their results laid
/// by `layout`.
#[derive(Copy, Clone, Debug)]
pub struct Batch<'a> {
    pub items: &'a [(Block, Block)],
    pub mkn: [usize; 3],
    pub layout: BatchedLayout,
}

/// Input payload to write into a trace's input buffer before replay.
#[derive(Clone, Debug)]
pub enum InputPayload {
    F32(Vec<f32>),
    Bits(Vec<u32>),
}

/// Output data kind for trace readback.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutputKind {
    F32,
    Bits,
}

impl OutputKind {
    /// How a trace reads `out` back. A BF16 output is read widened to F32, exactly (each value one it
    /// was): its buffer is a BF16 one, which the raw-bits download does not read.
    pub(crate) fn of(out: &crate::TtTensor) -> Self {
        if out.is_stored_f32()
            || burn_backend::TensorMetadata::dtype(out) == burn_backend::DType::BF16
        {
            Self::F32
        } else {
            Self::Bits
        }
    }
}

/// Output payload downloaded from a trace's output buffer after replay.
#[derive(Clone, Debug)]
pub enum OutputPayload {
    F32(Vec<f32>),
    Bits(Vec<u32>),
}

impl OutputPayload {
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            OutputPayload::F32(v) => Some(v),
            OutputPayload::Bits(_) => None,
        }
    }
    pub fn as_bits(&self) -> Option<&[u32]> {
        match self {
            OutputPayload::Bits(v) => Some(v),
            OutputPayload::F32(_) => None,
        }
    }
    pub fn into_f32(self) -> Option<Vec<f32>> {
        match self {
            OutputPayload::F32(v) => Some(v),
            OutputPayload::Bits(_) => None,
        }
    }
}

/// Results and timings of a multi-tensor generic trace run.
#[derive(Clone, Debug, Default)]
pub struct GenericTraceRun {
    pub outputs: Vec<OutputPayload>,
    pub write: std::time::Duration,
    pub replay: std::time::Duration,
    pub read: std::time::Duration,
}

/// One [`crate::Trace::run`]: the output, and where its time went on the
/// device's side -- the input written from the host, the replay to its end,
/// and the output read back -- each a different cost (the first and last are
/// PCIe's, the middle the card's).
#[derive(Clone, Debug, Default)]
pub struct TraceRun {
    pub output: Vec<f32>,
    pub write: std::time::Duration,
    pub replay: std::time::Duration,
    pub read: std::time::Duration,
}

/// What [`TopKOps::sort_planes`] made: each buffer with its `[rows, cols]`.
pub struct SortedBuffers<B = BufferId> {
    pub keys: (B, [usize; 2]),
    pub indices: Option<(B, [usize; 2])>,
}

/// A block of a resident buffer, as [`EltwiseOps::eltwise_blocks`] reads it: the
/// `dims` elements whose top-left is `at` (a tile boundary; ragged only at
/// the buffer's own edge).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlockArg<B = BufferId> {
    pub id: B,
    pub at: [usize; 2],
    pub dims: [usize; 2],
}

/// Where a mixture-of-experts layer's dense matrices keep zero blocks among their experts'
/// blocks: what an unused page of a route table can name, so that a grouped product skips it
/// (`docs/guide/mixture-of-experts.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Zeros {
    /// Nowhere (`[E0..E]`): on one card an unused page names the experts' count, past the weight's
    /// blocks, which only a product that skips it may be given.
    #[default]
    None,
    /// After the last expert (`[E0..E, Z]`): a layer that is whole on one card.
    Last,
    /// After each half (`[E0..h, Z, Eh..E, Z]`): experts dealt to two cards by expert
    /// (`crate::tp::place_experts`), or that layout on one card.
    Halves,
}

/// What a one-card engine's route table names for an unused page: the layout's last zero block, or
/// with none the experts' count, past the weight's blocks. Either way a grouped product skips those
/// pages (`docs/guide/mixture-of-experts.md`; [`crate::ops::Pages::unused`]).
pub fn one_card_unused(zeros: Zeros) -> tt_kernels::route::Unused {
    match zeros {
        Zeros::Last | Zeros::Halves => tt_kernels::route::Unused::ZeroBlock,
        Zeros::None => tt_kernels::route::Unused::Skipped,
    }
}

/// The blocks of a buffer that a grouped RMSNorm normalizes, one a group: `[rows, width]` each, its
/// first element at `at` (`tt_kernels::session::Session::rms_norm_grouped_blocks_as`).
#[derive(Clone, Debug)]
pub struct NormBlocks {
    pub rows: usize,
    pub width: usize,
    pub at: Vec<[usize; 2]>,
}

/// What a grouped filter is besides its tensors (`MoeOps::grouped_filter`).
#[derive(Clone, Copy, Debug)]
pub struct GroupedFilter {
    /// The first column of each tap's projected coefficients.
    pub taps: [usize; 2],
    pub add: bool,
    /// Rows of a block.
    pub block: usize,
    pub out: Elem,
}

/// A bounded attention's keys, values and bias (`tt_kernels::attention_bounded::Segment`).
pub type BoundedSegment<B = BufferId> = (B, B, Option<(B, tt_kernels::attention_bounded::Bias)>);

/// Rows `(buffer, first, rows)` that go together ([`crate::rows_to_host`]).
pub type RowGroup<B = BufferId> = Vec<(B, usize, usize)>;
