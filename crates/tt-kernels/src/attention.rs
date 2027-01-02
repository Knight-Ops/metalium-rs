//! Attention for a few query rows a key/value head (a decode step's), as one op: each head's
//! scores, softmax and product with its values computed on one unit, the intermediates kept in
//! L1 (`docs/guide/attention.md`).
//!
//! Bit for bit the composition burn-tt's attention runs for the same operands, which is
//! `Q K^T` (a batched product), the scale and mask (`SCALE_MASK_FILL`), the row maximum with
//! its clamp, `SUB_EXP`, the row sum with its clamp, `DIV`, and `P V`:
//! - a product's output row depends only on its `A` row, so a head's query rows read into rows
//!   `0..m` of `A`'s slots (64-byte face rows, wherever they sit in `q`) give its score rows
//!   there, the same products in the same `K` order;
//! - a reduction over columns never moves a value between rows (`sfpu::reduce::row_offsets`),
//!   and the element-wise kinds are lanewise, so a head's score rows reduce and divide as the
//!   same rows of the stacked `[heads, L]` scores do;
//! - the row-limited programs (`sfpu::ops::code_for_rows`, `reduce::math_programs_rows`; gates
//!   `step200` and the unit gates) compute those `m` rows as the whole-tile programs do. A head's
//!   rows at row 0 matter: built for rows `0..r0 + m`, a head at row 31 of a stacked `q` ran the
//!   whole-tile `SUB_EXP` and `DIV`, ~8 us a score tile (`silicon_probe_attention_rows`).
//!
//! A job is seven blocks on its unit, each a gather list, a kernel and a scatter list
//! (`tensor::Step`): the first reads the heads' query rows, keys, mask and values; the next
//! five read nothing (their operands are the previous kernel's outputs, which the roles'
//! retirement between batches orders); the last writes the heads' rows of the output.
//!
//! A job runs one head or several ([`items_per_job`]): with more heads than units (a batch's
//! sequences), each kernel runs over every head of its job, each head's tiles in its own slots,
//! so a unit pays a block's launch, credits and its reads' wait once for its heads rather than
//! once a head. Each head's tiles go through the same programs, in the same order, as alone: a
//! job of several heads computes each head's bits. The mask, the same row for every head, is
//! read once a job.

use crate::matmul::Arithmetic;
use crate::tensor::{DramTensor, TensorError};

mod gradient;
mod kernels;
mod online;
mod partials;
mod plan;
mod probe;
mod rows;

pub use gradient::{attention_gradient, gradient_fits, Gradient, GradientHead, Gradients};
pub use online::{
    attention_online, attention_online_merge, online_fits, online_merges, online_partial_cols,
    OnlineChain, OnlineHeads, OnlineMerge, TrimFault,
};
#[cfg(any(test, feature = "test-probes"))]
pub use online::{probe_attn_trim_wrong, probe_online_merge_drop_last};
pub use partials::{
    attention_partials, partials_row_mask, BlockItem, Partials, PARTIALS_EXTRA, PARTIALS_MAX_ROUNDS,
};
#[cfg(any(test, feature = "test-probes"))]
pub use partials::{probe_partials_last, probe_partials_rounds};
pub use plan::{fits, fits_as, fits_with, items_per_job, job_units};
pub(crate) use plan::{kv_format, kv_route};
use probe::runs_a_head;
#[cfg(any(test, feature = "test-probes"))]
pub use probe::{
    probe_heads_a_job, probe_skip_gathers, probe_skip_mask, probe_split, probe_stages,
};
pub use probe::{Stage, Stages};
pub use rows::{attention_rows, RowsJobs};

/// The tensors an attention reads: the queries, the keys and values of one element, and the
/// positions not attended (`true`).
#[derive(Copy, Clone, Debug)]
pub struct Operands<'a> {
    pub q: &'a DramTensor,
    pub k: &'a DramTensor,
    pub v: &'a DramTensor,
    pub mask: &'a DramTensor,
}

/// Attention for a few query rows a head ([`attention_rows`]): what is asked of it.
#[derive(Copy, Clone)]
pub struct Rows<'a> {
    pub of: Operands<'a>,
    pub items: &'a [Item],
    pub place: Placement,
    /// `[m, d, l, dv]`: a head's query rows, their width, its positions and its values' width.
    pub dims: [usize; 4],
    /// What the scores are multiplied by before the softmax.
    pub scale: f32,
    pub how: Arithmetic,
    /// An additive bias and sink logits a query row ([`Softmax::BiasSink`]: one head a job, the
    /// query rows stacked).
    pub sinks: Option<Sinks<'a>>,
}

impl Rows<'_> {
    /// The runs each head's positions are split into: a bias and sinks are the whole row's.
    pub(crate) fn runs(&self) -> usize {
        match self.sinks {
            Some(_) => 1,
            None => runs_a_head(self.dims[2]),
        }
    }

    /// The heads' two products, `q k^T` and `p v`: `2 m l (d + dv)` each.
    pub(crate) fn flops(&self) -> u64 {
        let [m, d, l, dv] = self.dims;
        2 * (self.items.len() * m * l * (d + dv)) as u64
    }

    /// The tile pairs of the heads' two products.
    pub(crate) fn pairs(&self) -> usize {
        let [_, d, l, dv] = self.dims;
        self.items.len() * (d / 32 + dv / 32) * l.div_ceil(32)
    }
}

/// One key/value head's operands, each the top-left element of its block: `q` of its first query
/// row (row `r` at `q + r` [`Placement::q_step`]), `k` of its `[l, d]` keys (read transposed), `v`
/// of its `[l, dv]` values; and `o`, where its first output row goes (row `r` at `o + r`
/// [`Placement::o_step`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Item {
    pub q: [usize; 2],
    pub k: [usize; 2],
    pub v: [usize; 2],
    pub o: [usize; 2],
}

/// Where the heads' rows lie and go: query row `r` of an item at `q + r q_step`, its output row
/// at `o + r o_step`, in a result of `out` (`[rows, cols]`). Each row is read and written as its
/// own 64-byte face rows, so a row may sit at any row of its tile, and the heads' rows need not
/// be a block: a batch's queries as RoPE leaves them (sequence `b` on row `b`, head `h` at column
/// `h d`), and its context where the projection after attention reads it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    pub q_step: [usize; 2],
    pub o_step: [usize; 2],
    pub out: [usize; 2],
}

impl Placement {
    /// The heads' query rows down their blocks, and their output rows in order along one row:
    /// item `i`'s row `r` at column `(i m + r) dv` of `[1, heads m dv]` ([`Item::stacked`]).
    pub fn stacked(heads: usize, m: usize, dv: usize) -> Self {
        Placement {
            q_step: [1, 0],
            o_step: [0, dv],
            out: [1, heads * m * dv],
        }
    }
}

impl Item {
    /// Head `i`'s operands with its output rows where [`Placement::stacked`] puts them.
    pub fn stacked(
        i: usize,
        m: usize,
        dv: usize,
        q: [usize; 2],
        k: [usize; 2],
        v: [usize; 2],
    ) -> Self {
        Item {
            q,
            k,
            v,
            o: [0, i * m * dv],
        }
    }
}

/// What a job's softmax is.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Softmax {
    /// burn-tt's attention's: the scale and mask (`SCALE_MASK_FILL`), the row maximum clamped
    /// below at `-f32::MAX`, `SUB_EXP`, the row sum clamped below at `f32::MIN_POSITIVE`, `DIV`.
    Clamped,
    /// With an additive bias and a sink logit a row ([`Sinks`]), unclamped, as a model writes it
    /// in Burn: `s = q K^T * scale + bias`, masked to `-inf`; `top = max_pair(max_dim(s), sink)`
    /// (`mask_where(max < sink, sink)`); `e = exp(s - top)`; `e / (sum(e) + exp(sink - top))`.
    /// The sink is a softmax term with no value (attention sinks); the bias a per-row, per-position
    /// one (a relative-position bias, ALiBi). One head a job.
    BiasSink,
    /// One block of a flash-style attention's keys ([`attention_partials`]): `s = q K_b^T * scale +
    /// bias_b`, masked to `-inf`; `m = max(max_dim(s), -f32::MAX)`; `p = exp(s - m)`; `l = sum(p)`;
    /// `o = p V_b`, unnormalized, with `m` and `l` written beside it for the combine. One head a job.
    /// `row_mask`: each row its own mask row (a chunk's rows, each its own causal end), else one
    /// row for every row. `tiled`: a job's rows one whole tile row (32 rows starting on a tile,
    /// written to 32 such rows), read and written as whole tiles; else row by row, face rows.
    BiasPartials { row_mask: bool, tiled: bool },
    /// A flash-style attention's whole rows ([`attention_online`]): `g` query heads of one
    /// key/value head, one tile row of positions each, against one block of `lb` keys a job, the
    /// block's keys, values and mask shared by the `g` heads (their rows see the same positions):
    /// `s = q K_b^T * scale`, masked to `-inf`; `m_b = max(max_dim(s), -f32::MAX)`;
    /// `p = exp(s - m_b)`; `l_b = sum(p)`; `o_b = p V_b`; then the running state, from
    /// `M = -f32::MAX`, `O = L = 0`: `M' = max_pair(M, m_b)`, `a = exp(M - M')`,
    /// `c = exp(m_b - M')`, `O' = O a + o_b c`, `L' = L a + l_b c`; after the last block
    /// `O / max(L, f32::MIN_POSITIVE)`. `row_mask`: each row its own mask row, else one row for all.
    Online { row_mask: bool },
    /// The backward pass's ([`attention_gradient`]): `g` tile rows of positions of one head, which share
    /// its keys and values. `p` is [`Softmax::Clamped`]'s, of a mask row a row; then, with `g` the
    /// result's gradient, `a = g V^T`, `s = (p (a - sum(p a))) scale` and `q' = s K`.
    Gradient,
}

/// A [`Softmax::BiasSink`] job's extra operands, row for row with the queries: `bias` the
/// `[q rows, l]` scores' bias, `sink` the sink logits as a column `[q rows, 1]` or a row
/// `[1, q rows]` (a projection's output: query row `r`'s logit at column `r`).
#[derive(Copy, Clone, Debug)]
pub struct Sinks<'a> {
    pub bias: &'a DramTensor,
    pub sink: &'a DramTensor,
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("attention rows: {what}"))
}
