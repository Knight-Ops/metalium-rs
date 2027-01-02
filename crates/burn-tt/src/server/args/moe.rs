//! What a mixture of experts' products are asked for beside their operands.

use crate::server::BufferId;
use tt_kernels::tensor::{DramTensor, Elem, Grouped, Routed, Routes};

/// Which of the blocks of `block` tiles of a matrix of experts a routed product multiplies each row
/// by: those that its row of ids names, the first `k` from row `row` on
/// (`tt_kernels::session::Session::matmul_routed`).
#[derive(Copy, Clone, Debug)]
pub struct RoutedProduct {
    pub row: usize,
    pub k: usize,
    pub block: usize,
    pub mode: Routed,
}

impl RoutedProduct {
    /// The blocks that `ids` name.
    pub(crate) fn routes(self, ids: &DramTensor) -> Routes<'_> {
        Routes {
            ids,
            row: self.row,
            k: self.k,
            block: self.block,
            mode: self.mode,
        }
    }

    /// The columns of its result: the matrix's own, which `matrix` tells, where its blocks are rows.
    pub fn cols(self, matrix: impl FnOnce() -> usize) -> usize {
        match self.mode {
            Routed::Columns => self.k * self.block * 32,
            Routed::Rows => matrix(),
        }
    }
}

/// How a grouped product reads a matrix of experts, in blocks of `block` tiles, one a page
/// (`tt_kernels::session::Session::matmul_grouped`).
#[derive(Copy, Clone, Debug)]
pub struct GroupedProduct {
    pub block: usize,
    pub mode: Routed,
    /// Pages that name this block or one past it hold no tokens and read nothing.
    pub skip: Option<usize>,
}

impl GroupedProduct {
    /// The product of `a` by the blocks of `b` that `pid` names.
    pub(crate) fn grouped<'a>(
        self,
        a: &'a DramTensor,
        b: &'a DramTensor,
        pid: &'a DramTensor,
    ) -> Grouped<'a> {
        Grouped {
            a,
            b,
            pid,
            block: self.block,
            mode: self.mode,
            skip: self.skip,
        }
    }

    /// The columns of its result: the matrix's own, which `matrix` tells, where its blocks are rows.
    pub fn cols(self, matrix: impl FnOnce() -> usize) -> usize {
        match self.mode {
            Routed::Columns => self.block * 32,
            Routed::Rows => matrix(),
        }
    }
}

/// The expert stage of a mixture of experts as one op
/// (`tt_kernels::session::Session::moe_grouped_fused`): pages of 32 rows of `x`, each through one
/// expert.
#[derive(Copy, Clone, Debug)]
pub struct GroupedMoe<B = BufferId> {
    pub x: B,
    /// The row of `x` in each row of the pages, and its weight.
    pub page_rows: B,
    pub wp: B,
    /// The experts' matrices, in blocks of `block` tiles.
    pub gate: B,
    pub up: B,
    pub down: B,
    /// Each page's expert.
    pub pid: B,
    pub block: usize,
    /// Pages that name this expert or one past it hold no tokens and read nothing.
    pub skip: Option<usize>,
    /// What `silu(gate) * up * wp` is kept as: F32 or BF16.
    pub hidden: Elem,
}

impl<B> GroupedMoe<B> {
    /// Each buffer as `by` names it.
    pub(crate) fn renamed<C, E>(
        self,
        mut by: impl FnMut(B) -> Result<C, E>,
    ) -> Result<GroupedMoe<C>, E> {
        Ok(GroupedMoe {
            x: by(self.x)?,
            page_rows: by(self.page_rows)?,
            wp: by(self.wp)?,
            gate: by(self.gate)?,
            up: by(self.up)?,
            down: by(self.down)?,
            pid: by(self.pid)?,
            block: self.block,
            skip: self.skip,
            hidden: self.hidden,
        })
    }
}

/// A hyper-connection's boundary of a few rows as one op
/// (`tt_kernels::session::Session::hyper_boundary`): a block's output written to the streams, and the
/// next block's input and weights read from them.
#[derive(Copy, Clone, Debug)]
pub struct HyperBoundary<B = BufferId> {
    /// The streams side by side, the block's output and its weight a stream.
    pub x: B,
    pub y: B,
    pub w: B,
    /// The norm's scale a column, and its epsilon.
    pub scale: B,
    pub eps: f32,
    pub down: B,
    pub up: B,
    pub inject: B,
    pub streams: usize,
}

impl<B> HyperBoundary<B> {
    /// Each buffer as `by` names it.
    pub(crate) fn renamed<C, E>(
        self,
        mut by: impl FnMut(B) -> Result<C, E>,
    ) -> Result<HyperBoundary<C>, E> {
        Ok(HyperBoundary {
            x: by(self.x)?,
            y: by(self.y)?,
            w: by(self.w)?,
            scale: by(self.scale)?,
            eps: self.eps,
            down: by(self.down)?,
            up: by(self.up)?,
            inject: by(self.inject)?,
            streams: self.streams,
        })
    }
}
