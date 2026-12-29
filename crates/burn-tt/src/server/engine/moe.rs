//! [`MoeOps`]: mixtures of experts.

use crate::error::TtError;
use crate::server::{one_card_unused, unsupported, BufferId, GroupedFilter, SessionBacked, Zeros};
use tt_kernels::matmul::Fidelity;
use tt_kernels::tensor::Elem;

/// A mixture of experts' products and route tables, and the fused stages of its layers' streams.
pub trait MoeOps {
    /// A routed product: `a` against the blocks of `b` that `ids`' row names
    /// (`tt_kernels::session::Session::matmul_routed`), at `fidelity` or the engine's own.
    #[allow(clippy::too_many_arguments)]
    fn matmul_routed(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _ids: BufferId,
        _row_k: [usize; 2],
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Routed products of `a` against several matrices `bs` of one shape as one joined op, a
    /// result each in `bs`' order (`tt_kernels::session::Session::matmul_routed_many`;
    /// `docs/guide/mixture-of-experts.md`), at `fidelity` or the engine's own.
    #[allow(clippy::too_many_arguments)]
    fn matmul_routed_many(
        &mut self,
        _a: BufferId,
        _bs: &[BufferId],
        _ids: BufferId,
        _row_k: [usize; 2],
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// A grouped product: `a`'s tile rows are pages, page `p` against the block of `b` that row
    /// `p` of `pid` names (`tt_kernels::session::Session::matmul_grouped_skipping`), at
    /// `fidelity` or the engine's own; pages naming `skip` or past it hold no tokens and read
    /// nothing (`docs/guide/mixture-of-experts.md`).
    #[allow(clippy::too_many_arguments)]
    fn matmul_grouped(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _pid: BufferId,
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
        _skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`MoeOps::matmul_grouped`] with its result's rows laid dense
    /// (`tt_kernels::session::Session::matmul_grouped_dense`): the slots, as a buffer of their own
    /// shape, for [`MoeOps::select_dense`].
    #[allow(clippy::too_many_arguments)]
    fn matmul_grouped_dense(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _pid: BufferId,
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
        _skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of the `[rows, cols]` table whose dense rows are `slots`
    /// ([`MoeOps::matmul_grouped_dense`]) chosen by the resident `[1, n]` I32 `indices`
    /// (`tt_kernels::session::Session::select_dense`).
    fn select_dense(
        &mut self,
        _slots: BufferId,
        _table: [usize; 2],
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The MoE combine as one op (`tt_kernels::session::Session::combine_dense`): the sum, in
    /// pick order from the first, of the rows `picks` (a resident `[t, k]` I32 buffer) names of
    /// the `[rows, cols]` table whose dense rows are `slots` ([`MoeOps::matmul_grouped_dense`]).
    fn combine_dense(
        &mut self,
        _slots: BufferId,
        _table: [usize; 2],
        _picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Fused L1-resident grouped MoE expert-page stage
    /// (`tt_kernels::session::Session::moe_grouped_fused`): gathers `x` rows, runs `gate`, `up`,
    /// `silu(g) * u * wp`, and `down` wholly in L1, writing dense rows consumed unchanged by
    /// [`MoeOps::combine_dense`].
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_fused(
        &mut self,
        _x: BufferId,
        _page_rows: BufferId,
        _wp: BufferId,
        _gate: BufferId,
        _up: BufferId,
        _down: BufferId,
        _pid: BufferId,
        _block: usize,
        _fidelity: Option<Fidelity>,
        _h_bf16: bool,
        _skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Fused L1-resident hyper-connection write + grouped RMSNorm (`Session::hyper_write_norm`):
    /// returns `[x_next, xn]`.
    fn hyper_write_norm(
        &mut self,
        _x: BufferId,
        _y: BufferId,
        _w: BufferId,
        _scale: BufferId,
        _streams: usize,
        _eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// What lies between two products of a stream with sandwich norms (`Session::sum_norm_add`):
    /// `ids` its two parts, the stream, the scale and, with `then`, the next norm's scale; `[y]` or
    /// `[y, normed]`.
    fn sum_norm_add(
        &mut self,
        _ids: &[BufferId],
        _eps: [f32; 2],
        _then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// A filter of two taps over blocks of rows, its coefficients a group of columns'
    /// (`Session::grouped_filter`): `ids` the projected coefficients, the fixed ones of each tap,
    /// the stream added where `shape` has one, and the one or two parts filtered.
    fn grouped_filter(
        &mut self,
        _ids: &[BufferId],
        _shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Fused L1-resident hyper-connection read mix (`Session::hyper_read_mix`).
    fn hyper_read_mix(
        &mut self,
        _m_low: BufferId,
        _w_up: BufferId,
        _xn: BufferId,
        _streams: usize,
        _fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A chunk's route table (`tt_kernels::session::Session::route_pages`): `ids`
    /// (`[t, k]` I32, each row's experts distinct) counting-sorted by expert into pages of up to
    /// 32 picks, over `experts` experts laid out as `halves` says (two halves each
    /// closed by a zero block, which unused pages name, or plain). Four results, I32: the pages'
    /// expert blocks `[P, 1]`, the slots' token rows and flat picks `[1, 32 P]`, and each pick's
    /// slot `[t, k]` (a pick not on this card the last slot, never used). On experts dealt by
    /// expert, each card's own.
    fn route_pages(
        &mut self,
        _ids: BufferId,
        _experts: usize,
        _zeros: Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> MoeOps for E {
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity());
        let (bufs, session) = self.resident()?;
        bufs.matmul_routed(session, a, b, ids, row_k, block, mode, f)
    }
    fn matmul_routed_many(
        &mut self,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let f = fidelity.unwrap_or(self.fidelity());
        let (bufs, session) = self.resident()?;
        bufs.matmul_routed_many(session, a, bs, ids, row_k, block, mode, f)
    }
    fn matmul_grouped(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity());
        let (bufs, session) = self.resident()?;
        bufs.matmul_grouped(session, a, b, pid, block, mode, f, skip)
    }
    fn matmul_grouped_dense(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity());
        let (bufs, session) = self.resident()?;
        bufs.matmul_grouped_dense(session, a, b, pid, block, mode, f, skip)
    }
    fn select_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.select_dense(session, slots, table, indices)
    }
    fn combine_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.combine_dense(session, slots, table, picks)
    }
    fn moe_grouped_fused(
        &mut self,
        x: BufferId,
        page_rows: BufferId,
        wp: BufferId,
        gate: BufferId,
        up: BufferId,
        down: BufferId,
        pid: BufferId,
        block: usize,
        fidelity: Option<Fidelity>,
        h_bf16: bool,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity());
        let (bufs, session) = self.resident()?;
        bufs.moe_grouped_fused(
            session, x, page_rows, wp, gate, up, down, pid, block, f, h_bf16, skip,
        )
    }
    fn hyper_write_norm(
        &mut self,
        x: BufferId,
        y: BufferId,
        w: BufferId,
        scale: BufferId,
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.hyper_write_norm(session, x, y, w, scale, streams, eps)
    }
    fn sum_norm_add(
        &mut self,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.sum_norm_add(session, ids, eps, then)
    }
    fn grouped_filter(
        &mut self,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.grouped_filter(session, ids, shape)
    }
    fn hyper_read_mix(
        &mut self,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity());
        let (bufs, session) = self.resident()?;
        bufs.hyper_read_mix(session, m_low, w_up, xn, streams, f)
    }
    fn route_pages(
        &mut self,
        ids: BufferId,
        experts: usize,
        zeros: Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (bufs, session) = self.resident()?;
        let at = (zeros == Zeros::Halves).then_some(experts / 2);
        bufs.route_pages(session, ids, experts, one_card_unused(zeros), at)
    }
}
