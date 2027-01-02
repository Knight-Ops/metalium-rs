//! The fused mixture-of-experts and hyper-connection ops.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::moe_fused::Experts;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Fused L1-resident grouped MoE expert-page stage (Slice 1): gathers each page's 32 token
    /// rows from `x` via `dense_rows(x)` + `SelectRowsWord::dense` + `op::TILIZE` directly into L1,
    /// runs `gate`, `up`, `silu(g) * u * wp` (F32 or BF16 `h_page`), and `down` wholly in L1
    /// with zero GDDR round-trips for `xp`, `g`, `u`, `h`, writing dense output rows consumed
    /// unchanged by [`Session::combine_dense`].
    pub fn moe_grouped_fused(
        &mut self,
        x: &DramTensor,
        of: Experts<'_>,
        fidelity: Fidelity,
        h_elem: tensor::Elem,
    ) -> Result<crate::index::DenseRows, TensorError> {
        if x.cols % 32 != 0 && x.pad() != tensor::Pad::Zero {
            return Err(TensorError::Shape(format!(
                "moe_grouped_fused: ragged x cols {} require Pad::Zero, got {:?}",
                x.cols,
                x.pad()
            )));
        }
        let dense_x = self.dense_rows(x)?;
        let res = self.moe_grouped_fused_from_dense(&dense_x, of, fidelity, h_elem);
        let _ = self.free(dense_x.into_slots());
        res
    }

    /// [`Session::moe_grouped_fused`] reading `x` from an already-built [`crate::index::DenseRows`].
    fn moe_grouped_fused_from_dense(
        &mut self,
        dense_x: &crate::index::DenseRows,
        of: Experts<'_>,
        fidelity: Fidelity,
        h_elem: tensor::Elem,
    ) -> Result<crate::index::DenseRows, TensorError> {
        let h_out = tensor::product_out(h_elem.into(), "moe_grouped_fused h_elem")?;
        let route_gu = SrcRoute::edges(tt_isa::format::TileFormat::FP32, of.gate.format())
            .ok_or_else(|| {
                TensorError::Shape(format!(
                    "moe_grouped_fused gate format {:?}: no gather reads it",
                    of.gate.format()
                ))
            })?;
        let down_a_fmt = match h_out {
            crate::matmul::Out::Bf16
            | crate::matmul::Out::Bf16TiesAway
            | crate::matmul::Out::Bf16Unrounded => tt_isa::format::TileFormat::BF16,
            crate::matmul::Out::Bfp8 => tt_isa::format::TileFormat::BFP8,
            crate::matmul::Out::Fp32 | crate::matmul::Out::Bf16AsFp32 => {
                tt_isa::format::TileFormat::FP32
            }
        };
        let route_down = SrcRoute::edges(down_a_fmt, of.down.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "moe_grouped_fused down formats ({down_a_fmt:?}, {:?}): no gather reads them",
                of.down.format()
            ))
        })?;
        let how_gu = self.arithmetic(route_gu, fidelity);
        let how_down = self.arithmetic(route_down, fidelity);
        let units = self.units.len().max(1);
        let how = self.rows_write();
        let pages = of.page_rows.cols / 32;
        let tiles = self.reuse_tiles(units);
        let shared = self.shared_pages(of, &tiles)?;
        let tensor::Work { out: c, jobs, desc } = self.dram_state().and_then(|d| {
            let asked = crate::moe_fused::GroupedMoe {
                dense_x: dense_x.slots(),
                x_rows: dense_x.rows,
                of,
                how_gu,
                how_down,
                h_out,
                write: how,
                shared: shared.as_ref().map(|s| (s, &tiles[..])),
            };
            crate::moe_fused::moe_grouped_fused(&mut d.alloc, &asked, units)
        })?;
        let rows = pages * 32;
        let cols = of.down.cols;
        self.note_flops(
            2 * rows as u64 * (2 * dense_x.cols as u64 * (of.block * 32) as u64),
            Some(how_gu.fidelity),
        );
        self.note_flops(
            2 * rows as u64 * (of.block * 32) as u64 * cols as u64,
            Some(how_down.fidelity),
        );
        self.submit_jobs_on(jobs, desc, units.min(pages), RESET_BUDGET)?;
        c.set_pad(tensor::Pad::Undefined);
        crate::index::DenseRows::new(c, rows, cols, tensor::Pad::Zero)
    }

    /// Which of `of`'s pages take their expert's weights from the page before
    /// ([`crate::route::jobs::shared_pages`]), where the units at `tiles` may: the pages of a group lie on
    /// neighbouring units of one round only where the units are whole groups.
    fn shared_pages(
        &mut self,
        of: Experts<'_>,
        tiles: &[(u8, u8)],
    ) -> Result<Option<DramTensor>, TensorError> {
        let (units, pages) = (self.units.len(), of.page_rows.cols / 32);
        let bound = of.gate.grid()[1] / of.block.max(1);
        let group = crate::moe_fused::SHARED;
        // A page that copies names no block to read: only a product that skips such pages takes one.
        let none = of.skip.filter(|&skip| skip == bound);
        let whole = tiles.len() == units && units % group == 0 && units <= pages;
        let Some(none) = none.filter(|_| whole) else {
            return Ok(None);
        };
        let tensor::Work { out, jobs, desc } = self.dram_state().and_then(|d| {
            crate::route::jobs::shared_pages(&mut d.alloc, of.pid, none as u32, group)
        })?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(Some(out))
    }

    /// Fused L1-resident hyper-connection write + grouped RMSNorm (`Slice 2`): computes
    /// `x_next = x + w_s * y` and `xn = rms_norm_grouped(x_next, scale, H, eps)` keeping `x_next`
    /// wholly in L1 between the two phases (zero GDDR read-back of `x_next`).
    pub fn hyper_write_norm(
        &mut self,
        x: &DramTensor,
        y: &DramTensor,
        w: &DramTensor,
        scale: &DramTensor,
        streams: usize,
        eps: f32,
    ) -> Result<(DramTensor, DramTensor), TensorError> {
        let units = self.units.len().max(1);
        let packed = self.kept_packed_row(scale)?;
        let scale = crate::hyper_fused::ScaleRow::new(scale, packed.as_ref());
        let work = self.dram_state().and_then(|d| {
            let write = crate::hyper_fused::Residual { y, w };
            crate::hyper_fused::hyper_write_norm(&mut d.alloc, x, write, scale, streams, eps, units)
        })?;
        let (x_next, xn) = self.submit_norm(work)?;
        Ok((x_next.expect("a write's streams"), xn))
    }

    /// Queue a streamed norm ([`crate::hyper_fused::NormWork`]) and its tail, if any.
    pub(super) fn submit_norm(
        &mut self,
        work: crate::hyper_fused::NormWork,
    ) -> Result<(Option<DramTensor>, DramTensor), TensorError> {
        let crate::hyper_fused::NormWork {
            x_next,
            xn,
            jobs,
            desc,
            tail,
        } = work;
        let active = jobs.len();
        let mut queued = self.submit_jobs_on(jobs, desc, active, RESET_BUDGET);
        if let Some(tail) = tail {
            if queued.is_ok() {
                let active = tail.jobs.len();
                crate::l1::note_planned(tail.planned);
                queued = self.submit_jobs_on(tail.jobs, tail.desc, active, RESET_BUDGET);
            }
            // Freed also where the tail was not queued.
            let freed = self.free(tail.stats);
            queued = queued.and(freed);
        }
        queued?;
        for t in x_next.iter().chain([&xn]) {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((x_next, xn))
    }

    /// Fused L1-resident hyper-connection read mix (`Slice 2`): computes
    /// `mean_s(sigmoid(m_low @ w_up_s) * xn_s)` keeping `W_up` for all `S` streams, `m_low`,
    /// `logits`, and the running sum wholly in L1.
    pub fn hyper_read_mix(
        &mut self,
        m_low: &DramTensor,
        w_up: &DramTensor,
        xn: &DramTensor,
        streams: usize,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        let route =
            SrcRoute::edges(tt_isa::format::TileFormat::FP32, w_up.format()).ok_or_else(|| {
                TensorError::Shape(format!(
                    "hyper_read_mix w_up format {:?}: no gather reads it",
                    w_up.format()
                ))
            })?;
        let fidelity = self.arithmetic(route, fidelity).fidelity;
        let units = self.units.len().max(1);
        let crate::hyper_fused::ReadMixWork { out, jobs, desc } =
            self.dram_state().and_then(|d| {
                crate::hyper_fused::hyper_read_mix(
                    &mut d.alloc,
                    m_low,
                    w_up,
                    xn,
                    streams,
                    (route, fidelity).into(),
                    units,
                )
            })?;
        let active = jobs.len();
        let rows = m_low.rows;
        let h_cols = xn.cols / streams.max(1);
        self.note_flops(
            2 * rows as u64 * m_low.cols as u64 * xn.cols as u64,
            Some(fidelity),
        );
        self.submit_jobs_on(jobs, desc, active, RESET_BUDGET)?;
        let _ = h_cols;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// A hyper-connection's boundary of a few rows as one op: `x_next = x + w_s y`, its grouped RMSNorm
    /// `xn` (`scale`, `eps`), `mixed = mean_s(sigmoid(silu(xn down / S) up) xn)` and the next weights
    /// `2 sigmoid(xn inject / S)`. `None` where it does not take the shapes or the units
    /// (`hyper_fused::boundary`). Its bits are not those of the ops it stands for (ADR 0008).
    pub fn hyper_boundary(
        &mut self,
        streams: crate::hyper_fused::Streams<'_>,
        weights: crate::hyper_fused::ReadWeights<'_>,
        fidelity: Fidelity,
    ) -> Result<Option<[DramTensor; 3]>, TensorError> {
        use crate::hyper_fused::{
            boundary, Boundary, BoundaryWork, ReadWeights, Residual, Streams,
        };
        let Streams { x, y, w, count } = streams;
        let ReadWeights {
            scale,
            eps,
            down,
            up,
            inject,
        } = weights;
        let tiles = self.reuse_tiles(self.units.len());
        let route = |t: &DramTensor| {
            SrcRoute::edges(tt_isa::format::TileFormat::FP32, t.format())
                .map(|route| self.arithmetic(route, fidelity))
        };
        let (Some(narrow), Some(wide)) = (route(down), route(up)) else {
            return Ok(None);
        };
        if tiles.is_empty() || inject.format() != down.format() {
            return Ok(None);
        }
        let asked = Boundary {
            x,
            write: Residual { y, w },
            scale: (scale, eps),
            down,
            up,
            inject,
            streams: count,
            how: [narrow, wide],
        };
        let Some(BoundaryWork {
            x_next,
            mixed,
            w_next,
            jobs,
            desc,
        }) = boundary(&mut self.dram_state()?.alloc, &asked, &tiles)?
        else {
            return Ok(None);
        };
        let units = jobs.len();
        self.writing_arena(|s| s.submit_jobs_on(jobs, desc, units, RESET_BUDGET))?;
        for (by, how) in [(down.cols + inject.cols, narrow), (up.rows, wide)] {
            let products = 2 * (x.rows * x.cols * by) as u64;
            self.note_flops(products, Some(how.fidelity));
        }
        let made = [x_next, mixed, w_next];
        for t in &made {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok(Some(made))
    }

    /// One round of sums over units and nothing else (`crate::hub_sums`): for its gate and its time.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    pub fn probe_hub_sums(
        &mut self,
        parts: &DramTensor,
        sums: usize,
        round: crate::HubRound,
    ) -> Result<DramTensor, TensorError> {
        let tiles = self.reuse_tiles(self.units.len());
        let (work, units) = self.dram_state().and_then(|d| {
            crate::hub_sums::meter::round(&mut d.alloc, parts, sums, &tiles, round)
        })?;
        let out = self.writing_arena(|s| s.execute_on(work, units, RESET_BUDGET))?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Whether [`Session::probe_hub_sums`]'s sums land where their readers do not take them.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    pub fn probe_hub_misroute(on: bool) {
        crate::hub_sums::probe_misroute(on);
    }
}
