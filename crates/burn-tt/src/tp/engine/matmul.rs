//! [`MatmulOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::{BufferOps, MatmulOps, PlacementOps};
use crate::server::BufferId;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, Elem};

impl<T: Transport> MatmulOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, self.fidelity, Elem::F32)
    }
    fn matmul_dram_as(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if out != Elem::BFP8 {
            return self.product(a, ta, b, tb, self.fidelity, out);
        }
        // A split weight's parts gather in F32 or BF16: stored once whole.
        let (c, _) = self.product(a, ta, b, tb, self.fidelity, Elem::F32)?;
        let stored = self.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8));
        self.free(c);
        stored
    }
    fn matmul_dram_at(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, fidelity, Elem::F32)
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, items, mkn, fidelity, BatchedLayout::STACKED);
        }
        let (route, budget) = (self.route, self.budget);
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                BatchedLayout::STACKED,
            )
        })
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let fidelity = self.fidelity;
        self.matmul_dram_batched_at(a, b, items, mkn, fidelity)
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, items, mkn, fidelity, layout);
        }
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                layout,
            )
        })
    }
}
