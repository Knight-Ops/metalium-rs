//! [`MatmulOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::{BufferOps, MatmulOps, PlacementOps};
use crate::server::{Batch, BufferId, MatmulArg};
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, Elem, ResultAs};

impl<T: Transport> MatmulOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn matmul_dram(
        &mut self,
        a: MatmulArg,
        b: MatmulArg,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, b, self.fidelity, Elem::F32)
    }
    fn matmul_dram_as(
        &mut self,
        a: MatmulArg,
        b: MatmulArg,
        out: ResultAs,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if out.elem != Elem::BFP8 {
            return self.product(a, b, self.fidelity, out.elem);
        }
        // A split weight's parts gather in F32 or BF16: stored once whole.
        let (c, _) = self.product(a, b, self.fidelity, Elem::F32)?;
        let stored = self.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8));
        self.free(c);
        stored
    }
    fn matmul_dram_at(
        &mut self,
        a: MatmulArg,
        b: MatmulArg,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, b, fidelity, Elem::F32)
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let layout = BatchedLayout::STACKED;
        self.batched(a, b, Batch { items, mkn, layout }, fidelity)
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.matmul_dram_batched_at(a, b, items, mkn, self.fidelity)
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.batched(a, b, Batch { items, mkn, layout }, self.fidelity)
    }
}

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// Each card's own heads of a `B` placed by heads, or the whole batch on both cards.
    fn batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        batch: Batch<'_>,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, batch, fidelity);
        }
        let (how, budget) = ((self.route, fidelity).into(), self.budget);
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(s, m.id(a)?, m.id(b)?, batch, how, budget)
        })
    }
}
