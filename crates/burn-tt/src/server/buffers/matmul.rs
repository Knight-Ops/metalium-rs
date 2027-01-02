//! Matrix products.

use crate::error::TtError;
use crate::server::{Batch, BufferId, DramBuffers, MatmulArg};
use tt_kernels::matmul::{Arithmetic, SrcRoute};
use tt_kernels::session::Session;
use tt_kernels::tensor::{BatchedProduct, Elem, Operand, ResultAs};

impl DramBuffers {
    pub fn matmul<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: MatmulArg,
        b: MatmulArg,
        how: Arithmetic,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.matmul_as(s, a, b, how, budget, Elem::F32.into())
    }

    /// [`DramBuffers::matmul`] with a result of `out` (F32, or BF16: `Session::matmul_dram_as`).
    /// A BF16 result the session has no schedule for (`K` blocked through the result) is the F32
    /// product narrowed, which it is bit for bit. One of a weight held by halves rounds ties to even.
    pub fn matmul_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: MatmulArg,
        b: MatmulArg,
        how: Arithmetic,
        budget: u64,
        out: ResultAs,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(&h) = self.halves.get(&b.id) {
            if a.transposed || b.transposed {
                return Err(self.halves_refused(b.id));
            }
            let (ta, lo, hi) = (
                self.operand(a.id)?,
                self.operand(h[0])?,
                self.operand(h[1])?,
            );
            if ta.rows > 32 {
                return Err(self.halves_refused(b.id));
            }
            let c = s
                .matmul_dram_halves_as(&ta, [&lo, &hi], how, budget, out.elem)
                .map_err(TtError::from)?;
            return Ok(self.insert_any(c));
        }
        let (ta, tb) = (self.operand(a.id)?, self.operand(b.id)?);
        // A packed operand's values are exact in either `Src` type: its edge picks the route.
        let route = match (ta.elem, tb.elem) {
            (Elem::Packed(_), _) | (_, Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
            _ => how.route,
        };
        let product = |s: &mut Session<T>, out: ResultAs| {
            s.matmul_dram_as(
                Operand::new(&ta, a.transposed),
                Operand::new(&tb, b.transposed),
                (route, how.fidelity),
                budget,
                out,
            )
        };
        let c = match product(s, out) {
            Err(tt_kernels::tensor::TensorError::NarrowKBlocks(_)) if out.elem == Elem::BF16 => {
                let wide = product(s, Elem::F32.into()).map_err(TtError::from)?;
                let narrowed = s.bf16_from_sums(&wide, out.rounding);
                let _ = s.free(wide);
                narrowed
            }
            c => c,
        };
        Ok(self.insert_any(c.map_err(TtError::from)?))
    }

    pub fn matmul_batched<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        Batch { items, mkn, layout }: Batch<'_>,
        how: Arithmetic,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // A BF16 `B` (a BF16 KV cache) is read as it lies, its edge picking the route.
        let (ta, tb) = (self.get(a)?.clone(), self.operand(b)?);
        let product = BatchedProduct {
            a: &ta,
            b: &tb,
            items,
            mkn,
            how,
        };
        let c = s
            .matmul_dram_batched_with(product, layout, budget)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }
}
