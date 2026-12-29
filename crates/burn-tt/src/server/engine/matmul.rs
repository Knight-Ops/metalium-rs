//! [`MatmulOps`]: products of resident matrices.

use crate::error::TtError;
use crate::server::engine::{BufferOps, PlacementOps};
use crate::server::{unsupported, BufferId};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::BatchedLayout;
use tt_kernels::tensor::{Block, Elem};

/// Products of resident matrices.
pub trait MatmulOps: BufferOps + PlacementOps {
    /// `op(A) @ op(B)`, each operand transposed if asked and in its own storage format (F32,
    /// BF16, BFP: one product for every pair, `Session::matmul_dram`), result left on the device as
    /// F32, as `(id, [rows, cols])`.
    fn matmul_dram(
        &mut self,
        _a: BufferId,
        _a_transposed: bool,
        _b: BufferId,
        _b_transposed: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`MatmulOps::matmul_dram`] with a result of `out`: BF16 (native BF16 arithmetic),
    /// the F32 product narrowed once, ties-even (`Session::bf16_from_f32`'s rounding), or BFP8, the
    /// F32 product stored so (`Session::bfp_from_f32`'s). An engine with its own native product
    /// (`Session::matmul_dram_as`, bit for bit this) takes it; the default runs the composition.
    fn matmul_dram_as(
        &mut self,
        a: BufferId,
        a_transposed: bool,
        b: BufferId,
        b_transposed: bool,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (c, dims) = self.matmul_dram(a, a_transposed, b, b_transposed)?;
        let out = match out {
            Elem::F32 => return Ok((c, dims)),
            Elem::BFP8 => self.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8)),
            _ => self.cast_float(c, true),
        };
        self.free(c);
        out
    }
    /// [`MatmulOps::matmul_dram`] at `fidelity` in place of the engine's own
    /// (`MatmulMode::Accurate` multiplies integer slices at `Fidelity::Lo`). An engine that cannot
    /// refuses.
    fn matmul_dram_at(
        &mut self,
        _a: BufferId,
        _a_transposed: bool,
        _b: BufferId,
        _b_transposed: bool,
        _fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`MatmulOps::matmul_dram_batched`] at `fidelity`; see [`MatmulOps::matmul_dram_at`].
    fn matmul_dram_batched_at(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _items: &[(Block, Block)],
        _mkn: [usize; 3],
        _fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `op(A_i) @ op(B_i)` for each pair of blocks of `a` and `b` in `items`,
    /// every product `mkn`, stacked into one `[items.len() m, n]` result left
    /// on the device (`Session::matmul_dram_batched`).
    fn matmul_dram_batched(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _items: &[(Block, Block)],
        _mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`MatmulOps::matmul_dram_batched`] with the left operand, the output or
    /// both a product per whole tile rows (`Session::matmul_dram_batched_with`).
    fn matmul_dram_batched_layout(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _items: &[(Block, Block)],
        _mkn: [usize; 3],
        _layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}
