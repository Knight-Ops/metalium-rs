//! [`RoundedOps`]: results rounded to BF16.

use crate::error::TtError;
use crate::server::engine::{BufferOps, EltwiseOps, ReduceOps};
use crate::server::{BlockArg, BufferId, Float, Rounding};

/// Ops whose F32 result is rounded once to BF16 on its way out. The defaults run the op, then
/// [`BufferOps::cast_float`]: bit for bit the native forms.
pub trait RoundedOps: BufferOps + EltwiseOps + ReduceOps {
    /// [`ReduceOps::rms_norm`], its F32 result rounded once where `out` is BF16
    /// (`Session::rms_norm_as`). The default runs the composition, the norm then
    /// [`BufferOps::cast_float`]: bit for bit the native one.
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        out: Float,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (wide, dims) = self.rms_norm(a, gamma, eps)?;
        if out == Float::F32 {
            return Ok((wide, dims));
        }
        let narrow = self.cast_float(wide, out);
        self.free(wide);
        narrow
    }
    /// [`EltwiseOps::eltwise_op`], its F32 result rounded as `round` says
    /// (`Session::eltwise3_as`). The default runs the composition, the op then
    /// [`BufferOps::cast_float`]: bit for bit the native one.
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        round: Rounding,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (wide, dims) = self.eltwise_op(op, a, b, c)?;
        if round == Rounding::None {
            return Ok((wide, dims));
        }
        let narrow = self.cast_float(wide, Float::Bf16);
        self.free(wide);
        narrow
    }
    /// [`EltwiseOps::eltwise_blocks`] as [`RoundedOps::eltwise_op_as`] takes it.
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        round: Rounding,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (wide, dims) = self.eltwise_blocks(op, a, b, c)?;
        if round == Rounding::None {
            return Ok((wide, dims));
        }
        let narrow = self.cast_float(wide, Float::Bf16);
        self.free(wide);
        narrow
    }
}
