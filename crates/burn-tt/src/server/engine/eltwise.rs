//! [`EltwiseOps`]: element-wise arithmetic.

use crate::error::TtError;
use crate::server::{unsupported, BlockArg, BufferId, Float, PowArg, SessionBacked};
use tt_kernels::sfpu::SfpuOp;

/// Element-wise arithmetic.
pub trait EltwiseOps {
    /// [`EltwiseOps::eltwise_op`] where `b` or `c` is a column-block operand of `spread`'s tiles
    /// a block (`Session::eltwise3_spread`).
    fn eltwise_spread(
        &mut self,
        _op: tt_kernels::tensor::Eltwise,
        _a: BufferId,
        _b: Option<BufferId>,
        _c: Option<BufferId>,
        _spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Element-wise `a (kind) b` or `a (kind) scalar` (`tt_kernels::kind`),
    /// result left on the device.
    fn eltwise(
        &mut self,
        _kind: SfpuOp,
        _scalar: f32,
        _a: BufferId,
        _b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`EltwiseOps::eltwise`] with the whole op -- both its scalars -- and a
    /// ternary op's third operand. An engine without its own forwards what
    /// the plain form carries.
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if op.scalar2 != 0.0 || c.is_some() {
            return Err(unsupported());
        }
        self.eltwise(op.kind, op.scalar, a, b)
    }
    /// [`EltwiseOps::eltwise_op`] over blocks of resident F32 buffers
    /// (`Session::eltwise_blocks`): each operand read where it lies, the
    /// result a new buffer of `a`'s block's dims.
    fn eltwise_blocks(
        &mut self,
        _op: tt_kernels::tensor::Eltwise,
        _a: BlockArg,
        _b: Option<BlockArg>,
        _c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rotary position embedding as one op (`tt_kernels::session::Session::rope`): `x cos +
    /// rotate(x) sin` over blocks whose columns are heads of `head` columns.
    fn rope_blocks(
        &mut self,
        _x: BlockArg,
        _cos: BlockArg,
        _sin: BlockArg,
        _head: usize,
        _out: Float,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `x^y` as `powf` (`tt_kernels::session::Session::pow`), result on the
    /// device.
    fn pow(&mut self, _x: BufferId, _y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> EltwiseOps for E {
    fn eltwise_spread(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.eltwise_spread(session, op, a, b, c, spread)
    }
    fn eltwise(
        &mut self,
        kind: SfpuOp,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.eltwise(session, kind, scalar, a, b)
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.eltwise_op(session, op, a, b, c)
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.eltwise_blocks(session, op, a, b, c)
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        out: Float,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.rope_blocks(session, x, cos, sin, head, out)
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.pow(session, x, y)
    }
}
