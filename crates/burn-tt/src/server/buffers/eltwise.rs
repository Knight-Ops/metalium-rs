//! Element-wise ops, over whole buffers and over blocks.

use crate::error::TtError;
use crate::server::{unsupported, BlockArg, BufferId, DramBuffers, PowArg};
use tt_kernels::matmul::Fidelity;
use tt_kernels::matrix_eltwise::{ElementwiseMode, MatrixEltwiseOp, SrcPrecision};
use tt_kernels::session::Session;
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{Elem, Numbers};

impl DramBuffers {
    fn matrix_eltwise<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        precision: SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::kind;
        let operation = match op.kind {
            kind::ADD | kind::ADD_SCALAR => MatrixEltwiseOp::Add,
            kind::SUB => MatrixEltwiseOp::Sub,
            kind::MUL | kind::MUL_SCALAR => MatrixEltwiseOp::Mul,
            _ => return Err(unsupported()),
        };
        // The scalar, as a tile of its own.
        let scalar = |s: &mut Session<T>| s.metadata(&[op.scalar.to_bits()], [1, 1], Elem::F32);
        let made = match (self.bf16.get(&a), b) {
            (Some(ta), Some(b)) => {
                let tb = self.bf16.get(&b).ok_or_else(unsupported)?;
                s.matrix_eltwise_bf16(operation, ta, tb, fidelity)
            }
            (Some(ta), None) => {
                let wide = scalar(s)?;
                let made = s.bf16_from_f32(&wide).and_then(|tb| {
                    let made = s.matrix_eltwise_bf16(operation, ta, &tb, fidelity);
                    let _ = s.free_bf16(tb);
                    made
                });
                let _ = s.free(wide);
                made
            }
            (None, Some(b)) => {
                s.matrix_eltwise(operation, self.get(a)?, self.get(b)?, precision, fidelity)
            }
            (None, None) => {
                let ta = self.get(a)?;
                let tb = scalar(s)?;
                let made = s.matrix_eltwise(operation, ta, &tb, precision, fidelity);
                let _ = s.free(tb);
                made
            }
        };
        Ok(self.insert(made?))
    }

    pub fn pow<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        y: PowArg,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::session::PowExponent;
        let tx = self.get(x)?.clone();
        let ty = match y {
            PowArg::Tensor(b) | PowArg::Int(b) => Some(self.get(b)?.clone()),
            PowArg::Scalar(_) => None,
        };
        let exp = match (y, &ty) {
            (PowArg::Tensor(_), Some(t)) => PowExponent::Tensor(t),
            (PowArg::Int(_), Some(t)) => PowExponent::Int(t),
            (PowArg::Scalar(v), _) => PowExponent::Scalar(v),
            _ => unreachable!(),
        };
        let c = s.pow(&tx, exp).map_err(TtError::from)?;
        let dims = [c.rows, c.cols];
        self.next += 1;
        self.live.insert(self.next, c);
        Ok((self.next, dims))
    }

    pub fn eltwise_spread<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tb = b.map(|b| self.get(b).cloned()).transpose()?;
        let tc = c.map(|c| self.get(c).cloned()).transpose()?;
        let out = s
            .eltwise3_spread(op, &ta, tb.as_ref(), tc.as_ref(), spread)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn eltwise<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        kind: SfpuOp,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let op = tt_kernels::tensor::Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        };
        self.eltwise_op(s, op, a, b, None)
    }

    pub fn eltwise_op<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.eltwise_op_as(s, op, a, b, c, None)
    }

    /// [`DramBuffers::eltwise_op`] with its result's element type asked for
    /// (`Session::eltwise3_as`): BF16 rounds an F32 result once before its pack.
    pub fn eltwise_op_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        out: Option<Elem>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if c.is_none()
            && out.is_none()
            && matches!(
                op.kind,
                tt_kernels::kind::ADD
                    | tt_kernels::kind::SUB
                    | tt_kernels::kind::MUL
                    | tt_kernels::kind::ADD_SCALAR
                    | tt_kernels::kind::MUL_SCALAR
            )
        {
            if let ElementwiseMode::Matrix {
                precision,
                fidelity,
            } = self.elementwise
            {
                return self.matrix_eltwise(s, op, a, b, precision, fidelity);
            }
        }
        // BF16 buffers as they lie: an element-wise op on BF16 operands is its widened op
        // rounded once (`Session::eltwise3`), its result BF16.
        let ta = self.operand(a)?;
        let tb = b.map(|b| self.operand(b)).transpose()?;
        let tc = c.map(|c| self.operand(c)).transpose()?;
        let c = s
            .eltwise3_as(op, &ta, tb.as_ref(), tc.as_ref(), out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    pub fn eltwise_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.eltwise_blocks_as(s, op, a, b, c, None)
    }

    /// [`DramBuffers::eltwise_blocks`] with its result's element type asked for, as
    /// [`DramBuffers::eltwise_op_as`] takes it.
    pub fn eltwise_blocks_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        out: Option<Elem>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // BF16 buffers as they lie, as `eltwise_op` reads them.
        let (ta, tb, tc) = (
            self.operand(a.id)?,
            b.map(|b| self.operand(b.id)).transpose()?,
            c.map(|c| self.operand(c.id)).transpose()?,
        );
        fn block(
            t: &tt_kernels::tensor::DramTensor,
            x: BlockArg,
        ) -> tt_kernels::tensor::BlockOperand<'_> {
            tt_kernels::tensor::BlockOperand {
                tensor: t,
                at: x.at,
                dims: x.dims,
            }
        }
        let made = s
            .eltwise_blocks_as(
                op,
                block(&ta, a),
                tb.as_ref().zip(b).map(|(t, x)| block(t, x)),
                tc.as_ref().zip(c).map(|(t, x)| block(t, x)),
                out,
            )
            .map_err(TtError::from)?;
        Ok(self.insert_any(made))
    }

    /// `values` in one tensor, for the ops of a trace to read each its own.
    pub fn numbers<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let made = s.numbers(values).map_err(TtError::from)?;
        self.next += 1;
        self.numbers.insert(self.next, made);
        Ok((self.next, Numbers::dims(values.len())))
    }

    fn numbers_of(&self, id: BufferId) -> Result<&Numbers, TtError> {
        self.numbers
            .get(&id)
            .ok_or_else(|| TtError::Device(format!("no numbers {id}")))
    }

    pub fn write_numbers<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        values: &[f32],
    ) -> Result<(), TtError> {
        s.write_numbers(self.numbers_of(id)?, values)
            .map_err(TtError::from)
    }

    /// [`DramBuffers::eltwise_blocks_as`] of a `kind` with a number, which it reads: number `n.1` of those of `n.0`.
    /// A BF16 `a` is widened first, and its result rounded once: bit for bit the op with the number built in.
    pub fn eltwise_with_number<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        kind: SfpuOp,
        a: BlockArg,
        n: (BufferId, usize),
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let number = self.numbers_of(n.0)?.at(n.1).map_err(TtError::from)?;
        let narrow = self.is_bf16(a.id);
        let out = (narrow || bf16).then_some(Elem::BF16);
        let wide = match narrow {
            true => Some(self.cast_block(s, a, false)?.0),
            false => None,
        };
        let block = match wide {
            Some(id) => BlockArg {
                id,
                at: [0, 0],
                dims: a.dims,
            },
            None => a,
        };
        let operand = tt_kernels::tensor::BlockOperand {
            tensor: self.get(block.id)?,
            at: block.at,
            dims: block.dims,
        };
        let made = s.eltwise_with_number(kind, operand, &number, out);
        if let Some(id) = wide {
            self.free(s, id);
        }
        Ok(self.insert_any(made?))
    }

    pub fn rope_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let block = |b: BlockArg| -> Result<tt_kernels::tensor::BlockOperand<'_>, TtError> {
            Ok(tt_kernels::tensor::BlockOperand {
                tensor: self.get(b.id)?,
                at: b.at,
                dims: b.dims,
            })
        };
        let elem = match bf16 {
            true => tt_kernels::tensor::Elem::BF16,
            false => tt_kernels::tensor::Elem::F32,
        };
        let out = s
            .rope_as(block(x)?, block(cos)?, block(sin)?, head, elem)
            .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }
}
