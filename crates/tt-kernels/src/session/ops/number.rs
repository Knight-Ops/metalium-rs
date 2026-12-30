//! Element-wise ops whose number is an operand, and the numbers they read.

use tt_device::Transport;

use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{
    BlockOperand, DramTensor, Elem, Eltwise, Number, NumberPadding, OpPadding, TensorError,
};

impl<T: Transport> Session<T> {
    /// `v` in GDDR, for ops to read ([`Session::eltwise_with_number`]).
    pub fn number(&mut self, v: f32) -> Result<Number, TensorError> {
        let [rows, cols] = Number::DIMS;
        let filled = self.upload_bits(&Number::datums(v), rows, cols, Elem::F32)?;
        Ok(Number::of_filled(filled))
    }

    /// Make `n` the number `v`, for the ops queued after this and for every later replay of a trace that reads it.
    /// Refused inside a capture, as any write by the host is.
    pub fn write_number(&mut self, n: &Number, v: f32) -> Result<(), TensorError> {
        self.write_bits(n.tensor(), &Number::datums(v))
    }

    /// `a (op) n`, `kind` an element-wise op with a number built in (`kind::ADD_SCALAR`, `kind::MUL_SCALAR`,
    /// `kind_sfpu::DIV_SCALAR`; another is refused): bit for bit [`Session::eltwise_blocks_as`] of
    /// `kind` and the number `n` holds when the op runs, by the same programs whatever that is. `a` is
    /// F32 (a BF16 one is widened first), `out` as there.
    pub fn eltwise_with_number(
        &mut self,
        kind: u32,
        a: BlockOperand<'_>,
        n: &Number,
        out: Option<Elem>,
    ) -> Result<DramTensor, TensorError> {
        let kind = Eltwise {
            kind,
            scalar: 0.0,
            scalar2: 0.0,
        }
        .in_mode(self.math)
        .kind;
        let units = self.spread_for(a.dims[0].div_ceil(32) * a.dims[1].div_ceil(32));
        let overlap = self.overlap();
        let mut op = crate::tile_op::eltwise_with_number(kind, a, n, out)?;
        let work = op.build(&mut self.dram_state()?.alloc, units, overlap)?;
        let made = self.execute_on(work, units, RESET_BUDGET)?;
        made.set_pad(NumberPadding.produces(&[a.tensor, n.tensor()]));
        Ok(made)
    }
}
