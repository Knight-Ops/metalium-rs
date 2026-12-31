//! Element-wise ops whose number is an operand, and the numbers they read.

use tt_device::Transport;

use crate::session::{Session, RESET_BUDGET};
use crate::sfpu::SfpuOp;
use crate::tensor::{
    BlockOperand, DramTensor, Elem, Eltwise, Number, NumberPadding, Numbers, OpPadding, TensorError,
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

    /// `values` in GDDR, in one tensor, for the ops of a step to read each its own ([`Numbers::at`]).
    pub fn numbers(&mut self, values: &[f32]) -> Result<Numbers, TensorError> {
        let [rows, cols] = Numbers::dims(values.len());
        let filled = self.upload_bits(&Numbers::datums(values), rows, cols, Elem::F32)?;
        Ok(Numbers::of_filled(filled))
    }

    /// Make `n` the numbers `values`, as many as it has, in one transfer: as [`Session::write_number`] does one.
    pub fn write_numbers(&mut self, n: &Numbers, values: &[f32]) -> Result<(), TensorError> {
        if values.len() != n.count() {
            return Err(TensorError::Shape(format!(
                "{} values for {} numbers",
                values.len(),
                n.count()
            )));
        }
        self.write_bits(n.tensor(), &Numbers::datums(values))
    }

    /// `a (op) n`, `kind` an element-wise op with a number built in (`kind::ADD_SCALAR`, `kind::MUL_SCALAR`,
    /// `kind_sfpu::DIV_SCALAR`; another is refused): bit for bit [`Session::eltwise_blocks_as`] of
    /// `kind` and the number `n` holds when the op runs, by the same programs whatever that is. `a` is
    /// F32 (a BF16 one is widened first), `out` as there.
    pub fn eltwise_with_number(
        &mut self,
        kind: SfpuOp,
        a: BlockOperand<'_>,
        n: &Number,
        out: Option<Elem>,
    ) -> Result<DramTensor, TensorError> {
        let kind = Eltwise {
            kind,
            scalar: 0.0,
            scalar2: 0.0,
        }
        .in_mode(self.settings.math)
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
