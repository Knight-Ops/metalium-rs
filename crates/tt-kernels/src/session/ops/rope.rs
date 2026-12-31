//! Rotary position embedding.

use tt_device::Transport;

use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Rotary position embedding as one op ([`tensor::Rope`]): `x cos + rotate(x) sin` over
    /// blocks of resident tensors whose columns are heads of `head` columns, bit for bit the two
    /// products and the sum.
    pub fn rope(
        &mut self,
        x: tensor::BlockOperand<'_>,
        cos: tensor::BlockOperand<'_>,
        sin: tensor::BlockOperand<'_>,
        head: usize,
    ) -> Result<DramTensor, TensorError> {
        self.rope_as(x, cos, sin, head, tensor::Elem::F32)
    }

    /// [`Session::rope`] with its result `out`: BF16 rounds it once at the pack (a BF16 KV
    /// cache's keys, written as RoPE leaves them), bit for bit the F32 result narrowed.
    pub fn rope_as(
        &mut self,
        x: tensor::BlockOperand<'_>,
        cos: tensor::BlockOperand<'_>,
        sin: tensor::BlockOperand<'_>,
        head: usize,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.run_rope(tensor::Rope {
            x,
            cos,
            sin,
            head,
            out,
            into: None,
        })
    }

    /// [`Session::rope_as`] written into `into` (a column view of a tensor the caller holds,
    /// `DramTensor::cols_view`), of `x`'s block's dims, its element the result's: tensor
    /// parallelism's RoPE on each card's heads, into its columns of a whole-width tensor that an
    /// exchange completes (`docs/guide/multi-card.md`). The same jobs as
    /// [`Session::rope_as`]'s, so the same bits; any twin of `into`'s allocation is dropped, and
    /// nothing of `into` is freed on an error.
    pub fn rope_into(
        &mut self,
        x: tensor::BlockOperand<'_>,
        cos: tensor::BlockOperand<'_>,
        sin: tensor::BlockOperand<'_>,
        head: usize,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        // An alias of `into`: freeing it on an error frees nothing.
        self.run_rope(tensor::Rope {
            x,
            cos,
            sin,
            head,
            out: into.elem,
            into: Some(into),
        })?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// `rope`'s result, its padding undefined.
    fn run_rope(&mut self, rope: tensor::Rope<'_>) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(rope.x.dims.map(|n| n.div_ceil(32)).iter().product());
        let work = rope.work(&mut self.dram_state()?.alloc, units)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }
}
