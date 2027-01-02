//! Programs compiled whole ([`crate::compiled`]): made for this session's units, checked, and queued as any
//! other operation is.

use tt_device::Transport;

use super::Session;
use crate::compiled::{Card, CompiledProgram, Gemm, Rotated};
use crate::tensor::{DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// `gemm` compiled for this session's units, its result's GDDR taken.
    pub fn compile_gemm(&mut self, gemm: &Gemm<'_>) -> Result<CompiledProgram, TensorError> {
        let tiles = self.unit_tiles(self.units.len());
        gemm.compile(&mut self.dram_state()?.alloc, &tiles)
    }

    /// `product` compiled for this session's units, its result's GDDR taken.
    pub fn compile_rotated(
        &mut self,
        product: &Rotated<'_>,
    ) -> Result<CompiledProgram, TensorError> {
        let tiles = self.unit_tiles(self.units.len());
        product.compile(&mut self.dram_state()?.alloc, &tiles)
    }

    /// Runs `program`, once every check of [`crate::compiled`] has passed; refused, nothing of it has.
    pub fn submit_compiled(
        &mut self,
        program: CompiledProgram,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let tiles = self.unit_tiles(self.units.len());
        let channels = u32::from(self.dram_state()?.dram.usable_mask());
        program.check(&Card {
            tiles: &tiles,
            channels,
            arena: crate::l1::arena(),
        })?;
        let units = program.units();
        let (work, pad, flops, fidelity) = program.into_parts();
        self.note_flops(flops, Some(fidelity));
        let out = self.writing_arena(|s| s.execute_on(work, units, budget))?;
        out.set_pad(pad);
        Ok(out)
    }
}
