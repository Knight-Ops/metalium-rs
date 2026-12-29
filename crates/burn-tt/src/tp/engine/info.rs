//! [`EngineInfo`] over the two cards.

use crate::error::TtError;
use crate::server::engine::EngineInfo;
use crate::tp::TpEngine;
use crate::MatmulMode;
use tt_device::Transport;
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::Session;

impl<T: Transport> EngineInfo for TpEngine<T>
where
    Session<T>: Send,
{
    /// Both cards' exchange state when an op first fails ([`Mesh::diagnose`]).
    fn failure_context(&mut self) -> Option<String> {
        Some(self.mesh.diagnose())
    }
    fn usable(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            if let Some(why) = self.mesh.card(c).broken() {
                return Err(TtError::Device(format!("card {c}: {why}")));
            }
        }
        Ok(self.mesh.usable()?)
    }
    fn matmul_mode(&self) -> MatmulMode {
        MatmulMode::Fast
    }
    fn elementwise_mode(&self) -> ElementwiseMode {
        ElementwiseMode::Sfpu
    }
    fn supports_dram(&self) -> bool {
        true
    }
    fn cards(&self) -> usize {
        2
    }
    fn supports_batched_layout(&self) -> bool {
        true
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.mode
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        self.mode = mode;
        for c in 0..2 {
            self.mesh.card(c).set_math_mode(mode);
        }
        Ok(())
    }
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.mesh.card(0).device().traffic())
    }
}
