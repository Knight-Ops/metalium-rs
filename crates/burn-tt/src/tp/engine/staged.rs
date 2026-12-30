//! [`StagedOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::StagedOps;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> StagedOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        Ok(self
            .mesh
            .card(0)
            .matmul(a, b, mkn, route, fidelity, budget)?)
    }
}
