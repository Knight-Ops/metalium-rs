//! [`StateOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::StateOps;
use crate::server::BufferId;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> StateOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
        // A state placed by heads written back over one placed alike: each card its part.
        if let (Some(sp), Some(dp)) = (self.one_part(src), self.one_part(dst)) {
            if (0..2).any(|c| (sp[c].col0, sp[c].cols) != (dp[c].col0, dp[c].cols)) {
                return Err(TtError::unsupported(
                    "tensor parallelism: a copy between tensors placed by heads differently",
                ));
            }
            for c in 0..2 {
                self.bufs[c].copy_into(self.mesh.card(c), sp[c].id, dp[c].id)?;
            }
            return Ok(());
        }
        self.each("copy", |bf, s, m| bf.copy_into(s, m.id(src)?, m.id(dst)?))?;
        Ok(())
    }
}
