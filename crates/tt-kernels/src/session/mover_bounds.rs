//! What the units' movers may touch in L1, their own and each other's: told to every running one, and to each as it
//! starts.

use tt_device::Transport;
use tt_isa::noc::Noc0;

use super::Session;
use crate::dm::{DataMover, DmError, L1Writes};
use crate::tensor::TensorError;

pub(super) struct MoverBounds {
    /// Where this session's movers may write other tiles' L1 (`dm::L1Writes`): nowhere outside a
    /// planned capture.
    pub(super) writes: L1Writes,
    /// What every unit's movers' lists may name in L1 (`DataMover::set_arena`): `DATA`, or the
    /// trace arena while a capture plans into it.
    pub(super) arena: tt_isa::l1::Region,
}

impl Default for MoverBounds {
    fn default() -> Self {
        MoverBounds {
            writes: L1Writes::default(),
            arena: tt_isa::l1::DATA,
        }
    }
}

impl MoverBounds {
    /// Tell `mover`, just started.
    pub(super) fn bind(&self, mover: &mut DataMover<Noc0>) -> Result<(), DmError> {
        mover.set_l1_writes(self.writes.clone())?;
        mover.set_arena(self.arena)
    }
}

impl<T: Transport> Session<T> {
    /// Let every unit's movers' lists name `arena` in L1 (`DataMover::set_arena`), and each
    /// started later.
    pub(super) fn set_mover_arena(&mut self, arena: tt_isa::l1::Region) -> Result<(), TensorError> {
        for unit in self.units.iter_mut() {
            for m in unit.movers() {
                m.set_arena(arena)?;
            }
        }
        self.bounds.arena = arena;
        Ok(())
    }

    /// Let every unit's movers write `writes` ([`L1Writes`]), and each started later.
    pub(super) fn set_l1_writes(&mut self, writes: L1Writes) -> Result<(), TensorError> {
        for unit in self.units.iter_mut() {
            for m in unit.movers() {
                m.set_l1_writes(writes.clone())?;
            }
        }
        self.bounds.writes = writes;
        Ok(())
    }

    /// `f`, which queues one op whose units write each other's L1 where the op's arena placed what
    /// they write: the movers admit that while it is queued, and after it what they did before (a
    /// planned capture's region, or nothing).
    pub(super) fn writing_arena<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let listed = tt_isa::l1::LISTED;
        let before = self.bounds.writes.clone();
        self.set_l1_writes(L1Writes {
            window: listed.base..listed.end,
            ..before.clone()
        })?;
        let made = f(self);
        self.set_l1_writes(before)?;
        made
    }
}
