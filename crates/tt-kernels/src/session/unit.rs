//! One tile a session computes on: its cores, what is queued on it and what its program cache holds.

use tt_device::{Device, Transport};
use tt_isa::noc::{Noc0, NocCoord};

use crate::dm::DataMover;
use crate::program_cache::ProgramCache;
use crate::runtime::Resident;
use crate::tensor::TensorError;

#[cfg(doc)]
use super::Session;

/// One tile a session computes on.
pub(super) struct Unit {
    pub(super) tile: NocCoord<Noc0>,
    /// The role images, resident since the last [`Session::prepare`]
    /// (`runtime::Resident`): one reset and one load per session rather than
    /// per run. `None` only between a failed run and the unit's next prepare.
    pub(super) resident: Option<Resident<Noc0>>,
    /// The data mover on this tile's RISCV B, started when first needed. It
    /// is reached through the resident roles' window.
    pub(super) mover: Option<DataMover<Noc0>>,
    /// Steps completed on this tile, for a gate that wants to know every
    /// unit did its share.
    pub(super) steps: u64,
    /// Mover lists submitted to this tile: one host round trip each.
    pub(super) lists: u64,
    /// The host's mirror of this tile's resident programs
    /// (`tt_isa::l1::PROGRAM_CACHE`).
    pub(super) programs: ProgramCache,
    /// Lists enqueued on this tile's mover and not yet retired, oldest first
    /// ([`Session::sync`]).
    pub(super) queued: std::collections::VecDeque<QueuedList>,
    /// The fixed NC writer, started for a compute region and restarted with B.
    pub(super) nc: Option<DataMover<Noc0>>,
    /// The barrier target this tile last waited for, by arriving or by a
    /// catch-up ([`Session::catch_up`]): behind [`Barriers::arrivals`](super::barrier_wait::Barriers::arrivals) while
    /// it sits ops out.
    pub(super) barrier_seen: u32,
    /// Restarted by a recovery ([`Session::recover`]) and not yet seen finishing a list: if its
    /// first work since fails as well, the tile did not recover ([`Health::broken`](super::recovery::Health::broken)).
    pub(super) recovered: bool,
}

impl Unit {
    /// Its movers that run: B's and NC's.
    pub(super) fn movers(&mut self) -> impl Iterator<Item = &mut DataMover<Noc0>> {
        [self.mover.as_mut(), self.nc.as_mut()]
            .into_iter()
            .flatten()
    }

    /// Its roles and B's mover, which every list needs: both run once [`Session::ensure_unit`] has
    /// seen the unit, until a failure stops it.
    pub(super) fn started(
        &mut self,
    ) -> Result<(&mut Resident<Noc0>, &mut DataMover<Noc0>), TensorError> {
        match (self.resident.as_mut(), self.mover.as_mut()) {
            (Some(r), Some(m)) => Ok((r, m)),
            _ => Err(stopped(self.tile)),
        }
    }

    /// Queue `list`, which reserves no kernels, on B's mover: `what` it is, for an error, and
    /// whether it runs the `roles`.
    pub(super) fn queue<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        list: &[[u32; 8]],
        what: &'static str,
        roles: bool,
    ) -> Result<(), TensorError> {
        let (r, m) = self.started()?;
        let number = m.enqueue(dev, r.window(), list)?;
        self.note_queued(number, what, roles);
        Ok(())
    }

    /// [`Unit::queue`] of `READ`s that put programs back in its cache
    /// ([`DataMover::enqueue_program_restore`]).
    pub(super) fn queue_restore<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        reads: &[[u32; 8]],
    ) -> Result<(), TensorError> {
        let (r, m) = self.started()?;
        let number = m.enqueue_program_restore(dev, r.window(), reads)?;
        self.note_queued(number, "program restore", false);
        Ok(())
    }

    /// Check `reads`, which a trace keeps to put programs back in its cache, as its mover will before
    /// it queues them ([`Unit::queue_restore`]), however many lists they take.
    pub(super) fn check_restore(&mut self, reads: &[[u32; 8]]) -> Result<(), TensorError> {
        for list in reads.chunks(tt_isa::dm::LIST_MAX as usize) {
            self.started()?.1.check_program_restore(list)?;
        }
        Ok(())
    }

    fn note_queued(&mut self, number: u32, what: &'static str, roles: bool) {
        self.queued.push_back(QueuedList {
            roles,
            number,
            kernels: false,
            what,
        });
        self.lists += 1;
    }
}

/// A unit's roles alone ([`Unit::started`]), its other fields left free to borrow.
pub(super) fn running(
    resident: Option<&Resident<Noc0>>,
    tile: NocCoord<Noc0>,
) -> Result<&Resident<Noc0>, TensorError> {
    resident.ok_or_else(|| stopped(tile))
}

/// What a unit answers whose roles or mover a failure stopped, and nothing started since.
fn stopped(tile: NocCoord<Noc0>) -> TensorError {
    TensorError::Shape(format!("the cores of {tile:?} do not run"))
}

/// A list on a mover's queue: its number, whether it reserved kernels (to
/// close when it is retired), and what it was, for an error.
pub(super) struct QueuedList {
    pub(super) roles: bool,
    pub(super) number: u32,
    pub(super) kernels: bool,
    pub(super) what: &'static str,
}
