//! Packed copies of one-row operands, kept beside them for the products that read them (`tensor::row_twins`).

use tt_device::Transport;

use super::{Session, PACKED_A_K_TILES, RESET_BUDGET};
use crate::codec::{Reader, Writer};
use crate::lease::Restored;
use crate::tensor::{self, DramTensor, Slots, TensorError, WeakTensor};

/// The packed copies the session keeps beside their operands.
#[derive(Default)]
pub(super) struct Twins {
    /// One-row element-wise results and their packed twins ([`Session::set_packed_twins`]), by
    /// the result's placement: dropped when the result is freed or written in place.
    made: Vec<(Slots, DramTensor)>,
    /// Constants' packed twins (`tensor::row_twins`): a product's one-row `A` that a capture
    /// neither made nor wrote, packed once outside it ([`Session::constant_twin`]); each also in
    /// `made`. By the operand, then its twin.
    constants: Vec<(WeakTensor, DramTensor)>,
    /// Constants' twins whose operand was written in place while a trace holds the twin: no
    /// operand's twin until [`Session::refresh_twins`] packs the new row into it again, before
    /// the next replay or capture (a replay reads it as the capture did).
    stale: Vec<(WeakTensor, DramTensor)>,
    /// Constants' twins whose operand a later capture writes in place (a training step's update):
    /// packed again before every replay, while a trace holds them, and no operand's twin again.
    volatile: Vec<(WeakTensor, DramTensor)>,
    /// The constants' twins the capture in progress made or read: an in-place write of their
    /// operand in it fails it ([`Session::drop_twin`]).
    read_in_capture: Vec<Slots>,
}

impl Twins {
    /// A capture begins: it has read none.
    pub(super) fn begin_capture(&mut self) {
        self.read_in_capture.clear();
    }

    /// The capture in progress reads `twin`: noted where it is a constant's.
    pub(super) fn note_read(&mut self, twin: &DramTensor) {
        let of = |(_, c): &(WeakTensor, DramTensor)| c.placement == twin.placement;
        if self.constants.iter().any(of) {
            self.read_in_capture.push((*twin.placement).clone());
        }
    }

    /// The tensor at `p` is given back: its twins go with it.
    pub(super) fn forget(&mut self, p: &Slots) {
        let gone = |q: &Slots| q.same_serial(p);
        while let Some(i) = self.made.iter().position(|(q, _)| gone(q)) {
            let (_, twin) = self.made.swap_remove(i);
            self.constants
                .retain(|(_, c)| c.placement != twin.placement);
        }
        self.stale.retain(|(q, _)| !gone(&q.placement.slots));
        self.volatile.retain(|(q, _)| !gone(&q.placement.slots));
    }

    /// Every twin kept, a constant's twice.
    pub(super) fn tensors(&self) -> impl Iterator<Item = &DramTensor> {
        let sources = [&self.constants, &self.stale, &self.volatile];
        let made = self.made.iter().map(|(_, t)| t);
        made.chain(sources.into_iter().flatten().map(|(_, t)| t))
    }

    /// As [`Twins::read_from`] reads. No capture is open.
    pub(super) fn write_to(&self, w: &mut Writer) {
        w.all(&self.made, |w, (p, t)| {
            p.write_to(w);
            t.write_to(w);
        });
        for list in [&self.constants, &self.stale, &self.volatile] {
            w.all(list, |w, (a, b)| {
                a.write_to(w);
                b.write_to(w);
            });
        }
    }

    pub(super) fn read_from(r: &mut Reader<'_>, of: &Restored) -> Option<Self> {
        let pair = |r: &mut Reader<'_>| {
            Some((WeakTensor::read_from(r, of)?, DramTensor::read_from(r, of)?))
        };
        Some(Twins {
            made: r.all(|r| {
                Some((
                    Slots::read_from(r, of.channels())?,
                    DramTensor::read_from(r, of)?,
                ))
            })?,
            constants: r.all(pair)?,
            stale: r.all(pair)?,
            volatile: r.all(pair)?,
            read_in_capture: Vec::new(),
        })
    }
}

impl<T: Transport> Session<T> {
    /// Whether a product of a few rows, measured fastest in one-tile-row blocks, reads its `A` from
    /// a stack of those rows ([`tensor::stack_rows`]) made first.
    pub(super) fn stack_for(&self, product: tensor::Product<'_>, units: usize) -> bool {
        let tensor::Operand {
            tensor: a,
            transposed: a_transposed,
        } = product.a;
        let tensor::Arithmetic { route, fidelity } = product.how;
        let q = tensor::ThinQuestion::of(product, units);
        let Some(q) = q.filter(|_| self.settings.stacked_a) else {
            return false;
        };
        let block = match (self.settings.block_stream, self.settings.reuse) {
            (tensor::BlockStream::Fixed(b), tensor::Reuse::Off | tensor::Reuse::Auto)
                if b[0] == 1 =>
            {
                Some(b)
            }
            (tensor::BlockStream::Measured, _) => match tensor::thin_measured_choice(&q).choice() {
                Some(tensor::ThinChoice::Block(b)) => Some(b),
                _ => None,
            },
            _ => None,
        };
        !a_transposed
            && a.elem == tensor::Elem::BF16
            && a.cols % 32 == 0
            && tensor::stack_height(a.rows).is_some()
            && block.is_some_and(|block| {
                // As the product then plans it (`tensor::matmul_dram`): the block
                // may not fit, or be all of `K`.
                let mode = tensor::BlockStream::Fixed(block);
                tensor::block_stream_choice(mode, q.tiles, units, f64::INFINITY, route, fidelity)
                    .is_some_and(|c| tensor::stacks(c.tiles[1]))
            })
    }

    /// `t`'s packed twin, if it has one and twins are on ([`Session::set_packed_twins`]).
    pub fn packed_twin(&self, t: &DramTensor) -> Option<&DramTensor> {
        if !self.settings.packed_twins {
            return None;
        }
        self.twins
            .made
            .iter()
            .find(|(p, _)| *p == *t.placement && t.rows == 1)
            .map(|(_, twin)| twin)
    }

    /// `t`'s stack ([`tensor::stack_rows`]), if the op that made it wrote one.
    pub(super) fn stacked_twin(&self, t: &DramTensor) -> Option<&DramTensor> {
        let on = self.settings.packed_twins && self.settings.stacked_a && t.rows > 1;
        let own = |(p, twin): &&(Slots, DramTensor)| {
            on && *p == *t.placement && tensor::twin_stacks(twin)
        };
        self.twins.made.iter().find(own).map(|(_, twin)| twin)
    }

    /// A twin for a `[rows, cols]` element-wise result of `elem`, when one is made.
    pub(super) fn new_twin(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<Option<DramTensor>, TensorError> {
        // A few rows' stack, for a BF16 result a product may read ([`tensor::stack_rows`]).
        if let Some(height) = tensor::stack_height(rows).filter(|_| {
            self.settings.packed_twins
                && self.settings.stacked_a
                && elem == tensor::Elem::BF16
                && cols % 32 == 0
                && cols / 32 >= PACKED_A_K_TILES
        }) {
            let alloc = &mut self.dram_state()?.alloc;
            return tensor::stack_tensor(alloc, cols / 32, height).map(Some);
        }
        if !(self.settings.packed_twins
            && rows == 1
            && cols % 32 == 0
            && cols / 32 >= PACKED_A_K_TILES
            && matches!(elem, tensor::Elem::F32 | tensor::Elem::BF16))
        {
            return Ok(None);
        }
        // A BF16 row's twin as `tensor::pack_row` lays one: BF16 face rows in FP32-sized slots,
        // which a product's packed `A` reads (roadmap W1).
        let twin = tensor::packed_row_tensor(&mut self.dram_state()?.alloc, cols / 32, elem)?;
        Ok(Some(twin))
    }

    /// Keep `twin`, if one was made, as `out`'s.
    pub(super) fn keep_twin(&mut self, out: &DramTensor, twin: Option<DramTensor>) {
        self.twins
            .made
            .extend(twin.map(|twin| ((*out.placement).clone(), twin)));
    }

    /// In a capture, `a`'s packed row (a product's one-row `A`, F32 or BF16,
    /// whole tiles, an allocation of its own) made once outside the capture and kept as `a`'s
    /// twin ([`Session::paused`]: no replay packs it), where the capture neither made `a` nor wrote
    /// it so far: a constant (a weight-like row, the Inkling residual mix's query), or an input
    /// the host writes between replays (its twin is then packed again before the next replay,
    /// [`Session::refresh_twins`]). A later in-place write of `a` in the same capture fails the
    /// capture ([`Session::drop_twin`]). `None` where the knob, twins or the capture say no.
    pub(super) fn constant_twin(
        &mut self,
        a: &DramTensor,
        units: usize,
        budget: u64,
    ) -> Result<Option<DramTensor>, TensorError> {
        let Some(c) = self.capture.as_ref() else {
            return Ok(None);
        };
        let made_or_written = c
            .written
            .iter()
            .chain(self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged()))
            .any(|p| p.same_allocation(&a.placement));
        if !(tensor::row_twins()
            && self.settings.packed_twins
            && !made_or_written
            && a.placement.owned()
            && a.rows == 1
            && a.cols % 32 == 0
            && a.cols / 32 >= PACKED_A_K_TILES
            && matches!(a.elem, tensor::Elem::F32 | tensor::Elem::BF16))
        {
            return Ok(None);
        }
        // Data movement alone (`tensor::pack_row`): no tile state to set again after it.
        let packed = self.paused_as(true, |s| {
            let work = tensor::pack_row(&mut s.dram_state()?.alloc, a, units)?;
            s.execute_on(work, units, budget)
        })??;
        self.twins
            .made
            .push(((*a.placement).clone(), packed.clone()));
        self.twins.constants.push((a.downgrade(), packed.clone()));
        Ok(Some(packed))
    }

    /// `a`'s packed row ([`tensor::pack_row`]) where one is kept or a capture may keep one: written by the op that made
    /// `a`, or a constant's ([`Session::constant_twin`]). For an op that reads one row of `a` and takes its tiles whole
    /// without; noted as the capture's read.
    pub(super) fn kept_packed_row(
        &mut self,
        a: &DramTensor,
    ) -> Result<Option<DramTensor>, TensorError> {
        let units = self.spread_for(a.cols / 32).max(1);
        let twin = match self.packed_twin(a).filter(|t| t.elem == a.elem).cloned() {
            None => self.constant_twin(a, units, RESET_BUDGET)?,
            made => made,
        };
        if let (Some(twin), true) = (&twin, self.capture.is_some()) {
            self.twins.note_read(twin);
        }
        Ok(twin)
    }

    /// Each constant's twin left stale by an in-place write ([`Session::drop_twin`]) packed again
    /// from its operand's new row, into the same tensor a trace reads, and kept as its twin once
    /// more: queued before a replay or a capture, after the write.
    pub(super) fn refresh_twins(&mut self) -> Result<(), TensorError> {
        // Those a capture writes: each replay may have written the operand.
        let mut volatile = std::mem::take(&mut self.twins.volatile);
        volatile.retain(|(_, twin)| self.traces.iter().any(|tr| tr.holds(&twin.placement)));
        for (src, twin) in &volatile {
            // Its operand dropped, and not given back yet: nothing reads the twin.
            let Some(src) = src.upgrade() else { continue };
            let src = &src;
            let units = self.spread_for(src.cols / 32).max(1);
            let work = tensor::pack_row_into(src, twin, units)?;
            let refreshed = self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
            if let Err(e) = refreshed {
                self.twins.volatile.append(&mut volatile);
                return Err(e);
            }
        }
        self.twins.volatile.append(&mut volatile);
        while let Some((weak, twin)) = self.twins.stale.pop() {
            let Some(src) = weak.upgrade() else { continue };
            let units = self.spread_for(src.cols / 32).max(1);
            let work = tensor::pack_row_into(&src, &twin, units)?;
            let refreshed = self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
            if let Err(e) = refreshed {
                self.twins.stale.push((weak, twin));
                return Err(e);
            }
            self.twins
                .made
                .push(((*src.placement).clone(), twin.clone()));
            self.twins.constants.push((weak, twin));
        }
        Ok(())
    }

    /// `t` is about to be written in place: its twin no longer holds its row, and a capture
    /// reads it ahead of no product ([`trace::Capture::written`]). A constant's twin
    /// ([`Session::constant_twin`]) that a trace holds is kept, stale, until
    /// [`Session::refresh_twins`] packs the new row into it; one a capture writes is packed again
    /// before every replay, unless that capture read it itself, which fails it (its replays would
    /// read the row as it was before the write).
    ///
    /// [`trace::Capture::written`]: crate::trace::Capture::written
    pub(crate) fn drop_twin(&mut self, t: &DramTensor) -> Result<(), TensorError> {
        self.note_written(t);
        // A write through a view ([`DramTensor::cols_view`]) changes its parent's row too.
        while let Some(i) = self.twins.made.iter().position(|(p, _)| {
            *p == *t.placement || (p.same_allocation(&t.placement) && p.same_serial(&t.placement))
        }) {
            let (_, twin) = self.twins.made.swap_remove(i);
            if let Some(k) = self
                .twins
                .constants
                .iter()
                .position(|(_, c)| c.placement == twin.placement)
            {
                let (src, twin) = self.twins.constants.swap_remove(k);
                let read_here = self.twins.read_in_capture.contains(&*twin.placement);
                if self.capture.is_some() && !read_here {
                    // An earlier trace's constant that this capture writes: each replay may write
                    // it, so the twin is packed again before every replay.
                    self.twins.volatile.push((src, twin));
                    continue;
                }
                if let Some(c) = self.capture.as_mut() {
                    c.failed.get_or_insert_with(|| {
                        format!(
                            "a [{}, {}] operand whose packed twin was made once as a constant's \
                             is written in place in the capture (the old path packs it at \
                             each product)",
                            t.rows, t.cols
                        )
                    });
                } else if self.traces.iter().any(|tr| tr.holds(&twin.placement)) {
                    self.twins.stale.push((src, twin));
                    continue;
                }
                self.free(twin)?;
                continue;
            }
            self.free(twin)?;
        }
        Ok(())
    }

    /// In a capture, `t` is written in place ([`trace::Capture::written`]).
    ///
    /// [`trace::Capture::written`]: crate::trace::Capture::written
    fn note_written(&mut self, t: &DramTensor) {
        if let Some(c) = self.capture.as_mut() {
            if !c.written.iter().any(|p| p.same_allocation(&t.placement)) {
                c.written.push((*t.placement).clone());
            }
        }
    }

    /// How many units an op may have whose units read and write each other's L1: none where they may not.
    #[must_use]
    pub fn linked_units(&self) -> usize {
        self.reuse_tiles(self.units.len()).len()
    }

    /// The tiles of a product's first `units` units, where it shares its reads
    /// ([`Session::set_operand_reuse`]) and the movers may copy from each other's arena; empty
    /// otherwise.
    pub(super) fn reuse_tiles(&self, units: usize) -> Vec<(u8, u8)> {
        if self.settings.reuse == tensor::Reuse::Off || self.bounds.writes.reads.is_empty() {
            return Vec::new();
        }
        self.units[..units.min(self.units.len())]
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect()
    }
}
