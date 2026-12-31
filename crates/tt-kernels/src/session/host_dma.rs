//! Pinned host memory the card moves tensors through: its staging ring, and transfers between it and GDDR.

use tt_device::Transport;

use super::host_io::{copy_rows, Src};
use super::{Session, Tilize, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

/// The host memory a session pins for the card's DMA of tensors: one 1 GiB
/// hugepage on silicon (`tt_kmd::host`); a transfer larger moves in parts.
pub(super) const HOST_DMA_STAGING: usize = 1 << 30;

/// The most one trip of [`Session::slots_to_host`] or [`Session::slots_from_host`] moves: the ring holds
/// four, so that one is filled while the card reads another.
pub(super) const HOST_SLOTS_TRIP: usize = HOST_DMA_STAGING / 4;

/// Where `bytes` of the staging ring go from `at` on, on the 64-byte boundary a card's host move needs
/// (`tt_isa::dm::op::HOST_READ`: host and L1 congruent mod 64): `None` if they would wrap.
pub(super) fn ring_region_in(at: usize, bytes: usize, capacity: usize) -> Option<usize> {
    let at = at.next_multiple_of(tt_isa::dram::ALIGN as usize);
    (at + bytes <= capacity).then_some(at)
}

/// Where the ring stands once each of `pieces`, in order, lies in it from `at` on.
pub(super) fn ring_end(at: usize, pieces: impl Iterator<Item = usize>) -> usize {
    pieces.fold(at, |at, bytes| {
        at.next_multiple_of(tt_isa::dram::ALIGN as usize) + bytes
    })
}

/// Tiles of several groups that cross in one trip: their slots, whose placements they are of (group,
/// index), and each group's bytes among them, `(group, from, to)`, in their order.
#[derive(Default)]
struct SlotTrip {
    slots: Vec<tt_isa::dram::DramRange>,
    of: Vec<(usize, usize)>,
    spans: Vec<(usize, usize, usize)>,
    bytes: usize,
}

/// `groups`' slots cut into trips of at most `most` bytes, and each group's bytes in all.
fn slot_trips(groups: &[Vec<tensor::Placement>], most: usize) -> (Vec<SlotTrip>, Vec<usize>) {
    let (mut trips, mut sizes) = (vec![SlotTrip::default()], Vec::new());
    for (g, group) in groups.iter().enumerate() {
        let mut at = 0;
        for (i, p) in group.iter().enumerate() {
            for slot in (0..p.tiles()).map(|t| p.slot(t)) {
                let len = slot.len() as usize;
                if trips.last().is_some_and(|t| t.bytes + len > most) {
                    trips.push(SlotTrip::default());
                }
                let trip = trips.last_mut().expect("one at least");
                if trip.of.last() != Some(&(g, i)) {
                    trip.of.push((g, i));
                }
                match trip.spans.last_mut() {
                    Some((of, _, to)) if *of == g => *to += len,
                    _ => trip.spans.push((g, at, at + len)),
                }
                trip.slots.push(slot);
                trip.bytes += len;
                at += len;
            }
        }
        sizes.push(at);
    }
    trips.retain(|t| t.bytes > 0);
    (trips, sizes)
}

/// Pass `words` as its little-endian bytes without allocating on little-endian hosts.
#[inline]
pub(super) fn with_words_le_bytes<R>(words: &[u32], f: impl FnOnce(&[u8]) -> R) -> R {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding or uninitialized bytes and `u8` has alignment 1;
        // on little-endian targets its in-memory bytes are its little-endian representation.
        let bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 4 * words.len()) };
        f(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        f(&bytes)
    }
}

/// Copy `words` as little-endian bytes into `out[..4 * words.len()]`.
#[inline]
pub(super) fn copy_words_le(words: &[u32], out: &mut [u8]) {
    with_words_le_bytes(words, |src| out[..src.len()].copy_from_slice(src));
}

/// Fewest tiles an upload or write takes by the card's DMA: every one. Queued,
/// a 50-tile upload costs the host ~19 us, a 2-tile one through the BAR 66.
pub(super) const HOST_DMA_MIN_UPLOAD: usize = 1;

/// `n` zeros, in memory the kernel backs with 2 MiB pages where it can
/// (`MADV_HUGEPAGE`, before anything touches it): a download's output is
/// written once, all of it, and in this VM every 4 KiB page's first touch is
/// a fault that cost a 32 MB download more than the card's DMA of it.
fn huge_zeroed(n: usize) -> Vec<f32> {
    let v = vec![0f32; n];
    advise_huge(&v);
    v
}

/// [`huge_zeroed`]'s advice, for a vector nothing has touched since `vec!` zeroed it.
pub(super) fn advise_huge<T>(v: &[T]) {
    let bytes = std::mem::size_of_val(v);
    const HUGE: usize = 2 << 20;
    if bytes >= 2 * HUGE {
        let start = (v.as_ptr() as usize).next_multiple_of(HUGE);
        let end = (v.as_ptr() as usize + bytes) / HUGE * HUGE;
        if end > start {
            // SAFETY: advice only, on whole pages inside `v`'s allocation,
            // which `vec!` zeroed without touching (a fresh mapping).
            unsafe {
                libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
            }
        }
    }
}

/// The host memory the card moves tensors through ([`Session::set_host_dma`]), used as a ring.
#[derive(Default)]
pub(super) struct Staging {
    /// Pinned on first use ([`Session::staging`]); `Err` once it could not be, or was given up
    /// ([`Session::abandon_staging`]), with why.
    memory: Option<Result<Box<dyn tt_device::HostMemory>, String>>,
    /// Its next free byte.
    at: usize,
    /// Whether anything queued may still use what is behind it.
    pub(super) busy: bool,
}

impl Staging {
    /// The pinned ring's actual size: the hugepage it landed in (at most
    /// [`HOST_DMA_STAGING`]), or `HOST_DMA_STAGING` before anything is pinned.
    pub(super) fn len(&self) -> usize {
        self.memory
            .as_ref()
            .and_then(|s| s.as_ref().ok().map(|b| b.len()))
            .unwrap_or(HOST_DMA_STAGING)
    }

    /// Whether `bytes` more do not fit before the ring's end: [`Session::staging_region`] then
    /// starts again at its beginning.
    pub(super) fn wraps(&self, bytes: usize) -> bool {
        ring_region_in(self.at, bytes, self.len()).is_none()
    }

    /// [`Staging::wraps`] of `pieces` one after another.
    pub(super) fn wraps_among(&self, pieces: impl Iterator<Item = usize>) -> bool {
        ring_end(self.at, pieces) > self.len()
    }

    /// Everything queued has run: nothing uses the memory any more.
    pub(super) fn idle(&mut self) {
        self.at = 0;
        self.busy = false;
    }
}

impl<T: Transport> Session<T> {
    /// Move tensors between the host and GDDR by the card's own DMA, through
    /// pinned host memory (`Transport::host_memory`, one 1 GiB hugepage on
    /// silicon), rather than the host's stores and loads through a BAR: on
    /// card 0, ~20 GB/s up and ~27 down against 0.15 and 0.04 through this
    /// VM's uncached BAR (`silicon_bench_host_dma`). On by default; where no
    /// host memory can be pinned, transfers take the BAR and the reason is
    /// said once.
    pub fn set_host_dma(&mut self, on: bool) {
        self.settings.host_dma = on;
    }

    /// `len` bytes of host memory the card only reads, filled by `fill` and pinned
    /// read-only for it through the host IOMMU
    /// ([`Transport::host_memory_read_only`]): the backing for card-side expert
    /// weight tables and the like.
    pub fn host_memory_read_only(
        &mut self,
        len: usize,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> std::result::Result<Box<dyn tt_device::HostMemory>, TensorError> {
        Ok(self.dev.transport().host_memory_read_only(len, fill)?)
    }

    /// The pinned staging buffer, pinned on first use; `None` (said once) if
    /// it cannot be, or host DMA is off.
    pub(super) fn staging(&mut self) -> Option<&mut Box<dyn tt_device::HostMemory>> {
        if !self.settings.host_dma {
            return None;
        }
        if self.staging.memory.is_none() {
            let got = self
                .dev
                .transport()
                .host_memory(HOST_DMA_STAGING)
                .map_err(|e| e.to_string());
            if let Err(e) = &got {
                eprintln!(
                    "session: tensor transfers go through the BAR, not the card's DMA: \
                     no host memory for it ({e})"
                );
            }
            self.staging.memory = Some(got);
        }
        self.staging.memory.as_mut().and_then(|s| s.as_mut().ok())
    }

    /// Never touch or free the staging memory again: a mover that could not be held (`why`) may still
    /// read and write it. Transfers take the BAR from here on.
    pub(super) fn abandon_staging(&mut self, why: &str) {
        let given_up = Err(format!("a mover may still be using it: {why}"));
        if let Some(Ok(memory)) = self.staging.memory.replace(given_up) {
            eprintln!("session: the card's host memory is given up ({why})");
            std::mem::forget(memory);
        }
    }

    /// [`Session::write_src`] by the card: tilized into the next free part of
    /// the staging ring, then each unit's share queued like an op's -- behind
    /// what is queued on it (whose lists end with their kernels done, so the
    /// L1 it stages through is free), with a barrier after, as an op has (so
    /// no later op on another unit reads a tile before it lands, and no write
    /// overtakes an earlier op still reading). Nothing waits: the ring syncs
    /// only when it wraps onto memory a queued transfer may still read.
    /// `None` if there is no host memory.
    pub(super) fn dma_upload(
        &mut self,
        t: &DramTensor,
        values: Src<'_>,
        tiles: usize,
    ) -> Result<Option<()>, TensorError> {
        // The DMA's records read interleaved tensors only; a weight laid by column goes tile by
        // tile through its slots.
        if self.staging().is_none() || t.placement.layout() != tensor::Layout::Interleaved {
            return Ok(None);
        }
        let stride = tensor::row_major_stride(t.cols);
        if self.settings.tilize == Tilize::Card && t.rows * stride <= self.staging.len() {
            // Row-major into the pinned memory; the card makes the tiles.
            let base = self.fill_staging(t.rows * stride, &mut |buf| {
                copy_rows(values.bytes(), t.rows, t.cols * 4, buf, stride);
            })?;
            let units = self.spread_for(tiles);
            let jobs =
                tensor::row_major_dma_jobs(t.tensor_ref(), [t.rows, t.cols], true, base, units);
            self.staging.busy = true;
            // From host memory, which is no tensor: `t` is only written.
            let desc = crate::graph::OpDesc::new("upload", [], [t]);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            return Ok(Some(()));
        }
        let slot = tt_isa::dm::TILE_SLOT as usize;
        let per = self.staging.len() / slot;
        for first in (0..tiles).step_by(per) {
            let n = (tiles - first).min(per);
            // Tilized straight into the pinned memory the card reads.
            let base = self.fill_staging(n * slot, &mut |buf| {
                let span = crate::startup::span(crate::startup::Stage::Tilize);
                span.bytes((n * slot) as u64);
                values.tilize(t, first..first + n, buf, slot);
            })?;
            let units = self.spread_for(n);
            let jobs = tensor::host_dma_jobs(t.tensor_ref(), first..first + n, true, base, units);
            self.staging.busy = true;
            // From host memory, which is no tensor: `t` is only written.
            let desc = crate::graph::OpDesc::new("upload", [], [t]);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        }
        Ok(Some(()))
    }

    /// `bytes` of the staging ring from its next free byte on, syncing first if they would wrap onto
    /// memory a queued transfer may still use: bytes nothing queued names.
    pub(super) fn staging_region(&mut self, bytes: usize) -> Result<usize, TensorError> {
        let capacity = self.staging.len();
        let at = match ring_region_in(self.staging.at, bytes, capacity) {
            Some(at) => at,
            None => {
                self.restart_staging()?;
                ring_region_in(0, bytes, capacity).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "{bytes} bytes in one transfer: the host memory for them holds {capacity}"
                    ))
                })?
            }
        };
        self.staging.at = at + bytes;
        Ok(at)
    }

    /// The staging ring from its beginning, once nothing queued uses it.
    pub(super) fn restart_staging(&mut self) -> Result<(), TensorError> {
        if self.staging.busy {
            self.sync()?;
        }
        self.staging.idle();
        Ok(())
    }

    /// `bytes` of the staging ring as `fill` leaves them, for a transfer queued after this: their NoC
    /// address. The caller has seen that there is a ring ([`Session::staging`]).
    pub(super) fn fill_staging(
        &mut self,
        bytes: usize,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> Result<u64, TensorError> {
        let at = self.staging_region(bytes)?;
        let host = self.staging().expect("the caller has seen it");
        // SAFETY: a region just claimed, which nothing queued names (`staging_region`); nothing is
        // queued before `fill` returns.
        unsafe { host.with_bytes(at..at + bytes, fill) };
        Ok(host.noc_address() + at as u64)
    }

    /// Run the transfer `jobs` makes, of `bytes` to the staging ring at the NoC address it is given, to
    /// its end; then `read` what it brought. As [`Session::fill_staging`], where there is a ring.
    pub(super) fn read_staging(
        &mut self,
        bytes: usize,
        units: usize,
        desc: crate::graph::OpDesc,
        jobs: impl FnOnce(u64) -> Vec<tensor::Job>,
        read: &mut dyn FnMut(&mut [u8]),
    ) -> Result<(), TensorError> {
        let at = self.staging_region(bytes)?;
        let host = self.staging().expect("the caller has seen it");
        let base = host.noc_address() + at as u64;
        self.submit_dma(jobs(base), desc, units)?;
        let host = self.staging().expect("the caller has seen it");
        // SAFETY: the sync in `submit_dma` has seen every queued list to its end, so the card is at no
        // byte of the ring, and nothing is queued before `read` returns.
        unsafe { host.with_bytes(at..at + bytes, read) };
        Ok(())
    }

    /// Run a transfer's jobs to their end, without a barrier (nothing is
    /// queued behind them before the sync).
    pub(super) fn submit_dma(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        units: usize,
    ) -> Result<(), TensorError> {
        self.next_op.unbarriered = true;
        let r = self.submit_jobs_on(jobs, desc, units, RESET_BUDGET);
        self.next_op.unbarriered = false;
        r?;
        self.sync()
    }

    /// A download by the card: each unit moves its share of `t`'s tiles' datums
    /// to host memory. `None` if there is no host memory (or a capture is on).
    /// The caller has synced.
    pub(super) fn dma_download(&mut self, t: &DramTensor) -> Result<Option<Vec<f32>>, TensorError> {
        t.expect_fp32_slots("read as 32-bit datums")?;
        if self.capture.is_some()
            || self.staging().is_none()
            || t.placement.layout() != tensor::Layout::Interleaved
        {
            return Ok(None);
        }
        let [rt, ct] = t.grid();
        let tiles = rt * ct;
        let mut out = huge_zeroed(t.rows * t.cols);
        let stride = tensor::row_major_stride(t.cols);
        // Rows that fill at most a quarter of their tile rows come back untilized by
        // the card whatever the setting: the tiles would carry four times the data
        // or more across PCIe (a `[1, 49152]` row of logits: 6.3 MB of tiles for its
        // 192 KiB, about 1 ms on card 1), against ~2.6 us of mover time a tile spread
        // over the units. With more rows the host's cores are as fast or faster for a
        // vocabulary of 202,048 (12 rows: 2.5 ms, the card 2.8), though not yet for one of
        // 49,152 (0.9 against 0.7) (`silicon_bench_host_dma::wide_downloads`).
        let mostly_padding = 4 * t.rows <= 32 * rt;
        if (self.settings.tilize == Tilize::Card || mostly_padding)
            && t.rows * stride <= self.staging.len()
        {
            // The card untilizes; the rows come back as they are. A unit for every 96
            // tiles: each unit is a list and a drain for the host, so past that more of
            // them cost more than their untilizing saves (the `[1, 49152]` logits on card
            // 1: 0.95 ms on 120 units, 0.46 on 16, 0.55 on 8).
            let units = self.spread_for(tiles).min(tiles.div_ceil(96));
            // SAFETY: `out` is `rows * cols` plain f32s, whose bytes any
            // pattern is.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4)
            };
            self.read_staging(
                t.rows * stride,
                units,
                // Into host memory, which is no tensor: `t` is only read.
                crate::graph::OpDesc::new("download", [t], []),
                |base| {
                    let dims = [t.rows, t.cols];
                    tensor::row_major_dma_jobs(t.tensor_ref(), dims, false, base, units)
                },
                &mut |buf| copy_rows(buf, t.rows, stride, bytes, t.cols * 4),
            )?;
            return Ok(Some(out));
        }
        let slot = tt_isa::dm::TILE_SLOT as usize;
        let per = self.staging.len() / slot;
        for first in (0..tiles).step_by(per) {
            let n = (tiles - first).min(per);
            let units = self.spread_for(n);
            self.read_staging(
                n * slot,
                units,
                // Into host memory, which is no tensor: `t` is only read.
                crate::graph::OpDesc::new("download", [t], []),
                |base| tensor::host_dma_jobs(t.tensor_ref(), first..first + n, false, base, units),
                // Detilized straight out of the pinned memory the card wrote.
                &mut |buf| {
                    let skip = tt_isa::dm::TILE_DATA as usize;
                    let tiles = first..first + n;
                    crate::matmul::detilize_from(buf, slot, skip, t.rows, t.cols, tiles, &mut out);
                },
            )?;
        }
        Ok(Some(out))
    }

    /// The tiles of each of `groups` as they lie in GDDR, their whole slots one after another
    /// ([`tensor::host_slot_jobs`]): what [`Session::slots_from_host`] puts back bit for bit, padding
    /// included, whatever the storage. By the card's DMA alone: refused where there is none.
    pub fn slots_to_host(
        &mut self,
        groups: &[Vec<tensor::Placement>],
    ) -> Result<Vec<Vec<u8>>, TensorError> {
        self.may_move_slots()?;
        let (trips, sizes) = slot_trips(groups, self.staging.len() / 4);
        let mut out: Vec<Vec<u8>> = sizes
            .into_iter()
            .map(|n| {
                let v = vec![0u8; n];
                advise_huge(&v);
                v
            })
            .collect();
        for trip in trips {
            let units = self.spread_for(trip.slots.len());
            let from = trip.of.iter().map(|&(g, i)| &groups[g][i]);
            self.read_staging(
                trip.bytes,
                units,
                // Into host memory, which is no tensor: the slots are only read.
                crate::graph::OpDesc::placed("slots to host", from, []),
                |base| tensor::host_slot_jobs(&trip.slots, false, base, units),
                &mut |buf| {
                    let mut at = 0;
                    for &(g, from, to) in &trip.spans {
                        let n = to - from;
                        copy_rows(&buf[at..at + n], n / 64, 64, &mut out[g][from..to], 64);
                        at += n;
                    }
                },
            )?;
        }
        Ok(out)
    }

    /// What [`Session::slots_to_host`] brought of tiles of the same sizes, into those of each of `groups`:
    /// queued, as an upload is.
    pub fn slots_from_host(
        &mut self,
        groups: &[Vec<tensor::Placement>],
        from: &[&[u8]],
    ) -> Result<(), TensorError> {
        self.may_move_slots()?;
        let (trips, sizes) = slot_trips(groups, self.staging.len() / 4);
        let given: Vec<usize> = from.iter().map(|b| b.len()).collect();
        if sizes != given {
            return Err(TensorError::Shape(format!(
                "tiles from the host: {given:?} bytes for slots of {sizes:?}"
            )));
        }
        for trip in trips {
            let base = self.fill_staging(trip.bytes, &mut |buf| {
                let mut at = 0;
                for &(g, first, last) in &trip.spans {
                    let n = last - first;
                    copy_rows(&from[g][first..last], n / 64, 64, &mut buf[at..at + n], 64);
                    at += n;
                }
            })?;
            let units = self.spread_for(trip.slots.len());
            let jobs = tensor::host_slot_jobs(&trip.slots, true, base, units);
            self.staging.busy = true;
            let to = trip.of.iter().map(|&(g, i)| &groups[g][i]);
            // From host memory, which is no tensor: the slots are only written.
            let desc = crate::graph::OpDesc::placed("slots from host", [], to);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        }
        Ok(())
    }
}
