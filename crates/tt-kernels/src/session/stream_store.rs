//! Writing a trace's command streams to GDDR, in one region or in pieces.

use std::ops::Range;

use tt_device::Transport;
use tt_isa::dram::DramRange;

use super::barrier_wait::barrier_entries;
use super::host_dma::ring_end;
use super::probes::PROBE_FLIP_STAGED;
use super::{Session, RESET_BUDGET, TRACE_PIECE_BYTES};
use crate::parallel;
use crate::tensor::{self, TensorError};
use crate::trace;

/// A piece of a region a trace stores ([`Session::place_pieces`]).
#[derive(Clone)]
pub(super) struct Piece {
    pub(super) region: tensor::Slots,
    /// Where `region` is: as many bytes as it holds, rounded up to its slots.
    pub(super) range: DramRange,
    /// The stored region's bytes it holds.
    pub(super) holds: Range<u64>,
}

impl Piece {
    fn new(region: tensor::Slots, holds: Range<u64>) -> Self {
        let range = region.region().expect("a one-channel placement");
        Self {
            region,
            range,
            holds,
        }
    }

    pub(super) fn channel(&self) -> u32 {
        u32::from(self.range.channel().index())
    }

    /// Its share of the stored region's `bytes` in `out`, then zeros.
    fn fill(&self, bytes: &[u8], out: &mut [u8]) {
        let share = &bytes[self.holds.start as usize..self.holds.end as usize];
        let (held, rest) = out.split_at_mut(share.len());
        held.copy_from_slice(share);
        rest.fill(0);
    }
}

/// The channel and the address there of byte `at` of the stored region that `pieces` hold.
fn place_in(pieces: &[Piece], at: u64) -> (u32, u64) {
    let piece = pieces.iter().find(|p| p.holds.contains(&at));
    let piece = piece.expect("every offset in a piece");
    (
        piece.channel(),
        piece.range.offset() + at - piece.holds.start,
    )
}

/// A unit's trace stream whose bytes in the staging ring are claimed, encoded into them before
/// [`Session::flush_trace_writes`] queues the transfer.
struct StagedEncode {
    uc: trace::UnitCapture,
    sections: Vec<trace::SectionAt>,
    pieces: Vec<Piece>,
    /// Where in the ring each piece's bytes are, ascending.
    staged_at: Vec<usize>,
}

impl StagedEncode {
    /// The bytes of the staging ring from its first piece to the end of its last.
    fn staged(&self) -> Range<usize> {
        let start = self.staged_at.first().map_or(0, |&at| at);
        let last = self.staged_at.last().zip(self.pieces.last());
        start..last.map_or(0, |(at, p)| at + p.range.len() as usize)
    }

    /// Encode it into the ring's bytes of each piece, `out`: straight there where one holds it all.
    fn encode(&self, mut out: Vec<&mut [u8]>) {
        let place = |at| place_in(&self.pieces, at);
        if let [out] = &mut out[..] {
            return trace::encode_region(&self.uc, &place, &self.sections, out);
        }
        let mut bytes = vec![0u8; self.pieces.last().map_or(0, |p| p.holds.end as usize)];
        trace::encode_region(&self.uc, &place, &self.sections, &mut bytes);
        for (piece, out) in self.pieces.iter().zip(out) {
            piece.fill(&bytes, out);
        }
    }
}

/// Trace regions encoded into the staging ring and not yet queued
/// ([`Session::flush_trace_writes`]): each run of bytes and the placement it fills, plus any
/// stream encodings deferred to run in parallel before the ring is flushed.
#[derive(Default)]
pub(super) struct PendingStore {
    runs: Vec<tensor::HostBytes>,
    placements: Vec<tensor::Slots>,
    encodes: Vec<StagedEncode>,
}

impl PendingStore {
    /// `piece` is written from the host's memory at NoC address `host`.
    fn push(&mut self, piece: &Piece, host: u64) {
        self.runs.push(tensor::HostBytes {
            channel: piece.channel(),
            offset: piece.range.offset(),
            len: piece.range.len(),
            host,
        });
        self.placements.push(piece.region.clone());
    }
}

impl<T: Transport> Session<T> {
    /// Room for `end` bytes of unit `u`'s stored trace (its stream and sections, or its program
    /// store): one region on the unit's own channel where one fits (as before), else pieces, each
    /// ending at one of `cuts` (ascending; `end` among them) and at most [`TRACE_PIECE_BYTES`] long
    /// where a cut allows, on the channels in turn from the unit's own, so that no one channel's
    /// largest free run bounds a trace (a stream is one contiguous region on channel `u % 8`
    /// otherwise: Qwen4's 1,024-row chunk was refused with 2.8x its size free there). A refusal
    /// frees what it took and is the unit's own channel's refusal, which names its free map.
    pub(super) fn place_pieces(
        &mut self,
        u: usize,
        end: u64,
        cuts: &[u64],
    ) -> Result<Vec<Piece>, TensorError> {
        let most = self.settings.trace_piece_bytes;
        let d = self.dram_state()?;
        let n = d.alloc.channel_count();
        let home = u % n;
        let refused = match most {
            Some(_) => None,
            None => match d.alloc.alloc_on(home, end) {
                Ok(p) => return Ok(vec![Piece::new(p, 0..end)]),
                Err(e) => Some(e),
            },
        };
        let most = most.unwrap_or(TRACE_PIECE_BYTES).max(1);
        let mut pieces: Vec<Piece> = Vec::new();
        let (mut start, mut next) = (0u64, 0usize);
        while start < end {
            // The longest piece a cut allows within `most`, then shorter ones by halves, down to
            // the next cut whatever its length.
            let first = cuts.partition_point(|&c| c <= start);
            let mut tries = Vec::new();
            let mut room = most;
            loop {
                let last = cuts.partition_point(|&c| c <= start + room);
                let e = cuts[last.max(first + 1) - 1];
                if tries.last() != Some(&e) {
                    tries.push(e);
                }
                if last <= first + 1 {
                    break;
                }
                room /= 2;
            }
            let placed = tries.iter().find_map(|&e| {
                (0..n).find_map(|i| {
                    let c = (home + next + i) % n;
                    d.alloc.alloc_on(c, e - start).ok().map(|p| (p, e, i))
                })
            });
            match placed {
                Some((p, e, i)) => {
                    pieces.push(Piece::new(p, start..e));
                    next += i + 1;
                    start = e;
                }
                None => {
                    for p in &pieces {
                        d.alloc.free(&p.region);
                    }
                    return Err(refused.unwrap_or_else(|| {
                        TensorError::Shape(format!(
                            "no channel has room for a {}-byte piece of a stored trace",
                            tries.last().copied().unwrap_or(end) - start
                        ))
                    }));
                }
            }
        }
        Ok(pieces)
    }

    /// The live traces' regions on unit `u` that the held sections of `at` lie in, each once. A trace gone
    /// stale keeps its regions until it is released, so no two of these overlap.
    fn regions_of(&self, u: usize, at: &[trace::SectionAt]) -> Vec<tensor::Slots> {
        let mut regions = std::collections::BTreeMap::new();
        for t in self.traces.iter().filter_map(|t| t.units[u].as_ref()) {
            for p in t.stream.iter().chain(&t.borrowed) {
                let r = p.region().expect("a one-channel placement");
                regions.insert((u32::from(r.channel().index()), r.offset()), p);
            }
        }
        let mut found = std::collections::BTreeMap::new();
        for at in at {
            if let &trace::SectionAt::Held { channel, at } = at {
                let (&key, &p) = regions
                    .range(..=(channel, at))
                    .next_back()
                    .expect("a held section lies in a live trace's region");
                found.insert(key, p.clone());
            }
        }
        found.into_values().collect()
    }

    /// Unit `u`'s captured stream and its packets' sections, laid out for
    /// streaming and written to GDDR in one region, or in pieces where none fits: the stream first,
    /// then each section no live trace of the unit has stored, once
    /// ([`trace::lay_sections`]), each `PAIR_CALL` given where its sections lie.
    /// The traces of one step at several lengths have most of theirs in common. One
    /// allocation and one write a unit, rather than a whole slot and a write for
    /// each section.
    ///
    /// **Written by the card's DMA where there is a staging ring**: the
    /// region is encoded straight into the ring ([`trace::encode_region`]) and left in `pending`, which
    /// [`Session::flush_trace_writes`] queues as one upload; a replay's `CALL`s come after its
    /// barrier. Through the BAR (0.14 GB/s on this host, run `1796678205`) only without one.
    /// `generations` is the unit's kernel generations in the capture, taken before any of it
    /// was queued.
    pub(super) fn store_stream(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
    ) -> Result<trace::UnitTrace, TensorError> {
        use tt_isa::dm::ENTRY_BYTES;
        debug_assert_eq!(uc.pending_sections.len(), 2 * uc.pair_calls.len());
        trace::compress_unit_capture(&mut uc);
        let top = trace::chunked_len(&uc.stream);
        // A section some live trace has stored on the unit already is read from there.
        let live = self.traces.live(self.health.epoch);
        let held = live.filter_map(|t| t.units[u].as_ref());
        let held = held.flat_map(|t| &t.kept_sections);
        let laid = trace::lay_sections(top, &uc.pending_sections, held);
        let (end, borrowed) = (laid.end, self.regions_of(u, &laid.at));
        // Each unit's on its own channel where it fits, so the movers' reads of their streams
        // spread out; else in pieces (`place_pieces`): the stream cut between chunks, a section
        // never cut.
        let chunk_bytes = u64::from(tt_isa::dm::TRACE_CHUNK_ENTRIES) * ENTRY_BYTES;
        let stream_bytes = top as u64 * ENTRY_BYTES;
        let mut cuts: Vec<u64> = (1..)
            .map(|k| k * chunk_bytes)
            .take_while(|&c| c < stream_bytes)
            .chain(laid.new_at())
            .chain([end])
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        let pieces = self.place_pieces(u, end, &cuts)?;
        // A `CALL` for each piece that holds stream entries.
        let calls = pieces.iter().filter(|p| p.holds.start < stream_bytes);
        let calls = calls.map(|p| {
            let entries = (p.holds.end.min(stream_bytes) - p.holds.start) / ENTRY_BYTES;
            [p.channel(), p.range.offset32(), entries as u32]
        });
        let mut composition = trace::Composition::of(&uc.stream, top);
        composition.add(&uc.sections_composition);
        let mut stored = trace::UnitTrace {
            stream: Vec::new(),
            calls: calls.collect(),
            kept_sections: laid.kept(|at| place_in(&pieces, at)),
            borrowed,
            generations,
            held_programs: std::mem::take(&mut uc.held_programs),
            programs: Vec::new(),
            program_store: Vec::new(),
            restore_reads: Vec::new(),
            restore_calls: Vec::new(),
            restored: None,
            stream_programs: Vec::new(),
            stream_copies: Vec::new(),
            program_segments: uc.program_segments,
            walked: None,
            settled: None,
            transitions: Vec::new(),
            sections: std::mem::take(&mut uc.sections),
            composition,
            top_level_entries: top as u32,
            top_level_padding: (top - uc.stream.len()) as u32,
            closing_entries: uc.closing,
            gddr_bytes: pieces.iter().map(|p| p.range.len()).sum(),
            barriers: barrier_entries(&uc.stream),
        };
        if let Err(e) = self.write_stream(&pieces, uc, laid.at, pending) {
            self.undo_store(pieces.iter().map(|p| &p.region));
            return Err(e);
        }
        stored.stream = pieces.into_iter().map(|p| p.region).collect();
        Ok(stored)
    }

    /// Unit capture `uc`'s stream and its new `sections` in `pieces`: encoded into the staging ring
    /// when `pending` is flushed where the ring holds them all, else here.
    fn write_stream(
        &mut self,
        pieces: &[Piece],
        uc: trace::UnitCapture,
        sections: Vec<trace::SectionAt>,
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        let lens = || pieces.iter().map(|p| p.range.len() as usize);
        let host = self.staging().map(|host| host.noc_address());
        let capacity = self.staging.len();
        let Some(host) = host.filter(|_| ring_end(0, lens()) <= capacity) else {
            let written = crate::startup::span(crate::startup::Stage::StreamWrite);
            let mut bytes = vec![0u8; pieces.last().map_or(0, |p| p.holds.end as usize)];
            written.bytes(bytes.len() as u64);
            trace::encode_region(&uc, &|at| place_in(pieces, at), &sections, &mut bytes);
            return pieces
                .iter()
                .try_for_each(|p| self.store_piece(p, &mut |out| p.fill(&bytes, out), pending));
        };
        if self.staging.wraps_among(lens()) {
            // What is encoded in the ring goes first, and every piece lies after the one before it.
            self.flush_trace_writes(pending)?;
            self.restart_staging()?;
        }
        let mut staged_at = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let at = self.staging_region(piece.range.len() as usize)?;
            staged_at.push(at);
            pending.push(piece, host + at as u64);
        }
        pending.encodes.push(StagedEncode {
            uc,
            sections,
            pieces: pieces.to_vec(),
            staged_at,
        });
        Ok(())
    }

    /// `piece` as `fill` leaves its bytes: in the staging ring, left in `pending`, where there is a
    /// ring that holds them, else written through the BAR.
    pub(super) fn store_piece(
        &mut self,
        piece: &Piece,
        fill: &mut dyn FnMut(&mut [u8]),
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        let len = piece.range.len() as usize;
        if self.staging().is_some() && len <= self.staging.len() {
            if self.staging.wraps(len) {
                // What is encoded in the ring goes first.
                self.flush_trace_writes(pending)?;
            }
            let host = self.fill_staging(len, fill)?;
            pending.push(piece, host);
            return Ok(());
        }
        let mut bytes = vec![0u8; len];
        fill(&mut bytes);
        let Session { dev, dram, .. } = self;
        let d = dram.as_mut().expect("checked at the capture's start");
        dev.dram_write(&d.w4, piece.range, &bytes)?;
        Ok(())
    }

    /// Give back the `regions` of a trace that could not be stored, once no upload still writes them.
    pub(super) fn undo_store<'a>(&mut self, regions: impl IntoIterator<Item = &'a tensor::Slots>) {
        if self.staging.busy {
            let _ = self.sync();
        }
        if let Ok(d) = self.dram_state() {
            for p in regions {
                d.alloc.free(p);
            }
        }
    }

    /// Encode every deferred unit stream in `encodes` into its claimed bytes of the staging ring, on
    /// several threads where there is much of it.
    fn encode_pending(&mut self, encodes: &mut Vec<StagedEncode>) {
        let tasks = std::mem::take(encodes);
        // In the order they were claimed, which is the ring's.
        let (Some(first), Some(last)) = (tasks.first(), tasks.last()) else {
            return;
        };
        let region = first.staged().start..last.staged().end;
        let pieces = tasks.iter().flat_map(|t| &t.pieces);
        let bytes: u64 = pieces.map(|p| p.range.len()).sum();
        let written = crate::startup::span(crate::startup::Stage::StreamWrite);
        written.bytes(bytes);
        let flip = PROBE_FLIP_STAGED.load(std::sync::atomic::Ordering::Relaxed);
        let host = self
            .staging()
            .expect("staged encodes are only queued with DMA staging");
        let mut encode = |buf: &mut [u8]| {
            // Each with the bytes of its pieces.
            let mut work = Vec::with_capacity(tasks.len());
            let (mut rest, mut cursor) = (&mut *buf, region.start);
            for task in &tasks {
                let claimed = task.pieces.iter().zip(&task.staged_at).map(|(p, &at)| {
                    let (_, after) = std::mem::take(&mut rest).split_at_mut(at - cursor);
                    let (out, tail) = after.split_at_mut(p.range.len() as usize);
                    (rest, cursor) = (tail, at + out.len());
                    out
                });
                work.push((task, claimed.collect::<Vec<_>>()));
            }
            let threads = match bytes >= (64 << 10) {
                true => parallel::cores().min(work.len()),
                false => 1,
            };
            parallel::par_take(work, threads, |(task, out)| task.encode(out));
            if flip {
                for task in &tasks {
                    buf[task.staged().start - region.start] ^= 0x80;
                }
            }
        };
        // SAFETY: from the first to the last region claimed since the ring was last flushed. What was
        // claimed since is queued only after this (`flush_trace_writes`), and a claim is of bytes
        // nothing queued names (`Session::staging_region`).
        unsafe { host.with_bytes(region.clone(), &mut encode) };
    }

    /// Queue what [`Session::store_stream`] and [`Session::store_program_words`] left in the
    /// staging ring: encode any deferred unit streams in parallel first, then queue one upload of
    /// every region by the card ([`tensor::host_bytes_upload_jobs`]), behind what is queued, with
    /// a barrier after it, as any upload. Nothing waits; the ring syncs only when it wraps onto it.
    pub(super) fn flush_trace_writes(
        &mut self,
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        self.encode_pending(&mut pending.encodes);
        if pending.runs.is_empty() {
            return Ok(());
        }
        let runs = std::mem::take(&mut pending.runs);
        let placements = std::mem::take(&mut pending.placements);
        let pieces: u64 = runs
            .iter()
            .map(|r| r.len.div_ceil(tensor::HOST_BYTES_PIECE))
            .sum();
        let units = self.spread_for(pieces as usize);
        let jobs = tensor::host_bytes_upload_jobs(&runs, units);
        self.staging.busy = true;
        // From host memory, which is no tensor: the regions are only written.
        let mut desc = crate::graph::OpDesc::placed("store trace", [], []);
        desc.writes = (placements.iter().map(crate::graph::Declared::of)).collect();
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }
}
