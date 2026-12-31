//! Storing a finished capture as a trace, with what each of its ops did.

use std::ops::Range;

use tt_device::Transport;

use super::barrier_wait::unit_barriers;
use super::profiling::op_stamps;
use super::stream_store::PendingStore;
use super::Session;
use crate::parallel;
use crate::profile_mode;
use crate::tensor::{self, TensorError};
use crate::trace::{self, TraceError, TraceId};

/// A stored trace region as [`Session::probe_trace_regions`] reads it back: its channel, its
/// offset and its bytes.
pub type StoredRegion = (u32, u64, Vec<u8>);

/// A capture's streams, for what their ops move through GDDR to be counted.
struct Streams<'a> {
    units: &'a [trace::UnitCapture],
    calls: &'a [trace::CallIndex],
    /// Each unit's tile.
    tiles: Vec<(u32, u32)>,
}

impl Streams<'_> {
    /// Add what unit `u`'s entries `range` move through GDDR to `bytes`: for a `PAIR_CALL`, both its
    /// sections (B runs the reader's, NC the writer's).
    fn count(
        &self,
        u: usize,
        range: Range<usize>,
        touched: &mut profile_mode::Touched,
        bytes: &mut profile_mode::OpBytes,
    ) {
        use profile_mode::entries::Core;
        let (uc, on) = (&self.units[u], Some(self.tiles[u]));
        let end = range.end.min(uc.stream.len());
        let mut i = range.start;
        while i < end {
            let head = uc.stream[i][0];
            let n = (tt_isa::dm::record::len(head) as usize).max(1);
            if head == tt_isa::dm::op::PAIR_CALL {
                bytes.count_on(&uc.stream[i..i + 1], on, Core::B, None);
                if let Some(k) = self.calls[u].get(i) {
                    let sections = uc.pending_sections.iter().skip(2 * k);
                    for (section, core) in sections.zip(Core::ALL) {
                        bytes.count_on(section, on, core, Some(touched));
                    }
                }
            } else {
                let record = &uc.stream[i..(i + n).min(uc.stream.len())];
                bytes.count_on(record, on, Core::B, Some(touched));
            }
            i += n;
        }
    }

    /// What op `k` moves on each unit: its entries, but for the lists of other ops that lie among them
    /// (`moved`: an op, a unit and its entries there), then the lists it read ahead.
    fn op_bytes(
        &self,
        k: usize,
        op: &trace::OpRecord,
        moved: &[(usize, usize, Range<usize>)],
        touched: &mut profile_mode::Touched,
    ) -> Vec<profile_mode::OpBytes> {
        let mut per_unit = vec![profile_mode::OpBytes::default(); self.units.len()];
        for (u, (range, own)) in op.entries.iter().zip(&mut per_unit).enumerate() {
            touched.unit = u;
            let mut holes: Vec<&Range<usize>> = moved
                .iter()
                .filter(|(j, v, r)| *j != k && *v == u && lies_in(r, range))
                .map(|(.., r)| r)
                .collect();
            holes.sort_by_key(|r| r.start);
            let mut from = range.start;
            for r in holes {
                self.count(u, from..r.start, touched, own);
                from = r.end;
            }
            self.count(u, from..range.end, touched, own);
        }
        // What its lists read ahead is its own too: counted again only where a list
        // lies outside its entries (moved to before the ops it runs under).
        for (u, r) in &op.ahead {
            let mut ahead = profile_mode::OpBytes::default();
            // A list inside its entries has been seen with them.
            let inside = lies_in(r, &op.entries[*u]);
            let mut seen = profile_mode::Touched::default();
            touched.unit = *u;
            let touched = if inside { &mut seen } else { &mut *touched };
            self.count(*u, r.clone(), touched, &mut ahead);
            let own = &mut per_unit[*u];
            if !inside {
                own.add(&ahead);
            }
            own.ahead += ahead.read;
            own.ahead_reads += ahead.reads;
            for (o, a) in own.ahead_channel_reads.iter_mut().zip(ahead.channel_reads) {
                *o += a;
            }
            for (o, a) in own.ahead_endpoint.iter_mut().zip(&ahead.endpoint) {
                for (o, a) in o.iter_mut().zip(a) {
                    *o += a;
                }
            }
        }
        per_unit
    }
}

fn lies_in(inner: &Range<usize>, outer: &Range<usize>) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

/// What each op moves through GDDR, its records expanded on the host as the movers expand them, and
/// which ops made what it reads. `given_back`: the GDDR free again by the capture's end.
fn count_traffic(ops: &mut [trace::OpRecord], streams: &Streams<'_>, given_back: Vec<(u64, u64)>) {
    // Lists read ahead that lie inside another op's entries (a list moved to before a
    // unit's arrival, `Session::set_read_ahead_early`): their op's, not the holder's.
    let moved: Vec<(usize, usize, Range<usize>)> = ops
        .iter()
        .enumerate()
        .flat_map(|(k, op)| {
            let outside = |(u, r): &&(usize, Range<usize>)| !lies_in(r, &op.entries[*u]);
            let ahead = op.ahead.iter().filter(outside);
            ahead.map(move |(u, r)| (k, *u, r.clone()))
        })
        .collect();
    let mut sources = profile_mode::traffic::Sources::default();
    for (k, op) in ops.iter_mut().enumerate() {
        let mut touched = profile_mode::Touched::default();
        let per_unit = streams.op_bytes(k, op, &moved, &mut touched);
        for (u, b) in per_unit.into_iter().enumerate() {
            op.bytes.add(&b);
            if b != profile_mode::OpBytes::default() {
                op.unit_bytes.push((u as u16, b));
            }
        }
        op.reuse = touched.reuse();
        sources.op(&touched, &op.bytes);
        op.distinct = touched.distinct();
    }
    let made_by = sources.made_by();
    for ((op, traffic), made_by) in ops.iter_mut().zip(sources.finish(given_back)).zip(made_by) {
        op.traffic = traffic;
        op.made_by = made_by;
    }
}

/// What each op could stamp in each detail of the profile mode, on its busiest unit: what sizes a
/// profiled replay's window (`profile_mode`).
fn stamp_ops(
    ops: &mut [trace::OpRecord],
    units: &[trace::UnitCapture],
    calls: &[trace::CallIndex],
) {
    // Each op's alone, so in parallel.
    let threads = parallel::threads_for(ops.len(), parallel::OPS_A_THREAD);
    let stamps = parallel::par_map(ops, threads, |op| {
        let mut most = [0u32; profile_mode::DETAILS];
        let mut over = [0u32; profile_mode::DETAILS];
        for ((uc, calls), range) in units.iter().zip(calls).zip(&op.entries) {
            let s = op_stamps(uc, calls, range.clone());
            most = core::array::from_fn(|d| most[d].max(s[d]));
            over =
                core::array::from_fn(|d| over[d] + u32::from(profile_mode::outruns_a_window(s[d])));
        }
        (most, over)
    });
    for (op, (most, over)) in ops.iter_mut().zip(stamps) {
        op.stamps = most;
        op.stamps_over = over;
    }
}

impl<T: Transport> Session<T> {
    /// Keep stored trace `id`'s line for the startup meter (`crate::startup::TraceRecord`): its
    /// footprint, what its end cost and, under the probe, its digest with its programs'.
    pub(super) fn record_trace(
        &self,
        id: TraceId,
        pass: &'static str,
        ops: usize,
        [analyse, store]: [std::time::Duration; 2],
        measured: crate::startup::Measured,
        streams: Option<crate::startup::Digest>,
    ) {
        let Ok(feet) = self.trace_footprint(id) else {
            return;
        };
        let mut r = crate::startup::TraceRecord {
            trace: id.0,
            pass,
            ops,
            analyse,
            store,
            measured,
            gddr_free: self.dram.as_ref().map_or(0, |d| d.alloc.free_bytes_total()),
            ..Default::default()
        };
        for f in feet.iter().flatten() {
            r.units += 1;
            let entries = u64::from(f.stream.entries);
            r.entries += entries;
            r.entries_max = r.entries_max.max(entries);
            r.padding += u64::from(f.stream.padding);
            r.top_level += u64::from(f.top_level_entries);
            r.gddr_bytes += f.gddr_bytes;
            r.gddr_max = r.gddr_max.max(f.gddr_bytes);
            r.program_store_bytes += f.program_store_bytes;
            r.programs_max = r.programs_max.max(f.programs);
            r.copy_bytes += f.stream_restore_bytes;
            r.copy_bytes_max = r.copy_bytes_max.max(f.stream_restore_bytes);
        }
        if let Some(t) = self.traces.get(&id.0) {
            for ut in t.units.iter().flatten() {
                let channels = ut
                    .calls
                    .iter()
                    .map(|c| c[0])
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                r.pieced_units += usize::from(channels > 1);
                r.channels_max = r.channels_max.max(channels);
                r.store_pieces_max = r.store_pieces_max.max(ut.program_store.len());
                r.segments_max = r.segments_max.max(ut.program_segments);
            }
        }
        r.digest = streams.map(|mut d| {
            let _span = crate::startup::span(crate::startup::Stage::Digest);
            if let Some(t) = self.traces.get(&id.0) {
                for (u, ut) in t.units.iter().enumerate() {
                    let Some(ut) = ut else { continue };
                    d.word(u as u32);
                    for (at, words, _) in ut.programs.iter().chain(&ut.stream_programs) {
                        d.word(crate::l1::address(*at));
                        d.words(words);
                    }
                }
            }
            d.0
        });
        crate::startup::trace_record(r);
    }

    /// The capture's run waited for and, unless `park`, each unit's stream stored
    /// ([`Session::store_stream`]) with its programs. A parked capture (a plan pass's whose plan is
    /// made, [`Session::begin_trace_planning`]) is checked as any, then kept unstored: it holds
    /// what a stored trace holds (its programs, its deferred frees, its pool) until released, as
    /// the stored trace did, so what is captured after its release is laid out as before. If
    /// `reject` is `Some`, the capture's own refusals still come first
    /// ([`Session::check_capture`]), and then `reject` is returned without computing stamps,
    /// traffic, or writing to GDDR.
    pub(super) fn store_trace(
        &mut self,
        capture: trace::Capture,
        park: bool,
        reject: Option<TraceError>,
    ) -> Result<TraceId, TensorError> {
        let checked = crate::startup::timed(crate::startup::Stage::Drain, || self.sync())
            .and_then(|()| self.check_capture(&capture))
            .and_then(|()| reject.map_or(Ok(()), |e| Err(e.into())));
        let trace::Capture {
            epoch,
            barriers,
            units,
            freed,
            mut ops,
            pool,
            within,
            ..
        } = capture;
        if let Err(e) = checked {
            self.give_back(freed, &pool);
            return Err(e);
        }
        let mut scratch = pool.own.clone();
        pool.used.iter().for_each(|r| scratch.add(r));
        let _encode = crate::startup::span(crate::startup::Stage::Encode);
        // Each unit's calls found by halves, not by a scan of them all a call
        // (with Qwen4's chunks that scan was most of the store's 11 s of host work a card).
        let calls: Vec<trace::CallIndex> = units.iter().map(trace::CallIndex::of).collect();
        if !park {
            stamp_ops(&mut ops, &units, &calls);
        }
        // In the profile mode, each unit's barriers in the order it runs them, so its stamps can be
        // told apart op by op.
        let unit_barriers = match self.profiling.mode {
            Some(_) => units
                .iter()
                .enumerate()
                .map(|(u, uc)| unit_barriers(uc, u, &ops))
                .collect(),
            None => Vec::new(),
        };
        // The streams are not kept once stored.
        if self.profiling.mode.is_some() || self.settings.count_trace_bytes {
            // What was given back by the end of the capture: freed, or in its pool.
            let channels: Vec<u64> = match self.dram_state() {
                Ok(d) => d.alloc.channel_indices().map(u64::from).collect(),
                Err(_) => Vec::new(),
            };
            let given_back = freed
                .iter()
                .flat_map(crate::tensor::Slots::extents)
                .map(|(c, at, len)| (u64::from(c) << 40 | at, len))
                .chain(
                    (scratch.iter().chain(pool.exchanged.iter().copied()))
                        .map(|(i, at, len)| (channels[i] << 40 | at, len)),
                )
                .map(|(at, len)| (at, at + len))
                .collect();
            let streams = Streams {
                units: &units,
                calls: &calls,
                tiles: self
                    .units
                    .iter()
                    .map(|u| (u32::from(u.tile.x()), u32::from(u.tile.y())))
                    .collect(),
            };
            count_traffic(&mut ops, &streams, given_back);
        }
        let (units, unstored) = match park {
            true => {
                let held = units.into_iter().map(|u| u.held_programs).collect();
                (self.units.iter().map(|_| None).collect(), Some(held))
            }
            false => match self.store_units(units) {
                Ok(stored) => (stored, None),
                Err(e) => {
                    self.give_back(freed, &pool);
                    return Err(e);
                }
            },
        };
        let free_at_end = self.dram_state()?.alloc.snapshot();
        Ok(self.traces.keep(trace::Trace {
            epoch,
            units,
            barriers,
            free_at_end,
            freed,
            scratch,
            exchanged: pool.exchanged,
            within,
            ops,
            unit_barriers,
            unstored,
            store_landed: park,
        }))
    }

    /// Why a finished capture whose run was waited for is no trace, if it is none: an op or its run
    /// failed, an op's L1 reaches the persistent region (what a replay leaves there must survive
    /// every op), or it holds nothing.
    fn check_capture(&self, capture: &trace::Capture) -> Result<(), TensorError> {
        let epoch = capture.epoch;
        let lost = self.health.lost.as_ref().filter(|(at, _)| *at >= epoch);
        let lost = lost.map(|(_, why)| why.clone());
        let stale = epoch != self.health.epoch;
        let failed = [capture.scattered, capture.crowded];
        if let Some(e) = trace::refusal(stale, lost, capture.failed.clone(), failed) {
            return Err(e);
        }
        if let Some(base) = capture.region_base {
            let mut ops = capture.ops.iter().enumerate();
            if let Some((k, op)) = ops.find(|(_, op)| op.l1_top == 0 || op.l1_top > base) {
                return Err(TraceError::IntoRegion {
                    op: k,
                    label: op.label,
                    what: op.what,
                    top: op.l1_top,
                    base,
                }
                .into());
            }
        }
        match capture.units.iter().all(|u| u.stream.is_empty()) {
            true => Err(TraceError::Empty.into()),
            false => Ok(()),
        }
    }

    /// What a refused capture deferred the free of, and its pool, are the session's again.
    fn give_back(&mut self, freed: Vec<tensor::Slots>, pool: &tensor::Pooled) {
        for p in freed {
            let _ = self.free_slots(p);
        }
        if let Ok(d) = self.dram_state() {
            let pool = pool.own.iter().chain(pool.exchanged.iter().copied());
            d.alloc.free_ranges(pool);
        }
    }

    /// Each unit's stream and programs in GDDR; `None` for a unit the capture did not run on. Where
    /// one cannot be stored, those before it are given back.
    fn store_units(
        &mut self,
        units: Vec<trace::UnitCapture>,
    ) -> Result<Vec<Option<trace::UnitTrace>>, TensorError> {
        // Each unit's kernel generations in the capture, taken before its regions' uploads are
        // queued.
        let generations: Vec<u32> = units
            .iter()
            .zip(&self.units)
            .map(|(uc, unit)| match unit.resident.as_ref() {
                Some(r) if !uc.stream.is_empty() => r.generation().wrapping_sub(uc.generation_base),
                _ => 0,
            })
            .collect();
        let mut pending = PendingStore::default();
        let mut stored = Vec::with_capacity(units.len());
        let mut each = units.into_iter().zip(generations).enumerate();
        let all = each.try_for_each(|(u, (uc, generations))| {
            stored.push(match uc.stream.is_empty() {
                true => None,
                false => Some(self.store_unit(u, uc, generations, &mut pending)?),
            });
            Ok(())
        });
        if let Err(e) = all.and_then(|()| self.flush_trace_writes(&mut pending)) {
            let stored = stored.iter().flatten();
            self.undo_store(stored.flat_map(|t| t.stream.iter().chain(&t.program_store)));
            return Err(e);
        }
        Ok(stored)
    }

    /// Unit `u`'s stream and the programs a replay puts back.
    fn store_unit(
        &mut self,
        u: usize,
        uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
    ) -> Result<trace::UnitTrace, TensorError> {
        if uc.program_segments > 0 {
            return self.store_segmented(u, uc, generations, pending);
        }
        let mut t = self.store_stream(u, uc, generations, pending)?;
        // The words of every program it holds, resident now (protected since the
        // capture took them): what a replay restores.
        let cache = &self.units[u].programs;
        let mut seen = std::collections::BTreeSet::new();
        for &(generation, at) in &t.held_programs {
            if generation == cache.generation() && seen.insert(at) {
                let (words, hash) = cache
                    .resident_at(at)
                    .expect("a capture's programs stay until it ends");
                t.programs.push((at, words, hash));
            }
        }
        t.restored = Some((cache.generation(), cache.changes()));
        if let Err(e) = self.store_programs(u, &mut t, pending) {
            self.undo_store(&t.stream);
            return Err(e);
        }
        Ok(t)
    }
}
