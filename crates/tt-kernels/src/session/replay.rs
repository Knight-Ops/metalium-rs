//! Replaying a trace, waiting for it, and releasing it.

use std::sync::atomic::Ordering;

use tt_device::Transport;

use super::deferred::Deferred;
use super::probes::{PROBE_SHARE_OUTPUTS, PROBE_UNFENCED_STORE, PROBE_WRONG_RECORDS};
use super::program_store::{
    checked_walk, keep_transition, record_copies, record_programs, Records, Walk,
};
use super::{HostStage, HostTimes, Session};
use crate::tensor::TensorError;
use crate::trace::{self, TraceError, TraceId};

impl<T: Transport> Session<T> {
    /// Run trace `id` again: one `CALL` entry on each unit's mover
    /// (`tt_isa::dm::op::CALL`), queued like any op. Between replays,
    /// [`Session::write`] puts new values into the tensors it reads.
    pub fn replay(&mut self, id: TraceId) -> Result<(), TensorError> {
        let start = self.mark();
        let r = self.replay_inner(id);
        self.stage(HostStage::Replay, start);
        r
    }

    fn replay_inner(&mut self, id: TraceId) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        if !self.settings.batching {
            return Err(TraceError::NotBatching.into());
        }
        if self.traces.find(id)?.unstored.is_some() {
            return Err(TensorError::Shape(format!(
                "trace {} is a plan pass's, kept unstored once its plan was made \
                 (`Session::begin_trace_planning`): it is only to be released",
                id.0
            )));
        }
        // The profile mode's: the host's time so far, to tell this replay's from it.
        let began = self
            .profiling
            .mode
            .is_some()
            .then(|| (std::time::Instant::now(), self.host.clone()));
        let mut lead: Option<(std::time::Instant, HostTimes)> = None;
        self.profiling.reloads.clear();
        // A constant's twin written since (an input the host wrote): its new row packed first.
        let twins = self.mark();
        self.refresh_twins()?;
        self.stage(HostStage::ReplayTwins, twins);
        // A mover stopped since (a failed list) starts here, which moves the
        // epoch on as well.
        let check = self.mark();
        for u in 0..self.units.len() {
            self.ensure_unit(u)?;
        }
        self.stage(HostStage::ReplayEnsure, check);
        let queued = self.units[0].lists;
        let t = self.traces.find(id)?;
        if t.epoch != self.health.epoch {
            return Err(TraceError::Stale.into());
        }
        // A tensor a refused capture's caller still holds would be written over, with nothing said.
        let probing = PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) == 2;
        if self.sharing.left() > 0 && !probing {
            return Err(TensorError::Shape(format!(
                "trace {} replayed while {} tensors of refused captures, still held, lie in the traces' \
                 scratch: drop them first, or make what is kept under `Session::keep_past_capture`",
                id.0,
                self.sharing.left()
            )));
        }
        // A paused capture's tensors may lie in this trace's scratch.
        if self.sharing.lent && !t.within && self.paused.any() {
            return Err(TensorError::Shape(format!(
                "trace {} replayed while a capture is paused that shares its scratch",
                id.0
            )));
        }
        // The units it runs on, and how each accounts for the trace's programs.
        let mut records: Vec<Option<Records>> = (t.units.iter())
            .map(|ut| ut.as_ref().map(|_| Records::Walked(None)))
            .collect();
        let barriers = t.barriers;
        let restored = (
            self.counters.mover_restored_bytes,
            self.counters.restored_bytes,
        );
        self.profiling.unit_records = [0; 3];
        let first = (began.is_some(), queued, &mut lead);
        let queued = self.queue_replay(id, &mut records, check, first);
        if queued.is_err() {
            // A unit whose first programs were queued on a kept or moved record that was never put
            // back: walked now, as if it had been (as many as were before a list failed, which stops
            // the unit and empties its cache).
            let Session { units, traces, .. } = self;
            for (u, r) in records.iter().enumerate() {
                if let (Some(Records::Kept | Records::Moved(..)), Some(ut)) =
                    (r, traces.unit(id, u))
                {
                    let _ = record_programs(&mut units[u].programs, &ut.programs);
                }
            }
        }
        let window = queued?;
        // The arrivals the capture counted: each captured barrier's units.
        self.barriers.arrivals = self.barriers.arrivals.wrapping_add(barriers);
        if barriers > 0 {
            let target = self.barriers.arrivals;
            for (unit, ran) in self.units.iter_mut().zip(&records) {
                if ran.is_some() {
                    unit.barrier_seen = target;
                }
            }
        }
        if window {
            // Profiled, a replay is timed alone, as an eager op is.
            let start = std::time::Instant::now();
            self.profiling.drain_time = std::time::Duration::ZERO;
            let host = Box::new(self.replay_host(id, began, lead, start));
            if self.deferred.on {
                self.deferred.owed = Some(Deferred::Replay {
                    start,
                    restored,
                    host,
                });
                return Ok(());
            }
            self.finish_replay(start, restored, host)?;
        }
        Ok(())
    }

    /// Queue trace `id`'s replay on every unit that has a call: its first programs put back, the
    /// catch-ups, the `CALL`s, then what the caches will hold. Whether the profile mode stamps it.
    fn queue_replay(
        &mut self,
        id: TraceId,
        records: &mut [Option<Records>],
        check: (std::time::Instant, tt_device::Traffic),
        (profiled, queued, lead): (bool, u64, &mut Option<(std::time::Instant, HostTimes)>),
    ) -> Result<bool, TensorError> {
        // Its first replay: every unit that runs it waits for the ops before it first, the trace's
        // store among them. Its B mover's program copies (`Session::restore_programs`) are queued
        // before the catch-ups below, so that they overlap the ops before; the first time, they
        // read a program store that the "store trace" op, queued on other units, may not have
        // written yet (on the simulator a role then runs words of zeros; on the card a Qwen4
        // 1,024-row chunk's tokens changed from process to process: `step354_program_segments`).
        let store_landed = self.traces.find(id)?.store_landed;
        // Its programs where it names them: another trace's may have taken the room since
        // (`ProgramCache::restore`).
        for (u, record) in records.iter_mut().enumerate() {
            if let Some(record) = record {
                if !store_landed && !PROBE_UNFENCED_STORE.load(Ordering::Relaxed) {
                    self.catch_up(u)?;
                }
                self.restore_programs(u, id, record)?;
            }
            if u == 0 && profiled && self.units[0].lists != queued {
                *lead = Some((std::time::Instant::now(), self.host.clone()));
            }
        }
        self.stage(HostStage::ReplayCheck, check);
        // Every unit that runs the trace starts after the ops before it.
        let catch_up = self.mark();
        for (u, record) in records.iter().enumerate() {
            if record.is_some() {
                self.catch_up(u)?;
            }
            if u == 0 && profiled && lead.is_none() && self.units[0].lists != queued {
                *lead = Some((std::time::Instant::now(), self.host.clone()));
            }
        }
        self.stage(HostStage::ReplayCatchUp, catch_up);
        self.traces.find_mut(id)?.store_landed = true;
        let start_calls = self.mark();
        // The profile mode stamps a window of the trace's ops on every unit.
        let window = match self.profiling.mode.is_some() {
            true => Some(self.profile_window(id)),
            false => None,
        };
        let barrier_base = self.barriers.arrivals;
        let Session {
            dev, units, traces, ..
        } = self;
        if let Some(w) = window {
            for unit in units.iter() {
                if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                    dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, w)?;
                }
            }
        }
        for (unit, ut) in units.iter_mut().zip(&traces.find(id)?.units) {
            let Some(ut) = ut else { continue };
            let (r, _) = unit.started()?;
            let generation_base = r.take_generations(ut.generations).wrapping_sub(1);
            // A stream in pieces: a `CALL` list for each, in order, with the same bases (a
            // `KERNEL`'s generation and a `BARRIER`'s target are the capture's, whichever piece).
            for &[channel, offset, count] in &ut.calls {
                let entry = [
                    tt_isa::dm::op::CALL,
                    channel,
                    offset,
                    count,
                    generation_base,
                    barrier_base,
                    0,
                    0,
                ];
                unit.queue(dev, &[entry], "trace", ut.generations != 0)?;
            }
            // The replay sets the roles' descriptors and semaphores without
            // the host.
            unit.started()?.0.forget_tile_state();
        }
        self.stage(HostStage::ReplayCall, start_calls);
        let bookkeeping = self.mark();
        self.record_replay(id, records)?;
        self.stage(HostStage::ReplayRecords, bookkeeping);
        Ok(window.is_some())
    }

    /// Take on in every unit's cache what the replay of trace `id` just queued does to it, by its
    /// `records`: a segmented trace's copies, in the order its stream makes them, what they evict
    /// fenced while it may still run. Host bookkeeping only, done once every unit's `CALL` is queued:
    /// between the `CALL`s it held each later unit's start back by its own copies' accounting (about
    /// 2 ms a segmented unit at 512-row chunks, the replay's first barrier waiting a staircase of
    /// them, profile 1797605275).
    fn record_replay(
        &mut self,
        id: TraceId,
        records: &mut [Option<Records>],
    ) -> Result<(), TensorError> {
        let Session {
            units,
            traces,
            counters,
            profiling,
            ..
        } = self;
        let t = traces.find_mut(id)?;
        for ((unit, ut), r) in units.iter_mut().zip(&mut t.units).zip(records) {
            let Some(ut) = ut.as_mut().filter(|ut| !ut.stream_copies.is_empty()) else {
                continue;
            };
            match r.replace(Records::Walked(None)) {
                None | Some(Records::Walked(None)) => {
                    record_copies(&mut unit.programs, ut)?;
                    ut.walked = Some(unit.programs.edits());
                    ut.settled = None;
                }
                Some(Records::Walked(Some(walk))) => {
                    let Walk {
                        before,
                        start,
                        copies,
                        walked,
                    } = *walk;
                    let unmoved = start.is_some() && walked == unit.programs.fingerprint();
                    record_copies(&mut unit.programs, ut)?;
                    ut.walked = Some(unit.programs.edits());
                    ut.settled = None;
                    if let Some(mut records) = before.and_then(|b| unit.programs.settle(&b)) {
                        if PROBE_WRONG_RECORDS.load(Ordering::Relaxed) {
                            records.probe_wrong();
                        }
                        ut.settled = Some(trace::SettledReplay {
                            reads: copies,
                            records,
                        });
                    } else if let Some(t) = start
                        .filter(|_| unmoved)
                        .and_then(|start| unit.programs.transition(&start))
                    {
                        // Not where its own last replay left the cache: how it moved from where it was.
                        keep_transition(ut, copies, t);
                    }
                }
                Some(Records::Kept) => {
                    let walked = checked_walk(&unit.programs, ut)?;
                    let settled = ut.settled.as_mut().expect("a kept replay's records");
                    // Its first replay where it was made notes the contents it holds at, so that a
                    // cache other traces' walks leave as this replay finds it takes it too.
                    unit.programs.note_settled(&mut settled.records);
                    unit.programs.replay_settled(&settled.records);
                    counters.kept_replays += 1;
                    if let Some(what) = walked.and_then(|w| w.differs(&unit.programs)) {
                        return Err(TensorError::Shape(format!(
                            "a segmented trace's kept program records on {:?} are not its \
                             replay's: {what} differ",
                            unit.tile
                        )));
                    }
                }
                Some(Records::Moved(i, matched)) => {
                    // Something between (a drain in `catch_up`) changed the cache: walked here as
                    // its restores and copies, which the copies already queued are.
                    if unit.programs.fingerprint() != matched {
                        record_programs(&mut unit.programs, &ut.programs)?;
                        record_copies(&mut unit.programs, ut)?;
                        ut.walked = Some(unit.programs.edits());
                        profiling.unit_records[1] -= 1;
                        profiling.unit_records[2] += 1;
                        continue;
                    }
                    let walked = checked_walk(&unit.programs, ut)?;
                    unit.programs.transit(&ut.transitions[i].record, 0);
                    ut.walked = Some(unit.programs.edits());
                    counters.moved_replays += 1;
                    if let Some(what) = walked.and_then(|w| w.differs(&unit.programs)) {
                        return Err(TensorError::Shape(format!(
                            "a segmented trace's program records from another trace's cache on \
                             {:?} are not its replay's: {what} differ",
                            unit.tile
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// What the host knows of trace `id`'s replay as it returns at `now`: its phases so far, from
    /// the host's time when it began and when unit 0 had its first list, and the programs it put
    /// back.
    fn replay_host(
        &mut self,
        id: TraceId,
        began: Option<(std::time::Instant, HostTimes)>,
        lead: Option<(std::time::Instant, HostTimes)>,
        now: std::time::Instant,
    ) -> crate::profile_mode::replays::ReplayHost {
        use crate::profile_mode::replays::{Phase, ReplayHost};
        let phases = |since: &Option<(std::time::Instant, HostTimes)>| {
            let Some((at, before)) = since else {
                return Default::default();
            };
            let mut p = self.host.replay_phases(before);
            let whole = now.duration_since(*at).as_secs_f64() * 1e6;
            p[Phase::Other as usize] = (whole - p.iter().sum::<f64>()).max(0.0);
            p
        };
        let mut host = ReplayHost {
            phases: phases(&began),
            lead: phases(&lead),
            ..Default::default()
        };
        if let (Some((at, _)), Some(ended)) = (&began, self.profiling.replay_ended) {
            host.phases[Phase::Between as usize] =
                at.saturating_duration_since(ended).as_secs_f64() * 1e6;
        }
        host.reloads = std::mem::take(&mut self.profiling.reloads);
        host.unit_records = self.profiling.unit_records;
        host.room = self.reload_room(id, &host.reloads);
        host
    }

    /// Why `reloads` were made before trace `id`'s replay: on the unit that took the most back, its
    /// cache, the trace's programs, and the other live traces' that lie over them.
    fn reload_room(
        &self,
        id: TraceId,
        reloads: &[crate::profile_mode::replays::Reload],
    ) -> Option<crate::profile_mode::replays::CacheRoom> {
        use crate::profile_mode::replays::{covered, CacheRoom};
        let mut per: std::collections::BTreeMap<u16, u64> = Default::default();
        for l in reloads {
            *per.entry(l.unit).or_default() += l.bytes;
        }
        let (&unit, _) = per
            .iter()
            .max_by_key(|(u, b)| (**b, std::cmp::Reverse(**u)))?;
        let u = unit as usize;
        // A trace's programs on the unit, each once: where they lie.
        let programs = |t: &trace::Trace| -> std::collections::BTreeMap<(u64, u64), u64> {
            let Some(ut) = t.units.get(u).and_then(Option::as_ref) else {
                return Default::default();
            };
            ut.programs
                .iter()
                .chain(&ut.stream_programs)
                .map(|(at, words, hash)| ((*at, *hash), words.len() as u64 * 4))
                .collect()
        };
        let own = programs(self.traces.get(&id.0)?);
        let ranges = |p: &std::collections::BTreeMap<(u64, u64), u64>| -> Vec<(u64, u64)> {
            p.iter().map(|(&(at, _), &b)| (at, at + b)).collect()
        };
        let mine = covered(&mut ranges(&own));
        let mut over: Vec<(u64, u64)> = (self.traces.others(id))
            .filter_map(|(other, t)| {
                // Where the two hold the same program at the same address, neither sends it out.
                let theirs: std::collections::BTreeMap<_, _> = programs(t)
                    .into_iter()
                    .filter(|(k, _)| !own.contains_key(k))
                    .collect();
                let mut theirs = ranges(&theirs);
                let alone = covered(&mut theirs);
                theirs.extend(ranges(&own));
                let shared = (mine + alone).saturating_sub(covered(&mut theirs));
                (shared > 0).then_some((other, shared))
            })
            .collect();
        over.sort_unstable();
        Some(CacheRoom {
            unit,
            cache: self.units[u].programs.region().len(),
            own: own.values().sum(),
            over,
        })
    }

    /// A profiled replay's sync and timing, from `start`, with the restore counts `restored` it
    /// began from and what the host knew of it as it was queued.
    pub(super) fn finish_replay(
        &mut self,
        start: std::time::Instant,
        restored: (u64, u64),
        mut host: Box<crate::profile_mode::replays::ReplayHost>,
    ) -> Result<(), TensorError> {
        use crate::profile_mode::replays::Phase;
        self.sync()?;
        self.profile_collect();
        host.mover_bytes = self.counters.mover_restored_bytes - restored.0;
        host.host_bytes = self.counters.restored_bytes - restored.1;
        host.drain = std::mem::take(&mut self.profiling.drain_time);
        host.host = start.elapsed();
        host.phases[Phase::Stamps as usize] = host.drain.as_secs_f64() * 1e6;
        host.phases[Phase::Card as usize] =
            host.host.saturating_sub(host.drain).as_secs_f64() * 1e6;
        if let Some(p) = self.profiling.mode.as_mut() {
            p.note_replay_host(*host);
        }
        self.profiling.replay_ended = Some(std::time::Instant::now());
        Ok(())
    }

    /// Give trace `id` back: once nothing queued runs it, its programs may be
    /// evicted, its stream's slots are free, and the frees it deferred happen.
    pub fn release_trace(&mut self, id: TraceId) -> Result<(), TensorError> {
        self.traces.find(id)?;
        self.sync()?;
        let t = self.traces.take(id)?;
        for (unit, held) in self.units.iter_mut().zip(t.unstored.into_iter().flatten()) {
            for (generation, at) in held {
                unit.programs.release_held(generation, at);
            }
        }
        for (u, (unit, ut)) in self.units.iter_mut().zip(t.units).enumerate() {
            let Some(ut) = ut else { continue };
            // A reset since the capture cleared the cache: what a hold named
            // is gone, and its address may be another trace's program now.
            for (generation, at) in ut.held_programs {
                unit.programs.release_held(generation, at);
            }
            if let Some(d) = self.dram.as_mut() {
                // Not a region another trace reads: it goes with the last that does.
                let others = || self.traces.iter().filter_map(|t| t.units[u].as_ref());
                let regions = ut.stream.iter().chain(&ut.borrowed);
                let regions = regions.filter(|p| !others().any(|t| t.reads(p)));
                for p in regions.chain(&ut.program_store) {
                    d.alloc.free(p);
                }
            }
        }
        for p in t.freed {
            // Another trace may hold it too.
            self.free_slots(p)?;
        }
        if let Some(d) = self.dram.as_mut() {
            d.alloc.free_ranges(t.exchanged);
        }
        self.sharing.owe(&t.scratch);
        // A capture that is open, or paused, may have taken some of it.
        if self.capture.is_none() && !self.paused.any() {
            self.free_scratch_due();
        }
        Ok(())
    }
}
