//! The profile mode and the timestamper streams: starting, draining and attributing the units' stamps.

use tt_device::{Device, Transport, TransportError};
use tt_isa::dm::trace_mode::TraceWord;
use tt_isa::dm::words;
use tt_isa::noc::Noc0;

use super::dataflow::{clear_nc_log, nc_log_words, take_nc_log, take_totals, write_counter_table};
use super::{Session, Unit};
use crate::profile_mode::{CounterTable, Detail, Profiler};
use crate::runtime::{self, Resident, RunError};
use crate::tensor::TensorError;
use crate::trace::{self, TraceId};

/// The timestamper streams, the profile mode over them, and what it was told of the replay being queued.
pub(super) struct Profiling {
    /// Every run's phases since the last [`Session::take_profile`].
    pub(super) runs: runtime::Profile,
    /// Each unit's timestamper stream so far, between
    /// [`Session::profile_start`] and [`Session::profile_stop`].
    pub(super) streams: Option<Vec<crate::profile::UnitProfile>>,
    /// The profile mode ([`Session::profile_mode`]): what the stamps are attributed to.
    pub(super) mode: Option<Profiler>,
    /// Each unit's stamps since the profile mode's last attribution.
    drained: Vec<Vec<tt_device::trace::TraceEvent>>,
    /// The host's time reading stamps back ([`Profiling::drain`]) since the profile mode last asked.
    pub(super) drain_time: std::time::Duration,
    /// Where each unit's stream goes, and its bytes ([`Session::set_profile_buffer`]): the fixed
    /// trace buffer unless moved.
    pub(super) buffer: (u64, u64),
    /// The last counter table generation a probe set ([`Session::probe_counter_words`]).
    #[cfg(any(test, feature = "test-probes"))]
    pub(super) counter_generation: u32,
    /// The profile mode's: the programs the replay being queued put back.
    pub(super) reloads: Vec<crate::profile_mode::replays::Reload>,
    /// The replay's units by how their programs went back: `[kept, moved, walked]`
    /// ([`Records`](super::program_store::Records)).
    pub(super) unit_records: [u32; 3],
    /// When the last profiled replay ended.
    pub(super) replay_ended: Option<std::time::Instant>,
}

impl Default for Profiling {
    fn default() -> Self {
        Profiling {
            runs: Default::default(),
            streams: None,
            mode: None,
            drained: Vec::new(),
            drain_time: Default::default(),
            buffer: FIXED_BUFFER,
            #[cfg(any(test, feature = "test-probes"))]
            counter_generation: 0,
            reloads: Vec::new(),
            unit_records: [0; 3],
            replay_ended: None,
        }
    }
}

/// The trace buffer's place in L1 and its bytes.
const FIXED_BUFFER: (u64, u64) = (
    tt_isa::mailbox::TRACE_BUFFER,
    tt_isa::mailbox::TRACE_BUFFER_BYTES,
);

impl Profiling {
    /// The mover's `tt_isa::dm::TRACE` word: the profile mode's detail, or every entry for a bare
    /// [`Session::profile_start`].
    pub(super) fn trace_word(&self) -> TraceWord {
        self.mode
            .as_ref()
            .map_or(TraceWord::new(tt_isa::dm::trace_mode::FULL), |p| {
                p.options.trace_word()
            })
    }

    /// The counter table every unit's NC samples and its generation, where the mode asks for one.
    pub(super) fn counters(&self) -> Option<(CounterTable, u32)> {
        let p = self.mode.as_ref().filter(|p| p.options.logs_nc())?;
        Some((p.options.counters?, p.counter_generation))
    }

    /// Have `r`'s runs stamp what the mode asks of the roles: their events if `roles`, and T0's and
    /// T2's batch tables in [`Detail::Pipeline`].
    pub(super) fn stamp_roles(&self, r: &mut Resident<Noc0>, roles: bool) {
        let options = self.mode.as_ref().map(|p| &p.options);
        r.set_profiling(true);
        r.set_profile_roles(roles);
        r.set_profile_push(options.is_some_and(|o| o.push));
        r.set_profile_batches(options.is_some_and(|o| o.detail == Detail::Pipeline));
    }

    /// Move the events of `unit`, unit `u`, into the profile and start its stream empty
    /// again, so the 1024-event buffer bounds one operation, not a whole profile.
    fn drain<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        unit: &Unit,
        u: usize,
    ) -> Result<(), TransportError> {
        let (Some(p), Some(r)) = (self.streams.as_mut(), unit.resident.as_ref()) else {
            return Ok(());
        };
        let (buffer, bytes) = self.buffer;
        let drain_start = std::time::Instant::now();
        let tile = unit.tile;
        let events = match (dev.read_trace(r.window(), tile, buffer), self.mode.as_mut()) {
            // The profile mode never fails a run: an op whose stamps outran the buffer is reported as
            // such, and the buffer starts again.
            (
                Err(TransportError::Hazard {
                    reason: tt_device::trace::OVERFLOWED,
                    ..
                }),
                Some(pr),
            ) => {
                pr.overflowed(u);
                Vec::new()
            }
            (events, _) => events?,
        };
        // The pipeline detail's batch log (`dm::BATCH_LOG`), read with the stamps that name its
        // records and emptied for the next; and NC's entry log, in that detail or with tile
        // counters at the default one (whose `BATCH_LOG` holds B's sums instead).
        let events = match self.mode.as_ref() {
            Some(pr) if pr.options.logs_nc() && unit.mover.is_some() => {
                let events = if pr.options.detail == Detail::Pipeline {
                    let used = dev
                        .read32(r.window(), tile, tt_isa::dm::BATCH_LOG)?
                        .min(tt_isa::dm::BATCH_LOG_WORDS - 1);
                    let mut bytes = vec![0u8; used as usize * 4];
                    if used > 0 {
                        dev.read(r.window(), tile, tt_isa::dm::BATCH_LOG + 4, &mut bytes)?;
                        dev.write32(r.window(), tile, tt_isa::dm::BATCH_LOG, 0)?;
                    }
                    let log: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect();
                    crate::profile_mode::splice_batch_log(events, &log)
                } else {
                    events
                };
                // NC's entry log, placed on the counter as it reads now.
                let (log, lost) = take_nc_log(dev, r.window(), tile)?;
                if log.is_empty() && lost == 0 {
                    events
                } else {
                    let now = dev.wall_clock(r.window(), tile)?;
                    crate::profile_mode::splice_nc_log(events, &log, lost, now)
                }
            }
            _ => events,
        };
        // B's own sums (`dm::b_totals`), in the same log under the other details.
        if let Some(pr) = self.mode.as_mut() {
            if pr.options.counts_totals() && unit.mover.is_some() {
                let rows = take_totals(dev, r.window(), tile)?;
                pr.rows(u, rows);
            }
        }
        if self.mode.is_some() {
            // The profile mode attributes them ([`Session::profile_collect`]) and keeps no raw stream.
            if self.drained.len() <= u {
                self.drained.resize(u + 1, Vec::new());
            }
            self.drained[u].extend(events);
        } else {
            p[u].events.extend(events);
        }
        let configured = dev.configure_trace(r.window(), tile, buffer, bytes);
        let took = drain_start.elapsed();
        self.drain_time += took;
        crate::profile_mode::note_readback(took);
        configured
    }
}

/// The events unit stream `uc`'s entries `range` could stamp in the profile mode, at most, in
/// [`crate::profile_mode::Detail::Ops`], `Full` and `Pipeline`: three a stamped entry (its begin and end and a
/// `KICK` or `ROLES_DONE` inside), and for a `PAIR_CALL`, its reader section's entries (B runs them;
/// NC, which runs the writer's, does not stamp). B also stamps each fetch of a chunk of the stream
/// or of a reader section and the chunk's patch, an outer chunk's read ahead, a pair's start, its
/// read ahead and its wait for its writer, and each prefetch `WAIT`
/// (`tt_isa::dm::trace_mode::FETCH`, `PATCH`, `READ_AHEAD`, `PAIR_START`, `WRITER_WAIT`,
/// `PREFETCH_WAIT`): two events each, and `range` may touch one chunk more than it fills. A prefetch `GATHER` adds its two `READ_BYTES` marks
/// (`crate::profile_mode::PREFETCH_MARKS`), here though the second may fall under a later op.
/// `Pipeline` stamps as `Ops` does and one base after a kernel
/// ([`crate::profile_mode::ProfileOptions::stamps`]), and logs its batch tables in B's batch log:
/// a header and the roles' run totals a kernel and six words a batch, one input `CB` reserve each,
/// charged to the window at the log's rate ([`crate::profile_mode::batch_log_cost`]).
pub(super) fn op_stamps(
    uc: &trace::UnitCapture,
    calls: &trace::CallIndex,
    range: core::ops::Range<usize>,
) -> [u32; crate::profile_mode::DETAILS] {
    use crate::profile_mode::{ProfileOptions, DETAILS};
    let options = |detail| ProfileOptions {
        detail,
        ..ProfileOptions::default()
    };
    let details = [
        options(Detail::Ops),
        options(Detail::Full),
        options(Detail::Pipeline),
        options(Detail::Release),
    ];
    let mut count = [0u32; DETAILS];
    debug_assert_eq!(details.len() + 1, DETAILS);
    let mut log_words = 0u32;
    let mut nc_words = 0u32;
    let mut add = |entries: &[[u32; 8]]| {
        let mut i = 0;
        while i < entries.len() {
            let head = entries[i][0];
            for (c, d) in count.iter_mut().zip(&details) {
                *c += d.stamps(head);
            }
            if words::Wait::of(&entries[i]) == Some(words::Wait::PREFETCH) {
                count[0] += 2;
                count[2] += 2;
                count[3] += 2;
            }
            if words::Buffer::of(&entries[i]).is_some_and(tt_isa::dm::words::Buffer::begins_batch) {
                log_words += tt_isa::mailbox::BATCH_TIME_WORDS * 2;
            }
            if matches!(head, tt_isa::dm::op::KERNEL | tt_isa::dm::op::KERNEL_WAIT) {
                // A record's header and the three roles' run totals.
                log_words += 1 + 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS;
            }
            use tt_isa::dm::record;
            let ahead = |g: record::Gather| {
                g.op == record::GatherOp::Gather && g.word.contains(record::GatherFlags::PREFETCH)
            };
            if record::Gather::of(&entries[i]).is_some_and(ahead) {
                for c in &mut count {
                    *c += crate::profile_mode::PREFETCH_MARKS;
                }
            }
            i += (tt_isa::dm::record::len(head) as usize).max(1);
        }
    };
    let chunks = |n: usize| 2 * n.div_ceil(tt_isa::dm::TRACE_CHUNK_ENTRIES as usize) as u32;
    // A stream chunk's fetch, patch and read ahead.
    let fetches = 3 * (chunks(range.len()) + 2);
    let mut waits = 0;
    let mut i = range.start;
    while i < range.end.min(uc.stream.len()) {
        let head = uc.stream[i][0];
        if head == tt_isa::dm::op::PAIR_CALL {
            // Its start, its read ahead and its wait for its writer.
            waits += 6;
            if let Some(k) = calls.get(i) {
                if let Some(reader) = uc.pending_sections.get(2 * k) {
                    // Each reader chunk's fetch and patch.
                    waits += 2 * chunks(reader.len());
                    add(reader);
                }
                if let Some(writer) = uc.pending_sections.get(2 * k + 1) {
                    nc_words += nc_log_words(writer);
                }
            }
        } else {
            add(&uc.stream[i..i + 1]);
        }
        i += (tt_isa::dm::record::len(head) as usize).max(1);
    }
    count[2] += crate::profile_mode::batch_log_cost(log_words);
    count[2] += crate::profile_mode::nc_log_cost(nc_words);
    // Tile counters at the default detail: its stamps, and NC's log.
    let ops = count[Detail::Ops as usize];
    count[crate::profile_mode::OPS_WITH_COUNTERS] =
        ops + crate::profile_mode::nc_log_cost(nc_words);
    count.map(|c| c + fetches + waits)
}

impl<T: Transport> Session<T> {
    /// Record what every unit's data mover and role runners do from now on,
    /// through each tile's debug timestamper (`crate::profile`), until
    /// [`Session::profile_stop`]. Each unit's stream is drained after every
    /// operation, so a profile may span any number of ops.
    ///
    /// Refused on the simulator, which does not model the event stream
    /// (divergence row 54).
    pub fn profile_start(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        if self.dev.transport().is_simulated() {
            return Err(RunError::Transport(TransportError::Hazard {
                address: tt_isa::tensix::timestamper::TIMESTAMP,
                reason: "ttsim does not model the timestamper's event stream (divergence row 54)",
            }));
        }
        if self.profiling.streams.is_some() {
            return Ok(());
        }
        // Stamping is compiled into the firmware only with its `profile` feature; without it there
        // is nothing to record. Checked on unit 0's mover, once it has started.
        if self.units.first().is_some_and(|u| u.resident.is_none()) {
            self.prepare_unit(0)?;
        }
        if self.dram.is_some() && self.units[0].mover.is_none() {
            // Movers start with their first list; this one is needed now, to ask it.
            self.ensure_unit(0).map_err(|e| match e {
                TensorError::Run(r) => r,
                TensorError::Transport(t) => RunError::Transport(t),
                _ => RunError::Transport(TransportError::Hazard {
                    address: tt_isa::dm::CAPS,
                    reason: "unit 0's data mover did not start, so whether it can stamp is unknown",
                }),
            })?;
        }
        if self.units[0].mover.as_ref().is_some_and(|m| !m.stamps()) {
            return Err(RunError::Transport(TransportError::Hazard {
                address: tt_isa::dm::CAPS,
                reason: "this firmware cannot stamp its work: build with the `profile` feature \
                         (`burn-tt/profile`, `tt-tests/profile`; `cargo xtask silicon --profile`)",
            }));
        }
        self.profiling.streams = Some(Vec::new());
        let (buffer, bytes) = self.profiling.buffer;
        let trace_word = self.profiling.trace_word();
        let profile_generation = (self.units[0]
            .resident
            .as_ref()
            .map(|r| self.dev.wall_clock(r.window(), self.units[0].tile))
            .transpose()?
            .unwrap_or(0) as u32)
            | 1;
        if let Some(p) = self.profiling.mode.as_mut() {
            p.counter_generation = profile_generation;
        }
        let counters = self.profiling.counters();
        let mut units = Vec::with_capacity(self.units.len());
        for u in 0..self.units.len() {
            if self.units[u].resident.is_none() {
                self.prepare_unit(u)?;
            }
            let Session {
                dev,
                units: us,
                profiling,
                settings,
                ..
            } = self;
            let unit = &mut us[u];
            let r = unit.resident.as_mut().expect("prepared above");
            dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
            profiling.stamp_roles(r, settings.profile_roles);
            // A batch table left by an earlier process (L1 outlives one) is never stamped as
            // this profile's: the mover stamps a table whose count is not zero.
            for role in [0, 2] {
                let count = tt_isa::mailbox::role::Mailbox::of(role).batch_count();
                dev.write32(r.window(), unit.tile, count, 0)?;
            }
            dev.write(r.window(), unit.tile, tt_isa::dm::BATCH_LOG, &[0; 8])?;
            // NC's entry log starts empty and disarmed: B arms it pair by pair
            // (`TraceFlags::NC_LOG`).
            clear_nc_log(dev, r.window(), unit.tile)?;
            // The counters NC samples at each logged pair: the table, then its generation, which
            // NC takes up at its next sample (the profile's start clock, odd, so never 0).
            if let (Some((table, generation)), true) = (counters, unit.mover.is_some()) {
                write_counter_table(dev, r.window(), unit.tile, &table, generation)?;
            }
            if unit.mover.is_some() {
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, trace_word.bits())?;
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0)?;
            }
            let counter_at_start = dev.wall_clock(r.window(), unit.tile)?;
            units.push(crate::profile::UnitProfile {
                tile: unit.tile,
                events: Vec::new(),
                counter_at_start,
                host_at_start: std::time::Instant::now(),
            });
        }
        self.profiling.streams = Some(units);
        Ok(())
    }

    /// Stop profiling and return what was recorded since
    /// [`Session::profile_start`], with the tiles' clock measured over it.
    pub fn profile_stop(&mut self) -> Result<crate::profile::DeviceProfile, RunError> {
        self.sync_run()?;
        let Some(mut units) = self.profiling.streams.take() else {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "profile_stop without profile_start",
            }));
        };
        let mut ticks_per_us = 0.0;
        let (buffer, _) = self.profiling.buffer;
        for (u, p) in units.iter_mut().enumerate() {
            let Session { dev, units: us, .. } = self;
            let unit = &mut us[u];
            let Some(r) = unit.resident.as_mut() else {
                continue;
            };
            p.events
                .extend(dev.read_trace(r.window(), unit.tile, buffer)?);
            r.set_profiling(false);
            if unit.mover.is_some() {
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, 0)?;
            }
            let nc_trace = tt_isa::dm::Mover::NC.at(tt_isa::dm::TRACE);
            dev.write32(r.window(), unit.tile, nc_trace, 0)?;
            if u == 0 {
                let now = dev.wall_clock(r.window(), unit.tile)?;
                let us_elapsed = p.host_at_start.elapsed().as_secs_f64() * 1e6;
                ticks_per_us = (now - p.counter_at_start) as f64 / us_elapsed;
            }
        }
        Ok(crate::profile::DeviceProfile {
            units,
            ticks_per_us,
        })
    }

    /// Turn the profile mode on (`Some`) or off (`None`, returning what it recorded): where the
    /// device's time goes, op by op, for whatever runs, eager or traced (`crate::profile_mode`).
    /// While it is on, every op is synced and timed alone, and every replay stamps the next window
    /// of its ops. Refused on the simulator, which does not model the stamp stream.
    pub fn profile_mode(
        &mut self,
        options: Option<crate::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile_mode::ProfileReport>, RunError> {
        match options {
            Some(options) => {
                if self.profiling.mode.is_some() || self.profiling.streams.is_some() {
                    return Err(RunError::Transport(TransportError::Hazard {
                        address: 0,
                        reason: "the profile mode is already on, or a bare profile is running",
                    }));
                }
                self.settings.profile_roles = options.roles;
                self.profiling.mode = Some(Profiler::new(options, 0));
                if let Err(e) = self.profile_start() {
                    self.profiling.mode = None;
                    return Err(e);
                }
                let counter = self.unit0_clock()?;
                // The counter table's generation `profile_start` chose stays: a unit started later
                // is given the table under it, and NC takes up no table of generation 0.
                let generation = self
                    .profiling
                    .mode
                    .as_ref()
                    .map_or(0, |p| p.counter_generation);
                let mut profiler = Profiler::new(options, counter);
                profiler.counter_generation = generation;
                self.profiling.mode = Some(profiler);
                Ok(None)
            }
            None => {
                let report = self.profile_report()?;
                self.profiling.mode = None;
                self.profiling.drained.clear();
                if self.profiling.streams.is_some() {
                    self.profile_stop()?;
                }
                Ok(report)
            }
        }
    }

    /// What the profile mode has recorded so far, if it is on.
    pub fn profile_report(
        &mut self,
    ) -> Result<Option<crate::profile_mode::ProfileReport>, RunError> {
        if self.profiling.mode.is_none() {
            return Ok(None);
        }
        self.sync_run()?;
        self.profile_collect();
        let counter = self.unit0_clock()?;
        if self
            .profiling
            .mode
            .as_ref()
            .is_some_and(|p| p.options.counters.is_some())
        {
            let mut status = Vec::new();
            let Session { dev, units, .. } = self;
            for (u, unit) in units.iter().enumerate() {
                if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                    let loaded =
                        dev.read32(r.window(), unit.tile, tt_isa::dm::nc_counters::LOADED)?;
                    let refused =
                        dev.read32(r.window(), unit.tile, tt_isa::dm::nc_counters::REFUSED)?;
                    status.push((u as u16, loaded, refused));
                }
            }
            if let Some(p) = self.profiling.mode.as_mut() {
                p.counter_status = status;
            }
        }
        Ok(self.profiling.mode.as_ref().map(|p| p.report(counter)))
    }

    fn unit0_clock(&mut self) -> Result<u64, RunError> {
        let Session { dev, units, .. } = self;
        match units
            .first()
            .and_then(|u| u.resident.as_ref().map(|r| (r, u.tile)))
        {
            Some((r, tile)) => Ok(dev.wall_clock(r.window(), tile)?),
            None => Ok(0),
        }
    }

    /// Hand the stamps drained since the last call to the profile mode, for what it was waiting
    /// to attribute (an eager op, or a replay).
    pub(super) fn profile_collect(&mut self) {
        let Some(p) = self.profiling.mode.as_mut() else {
            return;
        };
        let drained = std::mem::take(&mut self.profiling.drained);
        let was_replay = p.expecting_replay();
        p.drained(&drained);
        if was_replay {
            // The next list is no replay: it stamps every entry again.
            let Session { dev, units, .. } = self;
            for unit in units.iter() {
                if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                    let _ = dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0);
                }
            }
        }
    }

    /// [`Profiling::drain`] of unit `u`.
    pub(super) fn drain(&mut self, u: usize) -> Result<(), TransportError> {
        let Session {
            dev,
            units,
            profiling,
            ..
        } = self;
        profiling.drain(dev, &units[u], u)
    }

    /// The window of trace `id`'s ops its next replay stamps (`tt_isa::dm::TRACE_WINDOW`), its ops
    /// made known to the profile mode on its first replay.
    pub(super) fn profile_window(&mut self, id: TraceId) -> u32 {
        let detail = self
            .profiling
            .mode
            .as_ref()
            .map_or(0, |p| p.options.stamp_column());
        let (ops, unit_barriers) = self
            .traces
            .get(&id.0)
            .map_or((&[][..], &[][..]), |t| (&t.ops, &t.unit_barriers));
        let Some(p) = self.profiling.mode.as_mut() else {
            return 0;
        };
        p.know_trace(id.0, || {
            let info = ops
                .iter()
                .map(|o| crate::profile_mode::OpInfo {
                    label: o.label,
                    what: o.what,
                    section: o.section,
                    sections_crossed: o.sections_crossed,
                    entries: o.entries.iter().map(|r| r.len() as u64).sum::<u64>() + o.bytes.listed,
                    units: o
                        .entries
                        .iter()
                        .filter(|r| r.len() > usize::from(o.barrier))
                        .count(),
                    bytes: o.bytes,
                    unit_bytes: o.unit_bytes.clone(),
                    writes_unread: o.writes_unread.clone(),
                    flops: o.cost.flops,
                    flop_phases: o.cost.flop_phases,
                    distinct_read: o.distinct[0],
                    distinct_write: o.distinct[1],
                    reuse: o.reuse,
                    traffic: o.traffic,
                    made_by: o.made_by.clone(),
                    products: o.products.clone(),
                    programs: o.programs.clone(),
                    other_card: o.desc.agent.is_some(),
                    load: crate::profile_mode::entries::Entries::of(&o.unit_bytes, o.entries.len()),
                    units_over: o.stamps_over[detail],
                })
                .collect();
            let stamps = ops.iter().map(|o| o.stamps[detail]).collect();
            let segmented = !ops.is_empty() && ops.iter().all(|o| o.barrier);
            (info, stamps, segmented, unit_barriers.to_vec())
        });
        p.next_window(id.0)
    }

    /// The phases of every run since the last call, and forget them.
    pub fn take_profile(&mut self) -> runtime::Profile {
        std::mem::take(&mut self.profiling.runs)
    }

    /// Whether a profile records the roles' events as well as the mover's
    /// (the default; `Resident::set_profile_roles`). A profile of pipelined
    /// work wants the mover's alone.
    pub fn set_profile_roles(&mut self, on: bool) {
        self.settings.profile_roles = on;
    }

    /// Give the timestamper `bytes` of L1 at the top of the program cache instead of the
    /// fixed 1,024-event buffer, the cache shrunk to what is left below them and emptied
    /// ([`Session::limit_program_cache`]); `None` puts both back. For profiling a stretch
    /// of ops the fixed buffer cannot hold, one stream to a [`Session::sync`] -- a trace
    /// replay above all, which runs to its end with no sync inside
    /// (`docs/learnings/profiling.md`). Refused while a capture is open, a trace
    /// lives (it holds programs in the cache) or a profile runs.
    #[doc(hidden)]
    pub fn set_profile_buffer(&mut self, bytes: Option<u64>) -> Result<(), TensorError> {
        let full = tt_isa::l1::PROGRAM_CACHE;
        let refuse = |why: &str| Err(TensorError::Shape(format!("set_profile_buffer: {why}")));
        if self.capture.is_some() || !self.traces.is_empty() || self.profiling.streams.is_some() {
            return refuse("a capture, a trace or a profile is live");
        }
        let (buffer, cache) = match bytes {
            None => (FIXED_BUFFER, full.len()),
            Some(b) if b % tt_isa::tensix::timestamper::EVENT_BYTES == 0 && b < full.len() => {
                ((full.end - b, b), full.len() - b)
            }
            Some(_) => return refuse("whole 16-byte events, less than the program cache"),
        };
        self.limit_program_cache(cache)?;
        self.profiling.buffer = buffer;
        Ok(())
    }
}
