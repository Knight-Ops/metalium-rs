//! Queueing an op: which units its jobs start on, the barrier they wait for, and each unit's segments in turn.

use std::collections::VecDeque;

use tt_device::Transport;

use super::linking::LinkedGroups;
use super::program_bytes::op_programs_take;
use super::segments::{lead_with, streaming_segments, Segment};
use super::submit::shape_of;
use super::{linked_groups, HostStage, QueuedList, Session};
use crate::tensor::{self, Step, TensorError};
use crate::trace::{self, TraceError};

impl<T: Transport> Session<T> {
    /// The unit an op's jobs are dealt from (`docs/guide/traced-execution.md`): its queue `q` runs on
    /// unit `first + q`. Unit 0 everywhere but in a capture with [`Session::set_spread_capture`] on.
    /// Unit 0 runs a part of every op dealt from it, so it holds every distinct program of a trace
    /// (the program meter: Qwen4's QSA traces were refused there for room).
    ///
    /// Ops kept at unit 0: linked ops and products (their entries name their partners' tiles, or
    /// the next product's weights stream past their units), attention, the mesh's
    /// ([`Session::submit_jobs_on_first`]), and those spanning the units. Each such op seeds a
    /// segment: the ops after it, up to the next, start at one unit, a hash of it, below the units
    /// it ran on (the last product's, past which the next one's weights stream). A segment's ops
    /// so share their units, as dealt from unit 0 they did (a barrier between them is pruned where
    /// each unit reads what it wrote); every repeat of a layer deals as the last (planned
    /// residency's periods and holders see the same units); and the segments' programs are spread
    /// over the units rather than all on unit 0. Before the capture's first such op, unit 0.
    fn deal_start(
        &mut self,
        jobs: &[tensor::Job],
        desc: &crate::graph::OpDesc,
        units: usize,
    ) -> usize {
        if !self.settings.spread_capture {
            return 0;
        }
        let n = self.units.len();
        let spread = units.clamp(1, n);
        let Some(c) = self.capture.as_ref() else {
            return 0;
        };
        // The units the op's jobs occupy ([`Session::enqueue_work_inner`]'s width).
        let width = spread.min(jobs.len().max(1));
        let name = desc.name;
        let fixed = [
            "matmul",
            "product",
            "attention",
            "mesh",
            "exchange",
            "gather",
            "rows_to_dense",
            "rows_from_dense",
        ]
        .iter()
        .any(|k| name.contains(k))
            || desc.agent.is_some()
            || !desc.parts.is_empty()
            || self.next_op.pin_first
            || linked_groups(jobs, spread).is_ok_and(|l| l.is_some());
        if fixed {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            name.hash(&mut h);
            spread.hash(&mut h);
            for job in jobs {
                job.len().hash(&mut h);
            }
            self.next_op.deal_seed = Some(h.finish());
            return 0;
        }
        let (Some(seed), w) = (self.next_op.deal_seed, c.weight_units) else {
            return 0;
        };
        // Units past the last product's are where the next one's weights stream.
        let room = if w == 0 { n } else { w.min(n) };
        if n < 2 || width >= room {
            return 0;
        }
        (seed % (room - width + 1) as u64) as usize
    }

    /// Queue an op's jobs ([`Session::execute`] with batching): each unit's
    /// share as few lists as fit, then -- with more than one unit -- a barrier
    /// on every unit, since the next op may read what any unit wrote.
    pub(super) fn enqueue_work(
        &mut self,
        jobs: Vec<tensor::Job>,
        mut desc: crate::graph::OpDesc,
        units: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        let starts: Option<Vec<usize>> = self
            .capture
            .as_ref()
            .map(|c| c.units.iter().map(|u| u.stream.len()).collect());
        if cfg!(debug_assertions) {
            self.check_tensors(&jobs, &desc);
        }
        let mut what = "";
        let first = self.deal_start(&jobs, &desc, units);
        let start = self.mark();
        let result = self.enqueue_work_inner(jobs, units, first, budget, &mut what);
        // A linked op's programs, reserved until all its lists were queued (`place_linked`).
        for unit in &mut self.units {
            unit.programs.unreserve_all();
        }
        self.host.ops += 1;
        self.stage(HostStage::Enqueue, start);
        if let (Some(c), Some(starts)) = (self.capture.as_mut(), starts) {
            // Part of an op captured is no op a replay could run.
            if let Err(e) = &result {
                if c.failed.is_none() {
                    c.scattered = matches!(e, TensorError::Trace(TraceError::ProgramsScattered(_)));
                    c.crowded = matches!(e, TensorError::Trace(TraceError::ProgramsCrowded(_)));
                }
                c.failed.get_or_insert_with(|| format!("{what}: {e}"));
            }
            let planned = crate::l1::take_planned();
            let (cost, mut programs) = op_programs_take();
            if self.profiling.mode.is_none() {
                programs = Vec::new();
            }
            c.ops.push(trace::OpRecord {
                what,
                label: self.next_op.label,
                section: self.next_op.section,
                sections_crossed: 0,
                entries: c
                    .units
                    .iter()
                    .zip(starts)
                    .map(|(u, s)| s..u.stream.len())
                    .collect(),
                barrier: self.units.len() > 1,
                stamps: [0; crate::profile_mode::DETAILS],
                stamps_over: [0; crate::profile_mode::DETAILS],
                bytes: Default::default(),
                unit_bytes: Vec::new(),
                ahead: self.read_ahead.take_lists(),
                ahead_waits: self.read_ahead.take_waits(),
                l1_top: planned.top,
                l1_need: planned.need,
                shape: std::mem::take(&mut self.next_op.shape),
                allocs: std::mem::take(&mut self.next_op.allocs),
                writes_unread: Vec::new(),
                products: std::mem::take(&mut desc.products),
                desc: std::sync::Arc::new(desc),
                cost: self.next_op.take_flops(cost),
                programs,
                distinct: [0; 2],
                reuse: Default::default(),
                traffic: Default::default(),
                made_by: Vec::new(),
            });
            if c.planned {
                crate::graph::op_queued(c.ops.len());
            }
            let coords: Vec<(u8, u8)> = match self.settings.read_ahead_early {
                true if self.read_ahead.is_busy() => {
                    (self.units.iter().map(|u| (u.tile.x(), u.tile.y()))).collect()
                }
                _ => Vec::new(),
            };
            let early = self.settings.read_ahead_early.then_some(&coords[..]);
            self.read_ahead.move_busy(c, early);
        }
        result
    }

    /// [`tensor::probe_contiguous_b`]: each unit's weight streams (`GATHER_STREAM`, `B` only) as
    /// plain reads of `entry` bytes from a scratch region of their size, contiguous in channel
    /// `u % 8` (the chip's channels in order), allocated the first time the unit's record is seen
    /// and outside any capture's log and pool (never freed). A read ahead is left as it is.
    fn probe_contiguous_b(
        &mut self,
        queues: &mut [Vec<Step>],
        entry: u32,
    ) -> Result<(), TensorError> {
        let dram = self
            .dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("the contiguous-B probe needs GDDR".into()))?;
        let channels = dram.alloc.channel_count();
        for (u, steps) in queues.iter_mut().enumerate() {
            for step in steps.iter_mut() {
                let Step::List { entries, .. } = step else {
                    continue;
                };
                if !entries.iter().any(|e| e[0] == tt_isa::dm::record::GATHER) {
                    continue;
                }
                let mut out = Vec::with_capacity(entries.len());
                let mut i = 0;
                while i < entries.len() {
                    let head = entries[i];
                    let len = (tt_isa::dm::record::len(head[0])).max(1);
                    let moved = match head[0] == tt_isa::dm::record::GATHER {
                        true => tensor::contiguous_b_bytes(&head)?,
                        false => None,
                    };
                    let Some((bytes, b_at)) = moved else {
                        out.extend_from_slice(&entries[i..i + len]);
                        i += len;
                        continue;
                    };
                    let mut key_head = head;
                    key_head[2] = 0;
                    key_head[3] = 0;
                    let key = (u, key_head, [entries[i + 3], entries[i + 4]]);
                    let region = match dram.contiguous_b.get(&key) {
                        Some(&r) => r,
                        None => {
                            let held = dram.alloc.suspend();
                            let placed = dram.alloc.alloc_on(u % channels, bytes);
                            dram.alloc.resume(held);
                            let (channel, off, _) = placed?
                                .extents()
                                .next()
                                .expect("a placement on one channel");
                            dram.contiguous_b.insert(key, (channel as u32, off));
                            (channel as u32, off)
                        }
                    };
                    out.extend(tensor::contiguous_b_reads(b_at, bytes, region, entry)?);
                    i += len;
                }
                *entries = out;
            }
        }
        Ok(())
    }

    fn enqueue_work_inner(
        &mut self,
        jobs: Vec<tensor::Job>,
        units: usize,
        first: usize,
        budget: u64,
        what: &mut &'static str,
    ) -> Result<(), TensorError> {
        // The units the jobs were built for: the first `units` of the session's.
        let spread = units.clamp(1, self.units.len());
        // An op whose units hand each other data by credits (`tile_op::reuse`) is cut into
        // segments at the same chunks on every unit, a hole one placeholder a segment
        // ([`linked_groups`]).
        let mut linked = linked_groups(&jobs, spread)?;
        let lens: Vec<usize> = jobs.iter().map(Vec::len).collect();
        let first = if linked.is_some() { 0 } else { first };
        let mut queues = deal(jobs, spread, first, self.units.len());
        // Units that hand each other data by credits wait for each other themselves.
        if cfg!(debug_assertions) && linked.is_none() {
            self.assert_units_apart(&queues);
        }
        if self.capture.is_some() {
            self.next_op.shape = shape_of(&queues);
            self.next_op.allocs = self.dram.as_ref().map_or(0, |d| d.alloc.logged().len());
            self.apply_plan(&mut queues);
            let c = self.capture_mut()?;
            // A planned capture whose plan stopped queues nothing more: what the plan put in L1
            // for the ops before is not in GDDR, where the next ops would read it. It is refused.
            if c.planned && c.plan_mismatch.is_some() {
                return Ok(());
            }
            // A linked op's groups are cut again from what the plan rewrote, step for step (its
            // lists may have grown); cut from the jobs as queued, they dropped the rewrite.
            if linked.is_some() && c.applied.is_some() {
                linked = linked_groups(&jobs_of(&queues, &lens), spread)?;
            }
        }
        // A development probe (`docs/guide/matmul.md`): weight streams read from a
        // contiguous scratch in large entries. Not where units hand data on (their groups are cut).
        if let (Some(entry), None) = (tensor::probing_contiguous_b(), linked.as_ref()) {
            self.probe_contiguous_b(&mut queues, entry)?;
        }
        let (arriving, mut waits) = self.waits_before(&queues)?;
        let start = self.mark();
        // Every unit's cache has the same bounds (`limit_program_cache`).
        let cache = self.units[0].programs.region().len();
        let is_linked = linked.is_some();
        let mut lists = match linked {
            Some(groups) => linked_segments(groups, cache)?,
            // On this thread: scoped threads lost at every size measured, up to 4x, and on a decode
            // step's small uploads cost 0.4 ms an op (`failed-approaches.md`, segment threads).
            None => queues
                .into_iter()
                .map(|steps| match steps.is_empty() {
                    true => Ok(Default::default()),
                    false => streaming_segments(steps, cache)
                        .map(|segs| segs.into_iter().map(Some).collect()),
                })
                .collect::<Result<_, _>>()?,
        };
        self.stage(HostStage::Segments, start);
        if is_linked {
            let start = self.mark();
            self.place_linked(&lists)?;
            self.stage(HostStage::Place, start);
        }
        let barrier = self.next_barrier(arriving.len() as u32);
        if self.capture.is_some() && self.read_ahead.is_prefetching() {
            self.queue_prefetches(&mut lists, budget)?;
        }
        // With more than one unit, a barrier on each unit this op ran on, after
        // its share, since the next op may read what any of them wrote; a unit
        // it did not run on enqueues nothing, and catches up before its next
        // list ([`Session::catch_up`]). It rides at the end of the unit's last
        // list where there is room -- a list of its own was a second enqueue a
        // unit an op, half the host's time on many tiles (checklist 9.17) --
        // except while capturing, whose streams take it as an entry of its own.
        let fold = barrier.filter(|_| self.capture.is_none());
        let mut folded = vec![false; lists.len()];
        // Lists queued so far.
        let mut queued = 0usize;
        // In rounds: every unit's first list, then every unit's second, and
        // so on. A unit whose share is more than its ring holds makes the
        // host wait for room; enqueued unit by unit, that wait came before
        // the other units had anything to do, and they ran one after another
        // (a pipelined 1024^3 matmul on 8 tiles: 9 ms in the call, against
        // 0.4).
        while lists.iter().any(|q| !q.is_empty()) {
            for (u, q) in lists.iter_mut().enumerate() {
                let Some(Some(mut seg)) = q.pop_front() else {
                    continue;
                };
                if what.is_empty() && seg.what != tensor::BUSY_PREFETCH {
                    *what = seg.what;
                }
                self.wait_first(u, &mut seg, std::mem::take(&mut waits[u]))?;
                if let Some(entry) = fold {
                    if q.iter().all(Option::is_none)
                        && seg.entries.len() < tt_isa::dm::LIST_MAX as usize
                    {
                        if seg.streaming {
                            seg.entries[0][4] = 1;
                        }
                        seg.entries.push(entry);
                        folded[u] = true;
                    }
                }
                let at = self.captured(u);
                if let Err(e) = self.enqueue_segment(u, &seg, budget) {
                    if is_linked && queued > 0 {
                        // Its partners' lists, queued, wait on this unit's credits: the run
                        // stalls until its sync times out. `place_linked` reserves every
                        // list's programs so that this cannot come from the program cache;
                        // named here so that whatever else does is not an anonymous timeout.
                        eprintln!(
                            "session: a linked op ({}) refused on unit {u} after {queued} of \
                             its lists were queued, which wait on its credits: {e}",
                            *what
                        );
                    }
                    return Err(e);
                }
                queued += 1;
                if self.capture.is_some()
                    && self.read_ahead.is_busy()
                    && seg.what == tensor::BUSY_PREFETCH
                {
                    self.read_ahead.note_busy(u, at..self.captured(u));
                }
            }
        }
        if let Some(entry) = barrier {
            let start = self.mark();
            self.queue_barrier(entry, &arriving, &folded)?;
            self.stage(HostStage::Barrier, start);
        }
        Ok(())
    }

    /// The entries the capture holds for unit `u` so far; none outside one.
    fn captured(&self, u: usize) -> usize {
        self.capture.as_ref().map_or(0, |c| c.units[u].stream.len())
    }

    /// Panic if a unit of the op reads what another of its units writes, which nothing orders.
    fn assert_units_apart(&self, queues: &[Vec<Step>]) {
        let coords: Vec<_> = (self.units.iter().map(|u| (u.tile.x(), u.tile.y()))).collect();
        if let Some((r, w, ch, at)) = crate::barriers::read_before_written(queues, &coords) {
            panic!(
                "an op's unit {r} reads what its unit {w} writes (channel {ch}, {at:#x}), and \
                 nothing orders them: put both in one job, or submit two ops"
            );
        }
    }

    /// The units that arrive at this op's barrier, all of them started, and what each unit of
    /// `queues` waits for before its first list.
    ///
    /// The ones the op runs on arrive, in a capture too, whose trace then records how many did
    /// (`Capture::barriers`) for its replay to count. Nothing here loops over the session's other
    /// units: on many tiles that was a host cost every op paid.
    fn waits_before(
        &mut self,
        queues: &[Vec<Step>],
    ) -> Result<(Vec<usize>, Vec<Waits>), TensorError> {
        let mut arriving: Vec<usize> = (0..queues.len())
            .filter(|&u| !queues[u].is_empty())
            .collect();
        let mut waits = vec![Waits::default(); queues.len()];
        if self.units.len() < 2 {
            return Ok((arriving, waits));
        }
        // A released barrier is released by unit 0 once it arrives: it arrives at every one,
        // with a list of its own where the op did not run on it.
        if self.releasing()
            && !self.next_op.unbarriered
            && arriving.first().is_some_and(|&u| u != 0)
        {
            arriving.insert(0, 0);
        }
        // Unit 0 holds the barrier counter, which its mover's start resets: started even for
        // an op dealt past it ([`Session::deal_start`]).
        self.ensure_unit(0)?;
        for &u in &arriving {
            self.ensure_unit(u)?;
        }
        let arrivals = self.barriers.arrivals;
        for (u, waits) in waits.iter_mut().enumerate() {
            if queues[u].is_empty() {
                continue;
            }
            waits.run = (self.units[u].barrier_seen != arrivals).then_some(arrivals);
            waits.trace = self.capture.as_ref().and_then(|c| {
                (c.units[u].barriers_accounted != c.barrier_ops)
                    .then(|| arrivals.wrapping_sub(c.barriers_base))
            });
        }
        Ok((arriving, waits))
    }

    /// The barrier of the op being queued, at which `arrivals` units arrive; none where one unit is all
    /// there is, or the op takes none.
    fn next_barrier(&mut self, arrivals: u32) -> Option<[u32; 8]> {
        if self.units.len() < 2 || self.next_op.unbarriered || arrivals == 0 {
            return None;
        }
        self.barriers.arrivals = self.barriers.arrivals.wrapping_add(arrivals);
        let c = self.units[0].tile;
        Some([
            tt_isa::dm::op::BARRIER,
            self.barriers.arrivals,
            c.x() as u32,
            c.y() as u32,
            0,
            0,
            self.releasing() as u32,
            0,
        ])
    }

    /// Queue a prefetching product's `PREFETCH` lists (`tile_op::matmul::Plan::push_prefetched_jobs`)
    /// in a capture: each goes into its unit's stream ahead of the unit's catch-up wait, behind a
    /// wait for its anchor -- the last weight-streaming product, or the last the unit took
    /// part in ([`PrefetchAnchor`]) -- alone, so the unit reads its `B` while the ops since
    /// that product run. The unit ran nothing since it (the session took only such units),
    /// so nothing between touches the slots it reads into.
    fn queue_prefetches(&mut self, lists: &mut [Lists], budget: u64) -> Result<(), TensorError> {
        for (u, q) in lists.iter_mut().enumerate() {
            let first = q.front().and_then(Option::as_ref);
            if first.is_none_or(|seg| seg.what != tensor::PREFETCH) {
                continue;
            }
            let Some(seg) = q.pop_front().flatten() else {
                continue;
            };
            let anchor = self.read_ahead.anchor(u);
            let wait = self.barrier_wait(anchor);
            self.capture_mut()?.units[u].stream.push(wait);
            let at = self.captured(u);
            self.enqueue_segment(u, &seg, budget)?;
            self.read_ahead.note_list(u, at..self.captured(u), anchor);
        }
        Ok(())
    }

    /// Have unit `u`'s first list of an op, `seg`, wait for the barriers it sat out.
    fn wait_first(&mut self, u: usize, seg: &mut Segment, waits: Waits) -> Result<(), TensorError> {
        if let Some(rel) = waits.trace {
            // The trace's stream waits for the barrier, relative to the capture's
            // first as every captured target is, standing for the barriers the unit
            // sat out (which the profile mode's window counts as it counts
            // arrivals).
            let mut wait = self.barrier_wait(rel);
            let c = self.capture_mut()?;
            wait[tt_isa::dm::BARRIER_STANDS_FOR] = c.barrier_ops - c.units[u].barriers_accounted;
            c.units[u].barriers_accounted = c.barrier_ops;
            c.units[u].stream.push(wait);
        }
        let Some(target) = waits.run else {
            return Ok(());
        };
        if self.capture.is_none() && lead_with(seg, self.barrier_wait(target)) {
            self.units[u].barrier_seen = target;
            return Ok(());
        }
        // The capture's own run waits now, in a list of its own the trace does not hold; so does a
        // list already as long as a list may be.
        let start = self.mark();
        self.catch_up_to(u, target)?;
        self.stage(HostStage::Barrier, start);
        Ok(())
    }

    /// Queue the op's barrier `entry` on the units `arriving` at it whose last list it is not `folded`
    /// into, and record it in the capture.
    fn queue_barrier(
        &mut self,
        entry: [u32; 8],
        arriving: &[usize],
        folded: &[bool],
    ) -> Result<(), TensorError> {
        if let Some(c) = self.capture.as_mut() {
            // Relative to the capture's first: a replay adds its own. Only the
            // units the op ran on arrive; one that sat it out waits before its
            // next op ([`Session::wait_first`]) and at the trace's end (`end_trace`).
            let rel = entry[1].wrapping_sub(c.barriers_base);
            c.barriers += arriving.len() as u32;
            c.barrier_ops += 1;
            for &u in arriving {
                c.units[u].barriers_accounted = c.barrier_ops;
                c.units[u]
                    .stream
                    .push([entry[0], rel, entry[2], entry[3], 0, 0, entry[6], 0]);
            }
        }
        let Session { dev, units, .. } = self;
        for &u in arriving {
            if !folded.get(u).copied().unwrap_or(false) {
                let unit = &mut units[u];
                let (r, m) = unit.started()?;
                let number = m.enqueue(dev, r.window(), &[entry])?;
                unit.queued.push_back(QueuedList {
                    roles: false,
                    number,
                    kernels: false,
                    what: "barrier",
                });
            }
        }
        for &u in arriving {
            units[u].barrier_seen = entry[1];
        }
        Ok(())
    }
}

/// A unit's lists of an op, in order; `None` where a linked op leaves it out of a round.
type Lists = VecDeque<Option<Segment>>;

/// The barriers a unit must wait for before its first list of an op: the latest before the op, where
/// it sat out the ops up to it. Taken before the op's own barrier is counted, since that target
/// includes the unit's own arrival, which it would wait for in vain.
#[derive(Clone, Default)]
struct Waits {
    /// Its target on the card. It rides at the front of the list ([`lead_with`]), not in a list of its
    /// own.
    run: Option<u32>,
    /// In a capture, what the trace's stream waits for, by the trace's own count: the capture's run may
    /// have synced since (the profile mode syncs after every op), which catches every unit up on the
    /// card but puts no wait in a replay's stream.
    trace: Option<u32>,
}

/// `jobs` on a queue a unit: queue `u` is unit `u`'s, those before `first` ([`Session::deal_start`])
/// empty. One queue a unit the op can run on, not one a unit of the session: on many
/// tiles the empty ones were most of the host's time laying an op out (a
/// 120-tile session at a spread of 2: 7 us an op against 1.6 on 2 tiles).
fn deal(jobs: Vec<tensor::Job>, spread: usize, first: usize, session: usize) -> Vec<Vec<Step>> {
    // Dealt from past unit 0, an op of fewer jobs than units spans only its jobs' (each job is
    // still on queue `j % spread`).
    let width = spread.min(jobs.len().max(1));
    let (first, width) = match first > 0 && first + width <= session {
        true => (first, width),
        false => (0, spread),
    };
    let mut queues: Vec<Vec<Step>> = vec![Vec::new(); first + width];
    for (j, job) in jobs.into_iter().enumerate() {
        queues[first + j % width].extend(job);
    }
    queues
}

/// The jobs, of `lens` steps, that [`deal`] dealt over all of `queues`.
fn jobs_of(queues: &[Vec<Step>], lens: &[usize]) -> Vec<tensor::Job> {
    let mut taken = vec![0; queues.len()];
    let jobs = lens.iter().enumerate().map(|(j, &len)| {
        let u = j % queues.len();
        let at = taken[u];
        taken[u] += len;
        queues[u][at..at + len].to_vec()
    });
    jobs.collect()
}

/// A linked op's groups as each unit's lists: a segment a group.
fn linked_segments(groups: LinkedGroups, cache: u64) -> Result<Vec<Lists>, TensorError> {
    let segment = |steps: Vec<Step>| {
        let mut segments = streaming_segments(steps, cache)?;
        match (segments.len(), segments.pop()) {
            (1, Some(segment)) => Ok(segment),
            (n, _) => Err(TensorError::Shape(format!(
                "a linked op's chunk group made {n} segments, not one"
            ))),
        }
    };
    let unit = |groups: Vec<Option<Vec<Step>>>| {
        let lists = groups.into_iter();
        lists.map(|group| group.map(segment).transpose()).collect()
    };
    groups.into_iter().map(unit).collect()
}
