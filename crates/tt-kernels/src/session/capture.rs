//! Capturing a trace: beginning one, and recording what the units are sent.

use tt_device::Transport;
use tt_isa::dm::words;

use super::probes::{probing_background, probing_space};
use super::program_bytes::program_meter_reset;
use super::programs::stored_program;
use super::segments::{capture_commands, Segment};
use super::Session;
use crate::tensor::{self, TensorError};
use crate::trace::{self, TraceError};

impl<T: Transport> Session<T> {
    /// Add a segment about to be enqueued on unit `u` to the capture, as a
    /// replay will run it: before its kernel, the setup run [`Resident::reserve`]
    /// did for it, if any, as a kernel of its own, and `POKE`s for whatever
    /// of the roles' descriptors the stream has not set; then its entries,
    /// each `KERNEL`'s, `LAUNCH`'s and `KERNEL_WAIT`'s generation relative to
    /// the capture and the programs they name held, a packet's sections stored
    /// as streams of their own.
    ///
    /// [`Resident::reserve`]: crate::runtime::Resident::reserve
    pub(super) fn capture_segment(
        &mut self,
        u: usize,
        seg: &Segment,
        entries: &[[u32; 8]],
    ) -> Result<(), TensorError> {
        let mut kernel_descriptors = None;
        let mut setup = None;
        if let Some(kernel) = seg.kernel() {
            let Session { dev, units, .. } = self;
            let (r, _) = units[u].started()?;
            let mut d = Vec::with_capacity(3);
            for t in 0..3 {
                d.push(r.queued_descriptor(dev, &kernel, t)?);
            }
            kernel_descriptors = Some((d, kernel.dst_fmt));
            setup = r.take_setup_run();
        }
        let mut held = Vec::new();
        // The setup's program placed before the unit's capture is taken out below: placing it may
        // begin a program segment (`Session::segment_break`), which the capture records.
        let setup_at = match (&setup, &kernel_descriptors) {
            (Some((_, program)), Some(_)) => {
                let at = self.place_held(u, program)?;
                held.push((self.units[u].programs.generation(), at));
                Some(at)
            }
            _ => None,
        };
        let mut out = std::mem::take(&mut self.capture_mut()?.units[u]);
        let base = out.generation_base;
        // Where this segment's entries begin: a program segment's copies go there.
        let first = out.stream.len();
        let push_window = if self.dev.transport().is_simulated() {
            tt_isa::mailbox::SIM_PUSH_WINDOW
        } else {
            0
        };
        let result = (|| {
            if let (Some((generation, program)), Some((_, dst_fmt)), Some(at)) =
                (&setup, &kernel_descriptors, setup_at)
            {
                // As the host staged it (`Resident::begin`): thread 0 alone,
                // the others given nothing to run.
                out.poke_descriptor(
                    0,
                    &tt_isa::mailbox::Descriptor {
                        thread_index: 0,
                        dst_access_fmt: *dst_fmt,
                        push_window,
                        ..Default::default()
                    },
                );
                let (at, len) = (crate::l1::address(at), program.len() as u32);
                let rel = generation.wrapping_sub(base);
                out.stream.push(
                    words::Kernel {
                        op: words::KernelOp::Run,
                        generation: rel,
                        programs: [(at, len), (at, 0), (at, 0)],
                    }
                    .encode(),
                );
            }
            if let Some((descriptors, _)) = &kernel_descriptors {
                for (t, d) in descriptors.iter().enumerate() {
                    out.poke_descriptor(t, d);
                }
            }
            let relative = capture_commands(entries, base, |address| {
                let programs = &mut self.units[u].programs;
                if programs.hold(address) {
                    programs.protect(address);
                    held.push((programs.generation(), address));
                }
            })?;
            if seg.streaming {
                for programs in &seg.programs {
                    for role in 0..3 {
                        if programs.roles()[role].is_empty() {
                            continue;
                        }
                        let stored = stored_program(
                            programs,
                            role,
                            self.settings.ttinsn,
                            self.next_op.label,
                        )?;
                        let address = match self.units[u]
                            .programs
                            .place_hashed(&stored.words, stored.hash)
                        {
                            Ok(crate::program_cache::Placed::Hit(address)) => address,
                            _ => {
                                return Err(TensorError::Shape(
                                    "stream body disappeared during capture".into(),
                                ))
                            }
                        };
                        let programs = &mut self.units[u].programs;
                        if programs.hold(address) {
                            programs.protect(address);
                            held.push((programs.generation(), address));
                        }
                    }
                }
                crate::dm::check_pair(&relative).map_err(|code| {
                    TensorError::Shape(format!(
                        "captured `{}` breaks the ownership rules: mover error {code}",
                        seg.what
                    ))
                })?;
                // The sections are stored with the stream when the capture ends, so a
                // trace takes one region a unit (`store_stream`); the offsets are
                // filled in then.
                let writer_at = 1 + relative[0][1] as usize;
                let mut counts = [0u32; 2];
                for (i, part) in [&relative[1..writer_at], &relative[writer_at..]]
                    .into_iter()
                    .enumerate()
                {
                    let words = trace::chunked(part);
                    out.sections_composition
                        .add(&trace::Composition::of(part, words.len()));
                    counts[i] = words.len() as u32;
                    out.pending_sections.push(words);
                }
                out.sections.extend(counts);
                out.pair_calls.push(out.stream.len());
                out.stream.push(
                    words::PairCall {
                        read_channel: 0,
                        read_offset: 0,
                        read_count: counts[0],
                        write_channel: 0,
                        write_offset: 0,
                        write_count: counts[1],
                        capacity: relative[0][3],
                    }
                    .encode(),
                );
            } else {
                out.stream.extend(relative);
            }
            Ok(())
        })();
        if result.is_ok() && out.program_segments > 0 {
            self.copy_programs(u, &mut out, first, &held);
        }
        if probing_space() {
            let (label, what) = (self.next_op.label, seg.what);
            out.program_owners
                .extend(held.iter().map(|&(_, at)| (at, label, what)));
        }
        out.held_programs.extend(held);
        self.capture_mut()?.units[u] = out;
        result
    }

    /// The capture in progress, for what only a capture does.
    pub(super) fn capture_mut(&mut self) -> Result<&mut trace::Capture, TensorError> {
        let capture = self.capture.as_mut();
        capture.ok_or_else(|| TraceError::NotCapturing.into())
    }

    pub(super) fn refuse_while_capturing(&self, what: &'static str) -> Result<(), TensorError> {
        match self.capture {
            Some(_) => Err(TraceError::HostTransfer(what).into()),
            None => Ok(()),
        }
    }

    /// Start capturing a trace (`crate::trace`): every op from here to
    /// [`Session::end_trace`] runs as usual and is recorded, to be run again
    /// by [`Session::replay`]. Only on a batching session. Waits for what is
    /// queued, and forgets what the host knows of the tiles' descriptors and
    /// semaphores, so the capture records all its kernels need.
    pub fn begin_trace(&mut self) -> Result<(), TensorError> {
        self.begin_capture(self.l1_region_base(), false)
    }

    /// [`Session::begin_trace`] as a residency plan pass: with residency on
    /// ([`Session::set_residency`]), the capture ends by planning which of its tensors could stay
    /// in L1, for [`Session::begin_trace_planned`] to apply to a capture of the same graph. It
    /// keeps no region (unless `TT_RESIDENCY_REGION` or [`Session::set_l1_region`]
    /// keeps one), so it is laid out as a plain capture is, and is the trace to keep if the planned
    /// capture is refused. Otherwise it is [`Session::begin_trace`].
    pub fn begin_trace_plan_pass(&mut self) -> Result<(), TensorError> {
        // Once a planned capture has held, a plan pass keeps its region: the programs of the
        // traces kept name addresses planned below it, and a pass in the whole arena held a second
        // set beside them (a model on 12 tiles filled the program cache).
        let base = match (self.l1_region_base(), self.plans.base) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.begin_capture(base, self.settings.residency_region > 0)
    }

    /// [`Session::begin_trace_plan_pass`] for a caller that keeps the pass's trace only where it
    /// plans nothing ([`Session::has_pending_plan`] false after it), as burn-tt's planned capture
    /// does: where it makes a plan, its capture is neither analysed for barriers nor stored, and
    /// [`Session::end_trace`] returns a trace that holds what a stored one would until released
    /// and refuses a replay. Half the bytes a one-card residency build stored were such passes',
    /// dropped unreplayed (Qwen4's four layers: 486 of 949 MB, 10.6 s of a 56.5-s build:
    /// `docs/guide/traced-execution.md`).
    pub fn begin_trace_planning(&mut self) -> Result<(), TensorError> {
        self.begin_trace_plan_pass()?;
        if let Some(c) = self.capture.as_mut() {
            c.discard_if_planned = c.plan_pass;
        }
        Ok(())
    }

    /// Begin a capture whose ops plan below `region_base` (none: the whole arena).
    pub(super) fn begin_capture(
        &mut self,
        region_base: Option<u64>,
        plan_pass: bool,
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        if !self.settings.batching {
            return Err(TraceError::NotBatching.into());
        }
        self.claim_thread();
        self.dram_state()?;
        // A constant's twin written since is its operand's again before the capture reads it.
        self.refresh_twins()?;
        self.twins.begin_capture();
        self.sync()?;
        for u in 0..self.units.len() {
            self.ensure_unit(u)?;
        }
        // The capture lays its programs out in a cache holding only what live traces hold (none
        // in flight: synced above). Programs left from before -- eager ops', a dropped trace's --
        // were hits wherever they lay, and the capture protects them there: a second build of
        // the 1.7B kept the dropped first build's addresses, its programs spread over the cache
        // with 122 KB free in runs of at most 7 KB, and a product's 24 KB list was refused
        // (run `1795037344`). Its first build, laid out among those of its measurements, held.
        // Laid out afresh, the 1.7B's 128-token generation also restores 0.99 MB of programs, not
        // 1.85 (27.71 -> 26.49 ms, ABBA, 2026-11-19).
        for unit in &mut self.units {
            unit.programs.clear_unheld();
        }
        let units = self
            .units
            .iter_mut()
            .map(|unit| {
                let (r, _) = unit.started()?;
                r.forget_tile_state();
                // A setup run before the capture is not the capture's.
                let _ = r.take_setup_run();
                Ok(trace::UnitCapture {
                    generation_base: r.generation(),
                    ..Default::default()
                })
            })
            .collect::<Result<_, TensorError>>()?;
        // What was planned before the capture is no captured op's.
        crate::l1::take_planned_top();
        program_meter_reset();
        tensor::count_products(self.profiling.mode.is_some() || self.settings.count_trace_bytes);
        self.next_op.begin_capture();
        let serial = self.traces.begin_capture();
        self.capture = Some(trace::Capture {
            epoch: self.health.epoch,
            serial,
            barriers_base: self.barriers.arrivals,
            barriers: 0,
            barrier_ops: 0,
            units,
            freed: Vec::new(),
            ops: Vec::new(),
            failed: None,
            measured: Default::default(),
            scattered: false,
            crowded: false,
            weight_anchor: None,
            weight_units: 0,
            unit_anchors: Vec::new(),
            written: Vec::new(),
            region_base: None,
            applied: None,
            plan_mismatch: None,
            planned: false,
            plan_pass,
            plan_key: None,
            discard_if_planned: false,
            index: Default::default(),
            reuse: self.reuses_captures(),
            pooled: Vec::new(),
            pool: Default::default(),
            within: self.paused.any(),
        });
        if let Some(background) = probing_background() {
            if let Err(e) = self.push_probe_background(background) {
                self.capture = None;
                return Err(e);
            }
        }
        // The capture's own tensors, for its residency plan (`crate::residency`).
        self.dram_state()?.alloc.start_log();
        if self.capture.as_ref().is_some_and(|c| c.reuse) {
            // Within a paused capture nothing is shared: its tensors may lie in that scratch now.
            let outer = !self.paused.any();
            let lend = self
                .sharing
                .take_lend(self.settings.scratch_sharing && outer);
            let shared = match &lend {
                Some(_) => self.shared_scratch(),
                None => Default::default(),
            };
            if outer {
                self.sharing.lent = shared.bytes() > 0;
            }
            let alloc = &mut self.dram_state()?.alloc;
            alloc.start_pool_over(&shared, lend.unwrap_or_default());
        }
        // Its ops plan below the persistent region, if it keeps one. A region above `DATA` (in the
        // trace arena, `Session::set_trace_arena`) narrows nothing: every layout is as it is outside a
        // capture, a plan pass's and its planned capture's alike, and the movers' lists may name the
        // region (`docs/guide/l1-residency.md`).
        let region_base = region_base.filter(|&b| b < tt_isa::l1::TRACE_ARENA.end);
        if let Some(base) = region_base {
            if let Some(c) = self.capture.as_mut() {
                c.region_base = Some(base);
            }
            if base >= tt_isa::l1::DATA.end {
                if let Err(e) = self.set_mover_arena(tt_isa::l1::TRACE_ARENA) {
                    self.capture = None;
                    // Nothing was allocated yet: what the pool holds is other traces'.
                    let alloc = &mut self.dram_state()?.alloc;
                    alloc.take_log();
                    alloc.take_pool();
                    self.end_sharing();
                    return Err(e);
                }
            }
        }
        self.plan_here();
        Ok(())
    }

    /// Is a capture open?
    pub fn capturing(&self) -> bool {
        self.capture.is_some()
    }

    /// Has an op failed inside the open capture? Its [`Session::end_trace`] then refuses it,
    /// keeping nothing, whatever else is captured.
    pub fn capture_failed(&self) -> bool {
        self.capture.as_ref().is_some_and(|c| c.failed.is_some())
    }

    /// How many captures this session has begun, refused ones included. Dev-facing: a gate
    /// counting what a build captured ([`Session::begin_trace_cached`]).
    #[doc(hidden)]
    pub fn probe_captures(&self) -> u64 {
        self.traces.begun()
    }
}
