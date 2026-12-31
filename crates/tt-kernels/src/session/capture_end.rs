//! Ending a capture: what it recorded held to its plan, pruned of the barriers its data does not need,
//! and stored as a trace.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use tt_device::Transport;

use super::probes::{probing_space, relocate_probe_background, PROBE_SHARE_OUTPUTS};
use super::Session;
use crate::residency::Applied;
use crate::startup::{self, Stage};
use crate::tensor::{Slots, TensorError};
use crate::trace::{Capture, TraceError, TraceId};

impl<T: Transport> Session<T> {
    /// End the capture: wait for its ops, and store each unit's stream in
    /// GDDR. On any failure nothing is kept, and what the capture held is
    /// given back. Either way its programs are held as any trace's are from here
    /// on, no longer protected ([`ProgramCache::protect`]).
    ///
    /// [`ProgramCache::protect`]: crate::program_cache::ProgramCache::protect
    pub fn end_trace(&mut self) -> Result<TraceId, TensorError> {
        let result = self.end_trace_inner();
        self.clears.end_capture(result.is_ok());
        for (u, unit) in self.units.iter_mut().enumerate() {
            unit.programs.unprotect_all();
            self.paused.protect(u, &mut unit.programs);
        }
        result
    }

    fn end_trace_inner(&mut self) -> Result<TraceId, TensorError> {
        self.claim_thread();
        crate::graph::leave_planned();
        // What was dropped in the capture is given back in it.
        self.reclaim()?;
        let Some(mut capture) = self.capture.take() else {
            return Err(TraceError::NotCapturing.into());
        };
        let allocs = self.leave_capture(&mut capture)?;
        let within = capture.within;
        let outlived = capture.pool.outlived.clone();
        let captured_ops = capture.ops.len();
        self.close_streams(&mut capture);
        let held: Vec<Vec<(u64, u64)>> = capture
            .units
            .iter()
            .map(|u| u.held_programs.clone())
            .collect();
        if probing_space() {
            self.space_report(&capture);
        }
        // With residency on, the plan reported is the one made below, which the capture applies.
        if crate::residency::probing() && self.settings.residency_region == 0 {
            crate::residency::probe(&capture, &allocs);
        }
        let at = Instant::now();
        self.graph_of(&capture, &allocs);
        let mut analysed = at.elapsed();
        let tiles: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let outlives = !outlived.is_empty() && PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) != 2;
        let reject = self
            .against_plan(&capture, &allocs)
            .map(TraceError::Planned)
            .or_else(|| unordered_parts(&capture, &tiles).map(TraceError::UnorderedParts))
            .or_else(|| outlives.then_some(TraceError::Outlived(outlived.len())));
        let refused = matches!(reject, Some(TraceError::Planned(_)));
        if capture.planned {
            // Its write window ends with it; what the session's movers may read (operand reuse)
            // does not.
            self.set_l1_writes(crate::dm::L1Writes {
                window: 0..0,
                ..self.bounds.writes.clone()
            })?;
        }
        // A failed or refused capture is never stored: skip barrier analysis,
        // pruning, digesting, stamps, traffic accounting, and GDDR writes.
        let discarding = capture.failed.is_some() || reject.is_some();
        // A plan pass whose trace is wanted only if it plans nothing, its plan made: neither
        // analysed nor stored ([`Session::begin_trace_planning`]).
        let park = capture.discard_if_planned && !discarding && self.plans.last.is_some();
        self.barriers.last_prune = None;
        let barriers = match discarding {
            true => None,
            false => {
                let at = Instant::now();
                let barriers = self.prune_barriers(&mut capture, &allocs, &tiles, park);
                analysed += at.elapsed();
                barriers
            }
        };
        // What the startup meter keeps of it: the words as captured (each unit's stream and
        // sections before their GDDR addresses are filled in) digested under the probe.
        let digest = (startup::digesting() && !park && !discarding).then(|| digest_of(&capture));
        // For the startup meter.
        let pass = match (park, capture.plan_pass, capture.planned) {
            (true, ..) => "plan pass, unstored",
            (_, true, _) => "plan pass",
            (.., true) => "planned",
            _ => "plain",
        };
        let measured = capture.measured;
        let planned = capture.planned;
        let (key, applied) = (capture.plan_key, capture.applied.clone());
        let at = Instant::now();
        let result = startup::timed(Stage::Store, || self.store_trace(capture, park, reject));
        let stored_in = at.elapsed();
        if let Ok(id) = &result {
            let took = [analysed, stored_in];
            self.record_trace(*id, pass, captured_ops, took, measured, digest);
            if let Some(a) = &barriers {
                crate::barriers::write_probe(id.0, a);
            }
            if let (true, Some(applied)) = (planned, &applied) {
                self.plans.base = Some(applied.region_base);
            }
        }
        if let Some(key) = key {
            self.settle_plan(key, applied, refused, &result);
        }
        if !within {
            match &result {
                // Taken again, it keeps these apart as well.
                Err(TensorError::Trace(TraceError::Outlived(_))) => {
                    self.sharing.refused(outlived.iter().map(|o| o.1));
                }
                _ => self.sharing.held(),
            }
            self.end_sharing();
        }
        if result.is_err() {
            for (unit, held) in self.units.iter_mut().zip(held) {
                for (generation, at) in held {
                    unit.programs.release_held(generation, at);
                }
            }
        }
        result
    }

    /// Put back what the capture narrowed: ops after it plan in the whole arena again, their lists in
    /// `DATA`. Its pool is kept in it, and the tensors it allocated are returned.
    fn leave_capture(&mut self, capture: &mut Capture) -> Result<Vec<Slots>, TensorError> {
        let mut allocs = Vec::new();
        if let Some(d) = self.dram.as_mut() {
            allocs = d.alloc.take_log();
            capture.pool = d.alloc.take_pool();
        }
        // Not the allocator's to take back, whoever frees them.
        let outlived = capture.pool.outlived.iter();
        self.sharing.leave(outlived.filter_map(|o| o.0));
        crate::l1::set_arena_end(tt_isa::l1::DATA.end);
        crate::l1::set_ring_end(None);
        self.set_mover_arena(tt_isa::l1::DATA)?;
        // What the capture's own run left in the program slots is not what the eager runtime last
        // wrote there.
        for unit in &mut self.units {
            if let Some(r) = unit.resident.as_mut() {
                r.forget_program_slots();
            }
        }
        Ok(allocs)
    }

    /// End each unit's stream past every barrier of the capture: one that sat out its last ops waits
    /// for the last barrier there, so a replay leaves every unit it ran on past all of them.
    fn close_streams(&self, capture: &mut Capture) {
        let last = self.barriers.arrivals.wrapping_sub(capture.barriers_base);
        let ops = capture.barrier_ops;
        for u in 0..capture.units.len() {
            relocate_probe_background(capture, u);
        }
        for uc in capture.units.iter_mut() {
            if !uc.stream.is_empty() && uc.barriers_accounted != ops {
                let mut wait = self.barrier_wait(last);
                wait[tt_isa::dm::BARRIER_STANDS_FOR] = ops - uc.barriers_accounted;
                uc.barriers_accounted = ops;
                uc.stream.push(wait);
                uc.closing += 1;
            }
        }
    }

    /// The L2 graph (G0): a plan pass's, kept for the passes that decide over it; with
    /// `graph::probe` on, every unplanned capture's, beside the residency graph of the same
    /// capture (the oracle). A planned capture's moves are rewritten into L1, which the oracle
    /// does not read, and a failed one's ops are not what a replay would run.
    fn graph_of(&mut self, capture: &Capture, allocs: &[Slots]) {
        let (probing, checking) = (crate::graph::probing(), crate::graph::checking());
        let wanted = capture.plan_pass || probing || checking;
        if capture.planned || capture.failed.is_some() || !wanted {
            return;
        }
        let g = startup::timed(Stage::Analyse, || {
            startup::timed(Stage::Graph, || {
                crate::graph::Graph::from_records(&capture.ops, allocs)
            })
        });
        if probing || checking {
            let oracle = crate::residency::Graph::from_capture_by_owner(capture, allocs);
            if checking {
                if let Err(d) = crate::graph::check_against(&g, &oracle) {
                    let path = crate::graph::dump("probe", &g, &d);
                    panic!(
                        "TT_PROBE_L2_GRAPH: the graph disagrees ({}):\n{d}",
                        path.display()
                    );
                }
            }
            if probing {
                crate::graph::keep(g.clone(), oracle);
            }
        }
        if capture.plan_pass {
            self.plans.graph = Some(Arc::new(g));
        }
    }

    /// Why a planned capture is not its plan's, if it is not. A plan pass plans the next here
    /// ([`Session::begin_trace_planned`]).
    fn against_plan(&mut self, capture: &Capture, allocs: &[Slots]) -> Option<String> {
        let ran = capture.failed.is_none();
        if !capture.planned {
            if capture.plan_pass {
                let _span = ran.then(|| startup::span(Stage::Plan));
                self.plans.last = ran.then(|| self.plan_of(capture, allocs)).flatten();
            }
            return None;
        }
        match &capture.applied {
            Some(applied) if ran => {
                startup::timed(Stage::Plan, || applied.verify(capture, allocs).err())
            }
            Some(_) => None,
            None => {
                let why = capture.plan_mismatch.clone();
                Some(why.unwrap_or_else(|| "the plan stopped applying".into()))
            }
        }
    }

    /// Find which of the capture's barriers its data needs (`crate::barriers`), and drop the rest from
    /// its streams unless pruning is off or it is to be `park`ed. What was found, where it was looked
    /// for, for `TT_PROBE_BARRIERS`.
    fn prune_barriers(
        &mut self,
        capture: &mut Capture,
        allocs: &[Slots],
        tiles: &[(u8, u8)],
        park: bool,
    ) -> Option<crate::barriers::Analysis> {
        let prune =
            self.settings.barrier_prune && !park && self.units.len() > 1 && capture.ops.len() > 1;
        let profiled = self.profiling.mode.is_some();
        let checking = crate::graph::checking();
        let probed = crate::barriers::probe_dir().is_some();
        if !(prune || (profiled && !park) || checking || probed) {
            return None;
        }
        // A planned capture's resident (and dropped) tensors are moved in L1, not GDDR: their
        // declarations are not checked against the moves (the L1 half, roadmap).
        let in_l1: std::collections::BTreeSet<crate::graph::TensorId> = match &capture.applied {
            Some(applied) if capture.planned => applied
                .plan
                .resident()
                .chain(applied.plan.dropped.iter().copied())
                .filter_map(|t| allocs.get(t))
                .map(crate::graph::TensorId::of)
                .collect(),
            _ => Default::default(),
        };
        let _analyse = startup::span(Stage::Analyse);
        let found = startup::timed(Stage::Barriers, || {
            crate::barriers::analyse(capture, tiles, &in_l1)
        });
        if checking {
            assert_declared(capture, &found);
        }
        // In the profile mode, which writes the next op leaves alone (F3's ceiling): set before
        // pruning, which sums them over the ops it merges.
        if profiled {
            for (op, unread) in capture.ops.iter_mut().zip(&found.unread) {
                op.writes_unread = unread
                    .iter()
                    .map(|(&u, &free)| (u, [free as u16, 1]))
                    .collect();
            }
        }
        if prune {
            let _prune = startup::span(Stage::Prune);
            let keep = crate::barriers::keep_from(&found);
            if keep.iter().any(|&k| !k) {
                self.barriers.last_prune = Some(crate::barriers::prune(capture, &keep));
            }
        }
        Some(found)
    }

    /// Keep the plan `applied` under `key` while its captures are its own; one that was not, or whose
    /// capture failed, is dropped. One `refused` is another graph's and forgotten on disk too: the next
    /// process should not try it either. A capture refused for room says nothing against its plan.
    fn settle_plan(
        &mut self,
        key: u64,
        applied: Option<Arc<Applied>>,
        refused: bool,
        result: &Result<TraceId, TensorError>,
    ) {
        match (applied, result) {
            (Some(applied), Ok(_)) => {
                if self.plans.keep(key, applied.clone()) {
                    if let Some((store, name)) = self.stored_plan(key) {
                        store.write(&name, &applied, self.settings.spread_capture);
                    }
                }
            }
            // The plan holds: the same capture again, some of its tensors elsewhere.
            (Some(applied), Err(TensorError::Trace(TraceError::Outlived(_)))) => {
                self.plans.keep(key, applied);
            }
            _ => {
                self.drop_plan(key);
                if refused {
                    if let Some((store, name)) = self.stored_plan(key) {
                        store.forget(&name);
                    }
                }
            }
        }
    }
}

/// A joined op's parts held to its moves: those that race across units (`crate::barriers::check_parts`),
/// if any do.
fn unordered_parts(capture: &Capture, tiles: &[(u8, u8)]) -> Option<String> {
    if capture.failed.is_some() {
        return None;
    }
    let found = crate::barriers::check_parts(capture, tiles);
    (!found.is_empty()).then(|| found.join("\n"))
}

/// Under `TT_PROBE_L2_GRAPH=1`, an op whose declared tensor none of its moves reaches, and
/// which names no agent that moves it, is a declaration or a footprint the analysis gets
/// wrong: its barriers are kept, which is safe but costs a replay what pruning saves. A
/// refused planned capture is not checked: its plan stopped applying partway, so the ops
/// before that moved its tensors into L1 and nothing names them, and it is discarded.
fn assert_declared(capture: &Capture, found: &crate::barriers::Analysis) {
    let wrong: Vec<String> = found
        .unseen
        .iter()
        .filter(|(k, _)| capture.ops[*k].desc.agent.is_none())
        .map(|(k, t)| {
            let op = &capture.ops[*k];
            format!("op {k} `{}` ({}): {t:?}", op.label, op.desc.name)
        })
        .collect();
    assert!(
        wrong.is_empty(),
        "TT_PROBE_L2_GRAPH: declared tensors no move reaches:\n{}",
        wrong.join("\n")
    );
}

/// Each unit's stream and sections as captured.
fn digest_of(capture: &Capture) -> startup::Digest {
    let _span = startup::span(Stage::Digest);
    let mut d = startup::Digest::default();
    for (u, uc) in capture.units.iter().enumerate() {
        if uc.stream.is_empty() {
            continue;
        }
        d.word(u as u32);
        d.words(uc.stream.as_flattened());
        for section in &uc.pending_sections {
            d.words(section.as_flattened());
        }
    }
    d
}
