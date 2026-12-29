//! [`ReplayOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::ReplayOps;
use crate::server::{
    BufferId, EngineTrace, GenericTraceRun, InputPayload, OutputKind, OutputPayload, TraceRun,
};
use crate::tp::reserve::Owner;
use crate::tp::{Pending, Placed, TpEngine};
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> ReplayOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn trace_footprint(
        &mut self,
        EngineTrace(trace): EngineTrace,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        self.mesh.card(0).trace_footprint(id).map_err(TtError::from)
    }
    fn run_trace(
        &mut self,
        EngineTrace(trace): EngineTrace,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        let run = self.run_generic_trace(
            EngineTrace(trace),
            &[(input, InputPayload::F32(values.to_vec()))],
            &[(output, OutputKind::F32)],
        )?;
        let output = match run.outputs.into_iter().next() {
            Some(OutputPayload::F32(v)) => v,
            _ => {
                return Err(TtError::Device(
                    "tensor parallelism: no trace output".into(),
                ))
            }
        };
        Ok(TraceRun {
            output,
            write: run.write,
            replay: run.replay,
            read: run.read,
        })
    }
    fn run_generic_trace(
        &mut self,
        EngineTrace(trace): EngineTrace,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        if !self.traces.contains_key(&trace) {
            return Err(TtError::Device(format!("no trace {trace}")));
        }
        // A replay starts and ends with both cards idle (module docs).
        self.idle()?;
        let t0 = Instant::now();
        for c in 0..2 {
            let mapped: Vec<(BufferId, InputPayload)> = inputs
                .iter()
                .map(|(i, p)| Ok((self.rep_ids(*i)?[c], p.clone())))
                .collect::<Result<_, TtError>>()?;
            self.bufs[c].write_trace_inputs(self.mesh.card(c), &mapped)?;
        }
        let t1 = Instant::now();
        let t = self.traces.get(&trace).expect("checked above");
        let ids = t.traces().to_vec();
        match self.metered.as_mut() {
            Some(m) => {
                let r = self.mesh.replay_metered(t)?;
                let name = self
                    .trace_names
                    .get(&trace)
                    .cloned()
                    .unwrap_or_else(|| format!("#{trace}"));
                let e = m.entry(name).or_insert((0, r.clone()));
                *e = (e.0 + 1, r);
            }
            None => self.mesh.replay(t)?,
        }
        self.idle()?;
        // The trace's split results hold this replay's columns a card: split again.
        for (id, p) in self.split_outputs.get(&trace).cloned().unwrap_or_default() {
            match self.placed.get(&id) {
                Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. }))
                    if *ids == p.ids =>
                {
                    self.placed.insert(id, Placed::Pending(p));
                }
                _ => {}
            }
        }
        // Other traces' results it joined are whole on both cards.
        for (id, ids) in self.joins.get(&trace).cloned().unwrap_or_default() {
            if matches!(self.placed.get(&id), Some(Placed::Pending(p)) if p.ids == ids) {
                self.placed.insert(id, Placed::Rep(ids));
            }
        }
        let t2 = Instant::now();
        let mapped: Vec<(BufferId, OutputKind)> = outputs
            .iter()
            .map(|(i, k)| Ok((self.whole_ids(*i)?[0], *k)))
            .collect::<Result<_, TtError>>()?;
        let outputs = self.bufs[0].read_trace_outputs(self.mesh.card(0), &mapped)?;
        let (write, replay, read) = (t1 - t0, t2 - t1, t2.elapsed());
        if let Some(times) = self.replay_times.as_mut() {
            let host = crate::profile::take_host_inputs();
            for c in 0..2 {
                times[c]
                    .entry(ids[c].raw())
                    .or_default()
                    .push([host, write, replay, read]);
            }
        }
        Ok(GenericTraceRun {
            outputs,
            write,
            replay,
            read,
        })
    }
    fn set_trace_name(&mut self, EngineTrace(trace): EngineTrace, name: String) {
        if let Some(t) = self.traces.get(&trace) {
            for c in 0..2 {
                self.card_names[c].insert(t.traces()[c].raw(), name.clone());
            }
        }
        self.trace_names.insert(trace, name);
    }
    fn release_trace(&mut self, EngineTrace(trace): EngineTrace) {
        self.split_outputs.remove(&trace);
        self.joins.remove(&trace);
        if let Some(t) = self.traces.remove(&trace) {
            let _ = self.idle();
            let _ = self.mesh.release(t);
        }
        for r in &mut self.reserves {
            for run in &mut r.free {
                if run.owner == Owner::Trace(trace) {
                    run.owner = Owner::Eager;
                }
            }
            r.merge();
        }
        for g in self.gathers.values_mut() {
            if g.trace == Some(trace) {
                g.trace = None;
            }
        }
    }
    fn trace_ops(
        &mut self,
        EngineTrace(trace): EngineTrace,
    ) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        Ok(self
            .mesh
            .card(0)
            .trace_ops(id)
            .map_err(TtError::from)?
            .to_vec())
    }
    /// Card 0's: the trace's ops are card 0's too (`trace_ops`); card 1's records are its own
    /// thread's in the startup report.
    fn trace_record_id(&mut self, EngineTrace(trace): EngineTrace) -> Result<u64, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        Ok(t.traces()[0].raw())
    }
}
