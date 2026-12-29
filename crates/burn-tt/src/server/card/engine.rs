//! The [`Engine`] of one card: each op on its session and its buffers. What it shares with a mesh
//! is in [`SessionBacked`].

use crate::error::TtError;
use crate::server::engine::{
    AttentionOps, CaptureOps, EngineInfo, MatmulOps, PlacementOps, ProbeOps, ProfileOps, ReplayOps,
    RoundedOps, SessionBacked, StagedOps, StateOps,
};
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{
    unsupported, BlockArg, BoundedSegment, BufferId, CardEngine, DramBuffers, EngineSnapshot,
    GenericTraceRun, InputPayload, OutputKind, RowGroup, SessionSlot, TraceRun,
};
use crate::MatmulMode;
use std::ops::DerefMut;
use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, Elem};

impl<S, T> SessionBacked for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    type Transport = T;
    fn resident(&mut self) -> Result<(&mut DramBuffers, &mut Session<T>), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        Ok((bufs, &mut *self.session))
    }
    fn fidelity(&self) -> Fidelity {
        self.fidelity
    }
    fn budget(&self) -> u64 {
        self.budget
    }
}

impl<S, T> EngineInfo for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>> + SessionSlot,
{
    fn claim_thread(&mut self) {
        self.session.claim_thread();
    }
    fn elementwise_mode(&self) -> ElementwiseMode {
        self.buffers
            .as_ref()
            .map_or(ElementwiseMode::Sfpu, DramBuffers::elementwise_mode)
    }
    fn mesh_group(&mut self) -> Option<&mut dyn crate::mesh_group::GroupOps> {
        self.session.mesh_group()
    }
    fn usable(&mut self) -> Result<(), TtError> {
        if let Some(why) = self.session.broken() {
            return Err(TtError::Device(why.into()));
        }
        SessionSlot::usable(&mut self.session)
    }
    fn matmul_mode(&self) -> MatmulMode {
        self.matmul
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.session.math_mode()
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        self.session.set_math_mode(mode);
        Ok(())
    }
    fn supports_dram(&self) -> bool {
        self.buffers.is_some()
    }
    fn supports_batched_layout(&self) -> bool {
        self.buffers.is_some()
    }
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.session.device().traffic())
    }
}

impl<S, T> StagedOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Ok(self
            .session
            .matmul(a, b, mkn, self.route, self.fidelity, self.budget)?)
    }
}

impl<S, T> PlacementOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn cast_bfp(
        &mut self,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_bfp(&mut *self.session, id, format)
    }
    fn cast_bf16_storage(
        &mut self,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_bf16_storage(&mut *self.session, id, store)
    }
    fn place_split(
        &mut self,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        match self.buffers.as_mut() {
            Some(b) => b.place_split(&mut *self.session, id, dim, segments),
            None if dim == 0 && crate::tp::row_parallel_halves()? => Err(TtError::unsupported(
                "TT_ROW_PARALLEL=halves needs resident storage (a weight held as two `K` halves)",
            )),
            None => Ok(()),
        }
    }
}

impl<S, T> MatmulOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul(
            &mut *self.session,
            a,
            ta,
            b,
            tb,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn matmul_dram_as(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_as(
            &mut *self.session,
            a,
            ta,
            b,
            tb,
            self.route,
            self.fidelity,
            self.budget,
            out,
        )
    }
    fn matmul_dram_at(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul(
            &mut *self.session,
            a,
            ta,
            b,
            tb,
            self.route,
            fidelity,
            self.budget,
        )
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_batched(
            &mut *self.session,
            a,
            b,
            items,
            mkn,
            self.route,
            fidelity,
            self.budget,
            BatchedLayout::STACKED,
        )
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_batched(
            &mut *self.session,
            a,
            b,
            items,
            mkn,
            self.route,
            self.fidelity,
            self.budget,
            BatchedLayout::STACKED,
        )
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_batched(
            &mut *self.session,
            a,
            b,
            items,
            mkn,
            self.route,
            self.fidelity,
            self.budget,
            layout,
        )
    }
}

impl<S, T> AttentionOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn delta_rule(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        items: &[tt_kernels::delta_rule::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.delta_rule(
            &mut *self.session,
            operands,
            in_place,
            items,
            out,
            dims,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn delta_blocks(
        &mut self,
        operands: [BufferId; 8],
        in_place: bool,
        items: &[tt_kernels::delta_blocks::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.delta_blocks(
            &mut *self.session,
            operands,
            in_place,
            items,
            out,
            dims,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn delta_blocks_raw(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.delta_blocks_raw(
            &mut *self.session,
            operands,
            in_place,
            dims,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn attention_rows(
        &mut self,
        buffers: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_rows(
            &mut *self.session,
            buffers,
            items,
            place,
            dims,
            scale,
            self.route,
            self.fidelity,
            self.budget,
            sinks,
        )
    }
    fn attention_online(
        &mut self,
        buffers: [BufferId; 4],
        chains: &[tt_kernels::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_online(
            &mut *self.session,
            buffers,
            chains,
            dims,
            rows,
            scale,
            self.fidelity,
            self.budget,
        )
    }
    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[BoundedSegment],
        chains: &[tt_kernels::attention_bounded::Chain],
        dims: [usize; 3],
        out: [usize; 2],
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_bounded(
            &mut *self.session,
            q,
            segments,
            chains,
            dims,
            out,
            scale,
            self.fidelity,
            self.budget,
        )
    }
    fn attention_partials(
        &mut self,
        buffers: [BufferId; 5],
        items: &[tt_kernels::attention::BlockItem],
        index: Option<(BufferId, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_partials(
            &mut *self.session,
            buffers,
            items,
            index,
            dims,
            layout,
            rows,
            scale,
            self.fidelity,
            self.budget,
        )
    }
}

impl<S, T> RoundedOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        bufs.rms_norm_as(&mut *self.session, a, gamma, eps, out)
    }
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_op_as(&mut *self.session, op, a, b, c, bf16.then_some(Elem::BF16))
    }
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_blocks_as(&mut *self.session, op, a, b, c, bf16.then_some(Elem::BF16))
    }
}

impl<S, T> CaptureOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn capture_failed(&mut self) -> bool {
        self.session.capture_failed()
    }
    fn begin_trace(&mut self) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace(&mut *self.session)
    }
    fn end_trace(&mut self) -> Result<u64, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.end_trace(&mut *self.session)
    }
    fn begin_trace_planned(&mut self, key: u64) -> Result<bool, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace_planned(&mut *self.session, key)
    }
    fn keep_plan_as(&mut self, key: u64, name: &str) -> Result<(), TtError> {
        self.session.keep_plan_as(key, name);
        Ok(())
    }
    fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace_cached(&mut *self.session, key)
    }
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(self.session.has_pending_plan())
    }
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        Ok(self.session.clear_unprotected_programs()?)
    }
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        Ok(self.session.clear_scattered_programs()?)
    }
    fn set_spread_capture(&mut self, on: bool) -> Result<(), TtError> {
        self.session.set_spread_capture(on);
        Ok(())
    }
    fn set_scratch_sharing(&mut self, on: bool) {
        self.session.set_scratch_sharing(on);
    }
    fn keep_past_capture(&mut self, on: bool) {
        self.session.keep_past_capture(on);
    }
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace_planning(&mut *self.session)
    }
    fn set_op_label(&mut self, label: &'static str) {
        self.session.set_op_label(label);
    }
    fn set_op_section(&mut self, section: &'static str) {
        self.session.set_op_section(section);
    }
}

impl<S, T> ReplayOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn run_trace(
        &mut self,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.run_trace(&mut *self.session, trace, input, values, output)
    }
    fn release_trace(&mut self, trace: u64) {
        if let Some(b) = self.buffers.as_mut() {
            b.release_trace(&mut *self.session, trace);
        }
    }
    fn trace_ops(&mut self, trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.trace_ops(&*self.session, trace)
    }
    fn trace_record_id(&mut self, trace: u64) -> Result<u64, TtError> {
        self.buffers
            .as_ref()
            .ok_or_else(unsupported)?
            .trace_record_id(trace)
    }
    fn set_trace_name(&mut self, trace: u64, name: String) {
        if let Some(b) = self.buffers.as_mut() {
            b.set_trace_name(trace, name);
        }
    }
    fn trace_footprint(
        &mut self,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.trace_footprint(&*self.session, trace)
    }
    fn run_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.run_generic_trace(&mut *self.session, trace, inputs, outputs)
    }
}

impl<S, T> StateOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.snapshot_state(&mut *self.session)
    }
    fn take_snapshot(&mut self, start: &[u8]) -> Result<EngineSnapshot, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.take_snapshot(&mut *self.session, start, &[])
    }
    fn put_snapshot(&mut self, start: &[u8], state: &[u8], contents: &[u8]) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        let read = bufs.read_snapshot(&mut *self.session, start, state, contents.len(), &[])?;
        bufs.put_read(&mut *self.session, read, contents)
    }
    fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.copy_into(&mut *self.session, src, dst)
    }
    fn copy_all_into(&mut self, pairs: &[(BufferId, BufferId)]) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.copy_all_into(&mut *self.session, pairs)
    }
    fn rows_to_host(&mut self, groups: &[RowGroup]) -> Result<Vec<Vec<u8>>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.rows_to_host(&mut *self.session, groups)
    }
    fn rows_from_host(&mut self, groups: &[RowGroup], from: &[&[u8]]) -> Result<(), TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.rows_from_host(&mut *self.session, groups, from)
    }
}

impl<S, T> ProfileOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn profile_mode(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.profile_mode(&mut *self.session, options)
    }
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.profile_report(&mut *self.session)
    }
    fn set_profile_buffer(&mut self, bytes: Option<u64>) -> Result<(), TtError> {
        self.session
            .set_profile_buffer(bytes)
            .map_err(TtError::from)
    }
    fn profile_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.profile_generic_trace(&mut *self.session, trace, inputs, outputs)
    }
}

impl<S, T> ProbeOps for CardEngine<S>
where
    T: Transport,
    S: DerefMut<Target = Session<T>>,
{
    fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
        self.session.set_residency(bytes);
        Ok(())
    }
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Ok(self.session.probe_captures())
    }
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Ok(self.session.probe_nc_waits()?)
    }
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        Ok((
            self.session.restored_bytes(),
            self.session.mover_restored_bytes(),
        ))
    }
    fn probe_program_log(
        &mut self,
        on: bool,
    ) -> Result<Vec<Vec<tt_kernels::program_cache::Event>>, TtError> {
        let log = self.session.take_program_log();
        self.session.set_program_log(on);
        Ok(log)
    }
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        self.session.sync().map_err(TtError::from)?;
        self.session
            .dram_free_bytes_by_channel()
            .ok_or_else(|| TtError::Device("no GDDR attached".into()))
    }
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Ok(self
            .session
            .host_times()
            .stages
            .iter()
            .map(|(stage, t)| {
                (
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.write_calls,
                )
            })
            .collect())
    }
    fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
        self.session.set_count_trace_bytes(on);
        Ok(())
    }
    fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
        let was = self.session.capture_reuse();
        self.session.set_capture_reuse(on);
        Ok(was)
    }
    fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
        self.session.set_l1_region(bytes);
        Ok(())
    }
}
