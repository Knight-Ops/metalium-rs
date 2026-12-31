//! The [`Engine`] of a fabric of cards: products dealt over the cards, everything else that it has
//! on the first ([`SessionBacked`]).

use crate::error::TtError;
use crate::server::engine::{
    AttentionOps, BufferOps, CaptureOps, EltwiseOps, EngineInfo, MatmulOps, PlacementOps, ProbeOps,
    ProfileOps, ReduceOps, ReplayOps, RoundedOps, RowOps, SessionBacked, StagedOps, StateOps,
};
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{
    unsupported, BufferId, DramBuffers, EngineTrace, GenericTraceRun, InputPayload, MatmulArg,
    MeshEngine, OutputKind, TraceRun,
};
use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;
use tt_kernels::tensor::{Block, Operand, Product};

impl<T: Transport> SessionBacked for MeshEngine<T> {
    type Transport = T;
    /// The first card's: the tensors are there, and the other cards see only the products dealt to
    /// them.
    fn resident(&mut self) -> (&mut DramBuffers, &mut Session<T>) {
        (&mut self.buffers, self.fabric.chips[0].session())
    }
    fn fidelity(&self) -> Fidelity {
        self.fidelity
    }
    fn budget(&self) -> u64 {
        self.budget
    }
}

impl<T: Transport> EngineInfo for MeshEngine<T> {
    fn supports_exact_matmul(&self) -> bool {
        false
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.mode
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        for chip in &mut self.fabric.chips {
            chip.session().set_math_mode(mode);
        }
        self.mode = mode;
        Ok(())
    }
    fn supports_dram(&self) -> bool {
        true
    }
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.fabric.chips[0].device().traffic())
    }
    fn mesh_execution(&mut self) -> Option<tt_kernels::shard::FabricExecution> {
        Some(self.fabric.execution().clone())
    }
}

impl<T: Transport> StagedOps for MeshEngine<T> {
    fn matmul(&mut self, a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) -> Result<Vec<f32>, TtError> {
        let mut temporary = Vec::new();
        let result = (|| {
            let a = self.upload(a, m, k)?;
            temporary.push(a);
            let b = self.upload(b, k, n)?;
            temporary.push(b);
            let (out, _) = self.matmul_dram(a.into(), b.into())?;
            temporary.push(out);
            self.download(out)
        })();
        for t in temporary {
            self.free(t);
        }
        result
    }
    fn full_reduce(
        &mut self,
        values: &[f32],
        [r, c]: [usize; 2],
        mean: bool,
    ) -> Result<f32, TtError> {
        use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
        let mut temporary = Vec::new();
        let result = (|| {
            let input = self.upload(values, r, c)?;
            temporary.push(input);
            let (column, _) = self.reduce(input, ReduceOp::Sum, Axis::Cols, None, false)?;
            temporary.push(column);
            let (mut scalar, _) = self.reduce(column, ReduceOp::Sum, Axis::Rows, None, false)?;
            temporary.push(scalar);
            if mean {
                (scalar, _) = self.eltwise(
                    tt_kernels::sfpu::ops::kind_sfpu::DIV_SCALAR,
                    (r * c) as f32,
                    scalar,
                    None,
                )?;
                temporary.push(scalar);
            }
            Ok(self.download(scalar)?[0])
        })();
        for t in temporary {
            self.free(t);
        }
        result
    }
}

impl<T: Transport> MatmulOps for MeshEngine<T> {
    fn matmul_dram(
        &mut self,
        a: MatmulArg,
        b: MatmulArg,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.buffers.is_bf16(a.id) || self.buffers.is_bf16(b.id) {
            if a.transposed || b.transposed {
                return Err(unsupported());
            }
            return self.matmul_bf16_widened(a.id, b.id);
        }
        let ta = self.buffers.get(a.id)?.clone();
        let tb = self.buffers.get(b.id)?.clone();
        let out = self
            .fabric
            .matmul_resident(
                Product::new(
                    Operand::new(&ta, a.transposed),
                    Operand::new(&tb, b.transposed),
                    (self.route, self.fidelity),
                ),
                self.budget,
            )
            .map_err(TtError::from)?;
        Ok(self.buffers.insert(out))
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let [m, k, n] = mkn;
        if items.is_empty() || mkn.contains(&0) {
            return Err(TtError::Device(
                "mesh batched matmul requires nonempty products".into(),
            ));
        }
        let fits = |id, block: Block, rows, cols| -> Result<(), TtError> {
            let source = self.buffers.get(id)?;
            let [rows, cols] = if block.transposed {
                [cols, rows]
            } else {
                [rows, cols]
            };
            if block.at[0]
                .checked_add(rows)
                .is_none_or(|end| end > source.rows)
                || block.at[1]
                    .checked_add(cols)
                    .is_none_or(|end| end > source.cols)
            {
                return Err(TtError::Device(
                    "mesh batched matrix block is out of bounds".into(),
                ));
            }
            Ok(())
        };
        for &(ba, bb) in items {
            fits(a, ba, m, k)?;
            fits(b, bb, k, n)?;
        }
        let mut temporary = Vec::new();
        let result = (|| {
            let mut outputs = Vec::with_capacity(items.len());
            for &(ba, bb) in items {
                let mapping = |block: Block, rows: usize, cols: usize| {
                    (0..rows)
                        .flat_map(move |r| {
                            (0..cols).map(move |c| {
                                if block.transposed {
                                    [block.at[0] + c, block.at[1] + r]
                                } else {
                                    [block.at[0] + r, block.at[1] + c]
                                }
                            })
                        })
                        .collect::<Vec<_>>()
                };
                let (pa, _) = self.repack(a, &mapping(ba, m, k), [m, k])?;
                temporary.push(pa);
                let (pb, _) = self.repack(b, &mapping(bb, k, n), [k, n])?;
                temporary.push(pb);
                // Every batch product uses the column partitions and resident
                // Ethernet transfers, including the backward products.
                let (out, _) = self.matmul_dram(pa.into(), pb.into())?;
                // Retain only outputs across batches. Session defers operand
                // frees until their queued work retires.
                temporary.pop();
                self.free(pb);
                temporary.pop();
                self.free(pa);
                temporary.push(out);
                outputs.push(out);
            }
            let rows = (0..items.len())
                .flat_map(|batch| (0..m).map(move |r| (batch, r)))
                .collect::<Vec<_>>();
            self.gather_rows(&outputs, &rows, n)
        })();
        for id in temporary {
            self.free(id);
        }
        result
    }
}

impl<T: Transport> CaptureOps for MeshEngine<T> {
    /// Capture a mesh trace (`tt_kernels::mesh_trace`): one session trace per
    /// chip per stretch between Ethernet transfers, and the transfers
    /// themselves, replayed in the capture's order.
    fn begin_trace(&mut self) -> Result<(), TtError> {
        self.fabric.begin_mesh_trace().map_err(TtError::from)
    }
    fn end_trace(&mut self) -> Result<EngineTrace, TtError> {
        let trace = self.fabric.end_mesh_trace().map_err(TtError::from)?;
        Ok(EngineTrace::of_number(trace))
    }
}

impl<T: Transport> ReplayOps for MeshEngine<T> {
    fn run_trace(
        &mut self,
        trace: EngineTrace,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        use std::time::Instant;
        // The write waits for what was queued first: that wait is not the
        // write's.
        self.fabric.chips[0]
            .session()
            .sync()
            .map_err(TtError::from)?;
        let t0 = Instant::now();
        self.fabric.chips[0]
            .session()
            .write(self.buffers.get(input)?, values)
            .map_err(TtError::from)?;
        let t1 = Instant::now();
        self.fabric
            .replay_mesh_trace(trace.number())
            .map_err(TtError::from)?;
        let t2 = Instant::now();
        let output = self
            .buffers
            .download(self.fabric.chips[0].session(), output)?;
        Ok(TraceRun {
            output,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }
    fn release_trace(&mut self, trace: EngineTrace) {
        let _ = self.fabric.release_mesh_trace(trace.number());
    }
    fn run_generic_trace(
        &mut self,
        trace: EngineTrace,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        self.fabric.chips[0]
            .session()
            .sync()
            .map_err(TtError::from)?;
        let t0 = Instant::now();
        self.buffers
            .write_trace_inputs(self.fabric.chips[0].session(), inputs)?;
        let t1 = Instant::now();
        self.fabric
            .replay_mesh_trace(trace.number())
            .map_err(TtError::from)?;
        let t2 = Instant::now();
        let out_data = self
            .buffers
            .read_trace_outputs(self.fabric.chips[0].session(), outputs)?;
        Ok(GenericTraceRun {
            outputs: out_data,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }
}

// What only one card does: refused, or composed of the ops above. None of it may run on the first
// card as if that were the mesh.
impl<T: Transport> PlacementOps for MeshEngine<T> {}
impl<T: Transport> AttentionOps for MeshEngine<T> {}
impl<T: Transport> RoundedOps for MeshEngine<T> {}
impl<T: Transport> StateOps for MeshEngine<T> {}
impl<T: Transport> ProfileOps for MeshEngine<T> {}
impl<T: Transport> ProbeOps for MeshEngine<T> {}
