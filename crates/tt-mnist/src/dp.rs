//! Data-parallel training over several Burn devices, one model replica a device
//! (`docs/guide/multi-card.md`).
//!
//! A step: each replica runs its own shard forward and backward (Burn's default autodiff, no
//! `distributed` feature), then every parameter's gradient is all-reduced across the replicas in
//! the module's visiting order ([`all_reduce_grads`]), then each replica's optimizer steps. The
//! replicas start from the same bits ([`replicate`] forks one model, keeping its `ParamId`s) and
//! receive the same reduced gradients, so they stay identical.
//!
//! The reduction is a [`Reducer`]: [`TtReducer`] is `burn_tt::distributed::all_reduce`, the
//! cards' fixed-order fold; [`Fold`] is the same fold written with Burn tensor ops for any
//! backend, which on burn-flex is the oracle (the same shards, the same order, the same ops).

use burn::module::{AutodiffModule, ModuleVisitor, Param};
use burn::optim::{GradientsParams, Optimizer};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Tensor, TensorPrimitive};
use burn_tt::distributed::ReduceOp;
use burn_tt::{NativeBackend, TtBackend};

use crate::trace::TrainingBackend;

/// How a step's gradients are combined across replicas.
pub trait Reducer<B: Backend> {
    /// Rank `r`'s tensor in, rank `r`'s result out, each on its rank's device.
    fn all_reduce<const D: usize>(
        &self,
        parts: Vec<Tensor<B, D>>,
        op: ReduceOp,
    ) -> Vec<Tensor<B, D>>;
}

/// The cards' all-reduce: `burn_tt::distributed::all_reduce`, host-staged.
#[derive(Clone, Copy, Debug, Default)]
pub struct TtReducer;

impl<B: NativeBackend> Reducer<B> for TtReducer {
    fn all_reduce<const D: usize>(
        &self,
        parts: Vec<Tensor<B, D>>,
        op: ReduceOp,
    ) -> Vec<Tensor<B, D>> {
        let prims = parts
            .into_iter()
            .map(|t| B::float_native(t.into_primitive().tensor()))
            .collect();
        burn_tt::distributed::all_reduce(prims, op)
            .unwrap_or_else(|e| panic!("all-reduce of the gradients: {e}"))
            .into_iter()
            .map(|t| Tensor::from_primitive(TensorPrimitive::Float(B::float_from_native(t))))
            .collect()
    }
}

/// The contract's fold in Burn tensor ops, for any backend: left to right in rank order on each
/// rank's device, then (Mean) times `fl(1/n)`. Ranks sharing a device (burn-flex's one CPU
/// device) share one fold.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fold;

impl<B: Backend> Reducer<B> for Fold {
    fn all_reduce<const D: usize>(
        &self,
        parts: Vec<Tensor<B, D>>,
        op: ReduceOp,
    ) -> Vec<Tensor<B, D>> {
        let scale = 1.0f32 / parts.len() as f32;
        let fold = |device: &B::Device| {
            let mut it = parts.iter();
            let mut acc = it
                .next()
                .expect("at least one part")
                .clone()
                .to_device(device);
            for p in it {
                acc = acc + p.clone().to_device(device);
            }
            match op {
                ReduceOp::Sum => acc,
                ReduceOp::Mean => acc.mul_scalar(scale),
            }
        };
        let mut done: Vec<(B::Device, Tensor<B, D>)> = Vec::new();
        parts
            .iter()
            .map(|p| {
                let device = p.device();
                if let Some((_, t)) = done.iter().find(|(d, _)| *d == device) {
                    return t.clone();
                }
                let t = fold(&device);
                done.push((device, t.clone()));
                t
            })
            .collect()
    }
}

/// `model` on each of `devices`, the same bits and the same `ParamId`s (`Module::fork`).
///
/// Every parameter is initialised first: Burn's module configs make lazy parameters, and a lazy
/// one forked to another device runs its initialiser again there, drawing other numbers.
pub fn replicate<B: AutodiffBackend, M: AutodiffModule<B>>(
    model: M,
    devices: &[B::Device],
) -> Vec<M> {
    struct Initialise;
    impl<B: Backend> ModuleVisitor<B> for Initialise {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let _ = param.val();
        }
    }
    model.visit(&mut Initialise);
    devices.iter().map(|d| model.clone().fork(d)).collect()
}

/// All-reduce every parameter's gradient across `grads` (one `GradientsParams` a replica, in
/// rank order), in `model`'s visiting order, in place. A parameter no replica has a gradient
/// for is left alone; one that only some replicas have is a bug in the caller, and panics.
pub fn all_reduce_grads<B, M, R>(
    model: &M,
    grads: &mut [GradientsParams],
    reducer: &R,
    op: ReduceOp,
) where
    B: AutodiffBackend,
    M: AutodiffModule<B>,
    R: Reducer<B::InnerBackend>,
{
    struct Sync<'a, B: AutodiffBackend, R> {
        grads: &'a mut [GradientsParams],
        reducer: &'a R,
        op: ReduceOp,
        _b: core::marker::PhantomData<B>,
    }
    impl<B: AutodiffBackend, R: Reducer<B::InnerBackend>> ModuleVisitor<B> for Sync<'_, B, R> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let id = param.id;
            let parts: Vec<Option<Tensor<B::InnerBackend, D>>> = self
                .grads
                .iter_mut()
                .map(|g| g.remove::<B::InnerBackend, D>(id))
                .collect();
            if parts.iter().all(Option::is_none) {
                return;
            }
            let parts: Vec<_> = parts
                .into_iter()
                .enumerate()
                .map(|(r, p)| p.unwrap_or_else(|| panic!("rank {r} has no gradient for {id}")))
                .collect();
            for (g, t) in self
                .grads
                .iter_mut()
                .zip(self.reducer.all_reduce(parts, self.op))
            {
                g.register(id, t);
            }
        }
    }
    model.visit(&mut Sync::<B, R> {
        grads,
        reducer,
        op,
        _b: core::marker::PhantomData,
    });
}

/// One data-parallel step: `loss(replica, rank)` builds rank `r`'s loss on its shard, each
/// replica's gradients are all-reduced with `op`, and each replica's optimizer steps. Returns
/// the replicas and each rank's loss (not read back here).
pub fn step<B, M, O, R>(
    replicas: Vec<M>,
    optims: &mut [O],
    lr: f64,
    reducer: &R,
    op: ReduceOp,
    mut loss: impl FnMut(&M, usize) -> Tensor<B, 1>,
) -> (Vec<M>, Vec<Tensor<B, 1>>)
where
    B: AutodiffBackend,
    M: AutodiffModule<B>,
    O: Optimizer<M, B>,
    R: Reducer<B::InnerBackend>,
{
    assert_eq!(replicas.len(), optims.len(), "one optimizer a replica");
    let mut losses = Vec::with_capacity(replicas.len());
    let mut grads: Vec<GradientsParams> = replicas
        .iter()
        .enumerate()
        .map(|(r, m)| {
            let l = loss(m, r);
            losses.push(l.clone().detach());
            GradientsParams::from_grads(l.backward(), m)
        })
        .collect();
    all_reduce_grads(&replicas[0], &mut grads, reducer, op);
    let replicas = replicas
        .into_iter()
        .zip(optims.iter_mut())
        .zip(grads)
        .map(|((m, o), g)| o.step(lr, m, g))
        .collect();
    (replicas, losses)
}

/// Every float parameter's gradient in `grads`, in `model`'s visiting order, as the card's
/// tensors. A parameter with no gradient panics: a data-parallel step reduces them all.
fn grads_in_order<B: TrainingBackend, M: AutodiffModule<B>>(
    model: &M,
    mut grads: GradientsParams,
) -> Vec<burn_tt::TtTensor> {
    struct Take<'a>(&'a mut GradientsParams, Vec<burn_tt::TtTensor>);
    impl<B: TrainingBackend> ModuleVisitor<B> for Take<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let g = self
                .0
                .remove::<B::InnerBackend, D>(param.id)
                .unwrap_or_else(|| panic!("no gradient for parameter {}", param.id));
            self.1
                .push(B::InnerBackend::float_native(g.into_primitive().tensor()));
        }
    }
    let mut take = Take(&mut grads, Vec::new());
    model.visit(&mut take);
    take.1
}

/// `grads` (one a parameter, in `model`'s visiting order) as a `GradientsParams`.
fn grads_from_order<B: TrainingBackend, M: AutodiffModule<B>>(
    model: &M,
    grads: Vec<burn_tt::TtTensor>,
) -> GradientsParams {
    struct Give<I>(I, GradientsParams);
    impl<B: TrainingBackend, I: Iterator<Item = burn_tt::TtTensor>> ModuleVisitor<B> for Give<I> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let g = self.0.next().expect("a gradient a parameter");
            let g = B::InnerBackend::float_from_native(g);
            let g = Tensor::from_primitive(TensorPrimitive::Float(g));
            self.1.register::<B::InnerBackend, D>(param.id, g);
        }
    }
    let mut give = Give(grads.into_iter(), GradientsParams::new());
    model.visit(&mut give);
    give.1
}

/// What one traced data-parallel step took, wall clock on the host.
#[derive(Clone, Debug, Default)]
pub struct DpStepTiming {
    /// Each rank's loss.
    pub losses: Vec<f32>,
    /// The forward and backward replays on every card at once, their batches written and
    /// their losses and gradients read back (the all-gather's first half).
    pub backward: std::time::Duration,
    /// The update replays on every card at once, the peers' gradients written into them (the
    /// all-gather's second half), the fold and the optimizer step.
    pub update: std::time::Duration,
    /// Between the two: the host taking each rank's gradients for its peers' update traces.
    pub stage: std::time::Duration,
    /// Each rank's backward replay as its server thread timed it: the batch written, the
    /// replay to its end, the loss and gradients read back (`GenericTraceRun`).
    pub backward_parts: Vec<[std::time::Duration; 3]>,
    /// Each rank's update replay likewise: the peers' gradients written, the replay (with the
    /// fold and the optimizer), nothing read.
    pub update_parts: Vec<[std::time::Duration; 3]>,
    /// Bytes read back from every card this step (losses and gradients) and written to them
    /// (batches and peers' gradients). Trace inputs and outputs are not counted by
    /// `burn_tt::tensor_traffic`, which counts tensors moved outside traces.
    pub down_bytes: u64,
    pub up_bytes: u64,
}

fn payload_bytes(p: &burn_tt::InputPayload) -> u64 {
    match p {
        burn_tt::InputPayload::F32(v) => 4 * v.len() as u64,
        burn_tt::InputPayload::Bits(v) => 4 * v.len() as u64,
    }
}

/// A data-parallel training step as two traces a card (`docs/guide/multi-card.md`):
/// **A**, the forward and backward pass, whose outputs are the loss and every
/// parameter's gradient (in the module's visiting order); and **B**, which folds every rank's
/// gradient in rank order ([`burn_tt::distributed::fold`]: the eager all-reduce's own ops), then
/// runs the optimizer and writes the parameters in place. B's inputs are the peers' gradients; it
/// reads its own card's where A left them. A step replays A on every card at once, reads back
/// the gradients, writes each card's peers' into its B and replays B on every card at once:
/// the host-staged all-reduce, with no op built on the host.
///
/// The replicas' parameters are written in place by B's replays: `replicas` holds the trained
/// models throughout.
pub struct TracedDp<M> {
    a: Vec<burn_tt::TracedInference>,
    b: Vec<burn_tt::TracedInference>,
    grads: usize,
    /// One model a rank, its parameters the traces' state.
    pub replicas: Vec<M>,
}

impl<M> TracedDp<M> {
    /// Capture both traces on every rank, which runs step 0. `inputs[r]` are rank `r`'s batch
    /// tensors on its card (each owning its buffer: every later step writes it), and
    /// `loss(model, inputs)` builds that rank's loss from them. Returns step 0's loss a rank.
    pub fn capture<B, O>(
        replicas: Vec<M>,
        optims: &mut [O],
        lr: f64,
        inputs: &[Vec<burn_tt::TtTensor>],
        loss: impl Fn(&M, &[burn_tt::TtTensor]) -> Tensor<B, 1>,
    ) -> Result<(Self, Vec<f32>), burn_tt::TtError>
    where
        B: TrainingBackend,
        M: AutodiffModule<B>,
        O: Optimizer<M, B>,
    {
        use burn::tensor::ops::FloatTensorOps;
        use burn::tensor::TensorData;
        use burn_tt::distributed::fold;
        use burn_tt::{OutputPayload, TracedInference, TtError};
        let n = replicas.len();
        if inputs.len() != n || optims.len() != n {
            return Err(TtError::Device(format!(
                "{n} replicas, {} batches and {} optimizers: one of each a rank",
                inputs.len(),
                optims.len()
            )));
        }
        for m in &replicas {
            crate::trace::ensure_resident(m);
        }
        let mut a = Vec::with_capacity(n);
        let mut first: Vec<Vec<OutputPayload>> = Vec::with_capacity(n);
        for (m, ins) in replicas.iter().zip(inputs) {
            let refs: Vec<&burn_tt::TtTensor> = ins.iter().collect();
            let (t, outs) = TracedInference::capture_training(&refs, || {
                let l = loss(m, ins);
                let grads = GradientsParams::from_grads(l.backward(), m);
                let mut outs = vec![crate::trace::primitive_float(l)];
                outs.extend(grads_in_order(m, grads));
                (outs, Vec::new())
            })?;
            // Named for the profile mode's report (`TT_PROFILE`).
            t.set_name(format!("dp backward, rank {}", a.len()));
            a.push(t);
            first.push(outs);
        }
        let grads = first[0].len() - 1;
        let losses = first
            .iter()
            .map(|o| {
                o[0].as_f32()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(f32::NAN)
            })
            .collect();
        let mut b = Vec::with_capacity(n);
        for (r, (m, o)) in replicas.iter().zip(optims.iter_mut()).enumerate() {
            let device =
                &<TtBackend as FloatTensorOps<TtBackend>>::float_device(&a[r].output_tensor(0)?);
            let own: Vec<burn_tt::TtTensor> = (0..grads)
                .map(|p| a[r].output_tensor(1 + p))
                .collect::<Result<_, _>>()?;
            // Rank `q`'s gradient `p` for every `q != r`, on this card: B's inputs, in that order.
            let mut peers = Vec::with_capacity((n - 1) * grads);
            for (q, out) in first.iter().enumerate().filter(|(q, _)| *q != r) {
                for (p, g) in own.iter().enumerate() {
                    let values = out[1 + p].as_f32().ok_or_else(|| {
                        TtError::Device(format!("rank {q}'s gradient {p} is not F32"))
                    })?;
                    let t = <TtBackend as FloatTensorOps<TtBackend>>::float_from_data(
                        TensorData::new(values.to_vec(), burn::tensor::TensorMetadata::shape(g)),
                        device,
                    );
                    t.ensure_resident();
                    peers.push(t);
                }
            }
            let refs: Vec<&burn_tt::TtTensor> = peers.iter().collect();
            let (t, _) = TracedInference::capture_training(&refs, || {
                let reduced = (0..grads)
                    .map(|p| {
                        let parts = (0..n)
                            .map(|q| match q.cmp(&r) {
                                core::cmp::Ordering::Equal => own[p].clone(),
                                core::cmp::Ordering::Less => peers[q * grads + p].clone(),
                                core::cmp::Ordering::Greater => peers[(q - 1) * grads + p].clone(),
                            })
                            .collect();
                        fold(parts, ReduceOp::Mean)
                    })
                    .collect();
                let next = o.step(lr, m.clone(), grads_from_order(m, reduced));
                (
                    Vec::new(),
                    crate::trace::collect_parameter_updates(m, &next),
                )
            })?;
            t.set_name(format!("dp update, rank {r}"));
            b.push(t);
        }
        Ok((
            TracedDp {
                a,
                b,
                grads,
                replicas,
            },
            losses,
        ))
    }

    /// One step: rank `r`'s batch is `batches[r]` (one payload a trace input, as captured).
    pub fn step(
        &self,
        batches: Vec<Vec<burn_tt::InputPayload>>,
    ) -> Result<DpStepTiming, burn_tt::TtError> {
        use burn_tt::{InputPayload, TtError};
        let n = self.a.len();
        if batches.len() != n {
            return Err(TtError::Device(format!(
                "{n} ranks, {} batches",
                batches.len()
            )));
        }
        let batch_bytes: u64 = batches.iter().flatten().map(payload_bytes).sum();
        let t0 = std::time::Instant::now();
        let runs: Vec<burn_tt::GenericTraceRun> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .a
                .iter()
                .zip(batches)
                .map(|(t, b)| s.spawn(move || t.run_timed(b)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a rank's backward replay panicked"))
                .collect::<Result<_, _>>()
        })?;
        let backward = t0.elapsed();
        let t_stage = std::time::Instant::now();
        let backward_parts = runs.iter().map(|r| [r.write, r.replay, r.read]).collect();
        // Each rank's outputs, the loss first; each gradient goes to every other rank, moved to
        // the last of them rather than copied (with two cards, never copied).
        let mut outs: Vec<Vec<Option<Vec<f32>>>> = runs
            .into_iter()
            .enumerate()
            .map(|(q, r)| {
                r.outputs
                    .into_iter()
                    .enumerate()
                    .map(|(i, o)| match o {
                        burn_tt::OutputPayload::F32(v) => Ok(Some(v)),
                        burn_tt::OutputPayload::Bits(_) => {
                            Err(TtError::Device(format!("rank {q}'s output {i} is not F32")))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()?;
        let down_bytes = outs
            .iter()
            .flatten()
            .map(|v| 4 * v.as_ref().map_or(0, Vec::len) as u64)
            .sum();
        let losses = outs
            .iter()
            .map(|o| {
                o[0].as_ref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(f32::NAN)
            })
            .collect();
        let mut writes: Vec<Vec<InputPayload>> = (0..n)
            .map(|_| Vec::with_capacity((n - 1) * self.grads))
            .collect();
        for (r, ins) in writes.iter_mut().enumerate() {
            for q in (0..n).filter(|&q| q != r) {
                let last = (0..n).rev().find(|&d| d != q) == Some(r);
                for p in 0..self.grads {
                    let slot = &mut outs[q][1 + p];
                    let v = if last { slot.take() } else { slot.clone() };
                    ins.push(InputPayload::F32(v.expect("taken by its last rank only")));
                }
            }
        }
        let up_bytes = batch_bytes + writes.iter().flatten().map(payload_bytes).sum::<u64>();
        let stage = t_stage.elapsed();
        let t1 = std::time::Instant::now();
        let update_parts = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .b
                .iter()
                .zip(writes)
                .map(|(t, w)| s.spawn(move || t.run_timed(w)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .expect("a rank's update replay panicked")
                        .map(|r| [r.write, r.replay, r.read])
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        Ok(DpStepTiming {
            losses,
            backward,
            update: t1.elapsed(),
            stage,
            backward_parts,
            update_parts,
            down_bytes,
            up_bytes,
        })
    }
}

/// Where a traced data-parallel step's time goes, summed over steps ([`DpBreakdown::add`]) and
/// printed as means a step.
#[derive(Clone, Debug, Default)]
pub struct DpBreakdown {
    steps: u32,
    wall: std::time::Duration,
    backward: std::time::Duration,
    stage: std::time::Duration,
    update: std::time::Duration,
    backward_parts: Vec<[std::time::Duration; 3]>,
    update_parts: Vec<[std::time::Duration; 3]>,
    down: u64,
    up: u64,
}

impl DpBreakdown {
    /// Count one step that took `wall` on the host, end to end.
    pub fn add(&mut self, t: &DpStepTiming, wall: std::time::Duration) {
        let sum = |acc: &mut Vec<[std::time::Duration; 3]>, parts: &[[std::time::Duration; 3]]| {
            acc.resize(parts.len(), Default::default());
            for (a, p) in acc.iter_mut().zip(parts) {
                for i in 0..3 {
                    a[i] += p[i];
                }
            }
        };
        self.steps += 1;
        self.wall += wall;
        self.backward += t.backward;
        self.stage += t.stage;
        self.update += t.update;
        sum(&mut self.backward_parts, &t.backward_parts);
        sum(&mut self.update_parts, &t.update_parts);
        self.down += t.down_bytes;
        self.up += t.up_bytes;
    }
}

impl core::fmt::Display for DpBreakdown {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let n = self.steps.max(1);
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3 / f64::from(n);
        writeln!(
            f,
            "  data-parallel step, mean of {} replayed steps (ms):",
            self.steps
        )?;
        writeln!(
            f,
            "    host wall {:.3} = backward replays {:.3} + host staging {:.3} + update replays {:.3} + rest {:.3}",
            ms(self.wall),
            ms(self.backward),
            ms(self.stage),
            ms(self.update),
            ms(self.wall.saturating_sub(self.backward + self.stage + self.update))
        )?;
        for (r, (a, b)) in self
            .backward_parts
            .iter()
            .zip(&self.update_parts)
            .enumerate()
        {
            if self.update.is_zero() {
                // One trace a card: both cards replay together.
                writeln!(
                    f,
                    "    rank {r}: write {:.3}, replay {:.3} (issue {:.3}: lists reloaded and both \
                     traces started; wait {:.3}), read {:.3}",
                    ms(a[0]),
                    ms(a[1]),
                    ms(b[0]),
                    ms(b[1]),
                    ms(a[2])
                )?;
            } else {
                writeln!(
                    f,
                    "    rank {r}: backward write {:.3} replay {:.3} read {:.3}; update write {:.3} replay {:.3}",
                    ms(a[0]),
                    ms(a[1]),
                    ms(a[2]),
                    ms(b[0]),
                    ms(b[1])
                )?;
            }
        }
        write!(
            f,
            "    trace I/O a step: {:.2} MB read back, {:.2} MB written (not in tensor_traffic)",
            self.down as f64 / 1e6 / f64::from(n),
            self.up as f64 / 1e6 / f64::from(n)
        )
    }
}

/// The cards' all-reduce over their Ethernet (`burn_tt::mesh_pair::Ethernet`): the two ranks
/// must be the two cards of a mesh pair. The same fold as [`TtReducer`], so the same bits.
#[derive(Clone, Copy, Debug, Default)]
pub struct EthReducer;

impl<B: NativeBackend> Reducer<B> for EthReducer {
    fn all_reduce<const D: usize>(
        &self,
        parts: Vec<Tensor<B, D>>,
        op: ReduceOp,
    ) -> Vec<Tensor<B, D>> {
        let prims = parts
            .into_iter()
            .map(|t| B::float_native(t.into_primitive().tensor()))
            .collect();
        burn_tt::distributed::all_reduce_with(&burn_tt::mesh_pair::Ethernet, prims, op)
            .unwrap_or_else(|e| panic!("all-reduce of the gradients over Ethernet: {e}"))
            .into_iter()
            .map(|t| Tensor::from_primitive(TensorPrimitive::Float(B::float_from_native(t))))
            .collect()
    }
}

/// A data-parallel training step on a mesh pair as **one trace a card**
/// (`burn_tt::mesh_pair::PairTrace`; `docs/guide/multi-card.md`): each
/// card's forward and backward pass, every gradient exchanged with the other card over their
/// Ethernet and folded in rank order (`burn_tt::distributed::fold`, the contract), the optimizer,
/// the parameters written in place. A step writes each card's batch, replays both cards'
/// traces together and reads each card's loss: nothing else crosses PCIe.
pub struct TracedDpMesh<M> {
    trace: burn_tt::mesh_pair::PairTrace,
    /// One model a card, its parameters the trace's state.
    pub replicas: Vec<M>,
}

/// What the replicas' gradients cross to meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Link {
    /// PCIe, by way of the host: any number of cards.
    Host,
    /// The cards' Ethernet: the two cards of a mesh pair.
    Ethernet,
}

/// A traced data-parallel step over either [`Link`].
pub enum TracedReplicas<M> {
    /// Two traces a card, the all-reduce host-staged between them.
    Host(TracedDp<M>),
    /// One trace a card, the exchange inside it.
    Ethernet(TracedDpMesh<M>),
}

impl<M> TracedReplicas<M> {
    /// [`TracedDp::capture`] or [`TracedDpMesh::capture`], a replica on each of `devices`.
    pub fn capture<B, O>(
        link: Link,
        devices: &[burn_tt::TtDevice],
        replicas: Vec<M>,
        optims: &mut [O],
        lr: f64,
        inputs: &[Vec<burn_tt::TtTensor>],
        loss: impl Fn(&M, &[burn_tt::TtTensor]) -> Tensor<B, 1>,
    ) -> Result<(Self, Vec<f32>), burn_tt::TtError>
    where
        B: TrainingBackend,
        M: AutodiffModule<B>,
        O: Optimizer<M, B>,
    {
        match link {
            Link::Host => TracedDp::capture(replicas, optims, lr, inputs, loss)
                .map(|(t, losses)| (Self::Host(t), losses)),
            Link::Ethernet => {
                let pair = devices.try_into().map_err(|_| {
                    burn_tt::TtError::Device("Ethernet joins the two cards of a pair".into())
                })?;
                TracedDpMesh::capture(pair, replicas, optims, lr, inputs, loss)
                    .map(|(t, losses)| (Self::Ethernet(t), losses))
            }
        }
    }

    /// One step: rank `r`'s batch is `batches[r]` (a payload a trace input, as captured).
    pub fn step(
        &self,
        batches: Vec<Vec<burn_tt::InputPayload>>,
    ) -> Result<DpStepTiming, burn_tt::TtError> {
        match self {
            Self::Host(t) => t.step(batches),
            Self::Ethernet(t) => t.step(batches),
        }
    }

    /// The trained models, one a rank.
    pub fn replicas(&self) -> &[M] {
        match self {
            Self::Host(t) => &t.replicas,
            Self::Ethernet(t) => &t.replicas,
        }
    }
}

/// How a traced data-parallel step on a mesh pair exchanges its gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exchange {
    /// One `Mesh::exchange` a gradient (each with its own ring-and-wait op on each card).
    PerGradient,
    /// One `Mesh::exchange_many` a step: every gradient of a card in one exchange.
    Bucketed,
}

impl<M> TracedDpMesh<M> {
    /// Capture on the pair `devices` (card 0's, card 1's), which runs step 0: as
    /// [`TracedDp::capture`], the gradients bucketed ([`Exchange::Bucketed`]). Returns step 0's
    /// loss a card.
    pub fn capture<B, O>(
        devices: [burn_tt::TtDevice; 2],
        replicas: Vec<M>,
        optims: &mut [O],
        lr: f64,
        inputs: &[Vec<burn_tt::TtTensor>],
        loss: impl Fn(&M, &[burn_tt::TtTensor]) -> Tensor<B, 1>,
    ) -> Result<(Self, Vec<f32>), burn_tt::TtError>
    where
        B: TrainingBackend,
        M: AutodiffModule<B>,
        O: Optimizer<M, B>,
    {
        Self::capture_with(
            devices,
            replicas,
            optims,
            lr,
            inputs,
            loss,
            Exchange::Bucketed,
        )
    }

    /// [`TracedDpMesh::capture`], the gradients exchanged as `exchange` says.
    pub fn capture_with<B, O>(
        devices: [burn_tt::TtDevice; 2],
        replicas: Vec<M>,
        optims: &mut [O],
        lr: f64,
        inputs: &[Vec<burn_tt::TtTensor>],
        loss: impl Fn(&M, &[burn_tt::TtTensor]) -> Tensor<B, 1>,
        exchange: Exchange,
    ) -> Result<(Self, Vec<f32>), burn_tt::TtError>
    where
        B: TrainingBackend,
        M: AutodiffModule<B>,
        O: Optimizer<M, B>,
    {
        use burn_tt::distributed::{fold, Transport};
        use burn_tt::mesh_pair::{Ethernet, PairTrace};
        use burn_tt::{OutputPayload, TtError};
        if replicas.len() != 2 || inputs.len() != 2 || optims.len() != 2 {
            return Err(TtError::Device(
                "a mesh pair trains two replicas, a batch and an optimizer each".into(),
            ));
        }
        for m in &replicas {
            crate::trace::ensure_resident(m);
        }
        let (trace, first) = PairTrace::capture(devices, [&inputs[0], &inputs[1]], || {
            let mut losses = Vec::with_capacity(2);
            let mut grads = Vec::with_capacity(2);
            for (m, ins) in replicas.iter().zip(inputs) {
                let l = loss(m, ins);
                grads.push(grads_in_order(
                    m,
                    GradientsParams::from_grads(l.backward(), m),
                ));
                losses.push(crate::trace::primitive_float(l));
            }
            let (g1, g0) = (grads.pop().expect("two"), grads.pop().expect("two"));
            let mut reduced: [Vec<burn_tt::TtTensor>; 2] = Default::default();
            let groups: Vec<Vec<burn_tt::TtTensor>> =
                g0.into_iter().zip(g1).map(|(a, b)| vec![a, b]).collect();
            let gathered = match exchange {
                Exchange::Bucketed => Ethernet.all_gather_many(&groups),
                Exchange::PerGradient => groups.iter().map(|g| Ethernet.all_gather(g)).collect(),
            }
            .unwrap_or_else(|e| panic!("exchanging the gradients: {e}"));
            for per_rank in gathered {
                for (r, parts) in per_rank.into_iter().enumerate() {
                    reduced[r].push(fold(parts, ReduceOp::Mean));
                }
            }
            let mut updates = Vec::new();
            for ((m, o), g) in replicas.iter().zip(optims.iter_mut()).zip(reduced) {
                let next = o.step(lr, m.clone(), grads_from_order(m, g));
                updates.extend(crate::trace::collect_parameter_updates(m, &next));
            }
            let l1 = losses.pop().expect("two");
            let l0 = losses.pop().expect("two");
            ([vec![l0], vec![l1]], updates)
        })?;
        let loss_of = |o: &[OutputPayload]| {
            o.first()
                .and_then(|p| p.as_f32())
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN)
        };
        let losses = vec![loss_of(&first[0]), loss_of(&first[1])];
        Ok((TracedDpMesh { trace, replicas }, losses))
    }

    /// One step: card `c`'s batch is `batches[c]` (a payload a trace input, as captured).
    /// Each card's loss, and where the time went (both cards replay together, so `backward`
    /// holds the whole replay and `update` is zero).
    pub fn step(
        &self,
        batches: Vec<Vec<burn_tt::InputPayload>>,
    ) -> Result<DpStepTiming, burn_tt::TtError> {
        let [b0, b1]: [Vec<burn_tt::InputPayload>; 2] = batches
            .try_into()
            .map_err(|_| burn_tt::TtError::Device("two batches, one a card".into()))?;
        let up_bytes = b0.iter().chain(&b1).map(payload_bytes).sum();
        let t0 = std::time::Instant::now();
        let run = self.trace.run([b0, b1])?;
        let backward = t0.elapsed();
        let runs = &run.runs;
        let losses = runs
            .iter()
            .map(|r| {
                r.outputs
                    .first()
                    .and_then(|p| p.as_f32())
                    .and_then(|v| v.first().copied())
                    .unwrap_or(f32::NAN)
            })
            .collect();
        Ok(DpStepTiming {
            losses,
            backward,
            update: std::time::Duration::ZERO,
            stage: std::time::Duration::ZERO,
            backward_parts: runs.iter().map(|r| [r.write, r.replay, r.read]).collect(),
            // One trace a card: the replay's host side split, issue (lists reloaded, both
            // traces started) and wait (both cards and senders done), in the update columns.
            update_parts: vec![[run.issue, run.wait, std::time::Duration::ZERO]; 2],
            down_bytes: 8,
            up_bytes,
        })
    }
}
