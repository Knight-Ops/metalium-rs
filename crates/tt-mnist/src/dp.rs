//! Data-parallel training over several Burn devices, one model replica a device
//! (`docs/plans/data-parallel-training.md`, path E).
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
use burn_tt::TtBackend;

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

impl Reducer<TtBackend> for TtReducer {
    fn all_reduce<const D: usize>(
        &self,
        parts: Vec<Tensor<TtBackend, D>>,
        op: ReduceOp,
    ) -> Vec<Tensor<TtBackend, D>> {
        let prims = parts
            .into_iter()
            .map(|t| t.into_primitive().tensor())
            .collect();
        burn_tt::distributed::all_reduce(prims, op)
            .unwrap_or_else(|e| panic!("all-reduce of the gradients: {e}"))
            .into_iter()
            .map(|t| Tensor::from_primitive(TensorPrimitive::Float(t)))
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
