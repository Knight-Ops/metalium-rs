//! `tt_mnist::dp`'s plumbing on burn-flex (no card): the replicas share `ParamId`s and bits,
//! `all_reduce_grads` gives every replica the rank-order mean of the replicas' own gradients for
//! every parameter, and a data-parallel step leaves the replicas identical. The cards' all-reduce
//! itself is gated in `tt-tests` (`step293_dp_all_reduce`, `step294_dp_mnist`).

use burn::backend::Autodiff;
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{GradientsParams, SgdConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::distributed::ReduceOp;
use tt_mnist::dp::{self, Fold};

type B = Autodiff<Flex>;

#[derive(Module, Debug)]
struct Net<B: Backend> {
    a: Linear<B>,
    b: Linear<B>,
}

fn net() -> Net<B> {
    B::seed(&FlexDevice, 5);
    Net {
        a: LinearConfig::new(4, 3).init(&FlexDevice),
        b: LinearConfig::new(3, 2).init(&FlexDevice),
    }
}

fn x(rank: usize) -> Tensor<B, 2> {
    let v: Vec<f32> = (0..8)
        .map(|i| (i as f32 + 1.0) * (rank as f32 * 0.7 - 0.3))
        .collect();
    Tensor::from_data(TensorData::new(v, [2, 4]), &FlexDevice)
}

fn loss(m: &Net<B>, rank: usize) -> Tensor<B, 1> {
    m.b.forward(m.a.forward(x(rank)).tanh())
        .powf_scalar(2.0)
        .mean()
}

fn param_bits(m: &Net<B>) -> Vec<u32> {
    let mut v = Vec::new();
    for l in [&m.a, &m.b] {
        for t in [
            l.weight.val().into_data(),
            l.bias.as_ref().unwrap().val().into_data(),
        ] {
            v.extend(t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits));
        }
    }
    v
}

fn grad_bits(m: &Net<B>, g: &GradientsParams) -> Vec<Vec<u32>> {
    let w = |p: &Param<Tensor<B, 2>>| g.get::<Flex, 2>(p.id).unwrap().into_data();
    let b = |p: &Param<Tensor<B, 1>>| g.get::<Flex, 1>(p.id).unwrap().into_data();
    [
        w(&m.a.weight),
        b(m.a.bias.as_ref().unwrap()),
        w(&m.b.weight),
        b(m.b.bias.as_ref().unwrap()),
    ]
    .into_iter()
    .map(|d| {
        d.to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    })
    .collect()
}

#[test]
fn replicas_share_ids_and_bits() {
    let r = dp::replicate(net(), &[FlexDevice, FlexDevice]);
    assert_eq!(r[0].a.weight.id, r[1].a.weight.id);
    assert_eq!(param_bits(&r[0]), param_bits(&r[1]));
}

#[test]
fn every_replica_gets_the_rank_order_mean_of_every_gradient() {
    let r = dp::replicate(net(), &[FlexDevice, FlexDevice]);
    let mut grads: Vec<GradientsParams> = r
        .iter()
        .enumerate()
        .map(|(k, m)| GradientsParams::from_grads(loss(m, k).backward(), m))
        .collect();
    let pre: Vec<Vec<Vec<u32>>> = r.iter().zip(&grads).map(|(m, g)| grad_bits(m, g)).collect();
    assert_ne!(
        pre[0], pre[1],
        "the ranks' shards must give different gradients"
    );
    dp::all_reduce_grads(&r[0], &mut grads, &Fold, ReduceOp::Mean);
    for (m, g) in r.iter().zip(&grads) {
        let post = grad_bits(m, g);
        for p in 0..4 {
            let want: Vec<u32> = pre[0][p]
                .iter()
                .zip(&pre[1][p])
                .map(|(a, b)| ((f32::from_bits(*a) + f32::from_bits(*b)) * 0.5).to_bits())
                .collect();
            assert_eq!(post[p], want, "parameter {p}");
        }
    }
}

#[test]
fn a_step_leaves_the_replicas_identical_and_moved() {
    let r = dp::replicate(net(), &[FlexDevice, FlexDevice]);
    let before = param_bits(&r[0]);
    let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
    let (r, losses) = dp::step(r, &mut optims, 0.1, &Fold, ReduceOp::Mean, loss);
    assert_eq!(losses.len(), 2);
    assert_eq!(param_bits(&r[0]), param_bits(&r[1]));
    assert_ne!(param_bits(&r[0]), before);
}
