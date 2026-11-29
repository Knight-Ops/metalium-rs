//! Data-parallel training's all-reduce over the cards' Ethernet (`burn_tt::mesh_pair`,
//! `docs/plans/data-parallel-training.md`, Stage 2): two Burn devices as the two cards of the
//! tensor-parallel lane's mesh, each card's gradient copied to the other as its stored tiles
//! (`Mesh::exchange`), folded on each card in rank order.
//!
//! On the simulator's `bh_x2` build (its two links, the gate tile a chip) and on cards 0 and 1;
//! E1 on NoC #1 (`Mesh::new_on`), the path the TP lane measured clean on silicon.
//!
//! What is claimed:
//! * **The exchange is a copy**: each card receives the other's tensor bit for bit.
//! * **The all-reduce is the host's fold, bit for bit** (the contract, K1), and the host-staged
//!   transport's bits: ragged shapes, a transposed view as a part, Sum and Mean; one hand-written
//!   op in the report.
//! * **Bucketed, the same**: every tensor of a card in one exchange (`Mesh::exchange_many`), and
//!   the all-reduce of several tensors at once (`all_reduce_many_with`), bit for bit.
//! * **A data-parallel step over Ethernet is the host-staged one**: a `Linear` trained three
//!   steps eager with each transport, and as one trace a card (`tt_mnist::dp::TracedDpMesh`: the
//!   forward and backward pass, the exchanges, one a gradient or bucketed, the fold and SGD in one
//!   replay), every loss and both replicas' final weights bit for bit.
//!
//! Negative controls: the two cards' parts differ, so a received tensor that was the card's own
//! would fail the copy check; rank 0 trained alone ends with other weights than the pair.

use burn::backend::Autodiff;
use burn::module::{Module, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::Linear;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{ElementConversion, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::distributed::{all_reduce, all_reduce_many_with, all_reduce_with, ReduceOp};
use burn_tt::mesh_pair::{exchange, exchange_many, Ethernet};
use burn_tt::{InputPayload, TtBackend, TtDevice, TtTensor};
use tt_mnist::dp::{self, EthReducer, Exchange, TracedDpMesh, TtReducer};
use tt_tests::burn_device::{with_mesh_pair, Config};

type Ad = Autodiff<TtBackend>;

fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            let mag = 1e-3 * 30_000f32.powf(u);
            if (s >> 20) & 1 == 1 {
                -mag
            } else {
                mag
            }
        })
        .collect()
}

fn part(values: &[f32], shape: [usize; 2], device: &TtDevice) -> TtTensor {
    Tensor::<TtBackend, 2>::from_data(TensorData::new(values.to_vec(), shape), device)
        .to_device(device)
        .into_primitive()
        .tensor()
}

fn read(t: TtTensor) -> Vec<f32> {
    Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(t))
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn host_fold(parts: &[Vec<f32>], op: ReduceOp) -> Vec<f32> {
    let scale = 1.0f32 / parts.len() as f32;
    (0..parts[0].len())
        .map(|i| {
            let s = parts[1..].iter().fold(parts[0][i], |acc, p| acc + p[i]);
            match op {
                ReduceOp::Sum => s,
                ReduceOp::Mean => s * scale,
            }
        })
        .collect()
}

const SHAPES: &[[usize; 2]] = &[[1, 10], [33, 70], [64, 128], [784, 128]];

#[test]
fn the_exchange_copies_each_cards_tensor_to_the_other() {
    with_mesh_pair(Config::default(), |d| {
        for (k, &shape) in SHAPES.iter().enumerate() {
            let n = shape[0] * shape[1];
            let (a, b) = (normals(n, 2 * k as u64), normals(n, 2 * k as u64 + 1));
            assert_ne!(bits(&a), bits(&b));
            let [on0, on1] = exchange([&part(&a, shape, &d[0]), &part(&b, shape, &d[1])])
                .unwrap_or_else(|e| panic!("{shape:?}: {e}"));
            assert!(on0.computed_on_device() && on1.computed_on_device());
            assert_eq!(
                bits(&read(on0)),
                bits(&b),
                "card 0 received card 1's {shape:?}"
            );
            assert_eq!(
                bits(&read(on1)),
                bits(&a),
                "card 1 received card 0's {shape:?}"
            );
        }
    });
}

/// Bucketed: every shape of [`SHAPES`] from each card in one exchange (`Mesh::exchange_many`),
/// each received tensor the other card's, in order.
#[test]
fn one_exchange_copies_every_tensor_of_each_card() {
    with_mesh_pair(Config::default(), |d| {
        let values: Vec<[Vec<f32>; 2]> = SHAPES
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let n = s[0] * s[1];
                [
                    normals(n, 100 + 2 * k as u64),
                    normals(n, 101 + 2 * k as u64),
                ]
            })
            .collect();
        let on = |c: usize| -> Vec<TtTensor> {
            SHAPES
                .iter()
                .zip(&values)
                .map(|(&s, v)| part(&v[c], s, &d[c]))
                .collect()
        };
        let [got0, got1] = exchange_many([&on(0), &on(1)]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((got0.len(), got1.len()), (SHAPES.len(), SHAPES.len()));
        for (k, (a, b)) in got0.into_iter().zip(got1).enumerate() {
            assert_eq!(
                bits(&read(a)),
                bits(&values[k][1]),
                "card 0 got card 1's {:?}",
                SHAPES[k]
            );
            assert_eq!(
                bits(&read(b)),
                bits(&values[k][0]),
                "card 1 got card 0's {:?}",
                SHAPES[k]
            );
        }
    });
}

#[test]
fn the_ethernet_all_reduce_is_the_host_fold() {
    with_mesh_pair(Config::default(), |d| {
        for (k, &shape) in SHAPES.iter().enumerate() {
            let n = shape[0] * shape[1];
            let values = [normals(n, 40 + k as u64), normals(n, 50 + k as u64)];
            for op in [ReduceOp::Sum, ReduceOp::Mean] {
                let parts = || {
                    vec![
                        part(&values[0], shape, &d[0]),
                        part(&values[1], shape, &d[1]),
                    ]
                };
                let (out, report) =
                    burn_tt::with_report(|| all_reduce_with(&Ethernet, parts(), op).unwrap());
                for s in &report.0 {
                    assert!(s.hand_written, "{} is not hand-written:\n{report}", s.op);
                }
                let want = host_fold(&values, op);
                let staged: Vec<Vec<u32>> = all_reduce(parts(), op)
                    .unwrap()
                    .into_iter()
                    .map(|t| bits(&read(t)))
                    .collect();
                for (r, t) in out.into_iter().enumerate() {
                    let got = bits(&read(t));
                    assert_eq!(got, bits(&want), "{op:?} of {shape:?}, rank {r}");
                    assert_eq!(got, staged[r], "{op:?} of {shape:?}, rank {r}: host-staged");
                }
            }
        }
        // Bucketed: every shape's all-reduce in one exchange, each the host fold.
        let values: Vec<[Vec<f32>; 2]> = SHAPES
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let n = s[0] * s[1];
                [normals(n, 60 + k as u64), normals(n, 70 + k as u64)]
            })
            .collect();
        let groups: Vec<Vec<TtTensor>> = SHAPES
            .iter()
            .zip(&values)
            .map(|(&s, v)| vec![part(&v[0], s, &d[0]), part(&v[1], s, &d[1])])
            .collect();
        let (out, report) = burn_tt::with_report(|| {
            all_reduce_many_with(&Ethernet, groups, ReduceOp::Mean).unwrap()
        });
        for s in &report.0 {
            assert!(s.hand_written, "{} is not hand-written:\n{report}", s.op);
        }
        for (k, ranks) in out.into_iter().enumerate() {
            let want = bits(&host_fold(&values[k], ReduceOp::Mean));
            for (r, t) in ranks.into_iter().enumerate() {
                assert_eq!(bits(&read(t)), want, "bucketed {:?}, rank {r}", SHAPES[k]);
            }
        }

        // A transposed view as card 0's part: copied plain first.
        let (r, c) = (40, 96);
        let a = normals(r * c, 7);
        let b = normals(r * c, 8);
        let at = Tensor::<TtBackend, 2>::from_data(TensorData::new(a.clone(), [r, c]), &d[0])
            .to_device(&d[0])
            .transpose();
        let bt = Tensor::<TtBackend, 2>::from_data(TensorData::new(b.clone(), [r, c]), &d[1])
            .to_device(&d[1])
            .transpose();
        let want_t: Vec<f32> = {
            let s = host_fold(&[a, b], ReduceOp::Sum);
            (0..c)
                .flat_map(|j| (0..r).map(move |i| (i, j)))
                .map(|(i, j)| s[i * c + j])
                .collect()
        };
        let out = all_reduce_with(
            &Ethernet,
            vec![at.into_primitive().tensor(), bt.into_primitive().tensor()],
            ReduceOp::Sum,
        )
        .unwrap();
        for t in out {
            assert_eq!(bits(&read(t)), bits(&want_t), "transposed parts");
        }
    });
}

const ROWS: usize = 32;
const D_IN: usize = 64;
const D_OUT: usize = 16;
const STEPS: usize = 3;
const LR: f64 = 0.25;

#[derive(Module, Debug)]
struct Lin<B: Backend> {
    l: Linear<B>,
}

fn unit(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
}

fn model(device: &TtDevice) -> Lin<Ad> {
    let mut s = 0x5eed;
    let w: Vec<f32> = (0..D_IN * D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    let b: Vec<f32> = (0..D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    Lin {
        l: Linear {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(w, [D_IN, D_OUT]),
                device,
            )),
            bias: Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(b, [D_OUT]),
                device,
            ))),
        },
    }
}

fn batch(step: usize, r: usize) -> (Vec<f32>, Vec<i32>) {
    let mut s = (step * 7 + r * 13 + 1) as u64;
    let x = (0..ROWS * D_IN).map(|_| unit(&mut s)).collect();
    let y = (0..ROWS)
        .map(|i| ((i * 5 + step * 3 + r) % D_OUT) as i32)
        .collect();
    (x, y)
}

fn loss_of(m: &Lin<Ad>, x: Tensor<Ad, 2>, y: Tensor<Ad, 1, Int>) -> Tensor<Ad, 1> {
    CrossEntropyLossConfig::new()
        .init(&x.device())
        .forward(m.l.forward(x), y)
}

fn tensors(step: usize, r: usize, device: &TtDevice) -> (Tensor<Ad, 2>, Tensor<Ad, 1, Int>) {
    let (x, y) = batch(step, r);
    (
        Tensor::from_data(TensorData::new(x, [ROWS, D_IN]), device),
        Tensor::from_data(TensorData::new(y, [ROWS]), device),
    )
}

/// From the card: a parameter a trace writes in place keeps its stale initial host copy.
fn weights(m: &Lin<Ad>) -> Vec<u32> {
    let read = |t: Tensor<Ad, 1>| t.inner().into_primitive().tensor().download_device();
    let mut v: Vec<u32> = Vec::new();
    for t in [
        read(m.l.weight.val().flatten(0, 1)),
        read(m.l.bias.as_ref().unwrap().val()),
    ] {
        v.extend(t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits));
    }
    v
}

/// Eager data-parallel training with `reducer`: each step's losses (rank order) and the
/// replicas' final weights.
fn eager<R: dp::Reducer<TtBackend>>(
    d: [TtDevice; 2],
    reducer: &R,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut replicas = dp::replicate(model(&d[0]), &d);
    let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
    let mut losses = Vec::new();
    for step in 0..STEPS {
        let (next, l) = dp::step(
            replicas,
            &mut optims,
            LR,
            reducer,
            ReduceOp::Mean,
            |m, r| {
                let (x, y) = tensors(step, r, &d[r]);
                loss_of(m, x, y)
            },
        );
        replicas = next;
        losses.push(
            l.into_iter()
                .map(|l| l.into_scalar().elem::<f32>().to_bits())
                .collect(),
        );
    }
    (losses, replicas.iter().map(weights).collect())
}

#[test]
fn a_data_parallel_step_over_ethernet_is_the_host_staged_one() {
    with_mesh_pair(Config::default(), |d| {
        let (staged_losses, staged_weights) = eager(d, &TtReducer);
        assert_eq!(
            staged_weights[0], staged_weights[1],
            "host-staged replicas diverged"
        );

        let (eth_losses, eth_weights) = eager(d, &EthReducer);
        assert_eq!(eth_losses, staged_losses, "eager over Ethernet: losses");
        assert_eq!(eth_weights, staged_weights, "eager over Ethernet: weights");

        // One trace a card, the gradients exchanged one at a time and bucketed: step 0
        // captured, the rest replayed.
        for exchange in [Exchange::PerGradient, Exchange::Bucketed] {
            let replicas = dp::replicate(model(&d[0]), &d);
            let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
            let inputs: Vec<Vec<TtTensor>> = d
                .iter()
                .enumerate()
                .map(|(r, dev)| {
                    let (x, y) = tensors(0, r, dev);
                    let x = tt_mnist::trace::primitive_float(x);
                    let y = tt_mnist::trace::primitive_int(y);
                    x.ensure_resident();
                    y.ensure_resident();
                    vec![x, y]
                })
                .collect();
            let (traced, first) = TracedDpMesh::capture_with(
                d,
                replicas,
                &mut optims,
                LR,
                &inputs,
                |m, ins| {
                    let x = Tensor::<Ad, 2>::from_inner(Tensor::from_primitive(
                        TensorPrimitive::Float(ins[0].clone()),
                    ));
                    let y =
                        Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[1].clone()));
                    loss_of(m, x, y)
                },
                exchange,
            )
            .unwrap_or_else(|e| panic!("capturing the step over Ethernet ({exchange:?}): {e}"));
            let mut traced_losses = vec![first.iter().map(|l| l.to_bits()).collect::<Vec<_>>()];
            for step in 1..STEPS {
                let batches = (0..2)
                    .map(|r| {
                        let (x, y) = batch(step, r);
                        vec![
                            InputPayload::F32(x),
                            InputPayload::Bits(y.into_iter().map(|v| v as u32).collect()),
                        ]
                    })
                    .collect();
                let t = traced
                    .step(batches)
                    .unwrap_or_else(|e| panic!("replaying step {step} ({exchange:?}): {e}"));
                traced_losses.push(t.losses.iter().map(|l| l.to_bits()).collect());
            }
            let traced_weights: Vec<Vec<u32>> = traced.replicas.iter().map(weights).collect();
            assert_eq!(
                traced_losses, staged_losses,
                "one trace a card ({exchange:?}): losses"
            );
            assert_eq!(
                traced_weights, staged_weights,
                "one trace a card ({exchange:?}): weights"
            );
        }

        // Negative control: rank 0 alone, on its own shards.
        let alone = {
            let mut m = model(&d[0]);
            let mut o = SgdConfig::new().init();
            for step in 0..STEPS {
                let (x, y) = tensors(step, 0, &d[0]);
                let g = GradientsParams::from_grads(loss_of(&m, x, y).backward(), &m);
                m = o.step(LR, m, g);
            }
            weights(&m)
        };
        assert_ne!(
            alone, staged_weights[0],
            "the peer's gradients must change the weights"
        );
    });
}

/// A capture whose step panics inside it (an op or an exchange failing mid-capture, as the
/// profile firmware's exchange did on silicon, run of 2026-11-29) leaves neither card capturing:
/// both cards then read a tensor back, and a new capture opens and replays.
#[test]
fn a_capture_that_panics_leaves_neither_card_capturing() {
    use burn_tt::mesh_pair::PairTrace;
    with_mesh_pair(Config::default(), |d| {
        let ins: [Vec<TtTensor>; 2] = [0, 1].map(|c| {
            let t = part(&normals(64, 200 + c as u64), [2, 32], &d[c]);
            t.ensure_resident();
            vec![t]
        });
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            PairTrace::capture(d, [&ins[0], &ins[1]], || {
                let _ = exchange([&ins[0][0], &ins[1][0]]).unwrap();
                panic!("a step failing inside its capture");
            })
        }));
        assert!(failed.is_err(), "the step panicked");
        // Reads are refused while a session captures: these would fail if a card still did.
        for (c, t) in ins.iter().enumerate() {
            assert_eq!(
                read(t[0].clone()).len(),
                64,
                "card {c} reads back after the panic"
            );
        }
        let (trace, _) = PairTrace::capture(d, [&ins[0], &ins[1]], || {
            let [a, b] = exchange([&ins[0][0], &ins[1][0]]).unwrap();
            ([vec![a], vec![b]], Vec::new())
        })
        .unwrap_or_else(|e| panic!("a capture after the panicked one: {e}"));
        let x = [normals(64, 300), normals(64, 301)];
        let run = trace
            .run([
                vec![InputPayload::F32(x[0].clone())],
                vec![InputPayload::F32(x[1].clone())],
            ])
            .unwrap();
        let got = |c: usize| run.runs[c].outputs[0].as_f32().unwrap().to_vec();
        assert_eq!(bits(&got(0)), bits(&x[1]), "card 0 replayed card 1's input");
        assert_eq!(bits(&got(1)), bits(&x[0]), "card 1 replayed card 0's input");
    });
}
