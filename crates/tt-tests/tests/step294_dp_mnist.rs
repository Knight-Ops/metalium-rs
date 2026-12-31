//! Data-parallel training, the model: Burn's MNIST MLP on two cards, a replica on each, each card
//! training half of every batch, the gradients averaged across the cards by
//! `burn_tt::distributed::all_reduce` (host-staged), through `tt_mnist::dp`
//! (`docs/guide/multi-card.md`).
//!
//! A model workload: silicon only, both cards, which the gate opens itself (`cargo xtask silicon
//! --release --device 0 --filter step294_dp_mnist`), never on the simulator (`docs/learnings/test-tiers.md`).
//!
//! What is claimed:
//!
//! * **The all-reduce is the host's fold of the cards' own gradients, bit for bit**, at every step
//!   of the reduced run, for every parameter, on both cards (the contract's oracle: rank order,
//!   `fl(1/2)`, IEEE on normals; a subnormal gradient element is compared against the card's
//!   flush, as `step293` measured it).
//! * **The run is deterministic** (a second run gives the same loss bits and final weights) and
//!   **the replicas stay identical**.
//! * **Step 0 is within a derived bound of one card's** ([`step0_bound`]): one card summing the
//!   batch's 64 rows in one product, against two cards summing 32 each and the fold adding the
//!   halves. Precondition, checked: each card's logits are one card's rows bit for bit.
//! * **Training works**: the loss falls by [`DESCENT`], which the burn-flex data-parallel oracle
//!   (same shards, same fold order) also meets.
//! * **Not claimed**: later steps within a bound of one card or of burn-flex (step12's reason:
//!   chaotic divergence); the curves are printed side by side.

use burn::backend::Autodiff;
use burn::module::{Module, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Linear, Relu};
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{ElementConversion, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::distributed::ReduceOp;
use burn_tt::{TtBackend, TtDevice};
use tt_mnist::dp::{self, Fold, Reducer, TtReducer};
use tt_tests::burn_device::{with_devices, Config};
use tt_tests::mnist::{self, Split, PIXELS};
use tt_ttsim::outside_fork;

const HIDDEN: usize = 128;
const CLASSES: usize = 10;
const RANKS: usize = 2;
/// Rows a card a step; one card's step takes `RANKS * SHARD`.
const SHARD: usize = 32;
const SAMPLES: usize = 512;
const EPOCHS: usize = 4;
const LR: f64 = 0.5;
/// The last epoch's mean loss at most this fraction of the first step's (step12's factor).
const DESCENT: f32 = 0.5;

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
    relu: Relu,
}

impl<B: Backend> Mlp<B> {
    fn new(init: &Init, device: &B::Device) -> Self {
        let linear = |(w, b): &(TensorData, TensorData)| Linear {
            weight: Param::from_tensor(Tensor::from_data(w.clone(), device)),
            bias: Some(Param::from_tensor(Tensor::from_data(b.clone(), device))),
        };
        Mlp {
            l1: linear(&init.l1),
            l2: linear(&init.l2),
            relu: Relu::new(),
        }
    }

    fn hidden(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.relu.forward(self.l1.forward(x))
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.l2.forward(self.hidden(x))
    }
}

struct Init {
    l1: (TensorData, TensorData),
    l2: (TensorData, TensorData),
}

/// Step12's generator and `U(-k, k)`, `k = 1 / sqrt(d_in)`.
fn init() -> Init {
    let mut s: u64 = 0x3a15;
    let mut unit = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
    };
    let mut layer = |d_in: usize, d_out: usize| {
        let k = 1.0 / (d_in as f32).sqrt();
        let w: Vec<f32> = (0..d_in * d_out).map(|_| unit() * k).collect();
        let b: Vec<f32> = (0..d_out).map(|_| unit() * k).collect();
        (
            TensorData::new(w, [d_in, d_out]),
            TensorData::new(b, [d_out]),
        )
    };
    Init {
        l1: layer(PIXELS, HIDDEN),
        l2: layer(HIDDEN, CLASSES),
    }
}

fn images<B: Backend>(split: &Split, from: usize, n: usize, device: &B::Device) -> Tensor<B, 2> {
    Tensor::from_data(
        TensorData::new(
            split.images[from * PIXELS..(from + n) * PIXELS].to_vec(),
            [n, PIXELS],
        ),
        device,
    )
}

fn labels<B: Backend>(
    split: &Split,
    from: usize,
    n: usize,
    device: &B::Device,
) -> Tensor<B, 1, Int> {
    let y: Vec<i32> = split.labels[from..from + n]
        .iter()
        .map(|&l| i32::from(l))
        .collect();
    Tensor::from_data(TensorData::new(y, [n]), device)
}

fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every parameter's gradient in `grads`, in `model`'s order (l1.weight, l1.bias, l2.weight,
/// l2.bias), read back.
fn grad_values<B: AutodiffBackend>(model: &Mlp<B>, grads: &GradientsParams) -> Vec<Vec<f32>> {
    let w = |l: &Linear<B>| {
        let wg = grads
            .get::<B::InnerBackend, 2>(l.weight.id)
            .expect("weight gradient");
        let bg = grads
            .get::<B::InnerBackend, 1>(l.bias.as_ref().unwrap().id)
            .expect("bias gradient");
        [values(wg), values(bg)]
    };
    let [a, b] = w(&model.l1);
    let [c, d] = w(&model.l2);
    vec![a, b, c, d]
}

fn weights<B: Backend>(model: &Mlp<B>) -> Vec<u32> {
    let mut v = Vec::new();
    for l in [&model.l1, &model.l2] {
        v.extend(bits(&values(l.weight.val())));
        v.extend(bits(&values(l.bias.as_ref().unwrap().val())));
    }
    v
}

/// What a data-parallel run returns: rank 0's losses, rank 1's, the final replicas' weights,
/// and each audited step's (pre-reduction gradients per rank, reduced gradients per rank).
struct DpRun {
    losses: [Vec<f32>; RANKS],
    weights: [Vec<u32>; RANKS],
    audits: Vec<(RankGrads, RankGrads)>,
}

/// Each rank's gradients, read back, in `grad_values`' order.
type RankGrads = [Vec<Vec<f32>>; RANKS];

/// Data-parallel training on `devices` (one rank each, rank `r` taking rows
/// `[from + r * SHARD, from + (r + 1) * SHARD)` of each step's batch), reducing with `reducer`.
/// With `audit`, every step's gradients are read back before and after the all-reduce.
fn train_dp<B: AutodiffBackend, R: Reducer<B::InnerBackend>>(
    split: &Split,
    init: &Init,
    devices: &[B::Device],
    reducer: &R,
    audit: bool,
) -> DpRun {
    let mut replicas = dp::replicate(Mlp::<B>::new(init, &devices[0]), devices);
    let mut optims: Vec<_> = devices.iter().map(|_| SgdConfig::new().init()).collect();
    let loss_fn = CrossEntropyLossConfig::new().init(&devices[0]);
    let all: Vec<Tensor<B, 2>> = devices
        .iter()
        .map(|d| images::<B>(split, 0, SAMPLES, d).to_device(d))
        .collect();
    let mut run = DpRun {
        losses: Default::default(),
        weights: Default::default(),
        audits: Vec::new(),
    };
    for _ in 0..EPOCHS {
        for from in (0..SAMPLES).step_by(RANKS * SHARD) {
            let mut grads: Vec<GradientsParams> = Vec::with_capacity(RANKS);
            for (r, m) in replicas.iter().enumerate() {
                let at = from + r * SHARD;
                let x = all[r].clone().slice([at..at + SHARD, 0..PIXELS]);
                let y = labels::<B>(split, at, SHARD, &devices[r]);
                let loss = loss_fn.forward(m.forward(x), y.to_device(&devices[r]));
                run.losses[r].push(loss.clone().into_scalar().elem::<f32>());
                grads.push(GradientsParams::from_grads(loss.backward(), m));
            }
            let pre: Option<RankGrads> =
                audit.then(|| core::array::from_fn(|r| grad_values(&replicas[r], &grads[r])));
            dp::all_reduce_grads(&replicas[0], &mut grads, reducer, ReduceOp::Mean);
            if let Some(pre) = pre {
                let post = core::array::from_fn(|r| grad_values(&replicas[r], &grads[r]));
                run.audits.push((pre, post));
            }
            replicas = replicas
                .into_iter()
                .zip(optims.iter_mut())
                .zip(grads)
                .map(|((m, o), g)| o.step(LR, m, g))
                .collect();
        }
    }
    for (r, m) in replicas.iter().enumerate() {
        run.weights[r] = weights(m);
    }
    run
}

/// One card's step 0 on the whole batch of `RANKS * SHARD` rows: its gradients, logits and
/// hidden activations, read back.
fn one_card_step0<B: AutodiffBackend>(
    split: &Split,
    init: &Init,
    device: &B::Device,
) -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
    let model = Mlp::<B>::new(init, device);
    let n = RANKS * SHARD;
    let x = images::<B>(split, 0, n, device).to_device(device);
    let logits = model.forward(x.clone());
    let hidden = values(model.hidden(x));
    let loss = CrossEntropyLossConfig::new()
        .init(device)
        .forward(logits.clone(), labels::<B>(split, 0, n, device));
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    (grad_values(&model, &grads), values(logits), hidden)
}

/// Each rank's step-0 logits (its own rows), read back.
fn dp_logits0<B: Backend>(split: &Split, init: &Init, devices: &[B::Device]) -> Vec<f32> {
    let mut out = Vec::new();
    for (r, d) in devices.iter().enumerate() {
        let model = Mlp::<B>::new(init, d);
        out.extend(values(
            model.forward(images::<B>(split, r * SHARD, SHARD, d).to_device(d)),
        ));
    }
    out
}

/// The host fold of the contract: rank order, then `fl(1/n)`; an element whose IEEE result is
/// subnormal is what the card's flush leaves, a zero of that sign (`step293`).
fn host_mean(parts: &[Vec<f32>]) -> Vec<f32> {
    let scale = 1.0f32 / parts.len() as f32;
    let flush = |x: f32| {
        if x.is_subnormal() {
            0.0f32.copysign(x)
        } else {
            x
        }
    };
    (0..parts[0].len())
        .map(|i| {
            let s = parts[1..]
                .iter()
                .fold(flush(parts[0][i]), |acc, p| flush(acc + flush(p[i])));
            flush(s * scale)
        })
        .collect()
}

/// The derived bound on step 0's gradients, one card against two (element-wise, per parameter
/// in `grad_values`' order).
///
/// Both sum the same 64 per-row terms of each gradient element. Assumptions, each stated where
/// it is used:
///
/// * **A1, the Matrix Unit's rule** (`step158_matmul_accumulation`, `silicon-operating-notes.md`
///   "Matmul accumulation"): a product's `K` is taken in groups of eight rows, each group's
///   products aligned and rounded to a quantum `2^(e_max - 10)` (at most half a quantum a term),
///   with TF32 operands (relative error at most `2^-10` each), and each group sum added into an
///   F32 `Dst` at most an ulp of `Dst` off (`2^-23` relative).
/// * **A2, the same groups**: rows 0-31 are card 0's rows 0-31 and rows 32-63 card 1's 0-31;
///   32 is a multiple of 8, so both computations form the same eight-row groups.
/// * **A3, the same terms up to a factor of two**: each card's loss is the mean over 32 rows, one
///   card's over 64, so a card's `dY` rows are exactly twice one card's (`1/32 = 2 * 1/64`, a power
///   of two; everything between the loss and `dY` is row-wise), provided the forward rows are the
///   same bits, which [`precondition`] checks. Scaling by two keeps a TF32 mantissa and the group
///   quantum's ratio, so each card's group sums are exactly twice one card's, and the fold's
///   `* 0.5` is exact.
///
/// A weight gradient element is then `sum_g G_g` over eight groups: one card adds them in 7
/// `Dst` adds, the two cards in 3 + 3 and the fold in 1. Each add is at most `2^-23 |partial|`
/// off and every partial is at most `sum_g |G_g|`, so the two differ by at most
/// `14 * 2^-23 * sum_g |G_g|`, and `sum_g |G_g| <= (1 + 2^-8) (1 + 2^-10)^2 sum_i |a_i| |dy_i|`
/// (a group's rounding is at most `4 q <= 2^-8` of its largest term). `1.01` covers both factors.
///
/// The magnitudes, from what the host knows: `|dy_ik| <= 1/64` (a softmax minus a one-hot, over
/// the 64 rows), `sum_k |dy_ik| <= 2/64`; `|dh_im| <= sum_k |dy_ik| |W2_mk| <= (2/64) max_k |W2_mk|`,
/// times `1.01` for `dh`'s own rounding (the same in both runs). The activations `a` are `x` for
/// `W1` and the hidden layer `h` (read back from the card) for `W2`.
///
/// A bias gradient is a sum over the 64 rows in an order this bound does not assume: any order of
/// `n` terms is within `(n - 1) 2^-23 sum |term|` of the exact sum, so the two differ by at most
/// `(63 + 63) 2^-23 * 1.01 * sum_i |dy_i|` (or `|dh_i|`).
fn step0_bound(x: &[f32], h: &[f32], w2: &[f32]) -> Vec<Vec<f32>> {
    let n = RANKS * SHARD;
    let u = 2f64.powi(-23);
    let dy = 1.0 / n as f64;
    let dh: Vec<f64> = (0..HIDDEN)
        .map(|m| {
            let max = (0..CLASSES)
                .map(|k| f64::from(w2[m * CLASSES + k]).abs())
                .fold(0.0, f64::max);
            1.01 * 2.0 * dy * max
        })
        .collect();
    let col_abs_sum = |a: &[f32], cols: usize, j: usize| -> f64 {
        (0..n).map(|i| f64::from(a[i * cols + j]).abs()).sum()
    };
    let w_factor = 14.0 * u * 1.01;
    let b_factor = 126.0 * u * 1.01;
    let mut w1 = vec![0f32; PIXELS * HIDDEN];
    for j in 0..PIXELS {
        let sx = col_abs_sum(x, PIXELS, j);
        for m in 0..HIDDEN {
            w1[j * HIDDEN + m] = (w_factor * sx * dh[m]) as f32;
        }
    }
    let b1: Vec<f32> = dh
        .iter()
        .map(|d| (b_factor * n as f64 * d) as f32)
        .collect();
    let mut w2b = vec![0f32; HIDDEN * CLASSES];
    for m in 0..HIDDEN {
        let sh = col_abs_sum(h, HIDDEN, m);
        for k in 0..CLASSES {
            w2b[m * CLASSES + k] = (w_factor * sh * dy) as f32;
        }
    }
    let b2 = vec![(b_factor * n as f64 * dy) as f32; CLASSES];
    vec![w1, b1, w2b, b2]
}

/// A3's checkable half: each card's step-0 logits are one card's rows, bit for bit.
fn precondition(one: &[f32], dp: &[f32]) {
    assert_eq!(
        bits(one),
        bits(dp),
        "the cards' forward rows differ from one card's: step0_bound's A3 does not hold, re-derive it"
    );
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload on two cards, silicon tier: cargo xtask silicon --release --device 0 --filter step294_dp_mnist"
)]
fn the_mlp_trains_data_parallel_on_two_cards() {
    let split = mnist::load(true);
    let init = init();
    let steps = SAMPLES / (RANKS * SHARD);
    let host = outside_fork(|| {
        train_dp::<Autodiff<Flex>, _>(&split, &init, &[FlexDevice; RANKS], &Fold, false)
    });
    let h = &host.losses[0];
    assert!(
        mean(&h[h.len() - steps..]) <= DESCENT * h[0],
        "the setup itself must train on burn-flex: {h:?}"
    );

    with_devices(Config::default(), RANKS, |devices: &[TtDevice]| {
        // Step 0 against one card, on card 0.
        let (one, one_logits, hidden) =
            one_card_step0::<Autodiff<TtBackend>>(&split, &init, &devices[0]);
        precondition(
            &one_logits,
            &dp_logits0::<TtBackend>(&split, &init, devices),
        );

        let (run, report) = burn_tt::with_report(|| {
            train_dp::<Autodiff<TtBackend>, _>(&split, &init, devices, &TtReducer, true)
        });
        for op in &report.0 {
            assert!(op.hand_written, "unsupported method was called: {}", op.op);
            assert_eq!(op.staged, 0, "{} staged model computation", op.op);
        }

        // The all-reduce is the host's fold of the cards' own gradients, every step.
        for (step, (pre, post)) in run.audits.iter().enumerate() {
            for p in 0..pre[0].len() {
                let want = host_mean(&[pre[0][p].clone(), pre[1][p].clone()]);
                for (r, got) in post.iter().enumerate() {
                    assert_eq!(
                        bits(&got[p]),
                        bits(&want),
                        "step {step}, parameter {p}, rank {r}: not the host fold"
                    );
                }
            }
        }

        // Step 0 within the derived bound of one card's.
        let x: Vec<f32> = split.images[..RANKS * SHARD * PIXELS].to_vec();
        let w2: Vec<f32> = init.l2.0.to_vec::<f32>().unwrap();
        let bound = step0_bound(&x, &hidden, &w2);
        let reduced = &run.audits[0].1[0];
        let names = ["l1.weight", "l1.bias", "l2.weight", "l2.bias"];
        for p in 0..4 {
            let (mut worst, mut at) = (0f32, 0);
            for (i, ((a, b), lim)) in one[p].iter().zip(&reduced[p]).zip(&bound[p]).enumerate() {
                let d = (a - b).abs();
                assert!(
                    d <= *lim,
                    "{} [{i}]: one card {a:e}, two {b:e}, |diff| {d:e} > bound {lim:e}",
                    names[p]
                );
                if lim > &0.0 && d / lim > worst {
                    (worst, at) = (d / lim, i);
                }
            }
            println!(
                "MEASURE step-0 gradient {}, two cards against one: worst |diff| / bound {worst:.3} at {at}",
                names[p]
            );
        }

        // Deterministic, and the replicas identical.
        let again = train_dp::<Autodiff<TtBackend>, _>(&split, &init, devices, &TtReducer, false);
        for r in 0..RANKS {
            assert_eq!(
                bits(&run.losses[r]),
                bits(&again.losses[r]),
                "rank {r}'s losses run to run"
            );
            assert_eq!(
                run.weights[r], again.weights[r],
                "rank {r}'s weights run to run"
            );
        }
        assert_eq!(run.weights[0], run.weights[1], "the replicas diverged");

        let tt = &run.losses[0];
        for (i, (t, h)) in tt.iter().zip(&host.losses[0]).enumerate() {
            eprintln!("step {i:2}: cards {t:.6}  burn-flex {h:.6}");
        }
        assert!(
            mean(&tt[tt.len() - steps..]) <= DESCENT * tt[0],
            "the loss must fall to {DESCENT} of its first value: {tt:?}"
        );
        assert_ne!(tt, &host.losses[0], "the steps must have run on the cards");
    });
}

/// Every parameter's bits, read from the card: a parameter the traces update in place keeps
/// its initial host copy, which `into_data` would return.
fn weights_on_card(model: &Mlp<Autodiff<TtBackend>>) -> Vec<u32> {
    let read = |t: Tensor<TtBackend, 2>| {
        bits(
            &t.into_primitive()
                .tensor()
                .download_device()
                .to_vec::<f32>()
                .unwrap(),
        )
    };
    let mut v = Vec::new();
    for l in [&model.l1, &model.l2] {
        v.extend(read(l.weight.val().inner()));
        v.extend(read(
            l.bias.as_ref().unwrap().val().inner().unsqueeze_dim(0),
        ));
    }
    v
}

/// A traced step's replay: each card's batch in, rank 0's loss out.
type Replay = Box<dyn Fn(Vec<Vec<burn_tt::InputPayload>>) -> f32>;

/// [`train_dp`] as `tt_mnist::dp::TracedDp` (two traces a card), or with `ethernet` as
/// `tt_mnist::dp::TracedDpMesh` (one trace a card, the exchange over Ethernet inside it): rank
/// 0's losses and each replica's final weights.
fn train_dp_traced(
    split: &Split,
    init: &Init,
    devices: &[TtDevice],
    ethernet: bool,
) -> (Vec<f32>, Vec<Vec<u32>>) {
    train_dp_traced_from(split, init, devices, ethernet, false)
}

/// [`train_dp_traced`]; with `resident`, each card's batches selected on the card from the
/// training set kept there (`burn_tt::resident`), a replay writing row indices.
fn train_dp_traced_from(
    split: &Split,
    init: &Init,
    devices: &[TtDevice],
    ethernet: bool,
    resident: bool,
) -> (Vec<f32>, Vec<Vec<u32>>) {
    use burn::tensor::TensorPrimitive;
    use burn_tt::InputPayload;
    use tt_mnist::dp::TracedDp;
    type Ad = Autodiff<TtBackend>;
    let replicas = dp::replicate(Mlp::<Ad>::new(init, &devices[0]), devices);
    let mut optims: Vec<_> = devices.iter().map(|_| SgdConfig::new().init()).collect();
    let rows = |from: usize, r: usize| {
        let at = from + r * SHARD;
        (
            split.images[at * PIXELS..(at + SHARD) * PIXELS].to_vec(),
            split.labels[at..at + SHARD]
                .iter()
                .map(|&l| i32::from(l))
                .collect::<Vec<i32>>(),
        )
    };
    let sets: Vec<burn_tt::resident::ResidentSet> = match resident {
        true => devices
            .iter()
            .map(|d| {
                let labels: Vec<i32> = split.labels[..SAMPLES]
                    .iter()
                    .map(|&l| i32::from(l))
                    .collect();
                burn_tt::resident::ResidentSet::upload(
                    d,
                    vec![
                        TensorData::new(
                            split.images[..SAMPLES * PIXELS].to_vec(),
                            [SAMPLES, PIXELS],
                        ),
                        TensorData::new(labels, [SAMPLES]),
                    ],
                    64 << 20,
                )
                .unwrap_or_else(|e| panic!("{e}"))
            })
            .collect(),
        false => Vec::new(),
    };
    let idx_rows = |from: usize, r: usize| -> Vec<u32> {
        let at = from + r * SHARD;
        (at..at + SHARD).map(|i| i as u32).collect()
    };
    let inputs: Vec<Vec<burn_tt::TtTensor>> = devices
        .iter()
        .enumerate()
        .map(|(r, d)| {
            if resident {
                return vec![sets[r].indices(&idx_rows(0, r)).unwrap().into_primitive()];
            }
            let (x, y) = rows(0, r);
            let x = tt_mnist::trace::primitive_float(Tensor::<Ad, 2>::from_data(
                TensorData::new(x, [SHARD, PIXELS]),
                d,
            ));
            let y = tt_mnist::trace::primitive_int(Tensor::<Ad, 1, Int>::from_data(
                TensorData::new(y, [SHARD]),
                d,
            ));
            x.ensure_resident();
            y.ensure_resident();
            vec![x, y]
        })
        .collect();
    let weights_of: Box<dyn Fn() -> Vec<Vec<u32>>>;
    let loss = |m: &Mlp<Ad>, ins: &[burn_tt::TtTensor]| {
        let (x, y) = if resident {
            let idx = Tensor::<TtBackend, 1, Int>::from_primitive(ins[0].clone());
            let r = devices
                .iter()
                .position(|d| *d == idx.device())
                .expect("a rank's device");
            let mut cols = sets[r].batch(&idx).into_iter();
            let x = cols
                .next()
                .and_then(burn_tt::resident::Column::float)
                .unwrap();
            let y = cols
                .next()
                .and_then(burn_tt::resident::Column::int)
                .unwrap()
                .reshape([SHARD]);
            (
                Tensor::<Ad, 2>::from_inner(x),
                Tensor::<Ad, 1, Int>::from_inner(y),
            )
        } else {
            (
                Tensor::<Ad, 2>::from_inner(Tensor::from_primitive(TensorPrimitive::Float(
                    ins[0].clone(),
                ))),
                Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[1].clone())),
            )
        };
        CrossEntropyLossConfig::new()
            .init(&x.device())
            .forward(m.forward(x), y)
    };
    let (traced, first): (Replay, Vec<f32>) = if ethernet {
        let (t, l) = tt_mnist::dp::TracedDpMesh::capture(
            [devices[0], devices[1]],
            replicas,
            &mut optims,
            LR,
            &inputs,
            loss,
        )
        .unwrap_or_else(|e| panic!("capturing the data-parallel step over Ethernet: {e}"));
        let t = std::rc::Rc::new(t);
        let w = t.clone();
        weights_of = Box::new(move || w.replicas.iter().map(weights_on_card).collect());
        (
            Box::new(move |b| t.step(b).unwrap_or_else(|e| panic!("replay: {e}")).losses[0]),
            l,
        )
    } else {
        let (t, l) = TracedDp::capture(replicas, &mut optims, LR, &inputs, loss)
            .unwrap_or_else(|e| panic!("capturing the data-parallel step: {e}"));
        let t = std::rc::Rc::new(t);
        let w = t.clone();
        weights_of = Box::new(move || w.replicas.iter().map(weights_on_card).collect());
        (
            Box::new(move |b| t.step(b).unwrap_or_else(|e| panic!("replay: {e}")).losses[0]),
            l,
        )
    };

    let mut losses = vec![first[0]];
    let mut step = 0;
    for _ in 0..EPOCHS {
        for from in (0..SAMPLES).step_by(RANKS * SHARD) {
            step += 1;
            if step == 1 {
                continue; // step 0, captured
            }
            let batches = (0..RANKS)
                .map(|r| {
                    if resident {
                        return vec![InputPayload::Bits(idx_rows(from, r))];
                    }
                    let (x, y) = rows(from, r);
                    vec![
                        InputPayload::F32(x),
                        InputPayload::Bits(y.into_iter().map(|v| v as u32).collect()),
                    ]
                })
                .collect();
            losses.push(traced(batches));
        }
    }
    (losses, weights_of())
}

/// At model scale: the traced data-parallel run (two traces a card, the host-staged
/// all-reduce between them) is the eager one bit for bit: every step's loss, and both
/// replicas' final weights. `step295_dp_traced` is the same claim on one layer on the simulator.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload on two cards, silicon tier: cargo xtask silicon --release --device 0 --filter step294_dp_mnist"
)]
fn the_traced_data_parallel_run_is_the_eager_one() {
    let split = mnist::load(true);
    let init = init();
    with_devices(Config::default(), RANKS, |devices: &[TtDevice]| {
        let eager = train_dp::<Autodiff<TtBackend>, _>(&split, &init, devices, &TtReducer, false);
        let t0 = std::time::Instant::now();
        let (losses, weights) = train_dp_traced(&split, &init, devices, false);
        println!(
            "MEASURE traced data-parallel reduced run, {} steps incl. the capture: {:.2?}",
            losses.len(),
            t0.elapsed()
        );
        assert_eq!(
            bits(&losses),
            bits(&eager.losses[0]),
            "rank 0's losses, traced against eager"
        );
        assert_eq!(weights[0], weights[1], "the traced replicas diverged");
        assert_eq!(
            weights[0], eager.weights[0],
            "weights, traced against eager"
        );
    });
}

/// Phase 4's first gate: `tt-mnist`'s small transformer trained data-parallel on two cards, traced
/// and eager, every step's loss bit for bit the same (a step's loss reads the weights every
/// earlier step's all-reduce and update wrote); and the loss falls as the burn-flex
/// data-parallel oracle's does.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload on two cards, silicon tier: cargo xtask silicon --release --device 0 --filter step294_dp_mnist"
)]
fn the_transformer_trains_data_parallel_traced_as_eager() {
    use tt_mnist::transformer as tf;
    const STEPS: usize = 12;
    let weights = tf::init(59);
    let host = outside_fork(|| {
        tf::train_dp::<Autodiff<Flex>, _>(&weights, STEPS, &[FlexDevice; RANKS], &Fold)
    });
    let falls = |l: &[f32]| l[STEPS - 1] < l[0];
    assert!(
        falls(&host.losses),
        "the setup itself must train on burn-flex: {:?}",
        host.losses
    );
    with_devices(Config::default(), RANKS, |devices: &[TtDevice]| {
        let eager = tf::train_dp::<Autodiff<TtBackend>, _>(&weights, STEPS, devices, &TtReducer);
        let traced = tf::train_dp_traced(&weights, STEPS, devices, dp::Link::Host)
            .unwrap_or_else(|e| panic!("{e}"));
        for (i, ((e, t), h)) in eager
            .losses
            .iter()
            .zip(&traced.losses)
            .zip(&host.losses)
            .enumerate()
        {
            eprintln!("step {i:2}: eager {e:.6}  traced {t:.6}  burn-flex {h:.6}");
        }
        assert_eq!(
            bits(&traced.losses),
            bits(&eager.losses),
            "traced against eager"
        );
        assert!(
            falls(&eager.losses),
            "the loss must fall: {:?}",
            eager.losses
        );
        let ms = |r: &tf::Run| r.steady().map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
        println!(
            "MEASURE transformer data-parallel on two cards: eager {:.2} ms/step, traced {:.2} (debug builds are not timings)",
            ms(&eager),
            ms(&traced)
        );
    });
}

/// At model scale: the MNIST MLP trained over the cards' Ethernet as one trace a card
/// (`tt_mnist::dp::TracedDpMesh`) is the host-staged eager run bit for bit, every step's loss and
/// both replicas' weights; and the transformer likewise over 12 steps.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload on two cards, silicon tier: cargo xtask silicon --release --device 0 --filter step294_dp_mnist"
)]
fn training_over_ethernet_is_the_host_staged_run() {
    use tt_mnist::transformer as tf;
    let split = mnist::load(true);
    let init = init();
    tt_tests::burn_device::with_mesh_pair(Config::default(), |d: [TtDevice; 2]| {
        let eager = train_dp::<Autodiff<TtBackend>, _>(&split, &init, &d, &TtReducer, false);
        let t0 = std::time::Instant::now();
        let (losses, weights) = train_dp_traced(&split, &init, &d, true);
        println!(
            "MEASURE MLP over Ethernet, one trace a card, {} steps incl. the capture: {:.2?}",
            losses.len(),
            t0.elapsed()
        );
        assert_eq!(
            bits(&losses),
            bits(&eager.losses[0]),
            "MLP losses, Ethernet against host-staged"
        );
        assert_eq!(
            weights[0], weights[1],
            "the replicas diverged over Ethernet"
        );
        assert_eq!(
            weights[0], eager.weights[0],
            "MLP weights, Ethernet against host-staged"
        );

        const STEPS: usize = 12;
        let w = tf::init(59);
        let staged = tf::train_dp::<Autodiff<TtBackend>, _>(&w, STEPS, &d, &TtReducer);
        let eth = tf::train_dp_traced(&w, STEPS, &d, dp::Link::Ethernet)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            bits(&eth.losses),
            bits(&staged.losses),
            "transformer, Ethernet against host-staged"
        );
        assert!(
            eth.losses[STEPS - 1] < eth.losses[0],
            "the loss must fall: {:?}",
            eth.losses
        );
    });
}

/// At model scale: the traced data-parallel MNIST run reading its batches from the training
/// set kept on each card (`burn_tt::resident`, a replay writing row indices) is the run with its
/// batches written, bit for bit, every step's loss and both replicas' weights: host-staged (two
/// traces a card) and over Ethernet (one trace a card).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload on two cards, silicon tier: cargo xtask silicon --release --device 0 --filter step294_dp_mnist"
)]
fn resident_batches_train_as_the_written_ones() {
    let split = mnist::load(true);
    let init = init();
    with_devices(Config::default(), RANKS, |devices: &[TtDevice]| {
        let written = train_dp_traced_from(&split, &init, devices, false, false);
        let resident = train_dp_traced_from(&split, &init, devices, false, true);
        assert_eq!(bits(&resident.0), bits(&written.0), "host-staged: losses");
        assert_eq!(resident.1, written.1, "host-staged: weights");
    });
    tt_tests::burn_device::with_mesh_pair(Config::default(), |d: [TtDevice; 2]| {
        let written = train_dp_traced_from(&split, &init, &d, true, false);
        let resident = train_dp_traced_from(&split, &init, &d, true, true);
        assert_eq!(bits(&resident.0), bits(&written.0), "Ethernet: losses");
        assert_eq!(resident.1, written.1, "Ethernet: weights");
    });
}
