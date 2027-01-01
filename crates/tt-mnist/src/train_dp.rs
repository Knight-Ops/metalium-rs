//! `--data-parallel`: a replica on each card, op by op or traced, beside the same steps on burn-flex.

use std::time::{Duration, Instant};

use burn::backend::Autodiff;
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::SgdConfig;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{ElementConversion, FloatDType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::distributed::ReduceOp;
use burn_tt::{detach, AttachGuard, Topology, TtBackend, TtConfig, TtDevice, TtTensor};
use tt_mnist::dp::{self, DpBreakdown, EthReducer, Fold, Link, Reducer, TracedReplicas, TtReducer};

use crate::cli::{Args, Batches, DataParallel, Training};
use crate::dataset::{labels, Feed};
use crate::model::Classifier;
use crate::print_calls;
use crate::train::{Job, Run};
use crate::{print_traffic, BATCH, LR, PIXELS};

/// Data-parallel training (`tt_mnist::dp`): a replica on each of `devices`, rank `r` training
/// images `[from + r * BATCH, from + (r + 1) * BATCH)` of each step's `devices.len() * BATCH`,
/// the gradients averaged across the ranks in rank order by `reducer`, then each replica's SGD
/// step. The losses reported are rank 0's; accuracy is rank 0's replica's (all replicas hold the
/// same bits).
fn train_dp<B: AutodiffBackend, R: Reducer<B::InnerBackend>>(
    job: &Job<'_>,
    devices: &[B::Device],
    reducer: &R,
    report: impl Fn(usize, f32),
) -> Run {
    let t0 = Instant::now();
    let mut replicas = dp::replicate(Classifier::<B>::new(job.init, &devices[0]), devices);
    let mut optims: Vec<_> = devices.iter().map(|_| SgdConfig::new().init()).collect();
    let loss_fns: Vec<_> = devices
        .iter()
        .map(|d| CrossEntropyLossConfig::new().init(d))
        .collect();
    let per_step = devices.len() * BATCH;
    let samples = job.samples(per_step);
    // Each card holds the training images once; each batch is a view of them.
    let images: Vec<Tensor<B, 2>> = devices
        .iter()
        .map(|d| {
            let images = job.train.images[..samples * PIXELS].to_vec();
            Tensor::from_data(
                TensorData::new(images, [samples, PIXELS]),
                (d, job.init.dtype),
            )
            .to_device(d)
        })
        .collect();
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let t0 = Instant::now();
    let mut first = Duration::ZERO;
    let mut losses = Vec::new();
    let mut steps = 0;
    for (step, from) in job.batches(per_step) {
        let (next, rank_losses) = dp::step(
            replicas,
            &mut optims,
            LR,
            reducer,
            ReduceOp::Mean,
            |m, r| {
                let at = from + r * BATCH;
                let x = images[r].clone().slice([at..at + BATCH, 0..PIXELS]);
                let y = labels::<B>(job.train, at, BATCH, &devices[r]);
                loss_fns[r].forward(m.forward(x).cast(FloatDType::F32), y)
            },
        );
        replicas = next;
        if step % 100 == 0 {
            let l = rank_losses[0].clone().into_scalar().elem::<f32>();
            report(step, l);
            losses.push((step, l));
        }
        if step == 0 {
            first = t0.elapsed();
        }
        steps = step + 1;
    }
    let train = t0.elapsed();
    let trained = replicas.swap_remove(0).valid();
    Run {
        calls,
        losses,
        accuracy: job.accuracy(&trained, &devices[0]),
        preload,
        train,
        first,
        warm: 1,
        steps,
    }
}

/// [`train_dp`] as [`TracedReplicas`] over `link`: step 0 captured on every card, the steps after
/// it replayed, each card given its batch as `batches` says.
fn train_dp_traced(
    job: &Job<'_>,
    devices: &[TtDevice],
    link: Link,
    batches: Batches,
    report: impl Fn(usize, f32),
) -> Result<Run, String> {
    type Ad = Autodiff<TtBackend>;
    let t0 = Instant::now();
    let replicas = dp::replicate(Classifier::<Ad>::new(job.init, &devices[0]), devices);
    let mut optims: Vec<_> = devices.iter().map(|_| SgdConfig::new().init()).collect();
    let per_step = devices.len() * BATCH;
    let feeds: Vec<Feed<Ad>> = devices
        .iter()
        .map(|d| Feed::new(batches, job.train, job.samples(per_step), d))
        .collect::<Result<_, _>>()?;
    let mut inputs: Vec<Vec<TtTensor>> = Vec::new();
    for (r, (feed, d)) in feeds.iter().zip(devices).enumerate() {
        let of_rank = feed.inputs(job.train, r * BATCH, d)?;
        of_rank.iter().for_each(TtTensor::ensure_resident);
        inputs.push(of_rank);
    }
    let loss_fns: Vec<_> = devices
        .iter()
        .map(|d| CrossEntropyLossConfig::new().init(d))
        .collect();
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let t0 = Instant::now();
    let loss = |m: &Classifier<Ad>, ins: &[TtTensor]| {
        // The last input is an int tensor on the rank's card: its labels, or its indices.
        let last = Tensor::<TtBackend, 1, Int>::from_primitive(ins[ins.len() - 1].clone());
        let r = devices.iter().position(|d| *d == last.device());
        let r = r.expect("a rank's inputs are on its device");
        let (x, y) = feeds[r].batch(ins);
        let logits = m.forward(x.cast(job.init.dtype));
        loss_fns[r].forward(logits.cast(FloatDType::F32), y)
    };
    let (traced, rank_losses) =
        TracedReplicas::capture(link, devices, replicas, &mut optims, LR, &inputs, loss)
            .map_err(|e| format!("capturing the data-parallel step: {e}"))?;
    let first = t0.elapsed();
    report(0, rank_losses[0]);
    let mut losses = vec![(0, rank_losses[0])];
    let mut steps = 1;
    let mut breakdown = DpBreakdown::default();
    for (step, from) in job.batches(per_step).skip(1) {
        let payloads = feeds.iter().enumerate();
        let payloads = payloads.map(|(r, feed)| feed.payloads(job.train, from + r * BATCH));
        let payloads = payloads.collect();
        let started = Instant::now();
        let t = traced
            .step(payloads)
            .map_err(|e| format!("replaying data-parallel step {step}: {e}"))?;
        breakdown.add(&t, started.elapsed());
        steps = step + 1;
        if step % 100 == 0 || Some(steps) == job.steps {
            report(step, t.losses[0]);
            losses.push((step, t.losses[0]));
        }
    }
    let train = t0.elapsed();
    println!("{breakdown}");

    let trained = traced.replicas()[0].clone().valid();
    Ok(Run {
        calls,
        losses,
        accuracy: job.accuracy(&trained, &devices[0]),
        preload,
        train,
        first,
        warm: 1,
        steps,
    })
}

/// The cards of a data-parallel run, attached.
pub(super) struct Cards {
    pub(super) devices: Vec<TtDevice>,
    /// A mesh pair's: they detach its cards.
    guards: Vec<AttachGuard>,
}

impl Cards {
    /// Each card on its own, or over Ethernet the two as a mesh pair (`burn_tt::mesh_pair`).
    pub(super) fn open(dp: &DataParallel) -> Result<Self, String> {
        use burn_tt::mesh_pair::{attach_kmd, PairConfig};
        let (cards, tile) = (&dp.cards, dp.tiles);
        let devices: Vec<TtDevice> = cards.iter().map(|&c| TtDevice::new(c)).collect();
        if let (Link::Ethernet, &[a, b]) = (dp.link, &devices[..]) {
            let guards = attach_kmd([a, b], tile, PairConfig::default())
                .map_err(|e| format!("could not open cards {cards:?} as a mesh pair: {e}"))?;
            return Ok(Self { devices, guards });
        }
        for (&card, &device) in cards.iter().zip(&devices) {
            let topology = Topology::Single { card, tile };
            burn_tt::init(device, TtConfig::default().topology(topology))
                .map_err(|e| format!("could not open card {card}: {e}"))?;
        }
        Ok(Self {
            devices,
            guards: Vec::new(),
        })
    }

    pub(super) fn close(self) {
        for d in self.devices {
            let _ = detach(d);
        }
        drop(self.guards);
    }
}

/// [`train_dp`] or [`train_dp_traced`] on the cards `dp` names, and with `--host` the same steps on
/// burn-flex (the oracle: same shards, same fold order).
pub(super) fn data_parallel(a: &Args, dp: &DataParallel, job: &Job<'_>) -> Result<(), String> {
    let cards = Cards::open(dp)?;
    let n = dp.cards.len();
    println!(
        "data-parallel over cards {:?}: a replica on each, {BATCH} images a card a step \
         ({} a step), gradients averaged in card order ({} all-reduce), {}:",
        dp.cards,
        n * BATCH,
        match dp.link {
            Link::Ethernet => "Ethernet",
            Link::Host => "host-staged",
        },
        match (a.training, dp.link) {
            (Training::Traced(_), Link::Ethernet) => "traced (one trace a card; step 0 captured)",
            (Training::Traced(_), Link::Host) => "traced (two traces a card; step 0 captured)",
            (Training::Eager, _) => "eager",
        }
    );
    let before = burn_tt::tensor_traffic();
    let report = |step: usize, loss: f32| println!("  step {step:>5}   loss {loss:.4}");
    type Card = Autodiff<TtBackend>;
    let run = match (a.training, dp.link) {
        (Training::Traced(batches), link) => {
            train_dp_traced(job, &cards.devices, link, batches, report)?
        }
        (Training::Eager, Link::Ethernet) => {
            train_dp::<Card, _>(job, &cards.devices, &EthReducer, report)
        }
        (Training::Eager, Link::Host) => {
            train_dp::<Card, _>(job, &cards.devices, &TtReducer, report)
        }
    };
    let moved = burn_tt::tensor_traffic() - before;
    cards.close();
    println!("\non the cards:");
    run.print_steps();
    println!(
        "  images a second, after the first step     {:.0}",
        (n * BATCH) as f64 / (run.steady_ms() / 1e3)
    );
    print_calls(&run.calls, run.train, run.steps.max(1), "step");
    run.print_loss("loss (rank 0)");
    run.print_accuracy();
    print_traffic(moved, "the datasets");
    if a.host {
        println!(
            "\non the host CPU (burn-flex), the same data-parallel steps, same initial weights:"
        );
        let host = train_dp::<Autodiff<Flex>, _>(job, &vec![FlexDevice; n], &Fold, |_, _| {});
        host.print_steps();
        host.print_accuracy();
        for ((s, c), (_, h)) in run.losses.iter().zip(&host.losses) {
            println!("  step {s:>5}   loss card {c:.6}   burn-flex {h:.6}");
        }
    }
    Ok(())
}
