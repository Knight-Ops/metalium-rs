//! Training on one device, op by op, and what a run of any kind measures.

use std::time::{Duration, Instant};

use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamConfig, GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{ElementConversion, FloatDType, Tensor, TensorData};

use crate::cli::Update;
use crate::dataset::{labels, Split};
use crate::model::{Classifier, Init};
use crate::{ADAM_LR, BATCH, LR, PIXELS};

pub(super) struct Run {
    /// burn-tt's per-call timers once the dataset is resident.
    pub(super) calls: Vec<(&'static str, u64, Duration)>,
    pub(super) losses: Vec<(usize, f32)>,
    pub(super) accuracy: f64,
    pub(super) preload: Duration,
    pub(super) train: Duration,
    /// Of `train`, the first `warm` steps: programs built, and a traced run's steps up to its capture (its
    /// products' blocks measured on the card), which the steps after them do not pay.
    pub(super) first: Duration,
    pub(super) warm: usize,
    pub(super) steps: usize,
}

impl Run {
    /// Milliseconds a step after the first ones, or over every step if there were no others.
    pub(super) fn steady_ms(&self) -> f64 {
        match self.steps.saturating_sub(self.warm) {
            0 => self.train.as_secs_f64() * 1e3 / self.steps.max(1) as f64,
            n => (self.train - self.first).as_secs_f64() * 1e3 / n as f64,
        }
    }

    /// `  N training steps   total  (a ms/step; first f, then b ms/step)`: the total over every
    /// step first, which `bench_training` and older scripts read, then the first step apart.
    pub(super) fn print_steps(&self) {
        println!(
            "  {} training steps                        {:.2?}  ({:.1} ms/step; first {:.2?}, then {:.2} ms/step)",
            self.steps,
            self.train,
            self.train.as_secs_f64() * 1e3 / self.steps.max(1) as f64,
            self.first,
            self.steady_ms()
        );
    }

    /// The first and the last loss reported; `whose` as `loss (rank 0)`.
    pub(super) fn print_loss(&self, whose: &str) {
        println!(
            "  {whose:<41} {:.4} -> {:.4}",
            self.losses.first().map_or(f32::NAN, |l| l.1),
            self.losses.last().map_or(f32::NAN, |l| l.1)
        );
    }

    pub(super) fn print_accuracy(&self) {
        println!(
            "  test accuracy                             {:.2}%",
            self.accuracy * 100.0
        );
    }
}

/// What to train on, from which weights, and for how long.
pub(super) struct Job<'a> {
    pub(super) train: &'a Split,
    pub(super) test: &'a Split,
    pub(super) init: &'a Init,
    pub(super) epochs: usize,
    /// Stop after so many steps.
    pub(super) steps: Option<usize>,
    pub(super) update: Update,
}

impl Job<'_> {
    /// Training images an epoch takes, in whole steps of `per_step`.
    pub(super) fn samples(&self, per_step: usize) -> usize {
        self.train.n - self.train.n % per_step
    }

    /// Every step in turn, and the first of its `per_step` training images.
    pub(super) fn batches(&self, per_step: usize) -> impl Iterator<Item = (usize, usize)> {
        let samples = self.samples(per_step);
        let every = (0..self.epochs).flat_map(move |_| (0..samples).step_by(per_step));
        every.take(self.steps.unwrap_or(usize::MAX)).enumerate()
    }

    /// The learning rate of `step`, of a run of `per_step` images a step.
    pub(super) fn rate(&self, step: usize, per_step: usize) -> f64 {
        match self.update {
            Update::Sgd => LR,
            Update::Adam => {
                let whole = self.epochs * (self.samples(per_step) / per_step);
                let steps = self.steps.map_or(whole, |s| s.min(whole)).max(1);
                ADAM_LR * (steps - step.min(steps)) as f64 / steps as f64
            }
        }
    }

    /// The share of the test images `model` names rightly.
    pub(super) fn accuracy<B: Backend>(&self, model: &Classifier<B>, device: &B::Device) -> f64 {
        let (test, dtype) = (self.test, self.init.dtype);
        let mut right = 0usize;
        for from in (0..test.n).step_by(self.init.eval_batch()) {
            let m = self.init.eval_batch().min(test.n - from);
            let images = test.images[from * PIXELS..(from + m) * PIXELS].to_vec();
            let x =
                Tensor::<B, 2>::from_data(TensorData::new(images, [m, PIXELS]), (device, dtype));
            // Predictions are an explicit application result readback. Accuracy
            // bookkeeping compares them with the dataset's labels on the host.
            let pred = model
                .forward(x)
                .argmax(1)
                .reshape([m])
                .into_data()
                .convert::<i32>()
                .to_vec::<i32>()
                .expect("converted to I32");
            right += pred
                .iter()
                .zip(&test.labels[from..from + m])
                .filter(|(p, l)| **p == i32::from(**l))
                .count();
        }
        right as f64 / test.n as f64
    }
}

/// Training op by op.
pub(super) fn train<B: AutodiffBackend>(
    job: &Job<'_>,
    device: &B::Device,
    report: impl Fn(usize, f32),
) -> Run {
    match job.update {
        Update::Sgd => train_by::<B, _>(job, device, SgdConfig::new().init(), report),
        Update::Adam => train_by::<B, _>(job, device, AdamConfig::new().init(), report),
    }
}

fn train_by<B: AutodiffBackend, O: Optimizer<Classifier<B>, B>>(
    job: &Job<'_>,
    device: &B::Device,
    mut optim: O,
    report: impl Fn(usize, f32),
) -> Run {
    let t0 = Instant::now();
    let mut model = Classifier::<B>::new(job.init, device);
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let samples = job.samples(BATCH);
    // Uploaded once; each batch is a view of it (on the card: no copy).
    let images = job.train.images[..samples * PIXELS].to_vec();
    let images: Tensor<B, 2> = Tensor::from_data(
        TensorData::new(images, [samples, PIXELS]),
        (device, job.init.dtype),
    )
    .to_device(device);
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let t0 = Instant::now();
    let mut first = Duration::ZERO;
    let mut losses = Vec::new();
    let mut steps = 0;
    for (step, from) in job.batches(BATCH) {
        let x = images.clone().slice([from..from + BATCH, 0..PIXELS]);
        let y = labels::<B>(job.train, from, BATCH, device);
        // Keep cross-entropy in F32; cast gradients return to BF16 parameters.
        let loss = loss_fn.forward(model.forward(x).cast(FloatDType::F32), y);
        if step % 100 == 0 {
            let l = loss.clone().into_scalar().elem::<f32>();
            report(step, l);
            losses.push((step, l));
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(job.rate(step, BATCH), model, grads);
        if step == 0 {
            first = t0.elapsed();
        }
        steps = step + 1;
    }
    let train = t0.elapsed();
    Run {
        calls,
        losses,
        accuracy: job.accuracy(&model.valid(), device),
        preload,
        train,
        first,
        warm: 1,
        steps,
    }
}
