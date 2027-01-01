//! Training on one card with a hardware trace.

use std::time::{Duration, Instant};

use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamConfig, GradientsParams, Optimizer, SgdConfig};
use burn::tensor::FloatDType;
use burn_tt::{StartedStep, StepKind, StepState, TracedTrainingStep, TtDevice, TtTensor};
use tt_mnist::trace::{primitive_float, Trained, TrainingBackend};

use crate::cli::{Batches, Update};
use crate::dataset::Feed;
use crate::model::Classifier;
use crate::train::{Job, Run};
use crate::BATCH;

/// Train MNIST with the whole step (forward pass, loss, backward pass, the optimizer's update of the weights in
/// GDDR) replayed from a trace: the first steps run op by op, one is captured, and from there on the host only
/// notes what the step computes with (`TracedTrainingStep`), while the card runs the step before.
pub(super) fn train_traced<B>(
    job: &Job<'_>,
    device: &TtDevice,
    batches: Batches,
    report: impl Fn(usize, f32),
) -> Result<Run, String>
where
    B: TrainingBackend,
{
    match job.update {
        Update::Sgd => train_by::<B, _>(job, device, batches, SgdConfig::new().init(), report),
        Update::Adam => train_by::<B, _>(job, device, batches, AdamConfig::new().init(), report),
    }
}

fn train_by<B, O>(
    job: &Job<'_>,
    device: &TtDevice,
    batches: Batches,
    optim: O,
    report: impl Fn(usize, f32),
) -> Result<Run, String>
where
    B: TrainingBackend,
    O: Optimizer<Classifier<B>, B>,
    Trained<B, Classifier<B>, O>: StepState,
{
    let t0 = Instant::now();
    let model = Classifier::<B>::new(job.init, device);
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let feed = Feed::<B>::new(batches, job.train, job.samples(BATCH), device)?;
    let inputs = feed.inputs(job.train, 0, device)?;
    let refs: Vec<&TtTensor> = inputs.iter().collect();
    let state = Trained::new(model, optim);
    let mut run = TracedTrainingStep::new(&refs, state, |s, inputs, step| {
        let (x, y) = feed.batch(inputs);
        let logits = s.model.forward(x.cast(job.init.dtype));
        let loss = loss_fn.forward(logits.cast(FloatDType::F32), y);
        let grads = GradientsParams::from_grads(loss.backward(), &s.model);
        s.model = s.optim.step(job.rate(step, BATCH), s.model.clone(), grads);
        primitive_float(loss)
    })
    .map_err(|e| format!("a traced training step: {e}"))?;

    let t0 = Instant::now();
    let mut first = Duration::ZERO;
    let mut warm = 0;
    let mut losses = Vec::new();
    let mut ended = |step: usize, started: StartedStep| {
        let done = started
            .wait()
            .map_err(|e| format!("training step {step}: {e}"))?;
        if step % 100 == 0 || Some(step + 1) == job.steps {
            report(step, done.loss);
            losses.push((step, done.loss));
        }
        if done.kind != StepKind::Replayed {
            first = t0.elapsed();
            warm = step + 1;
        }
        Ok::<_, String>(())
    };
    let mut before = None;
    let mut steps = 0;
    for (step, from) in job.batches(BATCH) {
        let started = run
            .start(feed.payloads(job.train, from))
            .map_err(|e| format!("training step {step}: {e}"))?;
        if let Some((step, started)) = before.replace((step, started)) {
            ended(step, started)?;
        }
        steps = step + 1;
    }
    if let Some((step, started)) = before {
        ended(step, started)?;
    }
    let train = t0.elapsed();
    Ok(Run {
        calls,
        losses,
        accuracy: job.accuracy(&run.state().model.valid(), device),
        preload,
        train,
        first,
        warm,
        steps,
    })
}
