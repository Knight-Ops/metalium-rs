//! Training on one card with a hardware trace.

use std::time::Instant;

use burn::backend::Autodiff;
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::FloatDType;
use burn_tt::{TracedTrainingStep, TtBackend, TtDevice, TtTensor};
use tt_mnist::trace::{collect_parameter_updates, ensure_resident, primitive_float};

use crate::cli::Batches;
use crate::dataset::Feed;
use crate::model::Classifier;
use crate::train::{Job, Run};
use crate::{BATCH, LR};

/// Train MNIST using hardware-traced execution (`TracedTrainingStep`).
///
/// The forward pass, cross-entropy loss, backward pass, optimizer parameter updates,
/// and in-place GDDR weight buffer updates are captured into a single hardware command stream.
/// Subsequent steps replay the stream in hardware without host op construction.
pub(super) fn train_traced(
    job: &Job,
    device: &TtDevice,
    batches: Batches,
    report: impl Fn(usize, f32),
) -> Result<Run, String> {
    let t0 = Instant::now();
    let model = Classifier::<Autodiff<TtBackend>>::new(job.init, device);
    let mut optim = SgdConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    // Before the capture, which may upload nothing.
    ensure_resident(&model);
    let feed = Feed::new(batches, job.train, job.samples(BATCH), device)?;
    let inputs = feed.inputs(job.train, 0, device)?;

    // Step 0 is the capture.
    let t0 = Instant::now();
    let refs: Vec<&TtTensor> = inputs.iter().collect();
    let (traced, loss) = TracedTrainingStep::capture(&refs, || {
        let (x, y) = feed.batch(&inputs);
        let logits = model.forward(x.cast(job.init.dtype));
        let loss = loss_fn.forward(logits.cast(FloatDType::F32), y);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let new_model = optim.step(LR, model.clone(), grads);
        let updates = collect_parameter_updates(&model, &new_model);
        (primitive_float(loss), updates)
    })
    .map_err(|e| format!("capturing training step: {e}"))?;
    let first = t0.elapsed();
    report(0, loss);
    let mut losses = vec![(0, loss)];
    let mut steps = 1;

    for (step, from) in job.batches(BATCH).skip(1) {
        let timing = traced
            .step(feed.payloads(job.train, from))
            .map_err(|e| format!("replaying training step {step}: {e}"))?;
        steps = step + 1;
        if step % 100 == 0 || Some(steps) == job.steps {
            report(step, timing.loss);
            losses.push((step, timing.loss));
        }
    }
    let train = t0.elapsed();
    Ok(Run {
        calls,
        losses,
        // The replays wrote the trained weights into `model`'s own buffers.
        accuracy: job.accuracy(&model.valid(), device),
        preload,
        train,
        first,
        steps,
    })
}
