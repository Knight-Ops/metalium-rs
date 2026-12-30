//! `--infer`: the forward pass alone, op by op or as a trace.

use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{FloatDType, Tensor, TensorData};
use burn_tt::{Trace, TtBackend, TtDevice, TtError, TtTensor};

use crate::cli::Inference;
use crate::dataset::Split;
use crate::model::{Classifier, Init};
use crate::PIXELS;

/// What an inference run measured.
pub(super) struct Infer {
    /// burn-tt's per-call timers once the test set is resident.
    pub(super) calls: Vec<(&'static str, u64, Duration)>,
    /// The test images to the device, once.
    pub(super) preload: Duration,
    /// The first batch alone: program caches and the session cold.
    pub(super) first: Duration,
    /// Every batch after the first.
    pub(super) rest: Duration,
    pub(super) batches: usize,
    pub(super) accuracy: f64,
    /// With `--trace`, every batch after the first: the input's write from
    /// the host, the replay, and the logits' read, summed -- PCIe's time and
    /// the card's, reported apart.
    pub(super) traced: Option<TraceParts>,
}

impl Inference {
    /// The first image of every batch of every pass over `n` images.
    fn batches(&self, n: usize) -> impl Iterator<Item = usize> {
        let batch = self.batch;
        (0..self.passes).flat_map(move |_| (0..n).step_by(batch))
    }
}

#[derive(Default)]
pub(super) struct TraceParts {
    write: Duration,
    replay: Duration,
    read: Duration,
}

/// The forward pass alone, no autodiff: the test set uploaded once, then
/// `how.passes` rounds over it in batches of `how.batch`, each batch's predictions
/// downloaded (`argmax` on the host, as a caller would read them). Untrained
/// weights unless the caller trains first; accuracy is printed only as a
/// check that the right pictures went through.
pub(super) fn infer<B: Backend>(
    test: &Split,
    init: &Init,
    how: &Inference,
    device: &B::Device,
) -> Infer {
    let batch = how.batch;
    let model = Classifier::<B>::new(init, device);
    let t0 = Instant::now();
    let n = test.n - test.n % batch;
    let images: Tensor<B, 2> = Tensor::from_data(
        TensorData::new(test.images[..n * PIXELS].to_vec(), [n, PIXELS]),
        (device, init.dtype),
    )
    .to_device(device);
    let mut tally = Tally::new(t0.elapsed());
    for from in how.batches(n) {
        let t = Instant::now();
        let x = images.clone().slice([from..from + batch, 0..PIXELS]);
        let pred: Vec<i64> = model
            .forward(x)
            .argmax(1)
            .reshape([batch])
            .into_data()
            .convert::<i64>()
            .to_vec()
            .expect("converted to I64");
        tally.count(t.elapsed(), &pred, &test.labels[from..from + batch]);
    }
    tally.finish(None)
}

/// [`infer`], each batch run by a trace (`burn_tt::Trace`): the forward
/// pass captured once on a batch-sized input, then each batch written into
/// that input and replayed -- the logits come back, and `argmax` runs on the
/// host. A batch is written from the host each time, as a server's inputs
/// would be, where `infer` slices a test set already on the card.
pub(super) fn infer_traced(
    test: &Split,
    init: &Init,
    how: &Inference,
    device: &TtDevice,
    fusion: bool,
) -> Result<Infer, String> {
    let batch = how.batch;
    let t0 = Instant::now();
    let first = TensorData::new(test.images[..batch * PIXELS].to_vec(), [batch, PIXELS]);
    let trace = if fusion {
        capture::<burn_tt::Tt>(init, first, device, |t| {
            burn_tt::resolve_float_tensor(&t.into_primitive().tensor())
        })
        .map_err(|e| format!("capturing the forward pass with fusion: {e}"))?
    } else {
        capture::<TtBackend>(init, first, device, |t| t.into_primitive().tensor())
            .map_err(|e| format!("capturing the forward pass: {e}"))?
    };
    let classes = trace.output_dims()[1];
    let mut tally = Tally::new(t0.elapsed());
    let mut parts = TraceParts::default();
    for from in how.batches(test.n - test.n % batch) {
        let t = Instant::now();
        let input = test.images[from * PIXELS..(from + batch) * PIXELS].to_vec();
        let run = trace
            .run_timed(input)
            .map_err(|e| format!("replaying the forward pass: {e}"))?;
        if tally.batches > 0 {
            parts.write += run.write;
            parts.replay += run.replay;
            parts.read += run.read;
        }
        let pred: Vec<i64> = run
            .output
            .chunks_exact(classes)
            .map(|row| {
                let best = (0..classes)
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)))
                    .expect("a row has classes");
                best as i64
            })
            .collect();
        tally.count(t.elapsed(), &pred, &test.labels[from..from + batch]);
    }
    Ok(tally.finish(Some(parts)))
}

/// The forward pass over a batch like `first` as a trace; `primitive` gives a tensor's own on the
/// card, computed.
fn capture<B: Backend<Device = TtDevice>>(
    init: &Init,
    first: TensorData,
    device: &TtDevice,
    primitive: impl Fn(Tensor<B, 2>) -> TtTensor,
) -> Result<Trace, TtError> {
    let model = Classifier::<B>::new(init, device);
    let x: Tensor<B, 2> = Tensor::from_data(first, device);
    let input = primitive(x.clone());
    // Run once before the capture, so that the weights are resident in GDDR.
    let _ = primitive(model.forward(x.clone().cast(init.dtype)));
    let (trace, _) = Trace::capture(&input, || {
        let logits = model.forward(x.clone().cast(init.dtype));
        primitive(logits.cast(FloatDType::F32))
    })?;
    Ok(trace)
}

/// What the batches of a run add up to.
struct Tally {
    calls: Vec<(&'static str, u64, Duration)>,
    preload: Duration,
    first: Duration,
    rest: Duration,
    batches: usize,
    images: usize,
    right: usize,
}

impl Tally {
    /// Of a run about to start, its inputs uploaded in `preload`.
    fn new(preload: Duration) -> Self {
        Self {
            calls: burn_tt::device_time(),
            preload,
            first: Duration::ZERO,
            rest: Duration::ZERO,
            batches: 0,
            images: 0,
            right: 0,
        }
    }

    /// A batch that took `spent`, its predictions and labels.
    fn count(&mut self, spent: Duration, pred: &[i64], labels: &[u8]) {
        if self.batches == 0 {
            self.first = spent;
        } else {
            self.rest += spent;
        }
        self.batches += 1;
        self.images += labels.len();
        let pairs = pred.iter().zip(labels);
        self.right += pairs.filter(|(p, &l)| **p == i64::from(l)).count();
    }

    fn finish(self, traced: Option<TraceParts>) -> Infer {
        Infer {
            calls: self.calls,
            preload: self.preload,
            first: self.first,
            rest: self.rest,
            batches: self.batches,
            accuracy: self.right as f64 / self.images.max(1) as f64,
            traced,
        }
    }
}

pub(super) fn print_infer(r: &Infer, batch: usize) {
    let steady = r.rest.as_secs_f64() / (r.batches.saturating_sub(1)).max(1) as f64;
    println!(
        "  test images uploaded once                  {:.2?}",
        r.preload
    );
    println!(
        "  first batch (cold)                         {:.2?}",
        r.first
    );
    println!(
        "  {} more batches of {batch}                   {:.2?}  ({:.3} ms/batch, {:.0} images/s)",
        r.batches.saturating_sub(1),
        r.rest,
        steady * 1e3,
        batch as f64 / steady
    );
    if let Some(p) = &r.traced {
        let per = |d: Duration| d.as_secs_f64() * 1e3 / (r.batches.saturating_sub(1)).max(1) as f64;
        let replay = per(p.replay);
        println!(
            "    input written from the host            {:.3} ms/batch  (PCIe)",
            per(p.write)
        );
        println!(
            "    replay, to its end                     {replay:.3} ms/batch  ({:.0} images/s on the card alone)",
            batch as f64 / (replay / 1e3)
        );
        println!(
            "    logits read back                       {:.3} ms/batch  (PCIe)",
            per(p.read)
        );
        println!(
            "    the rest (argmax, server round trip)   {:.3} ms/batch",
            steady * 1e3 - per(p.write) - replay - per(p.read)
        );
    }
    println!(
        "  accuracy (untrained weights: a check, not a result)  {:.2}%",
        r.accuracy * 100.0
    );
}
