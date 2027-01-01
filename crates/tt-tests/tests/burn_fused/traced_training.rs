//! A traced training step is the step it was captured from (`burn_tt::TracedTrainingStep`).
//!
//! A small regression net, ragged in every shape, trains on the simulator under optimizers that keep state and
//! formulas whose numbers change from step to step, with a learning rate that decays and a loss scale that
//! changes. Every loss, and after the last step every parameter, moment and count of steps, is the eager run's
//! bit for bit.
//!
//! What makes the comparison able to fail:
//!
//! * a trace whose numbers are built in (`a_step_with_its_numbers_built_in_goes_another_way`) is not the eager run;
//! * steps that are not the captured one are refused, each for its own reason, and leave the state as it was.
//!
//! The cases are generic over the backend: `step487_traced_training` runs them on `Autodiff<TtBackend>`, and
//! `step490_traced_fused_training` on `Autodiff<Tt>`.

use burn::module::{AutodiffModule, Module, ModuleMapper, Param, ParamId};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PRelu, PReluConfig};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::momentum::MomentumConfig;
use burn::optim::{
    AdamConfig, AdamWConfig, GradientsParams, Optimizer, RmsPropConfig, Sgd, SgdConfig,
};
use burn::record::{BinBytesRecorder, FullPrecisionSettings, Record, Recorder};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{ElementConversion, FloatDType, Tensor, TensorData};
use burn_tt::{
    InputPayload, StepKind, StepState, TracedTrainingStep, TtBackend, TtDevice, TtError, TtTensor,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use tt_mnist::trace::{primitive_float, tensor_float as float, Trained, TrainingBackend};
use tt_tests::burn_device::{with_device, Config};

const BATCH: usize = 6;
const IN: usize = 10;
const HIDDEN: usize = 40;

#[derive(Module, Debug)]
pub(crate) struct Net<B: burn::tensor::backend::Backend> {
    a: Linear<B>,
    bend: PRelu<B>,
    b: Linear<B>,
    /// Statistics that the forward pass moves, beside the optimizer.
    norm: Option<BatchNorm<B>>,
}

pub(crate) fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    (0..n).map(|_| next()).collect()
}

fn param<B: TrainingBackend, const D: usize>(
    id: u64,
    dims: [usize; D],
    d: &TtDevice,
) -> Param<Tensor<B, D>> {
    let data = TensorData::new(values(id, dims.iter().product()), dims);
    Param::initialized(ParamId::from(id), Tensor::from_data(data, d).require_grad())
}

/// The same weights each time, under the same ids.
pub(crate) fn net<B: TrainingBackend>(d: &TtDevice) -> Net<B> {
    let mut a = LinearConfig::new(IN, HIDDEN).init(d);
    (a.weight, a.bias) = (param(1, [IN, HIDDEN], d), Some(param(2, [HIDDEN], d)));
    let mut b = LinearConfig::new(HIDDEN, 1).init(d);
    (b.weight, b.bias) = (param(3, [HIDDEN, 1], d), Some(param(4, [1], d)));
    let mut bend = PReluConfig::new().init(d);
    bend.alpha = param(5, [1], d);
    let norm = None;
    Net { a, bend, b, norm }
}

/// Step `step`'s batch.
fn batch(step: usize) -> [Vec<f32>; 2] {
    let x = values(100 + step as u64, BATCH * IN);
    let y = x.chunks(IN).map(|r| r.iter().sum::<f32>() - r[0]).collect();
    [x, y]
}

pub(crate) fn payloads(step: usize) -> Vec<InputPayload> {
    batch(step).map(InputPayload::F32).to_vec()
}

pub(crate) fn inputs(step: usize, d: &TtDevice) -> [TtTensor; 2] {
    let [x, y] = batch(step);
    let t = |v, dims: [usize; 2]| {
        let t = Tensor::<TtBackend, 2>::from_data(TensorData::new(v, dims), d);
        t.into_primitive().tensor()
    };
    [t(x, [BATCH, IN]), t(y, [BATCH, 1])]
}

/// What a step computes with that is not in its tensors.
#[derive(Clone, Copy)]
pub(crate) struct Schedule {
    rate: fn(usize) -> f64,
    scale: fn(usize) -> f32,
}

/// A rate that decays and a loss scale that moves, both every step.
pub(crate) const MOVING: Schedule = Schedule {
    rate: |step| 0.02 * 0.8f64.powi(step as i32),
    scale: |step| [1.0, 4.0, 2.0][step % 3],
};

pub(crate) fn learn<B: TrainingBackend, O: Optimizer<Net<B>, B>>(
    s: &mut Trained<B, Net<B>, O>,
    inputs: &[TtTensor],
    (rate, scale): (f64, f32),
) -> TtTensor {
    let (x, y) = (float::<B, 2>(&inputs[0]), float::<B, 2>(&inputs[1]));
    let net = &s.model;
    let hidden = net.a.forward(x.cast(net.a.weight.dtype()));
    let hidden = match &net.norm {
        Some(norm) => norm.forward(hidden),
        None => hidden,
    };
    let out = net.b.forward(net.bend.forward(hidden));
    let loss = (out.cast(FloatDType::F32) - y)
        .powi_scalar(2)
        .mean()
        .mul_scalar(scale);
    let grads = GradientsParams::from_grads(loss.backward(), &s.model);
    s.model = s.optim.step(rate, s.model.clone(), grads);
    primitive_float(loss)
}

pub(crate) fn bits(t: &TtTensor) -> Vec<u32> {
    let v = t.download_device().to_vec::<f32>().unwrap();
    v.into_iter().map(f32::to_bits).collect()
}

/// A checkpoint: the model's record and the optimizer's for each parameter, as they are written to a file.
pub(crate) type Checkpoint = (Vec<u8>, BTreeMap<ParamId, Vec<u8>>);

fn written<B: TrainingBackend>(record: impl Record<B>) -> Vec<u8> {
    BinBytesRecorder::<FullPrecisionSettings>::default()
        .record(record, ())
        .unwrap()
}

fn read<B: TrainingBackend, R: Record<B>>(bytes: &[u8], d: &TtDevice) -> R {
    BinBytesRecorder::<FullPrecisionSettings>::default()
        .load(bytes.to_vec(), d)
        .unwrap()
}

pub(crate) fn checkpoint<B, O, R>(s: &Trained<B, Net<B>, O>) -> Checkpoint
where
    B: TrainingBackend,
    O: Optimizer<Net<B>, B>,
    O::Record: IntoIterator<Item = (ParamId, R)>,
    R: Record<B>,
{
    let kept = s.optim.to_record().into_iter();
    let kept = kept.map(|(id, r)| (id, written(r))).collect();
    (written(s.model.clone().into_record()), kept)
}

pub(crate) const STEPS: usize = 10;

pub(crate) fn at(schedule: Schedule, step: usize) -> (f64, f32) {
    ((schedule.rate)(step), (schedule.scale)(step))
}

/// Steps `steps` taken op by op: each one's loss.
pub(crate) fn eagerly<B: TrainingBackend, O: Optimizer<Net<B>, B>>(
    s: &mut Trained<B, Net<B>, O>,
    steps: std::ops::Range<usize>,
    schedule: Schedule,
    d: &TtDevice,
) -> Vec<u32> {
    steps
        .flat_map(|step| bits(&learn(s, &inputs(step, d), at(schedule, step))))
        .collect()
}

/// A step's closure, as [`TracedTrainingStep`] takes it.
pub(crate) trait Step<S>: FnMut(&mut S, &[TtTensor], usize) -> TtTensor {}
impl<S, F: FnMut(&mut S, &[TtTensor], usize) -> TtTensor> Step<S> for F {}

pub(crate) fn traced<S: StepState, F: Step<S>>(
    d: &TtDevice,
    state: S,
    step: F,
) -> TracedTrainingStep<S, F> {
    let [x, y] = inputs(0, d);
    TracedTrainingStep::new(&[&x, &y], state, step).unwrap()
}

/// Steps `steps` of a traced run: each one's loss, and how many were replayed.
pub(crate) fn replayed<S: StepState>(
    run: &mut TracedTrainingStep<S, impl Step<S>>,
    steps: std::ops::Range<usize>,
) -> (Vec<u32>, usize) {
    let mut replays = 0;
    let losses = steps.map(|step| {
        let got = run
            .step(payloads(step))
            .unwrap_or_else(|e| panic!("step {step}: {e}"));
        replays += usize::from(got.kind == StepKind::Replayed);
        got.loss.to_bits()
    });
    (losses.collect(), replays)
}

/// `optim` trained eagerly and traced: each step's loss and the last checkpoint compared.
fn traced_as_eager<B, O, R>(d: &TtDevice, name: &str, optim: impl Fn() -> O)
where
    B: TrainingBackend,
    O: Optimizer<Net<B>, B>,
    O::Record: IntoIterator<Item = (ParamId, R)>,
    R: Record<B>,
    Trained<B, Net<B>, O>: StepState,
{
    traced_model_as_eager(d, name, || net(d), optim);
}

fn traced_model_as_eager<B, O, R>(
    d: &TtDevice,
    name: &str,
    net: impl Fn() -> Net<B>,
    optim: impl Fn() -> O,
) where
    B: TrainingBackend,
    O: Optimizer<Net<B>, B>,
    O::Record: IntoIterator<Item = (ParamId, R)>,
    R: Record<B>,
    Trained<B, Net<B>, O>: StepState,
{
    let mut eager = Trained::new(net(), optim());
    let want = eagerly(&mut eager, 0..STEPS, MOVING, d);
    let start = Trained::new(net(), optim());
    let fresh = checkpoint(&start);
    let mut run = traced(d, start, |s: &mut _, i: &[TtTensor], step| {
        learn(s, i, at(MOVING, step))
    });
    let (losses, replays) = replayed(&mut run, 0..STEPS);
    assert_eq!(losses, want, "{name}");
    assert!(replays >= 6, "{name}: {replays} of {STEPS} steps replayed");
    let ended = checkpoint(run.state());
    assert!(ended == checkpoint(&eager), "{name}: the state");
    assert!(ended != fresh, "{name}: a state that never changed");
}

pub(crate) fn a_traced_optimizer_is_the_eager_one<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        let momentum = MomentumConfig::new().with_momentum(0.9).with_dampening(0.1);
        traced_as_eager::<B, _, _>(&d, "SGD with momentum", || {
            SgdConfig::new()
                .with_momentum(Some(momentum.clone()))
                .init()
        });
        traced_as_eager::<B, _, _>(&d, "Adam", || AdamConfig::new().init());
        traced_as_eager::<B, _, _>(&d, "AMSGrad", || {
            AdamConfig::new().with_amsgrad(true).init()
        });
        traced_as_eager::<B, _, _>(&d, "AdamW", || AdamWConfig::new().init());
        traced_as_eager::<B, _, _>(&d, "RMSprop", || RmsPropConfig::new().init());
    });
}

/// Every parameter stored in BF16.
struct Half;

impl<B: TrainingBackend> ModuleMapper<B> for Half {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| Tensor::from_inner(t.inner().cast(FloatDType::BF16)).require_grad())
    }
}

/// What else a model may have: statistics of its own, which its forward pass moves, and a layer that is not trained.
pub(crate) fn a_traced_model_is_the_eager_one<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        let adam = || AdamConfig::new().init();
        let mut norm = BatchNormConfig::new(HIDDEN).init::<B>(&d);
        norm.gamma = param(6, [HIDDEN], &d);
        norm.beta = param(7, [HIDDEN], &d);
        let bytes = written(norm.into_record());
        let normed = || {
            // Made anew each time: clones share their statistics.
            let norm = BatchNormConfig::new(HIDDEN).init::<B>(&d);
            Net {
                norm: Some(norm.load_record(read(&bytes, &d))),
                ..net(&d)
            }
        };
        traced_model_as_eager::<B, _, _>(&d, "with batch norm", normed, adam);
        let frozen = || {
            let mut net = net(&d);
            net.a = net.a.no_grad();
            net
        };
        traced_model_as_eager::<B, _, _>(&d, "with a frozen layer", frozen, adam);
    });
}

/// Parameters and moments stored in BF16, their numbers read and the results rounded once.
pub(crate) fn a_traced_model_in_bf16_is_the_eager_one<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        let half = || net(&d).map(&mut Half);
        traced_model_as_eager::<B, _, _>(&d, "in BF16", half, || AdamConfig::new().init());
    });
}

/// The control of the gate above: with a schedule that stands still, every number is built into the capture, and
/// its replays are not the steps of a schedule that moves.
pub(crate) fn a_step_with_its_numbers_built_in_goes_another_way<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        const STILL: Schedule = Schedule {
            rate: |_| 0.02,
            scale: |_| 1.0,
        };
        let sgd = || Trained::new(net::<B>(&d), SgdConfig::new().init());
        let moving = eagerly(&mut sgd(), 0..STEPS, MOVING, &d);
        let still = eagerly(&mut sgd(), 0..STEPS, STILL, &d);
        let mut run = traced(&d, sgd(), |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(STILL, step))
        });
        let (losses, replays) = replayed(&mut run, 0..STEPS);
        assert!(replays >= 6);
        assert_eq!(losses, still);
        // The first loss is before the first update.
        let alike = losses.iter().zip(&moving).filter(|(a, b)| a == b);
        assert_eq!(alike.count(), 1);
    });
}

/// A number that stood still while the step was noted is built in. When it moves the step is refused, with the
/// state as it was, and a new capture has a slot for it, which takes the number that it moves to after that.
pub(crate) fn a_built_in_number_that_moves_is_refused<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        const LATE: Schedule = Schedule {
            rate: |step| match step {
                0..6 => 0.02,
                6..10 => 0.005,
                _ => 0.001,
            },
            scale: |step| 1.0 + step as f32,
        };
        let adam = || Trained::new(net::<B>(&d), AdamConfig::new().init());
        let mut eager = adam();
        let want = eagerly(&mut eager, 0..14, LATE, &d);
        let mut run = traced(&d, adam(), |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(LATE, step))
        });
        let (mut losses, replays) = replayed(&mut run, 0..6);
        assert!(replays > 0);
        let before = checkpoint(run.state());
        for _ in 0..2 {
            let refused = run.step(payloads(6)).unwrap_err();
            assert!(
                matches!(&refused, TtError::StepChanged { how } if how.contains("built into the capture")),
                "{refused}"
            );
            assert!(
                checkpoint(run.state()) == before,
                "a refused step has not run"
            );
        }
        run.capture_again();
        let (rest, replays) = replayed(&mut run, 6..14);
        assert!(replays > 0);
        losses.extend(rest);
        assert_eq!(losses, want);
        assert!(checkpoint(run.state()) == checkpoint(&eager));
    });
}

/// A run stopped at a checkpoint and taken up by a fresh process's state ends where one that was never stopped
/// does. The checkpoint is read between two replays, and so is the model's output.
pub(crate) fn a_checkpoint_of_a_traced_run_continues_it<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        const STOP: usize = 6;
        let adam = || Trained::new(net::<B>(&d), AdamWConfig::new().init());
        let step = |s: &mut _, i: &[TtTensor], step| learn(s, i, at(MOVING, step));
        let mut eager = adam();
        let want = eagerly(&mut eager, 0..STEPS, MOVING, &d);
        let want_state = checkpoint(&eager);

        let mut whole = traced(&d, adam(), step);
        let (mut losses, replays) = replayed(&mut whole, 0..STOP);
        assert!(replays > 0);
        let model = written(whole.state().model.clone().into_record());
        let optim = written(whole.state().optim.to_record());
        let seen = |s: &Trained<B, Net<B>, _>| {
            let x = float::<B, 2>(&inputs(50, &d)[0]).inner();
            let m = s.model.valid();
            m.b.forward(m.bend.forward(m.a.forward(x))).into_data()
        };
        let output = seen(whole.state());

        let load = |with_optimizer: bool| {
            let mut s = adam();
            s.model = s.model.load_record(read(&model, &d));
            if with_optimizer {
                s.optim = s.optim.load_record(read(&optim, &d));
            }
            s
        };
        assert_eq!(seen(&load(true)), output);
        losses.extend(replayed(&mut whole, STOP..STEPS).0);
        assert_eq!(losses, want);
        assert!(checkpoint(whole.state()) == want_state);

        // Its steps are counted by the state, not by the run: the schedule is the caller's.
        let late = |s: &mut _, i: &[TtTensor], step| learn(s, i, at(MOVING, STOP + step));
        for with_optimizer in [true, false] {
            let mut run = traced(&d, load(with_optimizer), late);
            let ended: Vec<_> = (STOP..STEPS)
                .map(|step| run.step(payloads(step)).unwrap().loss.to_bits())
                .collect();
            let same = ended == want[STOP..] && checkpoint(run.state()) == want_state;
            assert_eq!(same, with_optimizer, "with the optimizer's record");
        }
    });
}

/// A replay that is still running while the host notes the next step.
pub(crate) fn steps_started_before_the_last_one_ended_are_the_same<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        let adam = || Trained::new(net::<B>(&d), AdamConfig::new().init());
        let mut eager = adam();
        let want = eagerly(&mut eager, 0..STEPS, MOVING, &d);
        let mut run = traced(&d, adam(), |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(MOVING, step))
        });
        let started: Vec<_> = (0..STEPS)
            .map(|step| run.start(payloads(step)).unwrap())
            .collect();
        let losses: Vec<_> = started
            .into_iter()
            .map(|s| s.wait().unwrap().loss.to_bits())
            .collect();
        assert_eq!(losses, want);
        assert!(checkpoint(run.state()) == checkpoint(&eager));
    });
}

/// The state's tensors are the card's own. One kept past the next step is refused where it is read, not newer than
/// it was; and a view of one is refused before that step.
pub(crate) fn a_tensor_kept_from_the_state_is_never_silently_newer<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        let start = Trained::new(net::<B>(&d), SgdConfig::new().init());
        let mut run = traced(&d, start, |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(MOVING, step))
        });
        replayed(&mut run, 0..5);
        let kept = run.state().model.a.weight.val().inner();
        let read = run.state().model.b.weight.val().inner();
        let at_five = read.to_data();
        let view = run
            .state()
            .model
            .a
            .weight
            .val()
            .inner()
            .slice([0..5, 0..HIDDEN]);
        primitive_float(Tensor::<B, 2>::from_inner(view.clone())).ensure_resident();
        let refused = run.step(payloads(5)).unwrap_err().to_string();
        assert!(refused.contains("a view of tensor"), "{refused}");
        drop(view);
        replayed(&mut run, 5..6);
        // Read before: its data is the host's.
        assert_eq!(read.to_data(), at_five);
        let stale = kept.try_into_data().unwrap_err().to_string();
        assert!(stale.contains("traced training step"), "{stale}");
        // Nothing of that reaches the run.
        replayed(&mut run, 6..8);
        let _ = checkpoint(run.state());
    });
}

/// A net trained by plain SGD, its type said.
type SgdState<B> =
    Trained<B, Net<B>, OptimizerAdaptor<Sgd<<B as AutodiffBackend>::InnerBackend>, Net<B>, B>>;

/// What a step may not do in a trace is refused by name, and one that is another each time never gets a capture.
pub(crate) fn a_step_that_cannot_be_replayed_is_refused<B: TrainingBackend>() {
    with_device(Config::default(), |d| {
        let refused = |why: &str, odd: &dyn Fn(Tensor<B, 2>, usize) -> Tensor<B, 2>| {
            let start: SgdState<B> = Trained::new(net::<B>(&d), SgdConfig::new().init());
            let mut run = traced(&d, start, |s: &mut SgdState<B>, i: &[TtTensor], step| {
                let x = odd(float::<B, 2>(&i[0]), step);
                learn(s, &[primitive_float(x), i[1].clone()], at(MOVING, step))
            });
            let failed = (0..STEPS).find_map(|step| run.step(payloads(step)).err());
            let failed = failed.map_or_else(|| "no error".into(), |e| e.to_string());
            assert!(
                failed.contains(why),
                "{failed}\n  where this was expected: {why}"
            );
        };
        refused("no error", &|x, _| x.clone() + x.ones_like());
        refused("on the host, which a replay does not", &|x, _| {
            let mean: f32 = x.clone().mean().into_scalar().elem();
            x.sub_scalar(mean)
        });
        refused("random numbers", &|x, _| {
            let noise = x.random_like(burn::tensor::Distribution::Default);
            x + noise
        });
        refused("other values on the host", &|x, step| {
            let more = values(step as u64, BATCH * IN);
            let more = Tensor::from_data(TensorData::new(more, [BATCH, IN]), &x.device());
            x + more
        });
        refused("other values on the host", &|x, step| {
            let late = vec![step.max(5) as f32; BATCH * IN];
            let late = Tensor::from_data(TensorData::new(late, [BATCH, IN]), &x.device());
            x + late
        });
        refused(
            "not the one that was captured: op 0",
            &|x, step| match step {
                0..5 => x.abs(),
                _ => x.exp(),
            },
        );
        refused("another each time", &|x, step| {
            (0..step).fold(x, |x, _| x.abs())
        });
        // A tensor from one step to the next that is not in the state. Last: the device keeps the failure.
        let carried = RefCell::new(None);
        refused("kept outside its state", &|x, _| {
            let last = carried.replace(Some(x.clone().square()));
            x + last.unwrap_or_else(|| Tensor::zeros([BATCH, IN], &d))
        });
    });
}
