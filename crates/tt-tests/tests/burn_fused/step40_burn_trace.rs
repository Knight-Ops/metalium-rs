//! Phase 10 gate (X4d, Burn): `burn_tt::Trace` over a Burn forward pass.
//!
//! A two-layer MLP's forward pass -- `relu(x @ w1 + b1) @ w2 + b2`, as Burn's
//! `Linear` composes it -- captured on its input, then run on new inputs:
//! each run's output is the same Burn ops run fresh on that input, bit for
//! bit. And a capture whose closure downloads to the host is refused without
//! leaving the device capturing: the next capture works.

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::{Trace, TtBackend};
use tt_tests::burn_device::{with_device, Config};
use tt_tests::data::floats_in;

fn values(seed: u64, n: usize) -> Vec<f32> {
    floats_in(seed, n, -0.5..0.5)
}

type T2 = Tensor<TtBackend, 2>;

fn primitive<const D: usize>(t: Tensor<TtBackend, D>) -> burn_tt::TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(p) => p,
        TensorPrimitive::QFloat(_) => unreachable!("a float tensor"),
    }
}

const M: usize = 32;

#[test]
fn a_traced_forward_pass_is_the_fresh_one() {
    with_device(Config::default(), |device| {
        let t = |seed, r, c| -> T2 {
            Tensor::from_data(TensorData::new(values(seed, r * c), [r, c]), &device)
        };
        let (w1, b1, w2, b2) = (t(2, 784, 128), t(3, 1, 128), t(4, 128, 10), t(5, 1, 10));
        let forward = |x: T2| -> T2 {
            burn::tensor::activation::relu(x.matmul(w1.clone()) + b1.clone()).matmul(w2.clone())
                + b2.clone()
        };

        let x = t(1, M, 784);
        let xp = primitive(x.clone());
        let fresh = forward(x.clone()).into_data().to_vec::<f32>().unwrap();
        let (trace, first) = Trace::capture(&xp, || primitive(forward(x.clone()))).unwrap();
        assert_eq!(trace.output_dims(), [M, 10]);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&first), bits(&fresh), "the capture's own run");

        for round in 0..3u64 {
            let input = values(10 + round, M * 784);
            let got = trace.run(input.clone()).unwrap();
            let want = forward(Tensor::from_data(TensorData::new(input, [M, 784]), &device))
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "run {round}");
        }
    });
}

#[test]
fn a_capture_that_downloads_to_the_host_is_refused_and_ends() {
    with_device(Config::default(), |device| {
        let x: T2 = Tensor::from_data(TensorData::new(values(1, 32 * 32), [32, 32]), &device);
        let xp = primitive(x.clone());
        // Use an explicit download: cumsum now has a traceable native path.
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Trace::capture(&xp, || {
                let _ = x.clone().into_data();
                primitive(x.clone())
            })
        }));
        assert!(
            refused.is_err() || refused.as_ref().is_ok_and(Result::is_err),
            "a host download was captured"
        );
        // Not left capturing: an ordinary capture works.
        let relu = || primitive(burn::tensor::activation::relu(x.clone()));
        let (trace, first) = Trace::capture(&xp, relu).unwrap();
        let again = trace.run(values(1, 32 * 32)).unwrap();
        assert_eq!(first, again);
    });
}

#[test]
fn generalized_inference_trace_multi_input_multi_output() {
    use burn_tt::{InputPayload, TracedInference};
    with_device(Config::default(), |device| {
        let t = |seed: u64, r: usize, c: usize| -> T2 {
            Tensor::from_data(TensorData::new(values(seed, r * c), [r, c]), &device)
        };
        let x1 = t(100, 32, 64);
        let x2 = t(200, 32, 64);
        let (p1, p2) = (primitive(x1.clone()), primitive(x2.clone()));

        let (trace, first) = TracedInference::capture(&[&p1, &p2], || {
            vec![
                primitive(x1.clone() + x2.clone()),
                primitive(x1.clone() - x2.clone()),
            ]
        })
        .unwrap();

        assert_eq!(first.len(), 2);
        assert_eq!(trace.output_shapes(), vec![[32, 64], [32, 64]]);

        // Replay with new inputs
        let new_x1 = values(300, 32 * 64);
        let new_x2 = values(400, 32 * 64);
        let out = trace
            .run(vec![
                InputPayload::F32(new_x1.clone()),
                InputPayload::F32(new_x2.clone()),
            ])
            .unwrap();

        assert_eq!(out.len(), 2);
        let t_new_x1: T2 = Tensor::from_data(TensorData::new(new_x1, [32, 64]), &device);
        let t_new_x2: T2 = Tensor::from_data(TensorData::new(new_x2, [32, 64]), &device);
        let exp1 = (t_new_x1.clone() + t_new_x2.clone())
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let exp2 = (t_new_x1 - t_new_x2).into_data().to_vec::<f32>().unwrap();

        assert_eq!(out[0].as_f32().unwrap(), exp1.as_slice());
        assert_eq!(out[1].as_f32().unwrap(), exp2.as_slice());
    });
}

#[test]
fn traced_training_step_updates_weights_in_place_and_reduces_loss() {
    use burn::backend::Autodiff;
    use burn::module::Param;
    use burn::nn::Linear;
    use burn::optim::{GradientsParams, Optimizer, SgdConfig};
    use burn_tt::{InputPayload, TracedTrainingStep, TtTensor};
    use tt_mnist::trace::{primitive_float, Trained};

    type AD = Autodiff<TtBackend>;

    with_device(Config::default(), |device| {
        let model = Linear::<AD> {
            weight: Param::from_tensor(Tensor::from_data([[0.5], [1.5]], &device)),
            bias: Some(Param::from_tensor(Tensor::from_data([0.0], &device))),
        };
        let start = Trained::new(model, SgdConfig::new().init());
        let x: T2 = Tensor::zeros([1, 2], &device);
        let y: T2 = Tensor::zeros([1, 1], &device);
        let inputs = [primitive(x), primitive(y)];
        let float = |t: &TtTensor| -> Tensor<AD, 2> {
            Tensor::from_inner(T2::from_primitive(TensorPrimitive::Float(t.clone())))
        };
        let mut run = TracedTrainingStep::new(&[&inputs[0], &inputs[1]], start, |s, inputs, _| {
            let pred = s.model.forward(float(&inputs[0]));
            let loss = (pred - float(&inputs[1])).square().mean();
            let grads = GradientsParams::from_grads(loss.backward(), &s.model);
            s.model = s.optim.step(0.05, s.model.clone(), grads);
            primitive_float(loss)
        })
        .unwrap();

        // The output should approach 10, from 1*0.5 + 2*1.5 = 3.5.
        let mut last = f32::INFINITY;
        for step in 0..8 {
            let data = vec![
                InputPayload::F32(vec![1.0, 2.0]),
                InputPayload::F32(vec![10.0]),
            ];
            let loss = run.step(data).unwrap().loss;
            assert!(loss < last, "step {step}: {loss} after {last}");
            last = loss;
        }
        let w = run.state().model.weight.val().into_data();
        let w = w.to_vec::<f32>().unwrap();
        assert!(w[0] > 0.5 && w[1] > 1.5, "{w:?}");
    });
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step40_burn_trace"
)]
fn a_traced_transformer_trains_as_the_eager_one() {
    use burn::backend::Autodiff;
    use tt_mnist::transformer::{self as tf, Run};
    const STEPS: usize = 8;
    with_device(Config::default(), |device| {
        let weights = tf::init(59);
        let same = |on: &str, eager: Run, traced: Result<Run, String>| {
            let traced = traced.unwrap_or_else(|e| panic!("{on}: {e}"));
            assert!(traced.warm < STEPS, "{on}: no step was replayed");
            let bits = |run: &Run| run.losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&traced), bits(&eager), "{on}");
            let l = &traced.losses;
            assert!(l[2] < l[0], "{on}: {} -> {}", l[0], l[2]);
        };
        same(
            "TtBackend",
            tf::train::<Autodiff<TtBackend>>(&weights, STEPS, &device),
            tf::train_traced::<Autodiff<TtBackend>>(&weights, STEPS, &device),
        );
        same(
            "Tt",
            tf::train::<Autodiff<burn_tt::Tt>>(&weights, STEPS, &device),
            tf::train_traced::<Autodiff<burn_tt::Tt>>(&weights, STEPS, &device),
        );
    });
}

/// Two parameters multiplied along a ragged `K`, their updates leaving garbage in the padding
/// (`x + 0.5` writes the scalar there): the captured product took both paddings to be zero, so
/// every replay has to leave them zero again. Traced losses and parameters are the eager step's,
/// bit for bit, with nothing between the replays and with an eager product of the parameters
/// there, which repairs what padding it finds unclean.
#[test]
fn a_replay_starts_from_the_padding_its_capture_relied_on() {
    use burn_tt::{InputPayload, StepKind, TracedTrainingStep, TtTensor};
    const K: usize = 8;
    const STEPS: usize = 6;
    with_device(Config::default(), |device| {
        let t = |k: f32, r: usize, c: usize| -> T2 {
            let v: Vec<f32> = (0..r * c).map(|i| ((i % 5) as f32 - 2.0) * k).collect();
            Tensor::from_data(TensorData::new(v, [r, c]), &device)
        };
        let float = |t: &TtTensor| T2::from_primitive(TensorPrimitive::Float(t.clone()));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let held = |t: &TtTensor| bits(&t.download_device().to_vec::<f32>().unwrap());
        let x = t(1.0, M, M);
        // The parameters, moved by numbers that change from step to step.
        let step = |x: T2, [a, b]: [T2; 2], step: usize| {
            let loss = x.matmul(a.clone().matmul(b.clone())).sum();
            let by = 1.0 + step as f32;
            (loss, [a.add_scalar(0.5 / by), b.add_scalar(0.25 * by)])
        };
        let start = || [t(0.1, M, K), t(0.2, K, M)];

        let mut params = start();
        let mut eager = Vec::new();
        for i in 0..STEPS {
            let (loss, next) = step(x.clone(), params, i);
            eager.push(loss.into_scalar());
            params = next;
        }
        let want = params.map(|p| held(&primitive(p)));

        let xs = x.clone().into_data().to_vec::<f32>().unwrap();
        for read_between in [false, true] {
            let state = start().map(primitive).to_vec();
            let input = primitive(x.clone());
            let mut run = TracedTrainingStep::new(&[&input], state, |s: &mut Vec<_>, x, i| {
                let (loss, next) = step(float(&x[0]), [float(&s[0]), float(&s[1])], i);
                *s = next.map(primitive).to_vec();
                primitive(loss)
            })
            .unwrap();
            let mut traced = Vec::new();
            let mut replays = 0;
            for _ in 0..STEPS {
                if read_between {
                    let _ = float(&run.state()[0])
                        .matmul(float(&run.state()[1]))
                        .into_data();
                }
                let took = run.step(vec![InputPayload::F32(xs.clone())]).unwrap();
                replays += usize::from(took.kind == StepKind::Replayed);
                traced.push(took.loss);
            }
            assert!(replays >= 3, "{replays} replays");
            assert_eq!(
                bits(&traced),
                bits(&eager),
                "losses traced {traced:?}, eager {eager:?}, the parameters read between: \
                 {read_between}"
            );
            let ended = [0, 1].map(|i| held(&run.state()[i]));
            assert!(ended == want, "the parameters");
        }
    });
}

/// A trace reads a weight, or a state, whose padding it takes to be zero, and new values with garbage
/// there are put in the buffer between two replays: the next replay is the eager op on them.
#[test]
fn values_put_in_a_traced_buffer_bring_no_padding() {
    use burn_tt::{SharedStateTraces, TracedInference};
    const K: usize = 8;
    with_device(Config::default(), |device| {
        let old: T2 = Tensor::from_data(TensorData::new(values(1, M * K), [M, K]), &device);
        let square = |t: &T2| t.clone().matmul(t.clone().transpose());
        let new = || old.clone().add_scalar(0.5);
        let want = square(&new()).into_data().to_vec::<f32>().unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let x: T2 = Tensor::zeros([M, M], &device);
        let input = [primitive(x.clone())];
        let input = [&input[0]];
        let zeros = || vec![burn_tt::InputPayload::F32(vec![0.0; M * M])];
        // Not made of one another: each its own buffer.
        let held = || old.clone().mul_scalar(1.0);

        let weight = held();
        let step = || vec![primitive(square(&weight) + x.clone())];
        let (trace, _) = TracedInference::capture(&input, step).unwrap();
        burn_tt::overwrite(&primitive(weight.clone()), &primitive(new())).unwrap();
        let got = trace.run(zeros()).unwrap();
        assert_eq!(bits(got[0].as_f32().unwrap()), bits(&want), "a weight");

        let state = held();
        let mut set = SharedStateTraces::new(vec![primitive(state.clone())]).unwrap();
        let step = || {
            let out = primitive(square(&state) + x.clone());
            (vec![out], vec![primitive(state.clone())])
        };
        set.capture(0, &input, step).unwrap();
        set.write_state(&[primitive(new())]).unwrap();
        let got = set.get(0).unwrap().run(zeros()).unwrap();
        assert_eq!(bits(got[0].as_f32().unwrap()), bits(&want), "a state");
    });
}

/// Roadmap W1, the contract switch (ADR 0006): a trace records the numeric contract it was
/// captured under -- the attachment's (the reference contract by default) or a
/// `burn_tt::with_numerics` scope's -- and a capture that switches to another contract part way
/// is refused without leaving the device capturing. Negative control: the switching capture.
#[test]
fn a_trace_freezes_the_contract_it_was_captured_under() {
    use burn_tt::{with_numerics, Numerics, TracedInference};
    with_device(Config::default(), |device| {
        let x: T2 = Tensor::from_data(TensorData::new(values(7, 32 * 32), [32, 32]), &device);
        let xp = primitive(x.clone());
        let relu = || vec![primitive(burn::tensor::activation::relu(x.clone()))];

        assert_eq!(burn_tt::numerics(device).unwrap(), Numerics::Reference);
        let (plain, _) = TracedInference::capture(&[&xp], relu).unwrap();
        assert_eq!(plain.numerics(), Numerics::Reference);
        let (scoped, _) = with_numerics(Numerics::Performance, || {
            TracedInference::capture(&[&xp], relu).unwrap()
        });
        assert_eq!(scoped.numerics(), Numerics::Performance);
        // Recorded, not looked up: outside the scope it is still the performance trace.
        assert_eq!(burn_tt::numerics(device).unwrap(), Numerics::Reference);
        assert_eq!(scoped.numerics(), Numerics::Performance);

        let switched = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            TracedInference::capture(&[&xp], || with_numerics(Numerics::Performance, relu))
        }));
        let message = switched.expect_err("a capture switched contracts part way");
        let message = message
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(message.contains("inside a capture"), "{message}");

        // Not left capturing, nor under the switched contract: an ordinary capture works.
        let (again, first) = TracedInference::capture(&[&xp], relu).unwrap();
        assert_eq!(again.numerics(), Numerics::Reference);
        let want = burn::tensor::activation::relu(x.clone())
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(first[0].as_f32().unwrap(), want.as_slice());
    });
}
