//! L1 residency for a traced training step (`docs/guide/l1-residency.md`).
//!
//! A planned trace takes two captures, and each runs the step: the first finds which tensors can stay in L1, and the
//! second is made with them there. A training step adds to its state, so a second run on what the first left would be a
//! second step. The gate is that the state takes one: every loss, the parameters, Adam's moments and its count equal the
//! eager run's bit for bit, where the captures counted are two, and where captures of either pass are refused and taken
//! again. And the plan does something: the trace moves fewer GDDR bytes than one made with residency off.
//!
//! **Control**: a state whose tensors have taken one step more than the optimizer counts, as a plan pass that is not
//! taken back leaves them, gives other losses and another state.

use burn::backend::Autodiff;
use burn::optim::AdamConfig;
use burn_tt::{probe_captures, probe_refuse_captures, StepState, TtBackend, TtDevice, TtTensor};
use tt_mnist::trace::Trained;
use tt_tests::burn_device::{with_device, Config};

use crate::traced_training::{
    at, checkpoint, eagerly, inputs, learn, net, replayed, traced, Checkpoint, MOVING, STEPS,
};

type Ad = Autodiff<TtBackend>;

/// A run of traced steps: every loss, the state after them, the captures it took and the GDDR bytes of a replay.
struct Run {
    losses: Vec<u32>,
    state: Checkpoint,
    captures: u64,
    bytes: u64,
}

fn eager(d: &TtDevice) -> (Vec<u32>, Checkpoint) {
    let mut s = Trained::new(net::<Ad>(d), AdamConfig::new().init());
    let losses = eagerly(&mut s, 0..STEPS, MOVING, d);
    (losses, checkpoint(&s))
}

/// The steps under Adam with every changing number, `region` bytes a unit for residency, `refusals` captures refused.
fn run(d: &TtDevice, region: u64, refusals: u32) -> Run {
    burn_tt::set_residency(*d, region).unwrap();
    burn_tt::set_count_trace_bytes(*d, true).unwrap();
    let start = Trained::new(net::<Ad>(d), AdamConfig::new().init());
    let mut run = traced(d, start, |s: &mut _, i: &[TtTensor], step| {
        learn(s, i, at(MOVING, step))
    });
    let before = probe_captures(*d).unwrap();
    probe_refuse_captures(refusals);
    let (losses, replays) = replayed(&mut run, 0..STEPS);
    assert!(replays >= 6, "{replays} of {STEPS} steps replayed");
    let ops = run.ops().unwrap();
    Run {
        losses,
        state: checkpoint(run.state()),
        captures: probe_captures(*d).unwrap() - before,
        bytes: ops.iter().map(|o| o.bytes.read + o.bytes.write).sum(),
    }
}

#[test]
fn a_planned_step_is_captured_twice_and_taken_once() {
    with_device(Config::default(), |d| {
        let want = eager(&d);
        let region = tt_kernels::session::RESIDENCY_REGION;
        let plain = run(&d, 0, 0);
        assert_eq!(plain.captures, 1);
        // Refused: none, the plan pass, and the plan pass and then the planned one.
        for (refusals, captures) in [(0, 2), (1, 3)] {
            let planned = run(&d, region, refusals);
            let what = format!("{refusals} refused");
            assert_eq!(planned.captures, captures, "{what}");
            assert_eq!(planned.losses, want.0, "{what}");
            assert!(planned.state == want.1, "{what}: the state");
            eprintln!(
                "{what}: {} GDDR bytes, unplanned {}",
                planned.bytes, plain.bytes
            );
            assert!(planned.bytes < plain.bytes, "{what}: nothing stayed in L1");
        }
        assert_eq!(plain.losses, want.0);
        assert!(plain.state == want.1);
    });
}

#[test]
fn a_plan_pass_not_taken_back_would_be_seen() {
    with_device(Config::default(), |d| {
        let want = eager(&d);
        let mut s = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
        let mut losses = eagerly(&mut s, 0..2, MOVING, &d);
        let mut twice = s.clone();
        learn(&mut twice, &inputs(2, &d), at(MOVING, 2));
        for (held, moved) in s.tensors().iter().zip(twice.tensors()) {
            burn_tt::overwrite(held, &moved).unwrap();
        }
        losses.extend(eagerly(&mut s, 2..STEPS, MOVING, &d));
        let alike = losses.iter().zip(&want.0).take_while(|(a, b)| a == b);
        assert_eq!(alike.count(), 2);
        assert!(checkpoint(&s) != want.1);
    });
}
