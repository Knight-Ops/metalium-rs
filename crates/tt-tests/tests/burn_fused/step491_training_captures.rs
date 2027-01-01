//! The captures of a traced training step (`crates/burn-tt/src/trace/training/step_capture.rs`).
//!
//! A capture runs the step. One that is refused at its end has written the parameters and the optimizer's moments,
//! and the step is captured again: the gate is that the state has then taken one step and not two. A probe refuses
//! captures where a full program cache would. Each run is compared with the eager one, bit for bit: every loss, and
//! the last checkpoint.
//!
//! The control: a step that runs twice goes another way (`a_step_taken_twice_goes_another_way`).

use burn::backend::Autodiff;
use burn::optim::AdamConfig;
use burn_tt::{
    probe_captures, probe_refuse_captures, StepKind, StepState, TileChoice, TtBackend, TtDevice,
    TtTensor,
};
use tt_mnist::trace::Trained;
use tt_tests::burn_device::{with_device, Config};

use crate::traced_training::{
    at, checkpoint, eagerly, inputs, learn, net, payloads, replayed, traced, Checkpoint, MOVING,
    STEPS,
};

type Ad = Autodiff<TtBackend>;

/// Every loss, and the state after them, of steps under Adam taken op by op.
fn eager(d: &TtDevice) -> (Vec<u32>, Checkpoint) {
    let mut s = Trained::new(net::<Ad>(d), AdamConfig::new().init());
    let losses = eagerly(&mut s, 0..STEPS, MOVING, d);
    (losses, checkpoint(&s))
}

/// The same steps traced, `refusals` captures refused. Every loss, the last state, and how many captures it took.
fn with_refusals(d: &TtDevice, refusals: u32) -> (Vec<u32>, Checkpoint, u64) {
    let start = Trained::new(net::<Ad>(d), AdamConfig::new().init());
    let mut run = traced(d, start, |s: &mut _, i: &[TtTensor], step| {
        learn(s, i, at(MOVING, step))
    });
    let before = probe_captures(*d).unwrap();
    probe_refuse_captures(refusals);
    let (losses, replays) = replayed(&mut run, 0..STEPS);
    assert!(replays >= 6, "{replays} of {STEPS} steps replayed");
    let captures = probe_captures(*d).unwrap() - before;
    (losses, checkpoint(run.state()), captures)
}

#[test]
fn a_refused_capture_is_taken_again_and_the_step_once() {
    with_device(Config::default(), |d| {
        let want = eager(&d);
        // Alone on the card a second refusal is one for good: `a_step_whose_capture_fails_has_not_run`.
        for refusals in [0, 1] {
            let (losses, state, captures) = with_refusals(&d, refusals);
            // A plan pass and the planned capture; then, with the plan kept, one refused and one under it.
            assert_eq!(captures, 2, "{refusals} refused");
            assert_eq!(losses, want.0, "{refusals} refused");
            assert!(state == want.1, "{refusals} refused: the state");
        }
    });
}

#[test]
fn a_step_taken_twice_goes_another_way() {
    with_device(Config::default(), |d| {
        let want = eager(&d);
        let mut s = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
        let mut losses = eagerly(&mut s, 0..2, MOVING, &d);
        // As a capture whose first run was not taken back would leave it: the same number of the optimizer's steps,
        // the tensors of one more.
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

/// Refused for good, or not begun because the process is told to end: the step has not run, and can be taken later.
#[test]
fn a_step_whose_capture_fails_has_not_run() {
    with_device(Config::default(), |d| {
        let want = eager(&d);
        let start = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
        let mut run = traced(&d, start, |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(MOVING, step))
        });
        let mut losses = Vec::new();
        let (mut scattered, mut stopped) = (0, 0);
        while losses.len() < STEPS {
            let step = losses.len();
            let before = checkpoint(run.state());
            // Where a step is not captured neither matters.
            probe_refuse_captures(100);
            let refused = run.step(payloads(step));
            probe_refuse_captures(0);
            let refused = match refused {
                Ok(ran) => {
                    losses.push(ran.loss.to_bits());
                    continue;
                }
                Err(e) => e.to_string(),
            };
            assert!(refused.contains("program cache"), "{refused}");
            assert!(checkpoint(run.state()) == before, "a refused step has run");
            scattered += 1;

            burn_tt::stop_builds(true);
            let refused = run.step(payloads(step));
            burn_tt::stop_builds(false);
            let refused = refused.unwrap_err().to_string();
            assert!(refused.contains("was stopped"), "{refused}");
            assert!(checkpoint(run.state()) == before, "a stopped step has run");
            stopped += 1;

            let ran = run.step(payloads(step)).unwrap();
            assert_eq!(ran.kind, StepKind::Captured);
            losses.push(ran.loss.to_bits());
        }
        assert_eq!((scattered, stopped), (1, 1));
        assert_eq!(losses, want.0);
        assert!(checkpoint(run.state()) == want.1);
    });
}

/// `set_capture_reuse`: the intermediates that a capture frees hold its later ones, with the same bits in less GDDR.
#[test]
fn a_capture_that_reuses_its_gddr_trains_the_same() {
    // One unit reuses nothing: its ops end in no barrier that orders them.
    let several = Config {
        tiles: Some(TileChoice::Count(4)),
        ..Config::default()
    };
    with_device(several, |d| {
        let want = eager(&d);
        let held = |reuse: bool| {
            burn_tt::set_capture_reuse(d, reuse).unwrap();
            let start = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
            let mut run = traced(&d, start, |s: &mut _, i: &[TtTensor], step| {
                learn(s, i, at(MOVING, step))
            });
            let mut losses: Vec<u32> = Vec::new();
            let (mut before, mut held) = (0, None);
            for step in 0..STEPS {
                let ran = run.step(payloads(step)).unwrap();
                let free = burn_tt::gddr_free_bytes(d).unwrap().1;
                if ran.kind == StepKind::Captured {
                    held = Some(before - free);
                }
                before = free;
                losses.push(ran.loss.to_bits());
            }
            assert_eq!(losses, want.0, "reuse: {reuse}");
            assert!(checkpoint(run.state()) == want.1, "reuse: {reuse}");
            held.expect("a step was captured")
        };
        let (plain, reused) = (held(false), held(true));
        assert!(reused * 2 < plain, "{reused} bytes held of {plain}");
    });
}
