//! What a traced training step tells of its capture: its ops, what it costs each unit, its contract, and its name and
//! stamps in the profile mode, as `TracedInference` tells of an inference trace.
//!
//! - Before there is a capture each is refused by name, and asking takes no step.
//! - The ops are the step's own: its products, and the one copy that writes the state back. They are of one trace:
//!   every unit that the footprint has a stream for.
//! - On silicon (the simulator has no timestamps) a step run profiled is a step like any other: the losses go on as the
//!   eager run's. Its stamps are there, and the profile mode calls the trace by its name, also once captured anew.

use burn::backend::Autodiff;
use burn::optim::AdamConfig;
use burn_tt::{TtBackend, TtTensor};
use tt_mnist::trace::Trained;
use tt_tests::burn_device::{with_device, Config};

use crate::traced_training::{at, learn, net, payloads, traced, MOVING};

type Ad = Autodiff<TtBackend>;

#[test]
fn a_training_step_tells_of_its_capture() {
    with_device(Config::default(), |d| {
        let start = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
        let mut run = traced(&d, start, |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(MOVING, step))
        });
        run.set_name("a step");
        let early = [
            run.ops().map(|_| ()),
            run.footprint().map(|_| ()),
            run.run_profiled(payloads(0)).map(|_| ()),
        ];
        for refused in early {
            let refused = refused.unwrap_err().to_string();
            assert!(refused.contains("no step"), "{refused}");
        }
        assert_eq!(run.numerics(), None);

        for step in 0..4 {
            let _ = run.step(payloads(step)).unwrap();
        }
        assert_eq!(run.numerics(), Some(burn_tt::numerics(d).unwrap()));
        let ops = run.ops().unwrap();
        let labels: Vec<&str> = ops.iter().map(|o| o.label).collect();
        let products = labels.iter().filter(|l| l.contains("matmul")).count();
        assert!(products >= 2, "{labels:?}");
        let copies = ops.iter().filter(|o| o.what.contains("copy_into")).count();
        assert_eq!(
            copies,
            1,
            "{:?}",
            ops.iter().map(|o| o.what).collect::<Vec<_>>()
        );
        let cost = run.footprint().unwrap();
        for (u, cost) in cost.iter().enumerate() {
            let works = ops
                .iter()
                .any(|o| o.entries.get(u).is_some_and(|e| !e.is_empty()));
            assert!(!works || cost.is_some(), "unit {u} works and costs nothing");
        }
        assert!(cost.iter().flatten().any(|c| c.gddr_bytes > 0));
    });
}

#[test]
#[cfg_attr(
    not(all(feature = "silicon", feature = "profile")),
    ignore = "stamps: cargo xtask silicon --profile; the simulator has none"
)]
fn a_profiled_step_is_a_step_with_its_stamps() {
    use crate::traced_training::{checkpoint, eagerly};
    use burn_tt::profile::{profile_mode, ProfileOptions};
    with_device(Config::default(), |d| {
        // `--profile` begins with the mode on, which takes the stamps itself.
        let _ = profile_mode(d, None).unwrap();
        // A step makes more stamps on one tile than the fixed buffer holds.
        burn_tt::set_profile_buffer(d, Some(64 << 10)).unwrap();
        let mut eager = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
        let want = eagerly(&mut eager, 0..8, MOVING, &d);
        let start = Trained::new(net::<Ad>(&d), AdamConfig::new().init());
        let mut run = traced(&d, start, |s: &mut _, i: &[TtTensor], step| {
            learn(s, i, at(MOVING, step))
        });
        run.set_name("a step");
        let mut losses = Vec::new();
        for step in 0..8 {
            let loss = match step {
                4 | 6 => {
                    let (timing, stamps) = run.run_profiled(payloads(step)).unwrap();
                    assert!(stamps.ticks_per_us > 0.0);
                    assert!(stamps.units.iter().any(|u| !u.events.is_empty()));
                    timing.loss
                }
                _ => run.step(payloads(step)).unwrap().loss,
            };
            losses.push(loss.to_bits());
        }
        assert_eq!(losses, want);
        assert!(checkpoint(run.state()) == checkpoint(&eager));

        run.capture_again();
        profile_mode(d, Some(ProfileOptions::default())).unwrap();
        for step in 8..12 {
            let _ = run.step(payloads(step)).unwrap();
        }
        let profile = profile_mode(d, None).unwrap().expect("the mode was on");
        let names: Vec<&String> = profile.names.values().collect();
        assert!(names.contains(&&"a step".to_string()), "{names:?}");
    });
}
