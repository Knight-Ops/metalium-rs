//! What a trace of several cards tells of itself (`burn_tt::mesh_group::GroupTrace`): each card's ops, what it costs
//! that card's units, the contract, its name and its stamps.
//!
//! - Each card has its own ops, its exchange among them, and only the card that does more has more.
//! - On silicon (the simulator has no timestamps) a profiled replay returns what a plain one does, with each card's
//!   stamps, and the profile mode of every card calls the trace by its name.

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::mesh_group::{all_gather, GroupTrace};
use burn_tt::{InputPayload, TtBackend, TtDevice, TtTensor};
use tt_tests::burn_device::{with_mesh_group, Config};

type T = Tensor<TtBackend, 2>;
const DIMS: [usize; 2] = [64, 64];

fn values(card: usize) -> Vec<f32> {
    (0..DIMS[0] * DIMS[1])
        .map(|i| ((i * 7 + card * 31) % 97) as f32 / 97.0)
        .collect()
}

fn on(v: Vec<f32>, d: &TtDevice) -> TtTensor {
    let t = T::from_data(TensorData::new(v, DIMS), d)
        .into_primitive()
        .tensor();
    t.ensure_resident();
    t
}

fn of(t: &TtTensor) -> T {
    T::from_primitive(TensorPrimitive::Float(t.clone()))
}

/// Each card's input times itself, both cards' products summed on each; card 1 takes the exponential besides.
fn captured(d: &[TtDevice]) -> GroupTrace {
    let x: Vec<[TtTensor; 1]> = (0..2).map(|c| [on(values(c), &d[c])]).collect();
    let (trace, _) = GroupTrace::capture(d, &x, || {
        let made: Vec<[TtTensor; 1]> = x
            .iter()
            .map(|[x]| [of(x).matmul(of(x)).into_primitive().tensor()])
            .collect();
        let got = all_gather(&made.iter().map(|m| &m[..]).collect::<Vec<_>>()).unwrap();
        let sum = |c: usize| {
            let sum = of(&got[c][0][0]) + of(&got[c][1][0]);
            let sum = if c == 1 {
                sum.mul_scalar(1e-3).exp()
            } else {
                sum
            };
            vec![sum.into_primitive().tensor()]
        };
        (vec![sum(0), sum(1)], Vec::new())
    })
    .unwrap();
    trace
}

#[test]
fn a_group_s_trace_tells_of_each_card() {
    with_mesh_group(Config::default(), 2, |d| {
        let trace = captured(d);
        trace.set_name("a pair");
        assert_eq!(trace.numerics(), burn_tt::numerics(d[0]).unwrap());
        let ops = trace.ops().unwrap();
        assert_eq!(ops.len(), 2);
        for (c, ops) in ops.iter().enumerate() {
            let has = |label: &str| ops.iter().any(|o| o.label.contains(label));
            assert!(has("matmul"), "card {c}: {ops:?}");
            assert_eq!(has("exp"), c == 1, "card {c}: {ops:?}");
        }
        let cost = trace.footprint().unwrap();
        assert_eq!(cost.len(), 2);
        for cost in cost {
            assert!(cost.iter().flatten().any(|u| u.gddr_bytes > 0));
        }
    });
}

#[test]
#[cfg_attr(
    not(all(feature = "silicon", feature = "profile")),
    ignore = "stamps: cargo xtask silicon --profile; the simulator has none"
)]
fn a_group_s_profiled_replay_is_a_replay_with_each_card_s_stamps() {
    use burn_tt::profile::{profile_mode, ProfileOptions};
    with_mesh_group(Config::default(), 2, |d| {
        // `--profile` begins with the mode on, which takes the stamps itself.
        for &d in d {
            let _ = profile_mode(d, None).unwrap();
        }
        let trace = captured(d);
        trace.set_name("a pair");
        let inputs = || (0..2).map(|c| vec![InputPayload::F32(values(c + 5))]);
        let plain = trace.run(inputs()).unwrap();
        let (stamped, profiles) = trace.run_profiled(inputs()).unwrap();
        assert_eq!(profiles.len(), 2);
        for (c, profile) in profiles.iter().enumerate() {
            assert!(
                profile.units.iter().any(|u| !u.events.is_empty()),
                "card {c}"
            );
            let bits = |r: &burn_tt::mesh_group::GroupRun| {
                let v = r.runs[c].outputs[0].as_f32().unwrap();
                v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(bits(&plain), bits(&stamped), "card {c}");
        }
        for &d in d {
            profile_mode(d, Some(ProfileOptions::default())).unwrap();
        }
        let trace = captured(d);
        trace.set_name("a pair");
        let _ = trace.run(inputs()).unwrap();
        for &d in d {
            let profile = profile_mode(d, None).unwrap().expect("the mode was on");
            assert!(profile.names.values().any(|n| n == "a pair"));
        }
    });
}
