//! A probe of Inkling's routed MoE in traces (`docs/completed-plans/sparse-moe.md` phase 3): how long the toy
//! model's traced generator takes to build with prompt chunks of one row, every step routed one token
//! at a time, with the routed form and with the dense, and what its steps take. Residency planning is
//! off, as for the model's gates (`step278_inkling::traces_on`); `TT_PROBE_RESIDENCY` leaves it on (its
//! planner then takes minutes a capture: `docs/learnings/silicon-operating-notes.md`). Printed;
//! nothing is asserted but that each finishes. Silicon only.

mod ladder_support;

use burn_flex::{Flex, FlexDevice};
use tt_models::generate::Shapes;
use tt_models::inkling::{set_routed_experts, Inkling, TOY};
use tt_tests::burn_device::Config;

#[test]
#[cfg_attr(not(feature = "silicon"), ignore = "probe, silicon only")]
fn routed_traces_build() {
    build(true);
}

#[test]
#[cfg_attr(not(feature = "silicon"), ignore = "probe, silicon only")]
fn dense_traces_build() {
    build(false);
}

fn build(routed: bool) {
    let host = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let prompt = ladder_support::prompt(5, TOY.unpadded_vocab);
    set_routed_experts(routed);
    tt_tests::burn_device::with_device(Config::default(), |d| {
        let model = host.copied_to::<burn_tt::TtBackend>(&d);
        burn_tt::set_capture_reuse(d, true).unwrap();
        if std::env::var("TT_PROBE_RESIDENCY").is_err() {
            burn_tt::set_residency(d, 0).unwrap();
        }
        let t0 = std::time::Instant::now();
        let shapes = Shapes::new(64, &[1]).with_prefixes(&[]);
        let g = ladder_support::traced(&model, &shapes, &d);
        eprintln!(
            "routed {routed}: built in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        let got = ladder_support::generate(&g, &prompt, 4);
        eprintln!("tokens {:?}, times {:?}", got.tokens, got.times);
    });
}
