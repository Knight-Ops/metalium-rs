//! Step 342: a model's traces build on dummy cards as on a card (`tt-dummy`, `tt_tests::plan`):
//! Qwen4-35B-A3B's first four layers (`TT_QWEN4_LAYERS=4`) under the performance contract, as
//! `silicon_bench_models::qwen4_traced_generation` builds them, with no card.
//!
//! The build is `Ok`; no capture was refused for crowded or scattered programs (a refusal that
//! a retry absorbed is still a plan that does not fit as built); no unit's held program bytes
//! exceed its program cache; and with the block choices pinned (`TT_BLOCK_CHOICES`, as `cargo
//! xtask plan` pins a card run's), no product was left unmeasured. Unpinned, the unanswered
//! questions are listed instead (each ran `Auto`'s block).
//!
//! Needs the weights (`cargo xtask fetch-weights --model qwen4-35b-a3b`) and ~10 GB of host memory;
//! about a minute in release. Not in a silicon build: it opens no card.
#![cfg(not(feature = "silicon"))]

use tt_models::generate::{Shapes, TracedGenerator};
use tt_models::qwen4::model::Qwen4;
use tt_tests::burn_device::Config;
use tt_tests::plan::with_dummy_device;

#[test]
#[ignore = "a model's build on dummy cards, ~10 GB: cargo test -p tt-tests --release --test step342_dummy_plan -- --ignored"]
fn qwen4_four_layers_build_on_dummy_cards_within_the_program_cache() {
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_dummy_device(config, |d| {
        burn_tt::startup::reset();
        let (model, _) = Qwen4::<burn_tt::TtBackend>::qwen4_35b_a3b_for_inference(
            4,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        burn_tt::set_capture_reuse(d, true).unwrap();
        let g = TracedGenerator::<_, burn_tt::TtBackend>::new(
            &model,
            &Shapes::new(64, &[8, 16]).with_prefixes(&[]),
            &d,
        );
        let report = burn_tt::startup::report();
        eprintln!("{report}");
        let g = g.expect("the four layers' traces build on dummy cards");
        let refused: Vec<_> = report
            .notes
            .iter()
            .filter(|n| n.label.starts_with("capture refused") || n.label == "capture spread")
            .map(|n| format!("{}: {}", n.label, n.detail))
            .collect();
        assert!(
            refused
                .iter()
                .all(|r| !r.contains("crowded") && !r.contains("scattered")),
            "captures refused for room: {refused:#?}"
        );
        for set in g.footprint().unwrap() {
            for (name, units) in &set.traces {
                for (u, f) in units.iter().enumerate() {
                    let Some(f) = f else { continue };
                    assert!(
                        f.cache_held_bytes <= f.cache_bytes,
                        "{name}: unit {u} holds {} program bytes in a {}-byte cache",
                        f.cache_held_bytes,
                        f.cache_bytes
                    );
                }
            }
        }
        let names: Vec<String> = g.trace_ids().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 3, "a step and two chunk sizes: {names:?}");
        let unanswered = tt_kernels::tensor::unanswered_questions();
        if std::env::var_os("TT_BLOCK_CHOICES").is_some() {
            assert!(
                unanswered.is_empty(),
                "pinned block choices left {} products unmeasured: {unanswered:#?}",
                unanswered.len()
            );
        } else {
            eprintln!(
                "unpinned: {} products ran Auto's block unmeasured",
                unanswered.len()
            );
        }
    });
}
