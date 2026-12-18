//! Plans of the model benchmarks (`silicon_bench_models`): each model's traces built on dummy
//! cards as the benchmark builds them on a card, and its plan written (`tt_tests::plan`). Run by
//! `cargo xtask plan --filter <benchmark>`, which names the benchmark's test here.
//!
//! Not in a silicon build: a plan never opens a card, and the silicon suite has nothing to learn
//! from one.
#![cfg(not(feature = "silicon"))]

use std::time::Instant;

use tt_models::generate::{TracedBackend, TracedGenerator};
use tt_tests::burn_device::Config;
use tt_tests::plan::{with_dummy_device, write_plan, CostModel, TracePlan};

/// Write `g`'s plan as `bench`'s (`tt_tests::plan::write_plan`) to `TT_PLAN_DIR`, printing each
/// trace's digest and size, and return the traces: what a gate checks.
fn finish_plan<M: tt_models::generate::FixedShapeDecoder<B>, B: TracedBackend>(
    bench: &str,
    g: &TracedGenerator<'_, M, B>,
) -> Vec<TracePlan> {
    let ops: std::collections::HashMap<String, Vec<burn_tt::OpRecord>> =
        g.trace_ops().unwrap().into_iter().collect();
    let footprints: std::collections::HashMap<String, _> = g
        .footprint()
        .unwrap()
        .into_iter()
        .flat_map(|s| s.traces)
        .collect();
    let traces: Vec<TracePlan> = g
        .trace_ids()
        .into_iter()
        .map(|(name, id)| TracePlan {
            ops: ops.get(&name).cloned().unwrap_or_default(),
            footprint: footprints.get(&name).cloned().unwrap_or_default(),
            name,
            id,
        })
        .collect();
    let report = burn_tt::startup::report();
    let dir = tt_tests::plan::plan_dir();
    let written = write_plan(&dir, bench, &traces, &report, &CostModel::from_env()).unwrap();
    eprintln!("plan written: {} files in {}", written.len(), dir.display());
    traces
}

/// `silicon_bench_models::bench_config`: every tile, unless `TT_TILES` says otherwise.
fn bench_config() -> Config {
    Config {
        tiles: std::env::var("TT_TILES")
            .is_err()
            .then_some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

/// `silicon_bench_models::qwen4_traced_generation`'s build: `TT_QWEN4_LAYERS` layers of
/// Qwen4-35B-A3B under the performance contract, its traces built as the benchmark builds them
/// (`TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`, `TT_GEN_PREFIXES`, `TT_GEN_STEPS`, capture reuse on), on
/// `TtBackend` or `burn_tt::Tt` (`TT_GEN_FUSION=1`). No generation.
#[test]
#[ignore = "a plan: cargo xtask plan --filter qwen4_traced_generation"]
fn qwen4_traced_generation() {
    if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "1") {
        qwen4_on::<burn_tt::Tt>();
    } else {
        qwen4_on::<burn_tt::TtBackend>();
    }
}

fn qwen4_on<B: TracedBackend>() {
    use tt_models::generate::Shapes;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::QWEN4_35B_A3B;
    let layers: usize =
        std::env::var("TT_QWEN4_LAYERS").map_or(QWEN4_35B_A3B.mixer.layers, |v| v.parse().unwrap());
    with_dummy_device(bench_config(), |d| {
        let tp = burn_tt::tp::cards_of(&burn_tensor::Tensor::<B, 1>::zeros([1], &d)) > 1;
        let t0 = Instant::now();
        let (model, _) =
            Qwen4::<B>::qwen4_35b_a3b_for_inference(layers, burn_tt::Numerics::Performance, tp, &d)
                .unwrap();
        eprintln!("load: {:.1} s", t0.elapsed().as_secs_f64());
        burn_tt::set_capture_reuse(d, true).unwrap();
        let env = |key: &str, default: &str| std::env::var(key).unwrap_or_else(|_| default.into());
        let list = |v: String| -> Vec<usize> {
            v.split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect()
        };
        let max_len: usize = env("TT_GEN_MAX_LEN", "64").parse().unwrap();
        let chunks = list(env("TT_GEN_CHUNKS", "8,16"));
        let mut shapes = match max_len {
            64 => Shapes::new(64, &chunks).with_prefixes(&[]),
            _ => Shapes::new(max_len, &chunks),
        };
        if let Ok(v) = std::env::var("TT_GEN_PREFIXES") {
            shapes = shapes.with_prefixes(&list(v));
        }
        if let Ok(v) = std::env::var("TT_GEN_STEPS") {
            shapes = shapes.with_steps(&list(v));
        }
        burn_tt::reset_fusion_counters();
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let t0 = Instant::now();
        let g = TracedGenerator::<_, B>::new(&model, &shapes, &d);
        eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let g = g.unwrap();
        finish_plan("qwen4_traced_generation", &g);
    });
}

/// `step305_qwen4::the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them`'s
/// build: Qwen4-35B-A3B's first four layers on `TtBackend` under the performance contract, every
/// tile, its traces built as the gate builds them (`Shapes::new(64, &[8, 16])`, no prefixes,
/// capture reuse off). No generation. The plan whose trace table a card run of the gate is
/// checked against (`crates/tt-dummy/README.md`).
#[test]
#[ignore = "a plan: cargo xtask plan --filter step305_four_layers_traced"]
fn step305_four_layers_traced() {
    use tt_models::generate::Shapes;
    use tt_models::qwen4::model::Qwen4;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_dummy_device(config, |d| {
        burn_tt::startup::reset();
        let t0 = Instant::now();
        let (model, _) = Qwen4::<burn_tt::TtBackend>::qwen4_35b_a3b_for_inference(
            4,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let t0 = Instant::now();
        let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
        let g = TracedGenerator::<_, burn_tt::TtBackend>::new(&model, &shapes, &d);
        eprintln!("traces built in {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let g = g.unwrap();
        finish_plan("step305_four_layers_traced", &g);
    });
}

/// Does a long cache fit? Qwen4's first four layers (`TT_QWEN4_LAYERS` to change) with a cache of
/// 8,192 positions and prefill chunks of 1,024 rows (`Shapes::new(8192, &[1024])`, its default
/// prefixes and steps), capture reuse on, as `qwen4_traced_generation` builds them with
/// `TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=1024`: the build either fits, its plan written, or fails by
/// name (a refusal for room, GDDR).
#[test]
#[ignore = "a plan: cargo xtask plan --filter fits_8192_with_chunks_of_1024"]
fn fits_8192_with_chunks_of_1024() {
    use tt_models::generate::Shapes;
    use tt_models::qwen4::model::Qwen4;
    let layers: usize = std::env::var("TT_QWEN4_LAYERS").map_or(4, |v| v.parse().unwrap());
    with_dummy_device(bench_config(), |d| {
        let (model, _) = Qwen4::<burn_tt::TtBackend>::qwen4_35b_a3b_for_inference(
            layers,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        burn_tt::set_capture_reuse(d, true).unwrap();
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let t0 = Instant::now();
        let g =
            TracedGenerator::<_, burn_tt::TtBackend>::new(&model, &Shapes::new(8192, &[1024]), &d);
        eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let g = g.unwrap_or_else(|e| panic!("8,192 positions in chunks of 1,024 do not fit: {e}"));
        finish_plan("fits_8192_with_chunks_of_1024", &g);
    });
}

/// `silicon_bench_models::inkling_traced_generation`'s build on dummy cards:
/// Inkling 2 Mini under the performance contract (`TT_INKLING_EXPERTS=bfp8`, halves on two
/// cards), its traces built as the benchmark builds them. No generation.
#[test]
#[ignore = "a plan: cargo xtask plan --filter inkling_traced_generation"]
fn inkling_traced_generation() {
    use tt_models::generate::Shapes;
    use tt_models::inkling::{Inkling, INKLING_2_MINI};
    use tt_models::quant::Format;
    let experts = match std::env::var("TT_INKLING_EXPERTS").as_deref() {
        Ok("bfp8") => Format::Bfp8,
        _ => Format::Bfp4,
    };
    with_dummy_device(bench_config(), |d| {
        let tp = burn_tt::tp::cards_of(&burn_tensor::Tensor::<burn_tt::Tt, 1>::zeros([1], &d)) > 1;
        let mut config = tt_models::inkling::InklingConfig {
            expert_halves: tp,
            ..INKLING_2_MINI
        };
        // `TT_INKLING_LAYERS=n`: the first n layers, no loop (host memory beside other runs).
        if let Ok(n) = std::env::var("TT_INKLING_LAYERS") {
            // At most `loop_start` (6): a model stops before the loop or contains it.
            config.layers = n.parse().unwrap();
        }
        let t0 = Instant::now();
        let (model, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
            &config,
            burn_tt::Numerics::Performance,
            experts,
            &d,
        )
        .unwrap();
        let model = model.place_experts_if_halves().unwrap();
        eprintln!("load: {:.1} s", t0.elapsed().as_secs_f64());
        burn_tt::set_capture_reuse(d, true).unwrap();
        let list = |k: &str, default: &[usize]| -> Vec<usize> {
            std::env::var(k).map_or(default.to_vec(), |v| {
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect()
            })
        };
        let max_len: usize = std::env::var("TT_GEN_MAX_LEN").map_or(64, |v| v.parse().unwrap());
        let mut shapes = Shapes::new(max_len, &list("TT_GEN_CHUNKS", &[8]))
            .with_prefixes(&list("TT_GEN_PREFIXES", &[]));
        if std::env::var("TT_GEN_STEPS").is_ok() {
            shapes = shapes.with_steps(&list("TT_GEN_STEPS", &[]));
        }
        eprintln!("shapes: {shapes:?}");
        burn_tt::reset_fusion_counters();
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let t0 = Instant::now();
        let g = TracedGenerator::new(&model, &shapes, &d);
        eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let g = g.unwrap();
        finish_plan("inkling_traced_generation", &g);
    });
}
