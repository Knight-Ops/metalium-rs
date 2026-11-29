//! G0, the L2 graph from the capture (`docs/plans/kernel-ceiling-and-l2-graph.md` Phase G,
//! `tt_kernels::graph`): every captured op says what it is and which tensors it touches
//! (`graph::OpDesc`, which no submission can leave out), and the graph built from those
//! descriptions agrees, op by op, with the residency graph built from the lowered words
//! (`residency::Graph::from_capture`, the oracle): the same tensors of the capture read and
//! written, and an outside tensor (a weight, a cache, an input) read or written exactly where the
//! oracle moved bytes outside the capture's allocations.
//!
//! The claims, on a session of four units, each op family a decode step runs captured on its own
//! and together:
//! - **The graph agrees with the oracle** for an element-wise chain over reused slots
//!   (`Session::set_capture_reuse`), and for a decoder layer's ops: a norm, a product, rope, a
//!   reduction, a softmax, an argmax, an embedding's gather, a cache's rows written in place and a
//!   copy into an existing tensor.
//! - **Its edges are the dataflow:** each op of the chain reads its producer, the one before.
//! - **A plan pass keeps its graph** (`Session::last_graph`) for the passes that decide over it.
//!
//! **Negative controls:** the chain's graph with one op's read dropped, and the in-place write's
//! write dropped, each disagree with the oracle, naming that op.
//!
//! **Model scale** (silicon tier, `models` below): every capture the traced generators of
//! SmolLM2-1.7B under the performance contract and of Qwen3.5-4B's first four layers make (their
//! plan passes' decode steps and prefill chunks) has a graph that agrees with its oracle:
//! `cargo xtask silicon --release --device 0 --filter step283_l2_graph`.

use tt_kernels::graph::{self, check_against, Graph, Tensor};
use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::tensor::{BlockOperand, DramTensor, Elem, Eltwise};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 4;
const K: usize = 256;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 + 0.25
        })
        .collect()
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

#[cfg(not(feature = "silicon"))]
type S<'a> = Session<tt_ttsim::LibTtsim<'a>>;
#[cfg(feature = "silicon")]
type S<'a> = Session<tt_kmd::Kmd>;

#[cfg(feature = "silicon")]
fn open(f: impl FnOnce(&mut S<'_>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(not(feature = "silicon"))]
fn open(f: impl FnOnce(&mut S<'_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// The one graph `body`'s capture kept, checked against its oracle.
fn captured(s: &mut S<'_>, name: &str, body: impl FnOnce(&mut S<'_>)) -> Graph {
    graph::probe(true);
    s.begin_trace().unwrap();
    body(s);
    let id = s.end_trace().unwrap();
    let mut kept = graph::take_graphs();
    graph::probe(false);
    s.release_trace(id).unwrap();
    assert_eq!(kept.len(), 1, "{name}: one capture");
    let (g, oracle) = kept.pop().unwrap();
    if let Err(d) = check_against(&g, &oracle) {
        let path = graph::dump(name, &g, &d);
        panic!(
            "{name}: the graph disagrees with the oracle ({}):\n{d}",
            path.display()
        );
    }
    g
}

/// `x`'s chain, each intermediate freed once its last reader is queued (step228's).
fn chain(s: &mut S<'_>, x: &DramTensor) -> DramTensor {
    let e = s.eltwise(op(kind_sfpu::EXP), x, None).unwrap();
    let r = s.eltwise(op(kind_sfpu::RECIP), &e, None).unwrap();
    s.free(e).unwrap();
    let m = s.eltwise(op(kind::MUL), &r, Some(x)).unwrap();
    s.free(r).unwrap();
    let a = s.eltwise(op(kind_sfpu::ABS), &m, None).unwrap();
    s.free(m).unwrap();
    a
}

fn chain_graph(s: &mut S<'_>) -> (Graph, tt_kernels::residency::Graph) {
    let x = s.upload(&values(1, 32 * K), 32, K).unwrap();
    s.set_capture_reuse(true);
    graph::probe(true);
    s.begin_trace().unwrap();
    let y = chain(s, &x);
    let id = s.end_trace().unwrap();
    let mut kept = graph::take_graphs();
    graph::probe(false);
    s.release_trace(id).unwrap();
    let _ = y;
    assert_eq!(kept.len(), 1);
    kept.pop().unwrap()
}

#[test]
fn an_element_wise_chain_s_graph_is_its_dataflow_and_agrees_with_the_oracle() {
    open(|s| {
        let (g, oracle) = chain_graph(s);
        if let Err(d) = check_against(&g, &oracle) {
            panic!("{d}");
        }
        assert_eq!(g.nodes.len(), 4);
        // Each op reads its producer, the one before; the third also reads `x`, from before.
        for k in 1..4 {
            assert!(g.producers(k).contains(&(k - 1)), "op {k}: {:?}", g.edges);
        }
        assert!(g.nodes[0]
            .reads
            .iter()
            .all(|t| matches!(t, Tensor::External(_))));
        assert!(g.nodes[2]
            .reads
            .iter()
            .any(|t| matches!(t, Tensor::External(_))));
    });
}

/// The negative controls: the chain's graph with an op's read, or an op's write, dropped
/// disagrees with the oracle, naming the op.
#[test]
fn a_graph_missing_a_read_or_a_write_disagrees_with_the_oracle() {
    open(|s| {
        let (g, oracle) = chain_graph(s);
        let mut no_read = g.clone();
        let t = *no_read.nodes[2]
            .reads
            .iter()
            .find(|t| matches!(t, Tensor::Internal(_)))
            .unwrap();
        no_read.nodes[2].reads.remove(&t);
        let d = check_against(&no_read, &oracle).unwrap_err();
        assert!(d.to_string().contains("op 2 "), "{d}");
        let mut no_write = g.clone();
        no_write.nodes[1].writes.clear();
        let d = check_against(&no_write, &oracle).unwrap_err();
        assert!(d.to_string().contains("op 1 "), "{d}");
    });
}

/// A decoder layer's op families, each the graph and the oracle agree on.
#[test]
fn a_decoder_layer_s_ops_agree_with_the_oracle() {
    open(|s| {
        let x = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * K), K, K).unwrap();
        let cos = s.upload(&values(5, K), 1, K).unwrap();
        let sin = s.upload(&values(6, K), 1, K).unwrap();
        let scores = s.upload(&values(7, 32 * 64), 32, 64).unwrap();
        let mask = s
            .upload_bits(&vec![1u32; 32 * 64], 32, 64, Elem::Bool)
            .unwrap();
        let table = s.upload(&values(8, 64 * K), 64, K).unwrap();
        let cache = s.upload(&values(9, 32 * K), 32, K).unwrap();
        let g = captured(s, "decoder_layer", |s| {
            let h = s.rms_norm(&x, Some(&gamma), 1e-5).unwrap();
            let p = s
                .matmul_dram(
                    &h,
                    false,
                    &w,
                    false,
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    BUDGET,
                )
                .unwrap();
            let block = |t| BlockOperand {
                tensor: t,
                at: [0, 0],
                dims: [1, K],
            };
            let r = s.rope(block(&p), block(&cos), block(&sin), 64).unwrap();
            let sum = s.reduce(&r, ReduceOp::Sum, Axis::Cols).unwrap();
            let sm = s.softmax_rows(&scores, &mask, 0.125).unwrap();
            let top = s.argmax_row(&p).unwrap();
            let rows = s.gather_rows(&[&table], &[(0, 3), (0, 17)], K).unwrap();
            // The cache's row 5 becomes `rows`' row 1, in place.
            s.write_rows(&cache, &rows, &[(5, 1)]).unwrap();
            // A copy into a tensor made before the capture.
            s.copy_into(&r, &x).unwrap();
            for t in [h, p, r, sum, sm, top, rows] {
                s.free(t).unwrap();
            }
        });
        assert!(g.nodes.len() >= 9, "{} ops", g.nodes.len());
        // The norm's output is the product's operand: an edge from one to the other.
        assert!(!g.edges.is_empty());
    });
}

/// A plan pass keeps its graph for the passes that decide over it.
#[test]
fn a_plan_pass_keeps_its_graph() {
    open(|s| {
        let x = s.upload(&values(1, 32 * K), 32, K).unwrap();
        assert!(s.last_graph().is_none());
        s.begin_trace_plan_pass().unwrap();
        let y = chain(s, &x);
        let id = s.end_trace().unwrap();
        let g = s.last_graph().expect("the plan pass's graph");
        assert_eq!(g.nodes.len(), 4);
        s.release_trace(id).unwrap();
        s.free(y).unwrap();
    });
}

/// The traced generators' captures, on the card: model workloads (`docs/learnings/test-tiers.md`).
mod models {
    use super::*;
    use burn_tt::{Numerics, TtBackend};
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
    use tt_models::quant::WeightOptions;
    use tt_models::qwen35::Qwen35;
    use tt_tests::burn_device::{with_device, Config};

    /// Every graph the probe kept agrees with its oracle; how many captures and ops did.
    fn all_agree(name: &str) -> (usize, usize) {
        let kept = graph::take_graphs();
        graph::probe(false);
        assert!(!kept.is_empty(), "{name}: no capture kept");
        let mut ops = 0;
        for (i, (g, oracle)) in kept.iter().enumerate() {
            if let Err(d) = check_against(g, oracle) {
                let path = graph::dump(&format!("{name}_{i}"), g, &d);
                panic!(
                    "{name}, capture {i}: the graph disagrees ({}):\n{d}",
                    path.display()
                );
            }
            ops += g.nodes.len();
        }
        eprintln!(
            "{name}: {} captures, {ops} ops, every one agrees with its oracle",
            kept.len()
        );
        (kept.len(), ops)
    }

    fn config() -> Config {
        Config {
            tiles: Some(burn_tt::TileChoice::All),
            ..Config::default()
        }
    }

    #[test]
    #[cfg_attr(
        not(feature = "silicon"),
        ignore = "model workload, silicon tier: cargo xtask fetch-weights --model smollm2-1.7b-instruct, then cargo xtask silicon --release --filter step283_l2_graph"
    )]
    fn the_1_7b_s_captures_agree_with_the_oracle() {
        with_device(config(), |d| {
            let (model, _) = Llama::<TtBackend>::smollm2_1_7b_instruct(
                SMOLLM2_1_7B_INSTRUCT.layers,
                Precision::F32,
                &d,
            )
            .unwrap();
            let model = model.for_inference(Numerics::Performance, WeightOptions::default());
            graph::probe(true);
            let g =
                TracedGenerator::<_, TtBackend>::new(&model, &Shapes::new(128, &[64]), &d).unwrap();
            drop(g);
            let (captures, ops) = all_agree("smollm2_1_7b");
            assert!(captures >= 2 && ops > 200, "{captures} captures, {ops} ops");
        });
    }

    #[test]
    #[cfg_attr(
        not(feature = "silicon"),
        ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen3.5-4b, then cargo xtask silicon --release --filter step283_l2_graph"
    )]
    fn qwen3_5_s_first_layers_captures_agree_with_the_oracle() {
        with_device(config(), |d| {
            let (model, _) = Qwen35::<TtBackend>::qwen3_5_4b(4, Precision::F32, &d).unwrap();
            let model = model.with_bf16_weights();
            graph::probe(true);
            let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
            let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes, &d).unwrap();
            drop(g);
            all_agree("qwen3_5_4b_4_layers");
        });
    }
}
