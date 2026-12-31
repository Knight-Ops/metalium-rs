//! A joined op: several products submitted as one op whose parts stay ordered
//! (`graph::OpDesc::parts`, `docs/guide/mixture-of-experts.md`), the ordering
//! inside one op: a mixture-of-experts visit's
//! routed `gate` and `up` as one op (`Session::matmul_routed_many`), the case failed-approaches
//! records as "blocked, not killed" (planned residency read stale data when two products shared
//! one op).
//!
//! The claims:
//! - **Bit for bit:** each part's result is the product alone (`Session::matmul_routed`), for FP32,
//!   BF16, BFP8 and BFP4 weights, one row and several, `K` short and streamed, columns and rows
//!   (ADR 0005: each part keeps its own jobs and accumulation order).
//! - **Under residency and barrier pruning:** a toy MoE layer with its `gate` and `up` joined,
//!   captured plain (a plan pass) and planned for L1 residency, replays new inputs and new ids
//!   (chosen on the card) bit for bit as the unjoined layer runs fresh on them, one row (decode)
//!   and eight (a prompt chunk); its trace has fewer ops and runs between kept barriers than the
//!   unjoined layer's (`MEASURE` lines: the entries a visit before and after).
//! - **The model's layer (L3):** `tt_models::moe::routed_experts` with `gate` and
//!   `up` joined (`burn_tt::matmul_routed_pair`) is the unjoined layer bit for bit, eagerly and
//!   in a residency-planned capture, one token and five, on one card and on two with the experts
//!   dealt by expert, and on `burn_tt::Tt`'s fusion stream; fewer runs between kept barriers.
//!
//! Negative controls (`tensor::probe_joined_parts_aliased`: every part after the first writes the
//! first one's result from other units, so the parts depend on each other with no barrier):
//! - its declarations say so, and the submission is refused (`graph::OpDesc::part_conflict`);
//! - with that check off (`graph::probe_parts_undeclared`), the capture's check of the moves
//!   refuses the trace (`barriers::check_parts`, `TraceError::UnorderedParts`), naming the op;
//! - with both off (`barriers::probe_unchecked_parts`), the trace is kept and its result is wrong.

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Layout, Routed, Routes, TensorError};
use tt_kernels::trace::TraceError;
use tt_ttsim::fork_scope;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// `[rows, cols]` from `seed` stored in `format`, laid as `layout`.
fn weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    seed: u64,
    [rows, cols]: [usize; 2],
    format: TileFormat,
    layout: Layout,
) -> DramTensor {
    s.set_column_weights(layout == Layout::ByColumn).unwrap();
    let v = values(seed, rows * cols);
    let w = if format == TileFormat::FP32 {
        s.upload(&v, rows, cols).unwrap()
    } else if format == TileFormat::BF16 {
        let half: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        s.upload_bf16_weight(&half, rows, cols).unwrap()
    } else {
        let f = s.upload(&v, rows, cols).unwrap();
        let w = s
            .store_bfp(&f, BfpFormat::of(format).expect("a BFP format"))
            .unwrap();
        s.free(f).unwrap();
        w
    };
    s.set_column_weights(false).unwrap();
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Each row's three chosen experts of eight (rows repeat, share experts, and differ).
const IDS: [[u32; 3]; 12] = [
    [1, 4, 7],
    [0, 2, 4],
    [5, 6, 7],
    [3, 4, 5],
    [0, 2, 6],
    [1, 4, 7],
    [0, 3, 6],
    [2, 5, 7],
    [6, 1, 3],
    [7, 0, 2],
    [4, 5, 6],
    [1, 2, 3],
];

fn ids_rows(r: usize, t: usize) -> Vec<u32> {
    IDS[r..r + t].iter().flatten().copied().collect()
}

/// A toy MoE layer's routed part over `x`'s rows (ids rows `0..t`): `gate` and `up` (columns),
/// their product, `down` (rows), plus the residual `x`. `joined`: `gate` and `up` as one op.
#[allow(clippy::too_many_arguments)]
fn layer<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    gate: &DramTensor,
    up: &DramTensor,
    down: &DramTensor,
    di: &DramTensor,
    block: usize,
    joined: bool,
) -> DramTensor {
    use tt_kernels::tensor::Eltwise;
    let op = |kind| Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let rk = [0, 3];
    let (g, u) = match joined {
        true => {
            let mut gu = s
                .matmul_routed_many(
                    x,
                    &[gate, up],
                    &Routes {
                        ids: di,
                        row: rk[0],
                        k: rk[1],
                        block,
                        mode: Routed::Columns,
                    },
                    Fidelity::HiFi4,
                    Elem::F32,
                )
                .unwrap();
            let u = gu.pop().unwrap();
            (gu.pop().unwrap(), u)
        }
        false => {
            let mut routed = |b| {
                s.matmul_routed(
                    x,
                    b,
                    &Routes {
                        ids: di,
                        row: rk[0],
                        k: rk[1],
                        block,
                        mode: Routed::Columns,
                    },
                    Fidelity::HiFi4,
                    Elem::F32,
                )
                .unwrap()
            };
            (routed(gate), routed(up))
        }
    };
    let h = s.eltwise(op(tt_kernels::kind::MUL), &g, Some(&u)).unwrap();
    let y = s
        .matmul_routed(
            &h,
            down,
            &Routes {
                ids: di,
                row: rk[0],
                k: rk[1],
                block,
                mode: Routed::Rows,
            },
            Fidelity::HiFi4,
            Elem::F32,
        )
        .unwrap();
    let out = s.eltwise(op(tt_kernels::kind::ADD), &y, Some(x)).unwrap();
    for t in [g, u, h, y] {
        s.free(t).unwrap();
    }
    out
}

/// Each part of a joined routed op is the product alone, bit for bit: `gate` and `up` (columns)
/// and two `down`s (rows), for FP32, BF16, BFP8 and BFP4 weights, one row and five, `K` short and
/// streamed (1,024: a job holds its row's `A` in one slot, and the next job on its unit is another
/// part's of the same row). F32 results (ttsim refuses the BF16 result's pack, ttsim-divergence.md).
#[test]
fn a_joined_op_s_parts_are_each_product_alone_bit_for_bit() {
    with_session(|s| {
        let (block, experts) = (2usize, 8usize);
        let w = 32 * block;
        let mut cases = 0;
        for (format, layout, hidden) in [
            (TileFormat::FP32, Layout::Interleaved, 96usize),
            (TileFormat::BF16, Layout::ByColumn, 96),
            (TileFormat::BFP8, Layout::ByColumn, 96),
            (TileFormat::BFP4, Layout::ByColumn, 96),
            (TileFormat::BFP8, Layout::ByColumn, 1024),
        ] {
            for mode in [Routed::Columns, Routed::Rows] {
                let (shape, kdim) = match mode {
                    Routed::Columns => ([hidden, experts * w], hidden),
                    Routed::Rows => ([experts * w, hidden], 3 * w),
                };
                let b0 = weight(s, 11, shape, format, layout);
                let b1 = weight(s, 12, shape, format, layout);
                for t in [1usize, 5] {
                    let what = format!("{format:?} {mode:?} K {kdim}, {t} rows");
                    let di = s.upload_bits(&ids_rows(2, t), t, 3, Elem::I32).unwrap();
                    let a = s.upload(&values(40 + t as u64, t * kdim), t, kdim).unwrap();
                    let product = |s: &mut Session<_>, b: &DramTensor| {
                        let c = s
                            .matmul_routed(
                                &a,
                                b,
                                &Routes {
                                    ids: &di,
                                    row: 0,
                                    k: 3,
                                    block,
                                    mode,
                                },
                                Fidelity::HiFi4,
                                Elem::F32,
                            )
                            .unwrap();
                        let v = s.download_bits(&c).unwrap();
                        s.free(c).unwrap();
                        v
                    };
                    let alone = [product(s, &b0), product(s, &b1)];
                    let joined = s
                        .matmul_routed_many(
                            &a,
                            &[&b0, &b1],
                            &Routes {
                                ids: &di,
                                row: 0,
                                k: 3,
                                block,
                                mode,
                            },
                            Fidelity::HiFi4,
                            Elem::F32,
                        )
                        .unwrap();
                    assert_eq!(joined.len(), 2, "{what}: a result a product");
                    for (p, c) in joined.into_iter().enumerate() {
                        let v = s.download_bits(&c).unwrap();
                        assert_eq!(v, alone[p], "{what}: part {p} unlike its product alone");
                        assert!(v.iter().any(|&x| x != 0), "{what}: part {p}, a result");
                        s.free(c).unwrap();
                    }
                    assert_ne!(alone[0], alone[1], "{what}: the parts differ");
                    s.free(a).unwrap();
                    s.free(di).unwrap();
                    cases += 1;
                }
                s.free(b0).unwrap();
                s.free(b1).unwrap();
            }
        }
        println!("MEASURE joined ops: {cases} cases, each part bit for bit its product alone");
    });
}

/// What one capture of the layer was: its ops (pruned into runs between kept barriers) and the
/// ops captured before pruning.
struct Captured {
    runs: usize,
    ops: usize,
}

/// A toy MoE layer of `t` rows captured plain (a plan pass) and planned for L1 residency, with
/// `gate` and `up` joined or not, replaying the inputs after the first: each replay's result, and
/// what each capture holds.
#[allow(clippy::too_many_arguments)]
fn traced<T: tt_device::Transport>(
    s: &mut Session<T>,
    inputs: &[(Vec<f32>, Vec<u32>)],
    x: &DramTensor,
    di: &DramTensor,
    weights: [&DramTensor; 3],
    block: usize,
    joined: bool,
) -> [(Vec<Vec<u32>>, Captured); 2] {
    let [gate, up, down] = weights;
    let replays = |s: &mut Session<T>, id, out: &DramTensor| -> Vec<Vec<u32>> {
        let mut got = vec![bits(&s.download(out).unwrap())];
        for (xv, iv) in &inputs[1..] {
            s.write(x, xv).unwrap();
            s.write_bits(di, iv).unwrap();
            s.replay(id).unwrap();
            s.sync().unwrap();
            got.push(bits(&s.download(out).unwrap()));
        }
        got
    };
    let once = |s: &mut Session<T>, planned: bool| {
        s.write(x, &inputs[0].0).unwrap();
        s.write_bits(di, &inputs[0].1).unwrap();
        match planned {
            true => assert!(
                s.begin_trace_planned().unwrap(),
                "a plan with something resident"
            ),
            false => s.begin_trace_plan_pass().unwrap(),
        }
        let out = layer(s, x, gate, up, down, di, block, joined);
        let id = s.end_trace().unwrap();
        let ops = match s.last_barrier_prune() {
            Some(Ok(p)) => p.ops[0],
            _ => s.trace_ops(id).unwrap().len(),
        };
        let captured = Captured {
            runs: s.trace_ops(id).unwrap().len(),
            ops,
        };
        let got = replays(s, id, &out);
        s.release_trace(id).unwrap();
        s.free(out).unwrap();
        (got, captured)
    };
    let plain = once(s, false);
    let planned = once(s, true);
    [plain, planned]
}

/// The toy layer with `gate` and `up` joined, traced plain and planned for L1 residency (the
/// blocked case: planned residency read stale data when two products shared one op), replays new
/// inputs and new ids bit for bit as the unjoined layer runs fresh on them, one row (a decode
/// step) and eight (a prompt chunk). Its traces hold fewer ops, and fewer runs between kept
/// barriers (the profile's entries), than the unjoined layer's.
#[test]
fn a_planned_trace_with_a_joined_op_replays_as_the_layer_runs_unjoined() {
    with_session(|s| {
        let (hidden, block, experts) = (64usize, 2usize, 8usize);
        let w = 32 * block;
        let gate = weight(
            s,
            61,
            [hidden, experts * w],
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        let up = weight(
            s,
            62,
            [hidden, experts * w],
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        let down = weight(
            s,
            63,
            [experts * w, hidden],
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        for t in [1usize, 8] {
            let inputs: Vec<(Vec<f32>, Vec<u32>)> = [0usize, 3, 1, 4]
                .iter()
                .map(|&r| (values(70 + r as u64, t * hidden), ids_rows(r, t)))
                .collect();
            let x = s.upload(&inputs[0].0, t, hidden).unwrap();
            let di = s.upload_bits(&inputs[0].1, t, 3, Elem::I32).unwrap();
            // Fresh, unjoined: the oracle (the layer as it ran before the joined op).
            let mut fresh = Vec::new();
            for (xv, iv) in &inputs {
                s.write(&x, xv).unwrap();
                s.write_bits(&di, iv).unwrap();
                let out = layer(s, &x, &gate, &up, &down, &di, block, false);
                fresh.push(bits(&s.download(&out).unwrap()));
                s.free(out).unwrap();
            }
            assert_ne!(fresh[0], fresh[1], "new ids, another result");
            // Fresh, joined: the same bits.
            s.write(&x, &inputs[0].0).unwrap();
            s.write_bits(&di, &inputs[0].1).unwrap();
            let out = layer(s, &x, &gate, &up, &down, &di, block, true);
            assert_eq!(
                bits(&s.download(&out).unwrap()),
                fresh[0],
                "{t} rows: fresh, joined"
            );
            s.free(out).unwrap();
            let weights = [&gate, &up, &down];
            let [(plain, plain_cap), (planned, planned_cap)] =
                traced(s, &inputs, &x, &di, weights, block, true);
            assert_eq!(plain, fresh, "{t} rows: the joined layer's plain trace");
            assert_eq!(planned, fresh, "{t} rows: the joined layer's planned trace");
            let [(plain_u, plain_u_cap), (planned_u, planned_u_cap)] =
                traced(s, &inputs, &x, &di, weights, block, false);
            assert_eq!(plain_u, fresh, "{t} rows: the unjoined layer's plain trace");
            assert_eq!(
                planned_u, fresh,
                "{t} rows: the unjoined layer's planned trace"
            );
            for (what, joined, unjoined) in [
                ("plain", &plain_cap, &plain_u_cap),
                ("planned", &planned_cap, &planned_u_cap),
            ] {
                println!(
                    "MEASURE joined ops: toy MoE layer, {t} rows, {what} trace: joined {} ops in \
                     {} runs, unjoined {} ops in {} runs",
                    joined.ops, joined.runs, unjoined.ops, unjoined.runs
                );
                assert!(
                    joined.ops < unjoined.ops,
                    "{t} rows, {what}: the joined op is one op, and `x` packed once"
                );
                assert!(
                    joined.runs < unjoined.runs,
                    "{t} rows, {what}: fewer runs between kept barriers"
                );
            }
            s.free(x).unwrap();
            s.free(di).unwrap();
        }
        for t in [gate, up, down] {
            s.free(t).unwrap();
        }
    });
}

/// **Negative controls:** a joined op whose parts depend on each other across units (every part
/// after the first writes the first one's result, `tensor::probe_joined_parts_aliased`) is refused
/// at submission by what its parts declare; with that check off, the trace is refused at the
/// capture's end by what its parts move, naming the op; with both off, the trace is kept and its
/// result is wrong. Off again, the joined op is its products alone.
#[test]
fn a_joined_op_whose_parts_depend_is_refused_or_caught() {
    with_session(|s| {
        let (hidden, block, experts) = (64usize, 2usize, 8usize);
        let w = 32 * block;
        let gate = weight(
            s,
            61,
            [hidden, experts * w],
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        let up = weight(
            s,
            62,
            [hidden, experts * w],
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        let x = s.upload(&values(5, hidden), 1, hidden).unwrap();
        let di = s.upload_bits(&ids_rows(0, 1), 1, 3, Elem::I32).unwrap();
        let joined = |s: &mut Session<_>| {
            s.matmul_routed_many(
                &x,
                &[&gate, &up],
                &Routes {
                    ids: &di,
                    row: 0,
                    k: 3,
                    block,
                    mode: Routed::Columns,
                },
                Fidelity::HiFi4,
                Elem::F32,
            )
        };
        let gate_alone = {
            let c = s
                .matmul_routed(
                    &x,
                    &gate,
                    &Routes {
                        ids: &di,
                        row: 0,
                        k: 3,
                        block,
                        mode: Routed::Columns,
                    },
                    Fidelity::HiFi4,
                    Elem::F32,
                )
                .unwrap();
            let v = s.download_bits(&c).unwrap();
            s.free(c).unwrap();
            v
        };
        tt_kernels::tensor::probe_joined_parts_aliased(true);
        // 1. Declared: refused at submission.
        match joined(s) {
            Err(TensorError::Shape(why)) => {
                assert!(why.contains("part 1 writes"), "{why}");
                println!("MEASURE joined ops: refused at submission: {why}");
            }
            other => panic!(
                "a joined op whose parts depend was submitted: {:?}",
                other.map(|v| v.len())
            ),
        }
        // 2. Undeclared: the capture's check of the moves refuses the trace.
        tt_kernels::graph::probe_parts_undeclared(true);
        s.begin_trace().unwrap();
        let outs = joined(s).unwrap();
        match s.end_trace() {
            Err(TensorError::Trace(TraceError::UnorderedParts(why))) => {
                assert!(
                    why.contains("op 1") && why.contains("routed matmul"),
                    "{why}"
                );
                assert!(why.contains("written by parts [0, 1]"), "{why}");
                println!("MEASURE joined ops: refused at the capture's end: {why}");
            }
            other => panic!("a trace whose joined op's parts race was kept: {other:?}"),
        }
        for c in outs {
            s.free(c).unwrap();
        }
        // 3. Neither check: kept, and wrong. The second part writes the first one's result, so
        // its own is never written. Which part's bytes the first result ends with is a race
        // (whichever unit writes last: it moved with the mover's timing, 385bc77), so the
        // control reads the second result, against `up`'s product computed only now (no earlier
        // run left it where the second result lies).
        tt_kernels::barriers::probe_unchecked_parts(true);
        s.begin_trace().unwrap();
        let outs = joined(s).unwrap();
        let id = s.end_trace().unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        let second = s.download_bits(&outs[1]).unwrap();
        s.release_trace(id).unwrap();
        for c in outs {
            s.free(c).unwrap();
        }
        let up_alone = {
            let c = s
                .matmul_routed(
                    &x,
                    &up,
                    &Routes {
                        ids: &di,
                        row: 0,
                        k: 3,
                        block,
                        mode: Routed::Columns,
                    },
                    Fidelity::HiFi4,
                    Elem::F32,
                )
                .unwrap();
            let v = s.download_bits(&c).unwrap();
            s.free(c).unwrap();
            v
        };
        assert_ne!(
            second, up_alone,
            "the kept trace's second result is its product's"
        );
        // Off again: each part its product alone.
        for off in [
            tt_kernels::tensor::probe_joined_parts_aliased,
            tt_kernels::graph::probe_parts_undeclared,
            tt_kernels::barriers::probe_unchecked_parts,
        ] {
            off(false);
        }
        let outs = joined(s).unwrap();
        assert_eq!(
            s.download_bits(&outs[0]).unwrap(),
            gate_alone,
            "off again: gate alone"
        );
        for c in outs {
            s.free(c).unwrap();
        }
        for t in [gate, up, x, di] {
            s.free(t).unwrap();
        }
    });
}

/// What the model's MoE layer made, and the trace it was captured in: its bits eagerly and in the
/// capture's first run, the routed product calls it made eagerly, and the trace's ops (runs
/// between kept barriers) and its units' stream entries.
#[cfg(not(feature = "silicon"))]
struct Visit {
    eager: Vec<u32>,
    traced: Vec<u32>,
    routed_calls: u64,
    ops: usize,
    entries: usize,
    /// Captures the step took: 2 where it was planned for residency (the plan pass and the
    /// planned capture), 3 where the planned one was refused and captured plainly again.
    captures: u64,
}

/// The model's MoE layer (`tt_models::inkling::moe_experts`: the routed form, the halves' layout)
/// on `t` tokens, with `gate` and `up` joined or not (`tt_models::moe::probe::set_joined`): run
/// eagerly, and captured as a decoder's step is (`burn_tt::SharedStateTraces`, planned for L1
/// residency where the device plans).
#[cfg(not(feature = "silicon"))]
fn moe_visit(
    d: &burn_tt::TtDevice,
    model: &tt_models::inkling::Inkling<burn_tt::TtBackend>,
    cfg: &tt_models::inkling::InklingConfig,
    t: usize,
    joined: bool,
) -> Visit {
    use burn::tensor::{Int, Tensor, TensorData, TensorPrimitive};
    use tt_models::inkling::{moe_experts, Routing};
    type B = burn_tt::TtBackend;
    tt_models::moe::probe::set_joined(joined);
    let x_host = tt_tests::tp::fractions(23, t * cfg.hidden);
    let w_host = tt_tests::tp::fractions(24, t * 2);
    let flat: Vec<i32> = CHOSEN[..t].iter().flatten().copied().collect();
    let float = |x: Tensor<B, 2>| match x.into_primitive() {
        TensorPrimitive::Float(p) => p,
        TensorPrimitive::QFloat(_) => unreachable!("a float tensor"),
    };
    let layer = |x: Tensor<B, 2>| {
        let routing = Routing {
            ids: Tensor::<B, 2, Int>::from_data(TensorData::new(flat.clone(), [t, 2]), d),
            weights: Tensor::<B, 2>::from_data(TensorData::new(w_host.clone(), [t, 2]), d),
            experts: cfg.experts,
        };
        moe_experts(cfg, model.moe(0), None, x, &routing)
    };
    let x = Tensor::<B, 2>::from_data(TensorData::new(x_host, [t, cfg.hidden]), d);
    let (eager, report) =
        burn_tt::with_report(|| bits(&layer(x.clone()).into_data().to_vec::<f32>().unwrap()));
    let routed_calls = report.op("matmul_routed").map_or(0, |s| s.calls);
    let state = float(Tensor::<B, 2>::zeros([1, 32], d));
    let mut set = burn_tt::SharedStateTraces::<usize>::new(vec![state.clone()]).unwrap();
    // The two forms' graphs differ: each its own residency plan.
    set.set_plan_scope(u64::from(joined));
    let input = float(x);
    let before = burn_tt::probe_captures(*d).unwrap();
    let out = set
        .capture(t, &[&input], || {
            let y = layer(Tensor::<B, 2>::from_primitive(TensorPrimitive::Float(
                input.clone(),
            )));
            let kept = Tensor::<B, 2>::from_primitive(TensorPrimitive::Float(state.clone()))
                .add_scalar(0.0);
            (vec![float(y)], vec![float(kept)])
        })
        .unwrap();
    let captures = burn_tt::probe_captures(*d).unwrap() - before;
    let traced = bits(out[0].as_f32().unwrap());
    let ops = set.get(t).unwrap().ops().unwrap();
    let entries = ops
        .iter()
        .flat_map(|o| &o.entries)
        .map(ExactSizeIterator::len)
        .sum();
    tt_models::moe::probe::set_joined(true);
    Visit {
        eager,
        traced,
        routed_calls,
        ops: ops.len(),
        entries,
        captures,
    }
}

/// Experts 0..4 are card 0's, 4..8 card 1's; tokens 0 and 4 alike.
#[cfg(not(feature = "silicon"))]
const CHOSEN: [[i32; 2]; 5] = [[0, 3], [5, 6], [1, 6], [2, 4], [0, 3]];

/// The slice's L3 proof on the model's own MoE layer (`tt_models::moe::routed_experts`, the joined
/// form on by default): `gate` and `up` as one joined op are bit for bit the two products, eagerly
/// and traced (planned for residency), one token (decode) and five (a prompt chunk), on one card
/// (the halves' layout: two halves' `gate` and `up`, 4 routed calls a visit against 6) and on two
/// cards with the experts dealt by expert (each card's half of both as one op, 2 calls against 3),
/// against the one card's unjoined layer. Its decode traces take fewer runs between kept barriers
/// (the profile's entries a replay pays for), its chunk traces as many; their units' stream entries
/// are printed (`MEASURE`): the joined op may add a routed rows' break (an empty list) where a
/// unit's next job is another row's.
#[cfg(not(feature = "silicon"))]
#[test]
fn the_models_moe_layer_with_gate_and_up_joined_is_the_unjoined_layer_bit_for_bit() {
    use burn_flex::{Flex, FlexDevice};
    use tt_models::inkling::{Inkling, InklingConfig, TOY};
    type B = burn_tt::TtBackend;
    let cfg = InklingConfig {
        experts: 8,
        top_k: 2,
        expert_ff: 64,
        expert_halves: true,
        ..TOY
    }
    .prelude(1);
    // Host work while other tests fork: under `outside_fork`, so no fork lands inside it.
    let host = tt_ttsim::outside_fork(|| Inkling::<Flex>::new(&cfg, &FlexDevice));
    let file = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step310_moe_{}.bin", std::process::id()));
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    };
    let compare = |what: &str, t: usize, joined: &Visit, unjoined: &Visit, calls: [u64; 2]| {
        assert_eq!(joined.eager, unjoined.eager, "{what}, {t} tokens: eager");
        assert_eq!(
            joined.traced, unjoined.eager,
            "{what}, {t} tokens: joined, traced"
        );
        assert_eq!(
            unjoined.traced, unjoined.eager,
            "{what}, {t} tokens: unjoined, traced"
        );
        assert!(unjoined.eager.iter().any(|&w| w != 0), "{what}: a result");
        assert_eq!(
            [joined.captures, unjoined.captures],
            [2, 2],
            "{what}, {t} tokens: each capture planned for residency, and its plan applied"
        );
        assert_eq!(
            [joined.routed_calls, unjoined.routed_calls],
            calls,
            "{what}, {t} tokens: routed calls"
        );
        // Fewer runs at a decode step; at a prompt chunk no more. Since residency's slot gap
        // (f97b3d8) the unjoined chunk keeps no barrier the joined op saved (one card 22 -> 18
        // runs, two cards 14 -> 12, as the joined op's), and the joined chunk's rows' breaks add
        // entries (one card 581 against 567, two 431 against 405).
        assert!(
            joined.ops < unjoined.ops || t > 1 && joined.ops == unjoined.ops,
            "{what}, {t} tokens: joined {} runs ({} stream entries), unjoined {} runs ({})",
            joined.ops,
            joined.entries,
            unjoined.ops,
            unjoined.entries
        );
        println!(
            "MEASURE joined ops: {what}, the model's MoE layer of {t} tokens traced: joined {} runs \
             between kept barriers ({} stream entries); unjoined {} runs ({} stream entries)",
            joined.ops, joined.entries, unjoined.ops, unjoined.entries
        );
    };
    tt_tests::burn_device::with_device(config, |d| {
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        let model = host.copied_to::<B>(&d);
        let mut oracle = Vec::new();
        for t in [1usize, 5] {
            let unjoined = moe_visit(&d, &model, &cfg, t, false);
            let joined = moe_visit(&d, &model, &cfg, t, true);
            compare("one card", t, &joined, &unjoined, [4, 6]);
            oracle.extend(unjoined.eager);
        }
        let words: Vec<u8> = oracle.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&file, words).unwrap();
    });
    let oracle: Vec<u32> = std::fs::read(&file)
        .unwrap()
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let _ = std::fs::remove_file(&file);
    if let Err(e) = fork_scope(|| {
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        let model = host.copied_to::<B>(&d).place_experts().expect("dealt");
        let mut at = 0;
        for t in [1usize, 5] {
            let unjoined = moe_visit(&d, &model, &cfg, t, false);
            let joined = moe_visit(&d, &model, &cfg, t, true);
            let n = unjoined.eager.len();
            assert_eq!(
                unjoined.eager,
                oracle[at..at + n],
                "two cards, {t} tokens: one card's"
            );
            at += n;
            compare("two cards", t, &joined, &unjoined, [2, 3]);
        }
    }) {
        panic!("{e}");
    }
}

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
#[cfg(not(feature = "silicon"))]
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

/// The tensor-parallel engine over ttsim's two chips, attached as Burn device 0 (`step302`'s).
#[cfg(not(feature = "silicon"))]
fn attach_tp() -> burn_tt::AttachGuard {
    use tt_ttsim::{LibTtsim, Simulator};
    burn_tt::attach(burn_tt::TtDevice::new(0), |serve| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path())
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let mut s = Session::open(
                    tt_device::Device::open(t).unwrap(),
                    tt_firmware_images::ROLES,
                    TileChoice::Count(12),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let t = |x| tt_isa::eth::Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| tt_kernels::link::Link { a: t(a), b: t(b) });
        let mesh = tt_kernels::mesh::Mesh::new(
            sessions.try_into().ok().unwrap(),
            links,
            tt_firmware_images::ETH_E1,
        )
        .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let mut engine = burn_tt::tp::TpEngine::new(
            mesh,
            tt_kernels::matmul::SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            1024,
        )?;
        serve.serve(&mut engine);
        Ok(())
    })
    .unwrap()
}

/// On `burn_tt::Tt` (burn-fusion over `TtBackend`, what the model's benches run) the joined pair is
/// a custom op of two outputs in the fusion stream: the model's MoE layer with `gate` and `up`
/// joined there is the unjoined layer on `Tt` and on `TtBackend` bit for bit, one token and five.
#[cfg(not(feature = "silicon"))]
#[test]
fn in_the_fusion_stream_the_joined_layer_is_the_unjoined_layer_bit_for_bit() {
    use burn::tensor::{backend::Backend, Int, Tensor, TensorData};
    use burn_flex::{Flex, FlexDevice};
    use tt_models::inkling::{moe_experts, Inkling, InklingConfig, Routing, TOY};
    fn layer<B: Backend>(
        model: &Inkling<B>,
        cfg: &InklingConfig,
        d: &B::Device,
        t: usize,
        joined: bool,
    ) -> Vec<u32> {
        tt_models::moe::probe::set_joined(joined);
        let x = Tensor::<B, 2>::from_data(
            TensorData::new(tt_tests::tp::fractions(23, t * cfg.hidden), [t, cfg.hidden]),
            d,
        );
        let flat: Vec<i32> = CHOSEN[..t].iter().flatten().copied().collect();
        let routing = Routing {
            ids: Tensor::<B, 2, Int>::from_data(TensorData::new(flat, [t, 2]), d),
            weights: Tensor::<B, 2>::from_data(
                TensorData::new(tt_tests::tp::fractions(24, t * 2), [t, 2]),
                d,
            ),
            experts: cfg.experts,
        };
        let y = moe_experts(cfg, model.moe(0), None, x, &routing);
        let out = bits(&y.into_data().to_vec::<f32>().unwrap());
        tt_models::moe::probe::set_joined(true);
        out
    }
    let cfg = InklingConfig {
        experts: 8,
        top_k: 2,
        expert_ff: 64,
        expert_halves: true,
        ..TOY
    }
    .prelude(1);
    let host = tt_ttsim::outside_fork(|| Inkling::<Flex>::new(&cfg, &FlexDevice));
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let plain = host.copied_to::<burn_tt::TtBackend>(&d);
        let fused = host.copied_to::<burn_tt::Tt>(&d);
        for t in [1usize, 5] {
            let want = layer(&plain, &cfg, &d, t, false);
            assert!(want.iter().any(|&w| w != 0), "{t} tokens: a result");
            // Every thread's report (the fusion stream runs its custom ops where it executes);
            // this forked child runs nothing else.
            burn_tt::report_reset();
            let got = layer(&fused, &cfg, &d, t, true);
            let report = burn_tt::report();
            assert_eq!(
                got, want,
                "{t} tokens: joined on Tt against TtBackend's unjoined"
            );
            assert_eq!(
                report.op("matmul_routed").map_or(0, |s| s.calls),
                4,
                "{t} tokens: the halves' two joined pairs and two downs, on the card"
            );
            assert_eq!(
                layer(&fused, &cfg, &d, t, false),
                want,
                "{t} tokens: unjoined on Tt"
            );
        }
    });
}
