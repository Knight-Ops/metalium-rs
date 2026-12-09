//! A joined op: several products submitted as one op whose parts stay ordered
//! (`graph::OpDesc::parts`, `docs/plans/inkling-vertical-slice.md`), the L2 half of G0b's "ordering
//! inside one op" and the first step of Inkling's vertical slice: a mixture-of-experts visit's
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
use tt_kernels::tensor::{DramTensor, Elem, Layout, Routed, TensorError};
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
                    di,
                    rk,
                    block,
                    Routed::Columns,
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
                    di,
                    rk,
                    block,
                    Routed::Columns,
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
            di,
            rk,
            block,
            Routed::Rows,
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
                                &di,
                                [0, 3],
                                block,
                                mode,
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
                            &di,
                            [0, 3],
                            block,
                            mode,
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
                &di,
                [0, 3],
                block,
                Routed::Columns,
                Fidelity::HiFi4,
                Elem::F32,
            )
        };
        let gate_alone = {
            let c = s
                .matmul_routed(
                    &x,
                    &gate,
                    &di,
                    [0, 3],
                    block,
                    Routed::Columns,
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
        // 3. Neither check: kept, and wrong (the first part's result is the second's).
        tt_kernels::barriers::probe_unchecked_parts(true);
        s.begin_trace().unwrap();
        let outs = joined(s).unwrap();
        let id = s.end_trace().unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        let got = s.download_bits(&outs[0]).unwrap();
        assert_ne!(got, gate_alone, "the racing parts' result went unseen");
        s.release_trace(id).unwrap();
        for c in outs {
            s.free(c).unwrap();
        }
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
