//! Packed twins (`docs/learnings/performance-log.md`): **every one-row result writes its packed twin**
//! (`tt_kernels::tensor::row_twins`, on by default). A packed twin is the row as
//! `tensor::pack_row` lays it out, what a product's packed `A` and a norm's statistic read
//! (`step207_packed_twin`). Before E1 four producers wrote none, so a `pack_row` entry followed
//! each before its product: a native repack's one-row result (a `cat` of rows, a row view of a
//! several-row result), a reducing chain's one-row result (its twin was sized by its operands'
//! rows), and a constant one-row `A` (a parameter, packed again at every replay).
//!
//! The claims, on ttsim (eight units):
//! - **The twin is the packing.** For a `cat` of two `[1, 2304]` rows (`repack_many`), a row view
//!   of a `[4, 2304]` product (`repack`), a reducing chain (`x w` summed over 4 rows) and a
//!   constant operand, the twin equals `pack_row` of the row byte for byte.
//! - **Its readers pack nothing, and are the old path's bits.** The product of each (and the
//!   row view's RMS norm) runs no transfer packet, and equals the same with `row_twins` off (each
//!   reader packing first) bit for bit.
//! - **Traced, no `pack_row` op.** Each captured with its product holds no `pack_row` op (with
//!   the knob off it holds one), and its replays over new inputs are the ops run fresh. A constant
//!   is packed once, outside the capture: the trace reads its twin. Under a residency plan
//!   (`Session::set_residency`) the twin is resident, its face-row writes rewritten with the
//!   plan's other moves, and the planned capture's replays (product and norm) are the ops fresh.
//! - **A constant's twin follows its writes.** A trace input that is also a product's `A` (a
//!   constant to the capture), written between replays: each replay reads the new row's packing.
//!   Written in place by a later capture (a training step's update): packed again before every
//!   replay. Written in place in the capture that read its twin: the capture is refused by name.
//! - **Negative control.** The twin's writes taken one face row off
//!   (`tensor::probe_twin_row_shift`) make the twin differ from `pack_row` and the product's bits
//!   differ from the old path's.
//! - **Models** (`burn_tt::Tt`, traced, against `TtBackend` eagerly, bit for bit): a toy of
//!   Inkling's gate and residual mix (`tt_models::inkling::attention_residual` with a one-row
//!   constant query and three queries read as row views into products, then the gate's
//!   `cat([unit(x), unit(m)])` into its down projection), and a toy of the SmolLM2-1.7B's
//!   attention output (`out.swap_dims(1, 2).reshape([n, t, heads hd])` into `o_proj`). Their
//!   entries and packed rows with the knob on and off are printed (MEASURE).

#![cfg(not(feature = "silicon"))]

use burn::tensor::module::attention;
use burn::tensor::{Tensor, TensorData};
use burn_tensor::ops::AttentionModuleOptions;
use burn_tt::storage::{StorageBackend, StorageFormat, TensorStorageExt};
use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::chain::{self, Chain, Link, Src, SUM_ROWS};
use tt_kernels::tensor::{self, DramTensor, Eltwise};
use tt_kernels::trace::OpRecord;
use tt_tests::tp::fractions;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const K: usize = 2304;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 61 {
                7 => -0.0,
                19 => f32::from_bits(0x0000_0321),
                _ => ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0,
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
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
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn download<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    bits(&s.download(t).unwrap())
}

fn matmul<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    w: &DramTensor,
) -> DramTensor {
    s.matmul_dram(
        a,
        false,
        w,
        false,
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        1 << 40,
    )
    .unwrap()
}

fn product<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    w: &DramTensor,
) -> Vec<u32> {
    let p = matmul(s, a, w);
    let v = download(s, &p);
    s.free(p).unwrap();
    v
}

fn norm<T: tt_device::Transport>(s: &mut Session<T>, a: &DramTensor) -> Vec<u32> {
    let r = s.rms_norm(a, None, 1e-5).unwrap();
    let v = download(s, &r);
    s.free(r).unwrap();
    v
}

/// `x * w` summed over 4 rows: a reducing chain (a depthwise convolution's window at a decode
/// row), `[4, K]` operands to a `[1, K]` result.
fn window() -> Eltwise {
    let links = vec![
        Link::new(kind::MUL, [0.0, 0.0], vec![Src::Input(0), Src::Input(1)]),
        Link::new(SUM_ROWS, [4.0, 0.0], vec![Src::Link(0)]),
    ];
    Eltwise {
        kind: chain::intern(Chain::new(2, links).unwrap()).unwrap(),
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// The operands a case reads: written between replays (`inputs`), and kept.
struct Operands {
    inputs: Vec<DramTensor>,
    kept: Vec<DramTensor>,
}

const CASES: [&str; 3] = ["cat", "row view", "reducing chain"];

fn operands<T: tt_device::Transport>(s: &mut Session<T>, case: &str, seed: u64) -> Operands {
    match case {
        "cat" => Operands {
            inputs: vec![
                s.upload(&values(seed, K), 1, K).unwrap(),
                s.upload(&values(seed + 1, K), 1, K).unwrap(),
            ],
            kept: vec![],
        },
        "row view" => Operands {
            inputs: vec![s.upload(&values(seed, 4 * 64), 4, 64).unwrap()],
            kept: vec![s.upload(&values(77, 64 * K), 64, K).unwrap()],
        },
        _ => Operands {
            inputs: vec![s.upload(&values(seed, 4 * K), 4, K).unwrap()],
            kept: vec![s.upload(&values(78, 4 * K), 4, K).unwrap()],
        },
    }
}

/// The case's one-row result.
fn row<T: tt_device::Transport>(s: &mut Session<T>, case: &str, o: &Operands) -> DramTensor {
    match case {
        "cat" => {
            let sources: Vec<_> = (0..2 * K).map(|c| (c / K, [0, c % K])).collect();
            let [x, m] = [&o.inputs[0], &o.inputs[1]];
            s.repack_many(&[x, m], &sources, [1, 2 * K]).unwrap()
        }
        "row view" => {
            // Row 2 of a `[4, K]` product: a message's row view of a `[nq, K]` result.
            let p = matmul(s, &o.inputs[0], &o.kept[0]);
            let sources: Vec<_> = (0..K).map(|c| [2, c]).collect();
            let r = s.repack(&p, &sources, [1, K]).unwrap();
            s.free(p).unwrap();
            r
        }
        _ => s.eltwise(window(), &o.inputs[0], Some(&o.kept[0])).unwrap(),
    }
}

/// New values in the case's inputs, in place, between runs.
fn rewrite<T: tt_device::Transport>(s: &mut Session<T>, o: &Operands, seed: u64) {
    for (n, t) in o.inputs.iter().enumerate() {
        let len = t.rows * t.cols;
        s.write(t, &values(seed + n as u64, len)).unwrap();
    }
}

fn free_operands<T: tt_device::Transport>(s: &mut Session<T>, o: Operands) {
    for t in o.inputs.into_iter().chain(o.kept) {
        s.free(t).unwrap();
    }
}

/// A trace's ops that pack a row: a `pack_row` op, a joined op's part, or an op whose lists
/// include a packed row's (the capture queues a reducing chain's lists and the next product's
/// packing as one op).
fn packs(ops: &[OpRecord]) -> usize {
    ops.iter()
        .filter(|o| {
            o.desc.name == "pack_row"
                || o.desc.parts.iter().any(|p| p.name == "pack_row")
                || o.what.contains("packed row")
        })
        .count()
}

fn assert_twin_is_the_packing<T: tt_device::Transport>(
    s: &mut Session<T>,
    y: &DramTensor,
    what: &str,
) {
    let twin = s
        .packed_twin(y)
        .unwrap_or_else(|| panic!("{what}: a twin"))
        .clone();
    let packed = s.pack_row(y).unwrap();
    let want = download(s, &packed);
    // `[K / 32, 32]`, its rows the row's tiles' data rows (the padding rows past are not read).
    assert_eq!(download(s, &twin), want, "{what}: the twin is pack_row's");
    s.free(packed).unwrap();
}

/// Claims one and two, and the negative control.
#[test]
fn every_one_row_result_writes_the_packing_its_readers_read() {
    with_session(|s| {
        for case in CASES {
            let o = operands(s, case, 10);
            let y = row(s, case, &o);
            let w_rows = s.upload(&values(6, y.cols * 64), y.cols, 64).unwrap();
            assert_twin_is_the_packing(s, &y, case);
            let before = s.dataflow_stats().transfer_packets;
            let p = product(s, &y, &w_rows);
            let r = (case == "row view").then(|| norm(s, &y));
            assert_eq!(
                s.dataflow_stats().transfer_packets,
                before,
                "{case}: the readers packed nothing"
            );
            // The old path: no twin, each reader packs.
            tensor::set_row_twins(false);
            let y0 = row(s, case, &o);
            assert!(s.packed_twin(&y0).is_none(), "{case}: knob off, no twin");
            let before = s.dataflow_stats().transfer_packets;
            let p0 = product(s, &y0, &w_rows);
            let r0 = (case == "row view").then(|| norm(s, &y0));
            assert!(
                s.dataflow_stats().transfer_packets > before,
                "{case}: knob off, the readers pack"
            );
            tensor::set_row_twins(true);
            assert_eq!(download(s, &y), download(s, &y0), "{case}: the row");
            assert_eq!((&p, &r), (&p0, &r0), "{case}: twin against packing");
            assert!(p.iter().any(|&v| v != 0), "{case}: a product");
            // Negative control: the twin's rows one face row off.
            tensor::probe_twin_row_shift(true);
            let off = row(s, case, &o);
            tensor::probe_twin_row_shift(false);
            let twin = s.packed_twin(&off).expect("a twin").clone();
            let packed = s.pack_row(&off).unwrap();
            assert_ne!(
                download(s, &twin),
                download(s, &packed),
                "{case}: a shifted twin went unseen"
            );
            assert_ne!(
                product(s, &off, &w_rows),
                p0,
                "{case}: the shifted twin's product"
            );
            for t in [y, y0, off, packed, w_rows] {
                s.free(t).unwrap();
            }
            free_operands(s, o);
            println!("MEASURE row twins: {case}: the twin is pack_row's; product bit for bit");
        }
    });
}

/// Claim three for the producers: captured with the product, no `pack_row`; replays as fresh.
#[test]
fn a_captured_row_twin_replays_with_no_pack() {
    with_session(|s| {
        for case in CASES {
            for on in [true, false] {
                tensor::set_row_twins(on);
                let what = format!("{case}, row twins {on}");
                let o = operands(s, case, 10);
                let cols = if case == "cat" { 2 * K } else { K };
                let w = s.upload(&values(6, cols * 64), cols, 64).unwrap();
                let mut fresh = Vec::new();
                for seed in [10u64, 20, 30] {
                    rewrite(s, &o, seed);
                    let y = row(s, case, &o);
                    fresh.push(product(s, &y, &w));
                    s.free(y).unwrap();
                }
                rewrite(s, &o, 10);
                s.begin_trace().unwrap();
                let y = row(s, case, &o);
                let p = matmul(s, &y, &w);
                s.free(y).unwrap();
                let id = s.end_trace().unwrap();
                let ops = s.trace_ops(id).unwrap();
                assert_eq!(packs(ops), usize::from(!on), "{what}: the trace's packs");
                let mut got = vec![download(s, &p)];
                for seed in [20u64, 30] {
                    rewrite(s, &o, seed);
                    s.replay(id).unwrap();
                    s.sync().unwrap();
                    got.push(download(s, &p));
                }
                assert_eq!(got, fresh, "{what}: the capture and its replays");
                s.release_trace(id).unwrap();
                for t in [p, w] {
                    s.free(t).unwrap();
                }
                free_operands(s, o);
            }
        }
        tensor::set_row_twins(true);
    });
}

/// Claim three under a residency plan: the producer's face-row writes into its twin are
/// rewritten with every other move of a resident tensor (`residency::Applied::rewrite`), so the
/// planned capture's replays are the ops run fresh.
#[test]
fn a_planned_capture_s_row_twin_replays_as_fresh() {
    with_session(|s| {
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        for case in CASES {
            let o = operands(s, case, 10);
            let cols = if case == "cat" { 2 * K } else { K };
            let w = s.upload(&values(6, cols * 64), cols, 64).unwrap();
            let step = |s: &mut Session<_>| {
                let y = row(s, case, &o);
                let p = matmul(s, &y, &w);
                let r = s.rms_norm(&y, None, 1e-5).unwrap();
                s.free(y).unwrap();
                (p, r)
            };
            let mut fresh = Vec::new();
            for seed in [10u64, 20] {
                rewrite(s, &o, seed);
                let (p, r) = step(s);
                fresh.push((download(s, &p), download(s, &r)));
                s.free(p).unwrap();
                s.free(r).unwrap();
            }
            rewrite(s, &o, 10);
            s.begin_trace_plan_pass().unwrap();
            let (p, r) = step(s);
            let pass = s.end_trace().unwrap();
            // The resident tensors' tiles: the twin is `ceil(cols / 1024)` tiles.
            let resident: Vec<usize> = s.probe_last_plan().map_or(Vec::new(), |a| {
                a.plan
                    .resident()
                    .map(|t| a.graph.tensors[t].tiles)
                    .collect()
            });
            assert!(
                resident.contains(&cols.div_ceil(1024)),
                "{case}: the twin resident ({resident:?} tiles)"
            );
            s.free(p).unwrap();
            s.free(r).unwrap();
            assert!(
                s.begin_trace_planned().unwrap(),
                "{case}: a plan with resident tensors"
            );
            let (p, r) = step(s);
            let id = s.end_trace().unwrap();
            assert_eq!(
                packs(s.trace_ops(id).unwrap()),
                0,
                "{case}: planned, no pack"
            );
            let mut got = Vec::new();
            for seed in [10u64, 20] {
                rewrite(s, &o, seed);
                s.replay(id).unwrap();
                s.sync().unwrap();
                got.push((download(s, &p), download(s, &r)));
            }
            assert_eq!(got, fresh, "{case}: the planned capture's replays");
            println!("MEASURE row twins: {case}: planned capture, resident tensors of {resident:?} tiles");
            s.release_trace(id).unwrap();
            s.release_trace(pass).unwrap();
            for t in [p, r, w] {
                s.free(t).unwrap();
            }
            free_operands(s, o);
        }
    });
}

/// Claims three and four for a constant `A`.
#[test]
fn a_constant_is_packed_once_and_follows_its_writes() {
    with_session(|s| {
        let w = s.upload(&values(6, K * 64), K, 64).unwrap();
        let q = s.upload(&values(40, K), 1, K).unwrap();
        let fresh = |s: &mut Session<_>, seed: u64| {
            let x = s.upload(&values(seed, K), 1, K).unwrap();
            let v = product(s, &x, &w);
            s.free(x).unwrap();
            v
        };
        // Knob off: the trace packs the constant.
        tensor::set_row_twins(false);
        s.begin_trace().unwrap();
        let p = matmul(s, &q, &w);
        let id = s.end_trace().unwrap();
        assert_eq!(
            packs(s.trace_ops(id).unwrap()),
            1,
            "knob off: the trace packs"
        );
        assert!(s.packed_twin(&q).is_none(), "knob off: no constant twin");
        s.release_trace(id).unwrap();
        s.free(p).unwrap();
        tensor::set_row_twins(true);

        s.begin_trace().unwrap();
        let p = matmul(s, &q, &w);
        let id = s.end_trace().unwrap();
        assert_eq!(
            packs(s.trace_ops(id).unwrap()),
            0,
            "the trace packs nothing"
        );
        assert_twin_is_the_packing(s, &q, "the constant");
        assert_eq!(download(s, &p), fresh(s, 40), "the capture");
        // An input written between replays: each replay reads the new row's packing.
        for seed in [41u64, 42] {
            s.write(&q, &values(seed, K)).unwrap();
            s.replay(id).unwrap();
            s.sync().unwrap();
            assert_eq!(download(s, &p), fresh(s, seed), "replay after write {seed}");
        }
        assert_twin_is_the_packing(s, &q, "the constant, refreshed");
        // Written in place by a later capture (a training update): packed again each replay.
        let src = s.upload(&values(43, K), 1, K).unwrap();
        s.begin_trace().unwrap();
        s.copy_into(&src, &q).unwrap();
        let update = s.end_trace().unwrap();
        for seed in [44u64, 45] {
            s.write(&src, &values(seed, K)).unwrap();
            s.replay(update).unwrap();
            s.replay(id).unwrap();
            s.sync().unwrap();
            assert_eq!(
                download(s, &p),
                fresh(s, seed),
                "replay after update {seed}"
            );
        }
        s.release_trace(update).unwrap();
        s.release_trace(id).unwrap();
        s.free(p).unwrap();
        // Written in place in the capture that read its twin: refused by name.
        let q2 = s.upload(&values(46, K), 1, K).unwrap();
        s.begin_trace().unwrap();
        let p = matmul(s, &q2, &w);
        s.copy_into(&src, &q2).unwrap();
        let refused = s.end_trace();
        let why = format!("{:?}", refused.as_ref().err());
        assert!(
            refused.is_err() && why.contains("packed twin"),
            "a constant written in the capture that read its twin: {why}"
        );
        s.free(p).unwrap();
        for t in [q, q2, src, w] {
            s.free(t).unwrap();
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Models: toy blocks on `Tt` traced, against `TtBackend` eagerly.

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

/// A file the forked children write and the test reads, named by the test's own process.
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step313_{name}_{parent}.bin"))
}

fn save(name: &str, rows: &[Vec<u32>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|r| {
            (r.len() as u32)
                .to_le_bytes()
                .into_iter()
                .chain(r.iter().flat_map(|w| w.to_le_bytes()))
        })
        .collect();
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<Vec<u32>> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    let words: Vec<u32> = b
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut rows = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let n = words[at] as usize;
        rows.push(words[at + 1..at + 1 + n].to_vec());
        at += 1 + n;
    }
    rows
}

fn param<B: burn::tensor::backend::Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(fractions(seed, n), shape), d)
}

const H: usize = 1024;

/// A toy of Inkling's residual mix, messages and gate at `H`: the parameters, the projections
/// stored BFP8 as the model's are (a block-float `B` reads its `A` as a plain matrix, so a row
/// view into one is materialized: a native repack).
struct Block<B: StorageBackend> {
    /// The earlier states, made in the step as a model's are: `x` scaled.
    scales: Vec<Tensor<B, 1>>,
    bias: Tensor<B, 1>,
    ones: Tensor<B, 1>,
    query: Tensor<B, 2>,
    queries: Tensor<B, 2>,
    msg: Vec<Tensor<B, 2>>,
    down: Tensor<B, 2>,
    forget: Tensor<B, 2>,
    gain: Tensor<B, 2>,
}

impl<B: StorageBackend> Block<B> {
    fn new(d: &B::Device) -> Self {
        let stored = |t: Tensor<B, 2>| t.with_storage(StorageFormat::Bfp8);
        Block {
            scales: (0..2).map(|j| param(100 + j, [H], d)).collect(),
            bias: param(102, [H], d),
            ones: Tensor::ones([H], d),
            query: param(110, [1, H], d),
            queries: param(111, [3, H], d),
            msg: (0..3).map(|j| stored(param(120 + j, [H, H], d))).collect(),
            down: stored(param(130, [2 * H, 32], d)),
            forget: stored(param(131, [32, H], d)),
            gain: stored(param(132, [32, H], d)),
        }
    }

    fn unit(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        burn_tt::rms_norm(&x, &self.ones, 1e-6).expect("the norm on the card")
    }

    /// `x` (`[1, 1, H]`): the mix of the states with one constant query, three messages read as
    /// row views of one mix into their projections, and the gate over the mix and the messages.
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        use tt_models::inkling::attention_residual;
        let x = x + self.bias.clone().unsqueeze();
        let normed: Vec<_> = self
            .scales
            .iter()
            .map(|c| x.clone() * c.clone().unsqueeze())
            .chain([x.clone()])
            .map(|s| self.unit(s))
            .collect();
        let mixed = attention_residual(self.query.clone(), &normed).remove(0);
        let m = attention_residual(self.queries.clone(), &normed)
            .into_iter()
            .zip(&self.msg)
            .map(|(r, w)| r.matmul(w.clone().unsqueeze()))
            .reduce(|a, b| a + b)
            .unwrap();
        let z = Tensor::cat(vec![self.unit(mixed.clone()), self.unit(m.clone())], 2);
        let z = z.matmul(self.down.clone().unsqueeze());
        let forget = z.clone().matmul(self.forget.clone().unsqueeze()).tanh();
        let gain = z.matmul(self.gain.clone().unsqueeze()).tanh();
        (forget.neg().add_scalar(1.0)) * mixed + gain * m
    }
}

const HEADS: usize = 16;
const HD: usize = 64;
const LEN: usize = 32;

/// A toy of the SmolLM2-1.7B's attention output (`tt_models::llama`'s decode step, its projections
/// stored BFP8): the query from a projection split into heads, attention over a cache of `LEN` positions, the context
/// `out.swap_dims(1, 2).reshape([n, t, heads hd])` into `o_proj`.
struct Attn<B: StorageBackend> {
    bias: Tensor<B, 1>,
    wq: Tensor<B, 2>,
    keys: Tensor<B, 4>,
    values: Tensor<B, 4>,
    o_proj: Tensor<B, 2>,
}

impl<B: StorageBackend> Attn<B> {
    fn new(d: &B::Device) -> Self {
        let stored = |t: Tensor<B, 2>| t.with_storage(StorageFormat::Bfp8);
        Attn {
            bias: param(144, [H], d),
            wq: stored(param(140, [H, HEADS * HD], d)),
            keys: param(141, [1, HEADS, LEN, HD], d),
            values: param(142, [1, HEADS, LEN, HD], d),
            o_proj: stored(param(143, [HEADS * HD, H], d)),
        }
    }

    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        // The layer's input made in the step, as its norm makes it.
        let x = x + self.bias.clone().unsqueeze();
        let q = x
            .matmul(self.wq.clone().unsqueeze())
            .reshape([n, t, HEADS, HD])
            .swap_dims(1, 2);
        let out = attention(
            q,
            self.keys.clone(),
            self.values.clone(),
            None,
            None,
            AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal: false,
            },
        );
        let context = out.swap_dims(1, 2).reshape([n, t, HEADS * HD]);
        context.matmul(self.o_proj.clone().unsqueeze())
    }
}

fn eager_bits<B: burn::tensor::backend::Backend>(y: Tensor<B, 3>) -> Vec<u32> {
    bits(&y.into_data().to_vec::<f32>().unwrap())
}

/// `f` on `x` captured on `Tt`: its bits, and each entry's (label, first list).
fn traced(
    x: Tensor<burn_tt::Tt, 3>,
    f: impl FnOnce(Tensor<burn_tt::Tt, 3>) -> Tensor<burn_tt::Tt, 3>,
) -> (Vec<u32>, Vec<(String, String)>) {
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        vec![burn_tt::resolve_float_tensor(
            &f(x.clone()).into_primitive().tensor(),
        )]
    })
    .unwrap();
    let ops = trace.ops().unwrap();
    let entries = ops
        .iter()
        .map(|o| {
            let parts: Vec<&str> = o.desc.parts.iter().map(|p| p.name).collect();
            let name = if parts.is_empty() {
                o.desc.name.to_string()
            } else {
                parts.join("+")
            };
            (o.label.to_string(), format!("{} [{name}]", o.what))
        })
        .collect();
    (bits(out[0].as_f32().unwrap()), entries)
}

fn count(entries: &[(String, String)], what: &str) -> usize {
    entries.iter().map(|(_, w)| w.matches(what).count()).sum()
}

fn model_traced(model: &str, d: &burn_tt::TtDevice) -> (Vec<u32>, Vec<(String, String)>) {
    type B = burn_tt::Tt;
    let x = param::<B, 3>(150, [1, 1, H], d);
    // Each run eagerly first: the parameters resident before the capture, as a loaded model's.
    match model {
        "inkling" => {
            let b = Block::<B>::new(d);
            let _ = eager_bits(b.forward(x.clone()));
            traced(x, |x| b.forward(x))
        }
        _ => {
            let a = Attn::<B>::new(d);
            let _ = eager_bits(a.forward(x.clone()));
            traced(x, |x| a.forward(x))
        }
    }
}

fn model_eager(model: &str, d: &burn_tt::TtDevice) -> Vec<u32> {
    type B = burn_tt::TtBackend;
    let x = param::<B, 3>(150, [1, 1, H], d);
    match model {
        "inkling" => eager_bits(Block::<B>::new(d).forward(x)),
        _ => eager_bits(Attn::<B>::new(d).forward(x)),
    }
}

/// The models' claim: bit for bit, fewer entries and packed rows, the counts printed.
#[test]
fn toy_inkling_and_attention_output_trace_fewer_packs() {
    let _ = saved("");
    for model in ["inkling", "1.7B attention output"] {
        // The old path, in a process of its own.
        tt_tests::burn_device::with_device(device_config(), |d| {
            tensor::set_row_twins(false);
            let (got, entries) = model_traced(model, &d);
            for (l, w) in &entries {
                println!("  old {l:48} {w}");
            }
            save(
                "old",
                &[
                    got,
                    vec![
                        entries.len() as u32,
                        count(&entries, "[pack_row]") as u32,
                        count(&entries, "native repack") as u32,
                    ],
                ],
            );
        });
        let old = load("old");
        tt_tests::burn_device::with_device(device_config(), |d| {
            let want = model_eager(model, &d);
            assert!(want.iter().any(|&w| w != 0), "{model}: a result");
            let (got, entries) = model_traced(model, &d);
            assert_eq!(got, want, "{model}: Tt traced against TtBackend");
            assert_eq!(old[0], want, "{model}: Tt traced, knob off");
            let [old_entries, old_packs, old_repacks] = [old[1][0], old[1][1], old[1][2]];
            let packs = count(&entries, "[pack_row]") as u32;
            let repacks = count(&entries, "native repack") as u32;
            for (l, w) in &entries {
                println!("  new {l:48} {w}");
            }
            println!(
                "MEASURE row twins: {model}: {} entries traced ({old_entries} \
                 without twins), {packs} pack_row ops ({old_packs}), {repacks} repacks \
                 ({old_repacks}); bit for bit TtBackend",
                entries.len()
            );
            assert_eq!(packs, 0, "{model}: a pack_row left in {entries:?}");
            assert!(old_packs > 0, "{model}: the old path packs");
            assert!(
                (entries.len() as u32) < old_entries,
                "{model}: fewer entries"
            );
        });
    }
}
