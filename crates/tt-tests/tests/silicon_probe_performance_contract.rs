//! Roadmap W1, "Bound it first" (`docs/plans/tt-metal-parity.md` §5 W1; ADR 0006): what the
//! performance contract's products would cost on this stack before any Burn plumbing. SmolLM2-1.7B's
//! products at its decode and prefill shapes, on every tile, release, traced, through
//! `Session::matmul_dram` (the path a model's products take), over:
//! - `A` (the activation) in FP32 or BF16 (`Session::upload_bf16`, interleaved, as an activation
//!   would lie);
//! - `B` (the weight) stored BF16, BFP8 or BFP4, laid as a model's weights are
//!   (`Session::upload_bf16_weight`, `Session::store_bfp`);
//! - HiFi4, HiFi2 and LoFi.
//!
//! The reference contract's row is `A` FP32, `B` BF16, HiFi4: what the 1.7B decodes with today
//! (9.90 ms a step, card 1). The performance contract's row is `A` BF16, `B` BFP8, at the derived
//! fidelity (`SrcRoute::full_precision`) capped at HiFi2; BFP4 at LoFi is its named option.
//!
//! - **`decode_products`:** qkv, o, gate|up, down and the head at `m` = 1 (the 1.7B's batch-1 step)
//!   and 32 (tt-metal's `decode_mm.py` rows; W3's first look). Each op is timed as a trace of
//!   `DECODE_REPS` copies less a trace of one (`tt_tests::bench::trace_slope_us`), and each
//!   configuration's products summed as a step's (24 layers and the head) and turned into a
//!   predicted step: `TT_CONTRACT_STEP_MS` (9.90) less the reference row's sum plus its own. Each
//!   op's units and GDDR reads (`A`, `B`) are printed from a trace of one; with
//!   `TT_CONTRACT_DECODE_SKIP_A=1` each op is timed again with `A`'s gathers skipped
//!   (`tensor::probe_skip_a_reads`, the results wrong) and summed as a step: what sharing `A`
//!   could save at best (W3 P1, `docs/plans/batched-decode.md`).
//!   With `TT_CONTRACT_PIPELINE=1` (a `--profile` build) each decode op is also metered as
//!   [`pipeline`] meters a prefill product.
//! - **`prefill_products`:** tt-metal's `prefill_mm.py` shapes and H13's 512-row chunk of the 1.7B,
//!   in TFLOPS, under a shorter list of configurations (`PREFILL_CONFIGS`), and each again with
//!   `A`'s gathers skipped (`tensor::probe_skip_a_reads`: what `A`'s reads cost) and with every
//!   gather skipped (`tensor::probe_skip_block_gathers`: the kernel's own ceiling, roadmap W2's
//!   "reads-free ceiling"). Each product's GDDR reads (`A`, `B`) and units are printed from a
//!   trace of one, and its time a K-tile pair on each unit.
//! - **`prefill_products_without_the_reload`** (its own process: the hook is read when programs
//!   are built): each continuing K chunk without reloading its priors into `Dst`
//!   (`matmul::probe_skip_reload`): the most packer L1 accumulation could save.
//!
//! **Validated outside the timing.** The operands are small integers (every product and sum exact
//! at every fidelity: at most two significant bits), and every timed product but the hooks' equals
//! the exact sums over the values its operands decode to, bit for bit. Then, a reading and not a
//! gate (ADR 0006's gate is W1's per-op specification models), each configuration once more on
//! values in [-1, 1]: its PCC against an f64 product of the source values (what tt-metal's
//! `ttnn_parity` scripts report) and its largest error against an f64 product of the decoded
//! values, over the largest such product (the fidelity's own loss).
//!
//! Knobs: `TT_CONTRACT_ROWS` (`1,32`), `TT_CONTRACT_A` (`fp32,bf16`), `TT_CONTRACT_B`
//! (`bf16,bfp8,bfp4`), `TT_CONTRACT_FIDELITIES` (`hifi4,hifi2,lo`), `TT_CONTRACT_STEP_MS`
//! (`9.90`), `TT_CONTRACT_PREFILL` (`m,k,n;...`), `TT_CONTRACT_PREFILL_CONFIGS`
//! (`a:b:fidelity,...`), `TT_CONTRACT_UNITS` (at most this many units a product,
//! `Spread::Fixed`; every unit by default), `TT_CONTRACT_GRID` (`<rows>x<cols>`: the session's
//! tiles a rectangle of the grid, `TileChoice::Rect`, for roadmap W2's multicast products with
//! `TT_OPERAND_REUSE=mcast`). Silicon only, a probe:
//! `cargo xtask bench --device 1 --filter silicon_probe_performance_contract`.
#![cfg(feature = "silicon")]

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, Spread, TileChoice};
use tt_kernels::tensor::{DramTensor, Pad};
use tt_tests::backend::device_index;
use tt_tests::bench::trace_slope_us;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

type Card = Session<tt_kmd::Kmd>;

const WARMUPS: usize = 2;
const SAMPLES: usize = 7;
/// Copies of a decode product in the long trace.
const DECODE_REPS: usize = 8;
/// Copies of a prefill product in the long trace (each is milliseconds).
const PREFILL_REPS: usize = 3;
/// SmolLM2-1.7B's layers (`tt_models::llama::SMOLLM2_1_7B_INSTRUCT`).
const LAYERS: f64 = 24.0;

/// A layer's products and the head, `(name, k, n)`, hidden 2048, ff 8192, vocabulary 49,152.
const DECODE_SHAPES: [(&str, usize, usize); 5] = [
    ("qkv", 2048, 6144),
    ("o", 2048, 2048),
    ("gate|up", 2048, 16384),
    ("down", 8192, 2048),
    ("head", 2048, 49152),
];

/// tt-metal's `prefill_mm.py` shapes and H13's 512-row chunk of the 1.7B.
const PREFILL_SHAPES: [[usize; 3]; 7] = [
    [2048, 2048, 16384],
    [1024, 8192, 2048],
    [2048, 8192, 2048],
    [4096, 4096, 4096],
    [512, 2048, 6144],
    [512, 2048, 16384],
    [512, 8192, 2048],
];

/// The prefill configurations, `(A, B, fidelity)`: the reference row, P7's LoFi with a BF16 `B`,
/// BF16 `A` at each fidelity, and the contract's BF16 x BFP8 (tt-metal's `prefill_mm.py` modes
/// `bf16:bf16:HiFi4`, `bf16:bf16:HiFi2`, `bf16:bfp8:LoFi` among them).
const PREFILL_CONFIGS: [(TileFormat, TileFormat, Fidelity); 7] = [
    (TileFormat::FP32, TileFormat::BF16, Fidelity::HiFi4),
    (TileFormat::FP32, TileFormat::BF16, Fidelity::Lo),
    (TileFormat::BF16, TileFormat::BF16, Fidelity::HiFi4),
    (TileFormat::BF16, TileFormat::BF16, Fidelity::HiFi2),
    (TileFormat::BF16, TileFormat::BF16, Fidelity::Lo),
    (TileFormat::BF16, TileFormat::BFP8, Fidelity::HiFi2),
    (TileFormat::BF16, TileFormat::BFP8, Fidelity::Lo),
];

fn env_list<T>(key: &str, default: &str, parse: impl Fn(&str) -> T) -> Vec<T> {
    std::env::var(key)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .map(|v| parse(v.trim()))
        .collect()
}

fn format_named(v: &str) -> TileFormat {
    match v {
        "fp32" => TileFormat::FP32,
        "bf16" => TileFormat::BF16,
        "bfp8" => TileFormat::BFP8,
        "bfp4" => TileFormat::BFP4,
        other => panic!("a format: fp32, bf16, bfp8 or bfp4, not {other}"),
    }
}

fn fidelity_named(v: &str) -> Fidelity {
    match v {
        "lo" => Fidelity::Lo,
        "hifi2" => Fidelity::HiFi2,
        "hifi3" => Fidelity::HiFi3,
        "hifi4" => Fidelity::HiFi4,
        other => panic!("a fidelity: lo, hifi2, hifi3 or hifi4, not {other}"),
    }
}

fn name(f: TileFormat) -> &'static str {
    match f {
        TileFormat::FP32 => "FP32",
        TileFormat::BF16 => "BF16",
        TileFormat::BFP8 => "BFP8",
        TileFormat::BFP4 => "BFP4",
        TileFormat::BFP2 => "BFP2",
        _ => "?",
    }
}

fn fid(f: Fidelity) -> &'static str {
    match f {
        Fidelity::Lo => "LoFi",
        Fidelity::HiFi2 => "HiFi2",
        Fidelity::HiFi3 => "HiFi3",
        Fidelity::HiFi4 => "HiFi4",
    }
}

/// The contract's fidelity for a pair: the derived one (every mantissa bit the edges bring),
/// capped at HiFi2, and LoFi wherever an edge is BFP4 or narrower (ADR 0006).
fn contract_fidelity(a: TileFormat, b: TileFormat) -> Fidelity {
    let derived = SrcRoute::edges(a, b)
        .expect("a pair a gather reads")
        .full_precision();
    if [a, b]
        .iter()
        .any(|&f| f == TileFormat::BFP4 || f == TileFormat::BFP2)
    {
        return Fidelity::Lo;
    }
    Fidelity::from_phases(derived.phases().min(2)).unwrap()
}

/// Integers in [-2, 2]: every product and sum exact in FP32 at any fidelity, in any format here.
fn integers(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7 + seed) % 5) as f32 - 2.0).collect()
}

/// Values in about [-1, 1] with every FP32 mantissa bit live.
fn floats(seed: u64, n: usize) -> Vec<f32> {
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

/// `v` rounded to BF16 (ties to even), held in F32.
fn bf16(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

/// `vals` as a `[rows, cols]` operand in `format` (an activation interleaved, a weight laid as
/// stored weights are), and the values it decodes to.
fn operand(
    s: &mut Card,
    format: TileFormat,
    weight: bool,
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> (DramTensor, Vec<f32>) {
    match format {
        TileFormat::FP32 => (s.upload(vals, rows, cols).unwrap(), vals.to_vec()),
        TileFormat::BF16 => {
            let rounded: Vec<f32> = vals.iter().map(|&v| bf16(v)).collect();
            let bits: Vec<u16> = rounded.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let t = if weight {
                s.upload_bf16_weight(&bits, rows, cols).unwrap()
            } else {
                DramTensor::from_bf16(s.upload_bf16(&bits, rows, cols).unwrap(), Pad::Zero)
            };
            (t, rounded)
        }
        f => {
            let bfp = BfpFormat::of(f).expect("a BFP format");
            assert!(weight, "a BFP activation is not in the contract");
            let w = s.upload(vals, rows, cols).unwrap();
            let t = s.store_bfp(&w, bfp).unwrap();
            s.free(w).unwrap();
            let decoded = s.bfp_to_f32(&t.as_bfp().unwrap()).unwrap();
            let v = s.download(&decoded).unwrap();
            s.free(decoded).unwrap();
            (t, v)
        }
    }
}

fn product(s: &mut Card, a: &DramTensor, b: &DramTensor, fidelity: Fidelity) -> DramTensor {
    product_as(s, a, b, fidelity, tt_kernels::tensor::Elem::F32)
}

/// [`product`] with a result of `out` (F32, or BF16: roadmap W1, native BF16 arithmetic).
fn product_as(
    s: &mut Card,
    a: &DramTensor,
    b: &DramTensor,
    fidelity: Fidelity,
    out: tt_kernels::tensor::Elem,
) -> DramTensor {
    s.matmul_dram_as(
        a,
        false,
        b,
        false,
        SrcRoute::Tf32FromFp32,
        fidelity,
        BUDGET,
        out,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

/// The output elements a check reads: every row up to 32, then a stride; columns a stride, and
/// the last of each.
fn samples(m: usize, n: usize) -> Vec<(usize, usize)> {
    let rows: Vec<usize> = if m <= 32 {
        (0..m).collect()
    } else {
        (0..m).step_by(97).chain([m - 1]).collect()
    };
    let step = (n / 64).max(1) | 1;
    let cols: Vec<usize> = (0..n).step_by(step).chain([n - 1]).collect();
    rows.iter()
        .flat_map(|&i| cols.iter().map(move |&j| (i, j)))
        .collect()
}

/// Every sampled element of `out` equals the exact sum over the decoded operands.
fn check_exact(what: &str, out: &[f32], a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) {
    for (i, j) in samples(m, n) {
        let exact: f32 = (0..k).map(|q| a[i * k + q] * b[q * n + j]).sum();
        assert_eq!(
            out[i * n + j].to_bits(),
            exact.to_bits(),
            "{what}: ({i}, {j}): {} against {exact}",
            out[i * n + j]
        );
    }
}

/// `(PCC against the source values' f64 product, largest error against the decoded values' f64
/// product over that product's largest magnitude)`, over the sampled elements.
fn accuracy(
    out: &[f32],
    (a, a_dec): (&[f32], &[f32]),
    (b, b_dec): (&[f32], &[f32]),
    [m, k, n]: [usize; 3],
) -> (f64, f64) {
    let dot = |x: &[f32], y: &[f32], i: usize, j: usize| -> f64 {
        (0..k)
            .map(|q| x[i * k + q] as f64 * y[q * n + j] as f64)
            .sum()
    };
    let (mut got, mut src, mut dec) = (Vec::new(), Vec::new(), Vec::new());
    for (i, j) in samples(m, n) {
        got.push(out[i * n + j] as f64);
        src.push(dot(a, b, i, j));
        dec.push(dot(a_dec, b_dec, i, j));
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (mg, ms) = (mean(&got), mean(&src));
    let cov: f64 = got.iter().zip(&src).map(|(g, s)| (g - mg) * (s - ms)).sum();
    let vg: f64 = got.iter().map(|g| (g - mg).powi(2)).sum();
    let vs: f64 = src.iter().map(|s| (s - ms).powi(2)).sum();
    let pcc = cov / (vg * vs).sqrt();
    let scale = dec.iter().fold(0f64, |a, d| a.max(d.abs()));
    let err = got
        .iter()
        .zip(&dec)
        .fold(0f64, |a, (g, d)| a.max((g - d).abs()));
    (pcc, err / scale)
}

fn open() -> Card {
    let choice = match std::env::var("TT_CONTRACT_GRID") {
        Err(_) => TileChoice::All,
        Ok(v) => {
            let (rows, cols) = v
                .split_once('x')
                .and_then(|(r, c)| Some((r.trim().parse().ok()?, c.trim().parse().ok()?)))
                .unwrap_or_else(|| panic!("TT_CONTRACT_GRID: <rows>x<cols>, not {v:?}"));
            TileChoice::Rect { cols, rows }
        }
    };
    let mut s = Session::open_card(device_index(), tt_firmware_images::ROLES, choice)
        .unwrap_or_else(|e| panic!("{e}"));
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    s.set_batching(true).unwrap();
    if let Ok(v) = std::env::var("TT_CONTRACT_UNITS") {
        let n: usize = v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("TT_CONTRACT_UNITS: a unit count, not {v:?}"));
        assert!(n > 0, "TT_CONTRACT_UNITS: at least one unit");
        s.set_spread(Spread::Fixed(n));
    }
    s
}

/// What a prefill product's gathers skip: nothing, `A`'s, or every one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Skip {
    None,
    /// Every gather reads no `A`: under multicast no `A` strip is sent either (a reader that reads
    /// no `A` waits for none), so it is `A`'s traffic that goes, not only its reads.
    A,
    /// Under multicast only: `A`'s senders read none of their strips from GDDR and still multicast
    /// them, credits and all (`multicast::probe_skip_sender_reads`).
    ASenders,
    /// Under multicast only: every sender, of `A` and of `B`, reads none of its strips and still
    /// multicasts them: the bound on a sender's gather made free.
    Senders,
    All,
}

impl Skip {
    fn set(self) {
        tt_kernels::tensor::probe_skip_a_reads(self == Skip::A);
        let senders = self == Skip::Senders;
        tt_kernels::tile_op::multicast::probe_skip_sender_reads(
            0,
            self == Skip::ASenders || senders,
        );
        tt_kernels::tile_op::multicast::probe_skip_sender_reads(1, senders);
        tt_kernels::tensor::probe_skip_block_gathers(self == Skip::All);
    }
}

/// One product traced alone: `(units it ran on, GDDR read, of it A's and B's, in MB)`.
fn traced_reads(s: &mut Card, op: impl FnOnce(&mut Card) -> DramTensor) -> (usize, [f64; 3]) {
    s.set_count_trace_bytes(true);
    s.begin_trace().unwrap();
    let out = op(s);
    let id = s.end_trace().unwrap();
    let ops = s.trace_ops(id).unwrap();
    let mut moved = tt_kernels::profile_mode::OpBytes::default();
    for op in ops {
        moved.add(&op.bytes);
    }
    let units = (0..ops.first().map_or(0, |op| op.entries.len()))
        .filter(|&u| ops.iter().any(|op| !op.entries[u].is_empty()))
        .count();
    s.release_trace(id).unwrap();
    s.set_count_trace_bytes(false);
    s.free(out).unwrap();
    let mb = |b: u64| b as f64 / 1e6;
    (units, [mb(moved.read), mb(moved.a), mb(moved.b)])
}

fn conditions(what: &str, reps: usize) {
    println!(
        "BENCH {{\"kind\":\"conditions\",\"probe\":\"{what}\",\"git\":\"{}\",\"release\":{},\"warmups\":{WARMUPS},\"samples\":{SAMPLES},\"reps\":{reps},\"timing\":\"replay of {reps} ops less replay of 1, over {}\"}}",
        tt_tests::bench::git_sha(),
        !cfg!(debug_assertions),
        reps - 1
    );
}

fn bench(key: &str, unit: &str, v: f64) {
    println!(
        "BENCH {{\"kind\":\"result\",\"key\":\"{key}\",\"unit\":\"{unit}\",\"timed\":\"host\",\"median\":{v},\"p10\":{v},\"p90\":{v},\"n\":{SAMPLES}}}"
    );
}

/// One configuration's accuracy reading on values in [-1, 1], eager.
fn read_accuracy(
    s: &mut Card,
    (fa, fb, fidelity): (TileFormat, TileFormat, Fidelity),
    [m, k, n]: [usize; 3],
) -> (f64, f64) {
    let (av, bv) = (floats(11, m * k), floats(13, k * n));
    let (a, a_dec) = operand(s, fa, false, &av, m, k);
    let (b, b_dec) = operand(s, fb, true, &bv, k, n);
    let c = product(s, &a, &b, fidelity);
    let out = s.download(&c).unwrap();
    for t in [a, b, c] {
        s.free(t).unwrap();
    }
    accuracy(&out, (&av, &a_dec), (&bv, &b_dec), [m, k, n])
}

#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_performance_contract"]
fn decode_products() {
    let rows = env_list("TT_CONTRACT_ROWS", "1,32", |v| v.parse::<usize>().unwrap());
    let a_formats = env_list("TT_CONTRACT_A", "fp32,bf16", format_named);
    let b_formats = env_list("TT_CONTRACT_B", "bf16,bfp8,bfp4", format_named);
    let fidelities = env_list("TT_CONTRACT_FIDELITIES", "hifi4,hifi2,lo", fidelity_named);
    let step_ms: f64 = std::env::var("TT_CONTRACT_STEP_MS").map_or(9.90, |v| {
        v.parse().expect("TT_CONTRACT_STEP_MS: milliseconds")
    });
    let skip_a = std::env::var("TT_CONTRACT_DECODE_SKIP_A").is_ok_and(|v| v == "1");
    let reference = (TileFormat::FP32, TileFormat::BF16, Fidelity::HiFi4);
    let mut configs = vec![reference];
    for &fa in &a_formats {
        for &fb in &b_formats {
            for &f in &fidelities {
                if !configs.contains(&(fa, fb, f)) {
                    configs.push((fa, fb, f));
                }
            }
        }
    }
    fork_scope(|| {
        let mut s = open();
        conditions("decode_products", DECODE_REPS);
        let mut pairs: Vec<(TileFormat, TileFormat)> = Vec::new();
        for &(fa, fb, _) in &configs {
            if !pairs.contains(&(fa, fb)) {
                pairs.push((fa, fb));
            }
        }
        for &(fa, fb) in &pairs {
            let derived = SrcRoute::edges(fa, fb).unwrap().full_precision();
            println!(
                "MEASURE contract fidelity A {} B {}: derived {}, the contract's {}",
                name(fa),
                name(fb),
                fid(derived),
                fid(contract_fidelity(fa, fb))
            );
        }
        for &m in &rows {
            // Per configuration: each op's microseconds, in DECODE_SHAPES' order.
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); configs.len()];
            let mut times_free: Vec<Vec<f64>> = vec![Vec::new(); configs.len()];
            for &(op, k, n) in &DECODE_SHAPES {
                let (av, bv) = (integers(m * k, 1), integers(k * n, 3));
                for (c, &(fa, fb, fidelity)) in configs.iter().enumerate() {
                    let what = format!(
                        "decode m={m} {op} [{k},{n}] A {} B {} {}",
                        name(fa),
                        name(fb),
                        fid(fidelity)
                    );
                    let (a, a_dec) = operand(&mut s, fa, false, &av, m, k);
                    let (b, b_dec) = operand(&mut s, fb, true, &bv, k, n);
                    let mut outs = Vec::new();
                    let us = trace_slope_us(&mut s, DECODE_REPS, WARMUPS, SAMPLES, |s| {
                        outs.push(product(s, &a, &b, fidelity))
                    });
                    let got = s.download(outs.last().unwrap()).unwrap();
                    check_exact(&what, &got, &a_dec, &b_dec, [m, k, n]);
                    for t in outs {
                        s.free(t).unwrap();
                    }
                    let bytes = (k.div_ceil(32) * n.div_ceil(32)) as f64 * fb.slot_bytes() as f64;
                    println!(
                        "MEASURE contract {what}: {us:.1} us, B {:.0} GB/s",
                        bytes / us / 1e3
                    );
                    bench(&format!("contract {what}"), "us", us);
                    times[c].push(us);
                    let (units, [read, read_a, read_b]) =
                        traced_reads(&mut s, |s| product(s, &a, &b, fidelity));
                    println!(
                        "MEASURE contract {what}: {units} units, GDDR read {read:.1} MB (A {read_a:.1}, \
                         B {read_b:.1})"
                    );
                    if std::env::var("TT_CONTRACT_PIPELINE").as_deref() == Ok("1") {
                        pipeline(&mut s, &what, |s| product(s, &a, &b, fidelity));
                    }
                    if skip_a {
                        // W3 P1's bound: the product with `A`'s gathers skipped (its results
                        // wrong), what any sharing of `A` could save at best.
                        Skip::A.set();
                        let mut outs = Vec::new();
                        let us = trace_slope_us(&mut s, DECODE_REPS, WARMUPS, SAMPLES, |s| {
                            outs.push(product(s, &a, &b, fidelity))
                        });
                        let (_, [read, read_a, _]) =
                            traced_reads(&mut s, |s| product(s, &a, &b, fidelity));
                        Skip::None.set();
                        for t in outs {
                            s.free(t).unwrap();
                        }
                        println!(
                            "MEASURE contract {what}, without A's gathers: {us:.1} us, GDDR read \
                             {read:.1} MB (A {read_a:.1})"
                        );
                        bench(&format!("contract {what}, without A's gathers"), "us", us);
                        times_free[c].push(us);
                    }
                    for t in [a, b] {
                        s.free(t).unwrap();
                    }
                }
            }
            let step = |t: &[f64]| (LAYERS * (t[0] + t[1] + t[2] + t[3]) + t[4]) / 1e3;
            let reference_ms = step(&times[0]);
            for (c, &(fa, fb, fidelity)) in configs.iter().enumerate() {
                let ms = step(&times[c]);
                let marks = match (fa, fb, fidelity) {
                    _ if c == 0 => " (the reference contract)",
                    (TileFormat::BF16, TileFormat::BFP8, f) if f == contract_fidelity(fa, fb) => {
                        " (the performance contract)"
                    }
                    _ => "",
                };
                let what = format!(
                    "decode m={m} A {} B {} {}",
                    name(fa),
                    name(fb),
                    fid(fidelity)
                );
                println!(
                    "MEASURE contract {what}{marks}: products {ms:.3} ms a step (24 layers + head), \
                     predicted step {:.2} ms ({step_ms} - {reference_ms:.3} + {ms:.3})",
                    step_ms - reference_ms + ms
                );
                bench(&format!("contract {what}, products a step"), "ms", ms);
                if skip_a {
                    let free = step(&times_free[c]);
                    println!(
                        "MEASURE contract {what}: products {free:.3} ms a step without A's gathers \
                         ({:.3} ms of A's reads)",
                        ms - free
                    );
                    bench(
                        &format!("contract {what}, products a step without A's gathers"),
                        "ms",
                        free,
                    );
                }
            }
        }
        // The accuracy reading: one row, the 1.7B's gate|up and down (each of K's two sizes).
        for &(op, k, n) in &DECODE_SHAPES[2..4] {
            for &config in &configs {
                let (pcc, err) = read_accuracy(&mut s, config, [1, k, n]);
                println!(
                    "MEASURE contract accuracy decode m=1 {op} [{k},{n}] A {} B {} {}: PCC {pcc:.7} \
                     against the source, largest error {err:.3e} of the decoded product's largest",
                    name(config.0),
                    name(config.1),
                    fid(config.2)
                );
            }
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// `TT_CONTRACT_PIPELINE=1` (a `--profile` build): one product captured and replayed in the
/// profile mode's pipeline detail, its slowest unit's streamed batches and the mean unit's, in
/// microseconds: what its units wait for (`tt_kernels::profile_mode::PipeStats`). Under multicast
/// (`TT_OPERAND_REUSE=mcast`) also the slowest and the mean sender's, and every line's NC from its
/// entry log (`NcStats`): what a sender's strips wait for between its reads and its readers.
/// `TT_CONTRACT_PIPELINE_SKIP` meters a variant instead (its gathers skipped as named).
fn pipeline(s: &mut Card, what: &str, op: impl Fn(&mut Card) -> DramTensor) {
    use tt_kernels::profile_mode::{Detail, NcStats, PipeStats, ProfileOptions};
    let options = ProfileOptions {
        detail: Detail::Pipeline,
        ..ProfileOptions::default()
    };
    s.profile_mode(Some(options)).unwrap();
    s.begin_trace().unwrap();
    let out = op(s);
    let id = s.end_trace().unwrap();
    s.profile_mode(None).unwrap();
    s.profile_mode(Some(options)).unwrap();
    for _ in 0..3 {
        s.replay(id).unwrap();
    }
    s.sync().unwrap();
    let report = s.profile_mode(None).unwrap().expect("the mode was on");
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    let us = |c: u64| c as f64 / report.ticks_per_us;
    for t in report.traces.values() {
        println!(
            "MEASURE pipeline {what}: dropped {:?}, overflowed {}",
            t.pipe_dropped, t.overflowed
        );
        let line = |name: &str, p: &PipeStats, n: u64| {
            let n = n.max(1) as f64;
            println!(
                "MEASURE pipeline {what} {name}: {} batches, work {:.0} us, head {:.0}, ring \
                 {:.0}, issue {:.0}, land {:.0}, starve {:.0}, kernel {:.0}, out_wait {:.0}, \
                 tail {:.0}, pipe {:.0}, ideal {:.0}",
                p.batches as f64 / n,
                us(p.work) / n,
                us(p.head) / n,
                us(p.ring) / n,
                us(p.issue) / n,
                us(p.land) / n,
                us(p.starve) / n,
                us(p.kernel) / n,
                us(p.out_wait) / n,
                us(p.tail) / n,
                us(p.pipe) / n,
                us(p.ideal) / n,
            );
            println!(
                "MEASURE pipeline {what} {name} B: sent {:.1}, gather {:.0} us, transfer ring {:.0}, \
                 transfer land {:.0}, credit wait {:.0}, credit {:.0}",
                p.sent as f64 / n,
                us(p.gather) / n,
                us(p.transfer_ring) / n,
                us(p.transfer_land) / n,
                us(p.credit_wait) / n,
                us(p.credit) / n,
            );
            let c: &NcStats = &p.nc;
            println!(
                "MEASURE pipeline {what} {name} NC: {:.0} records ({} lost), strips {:.1}, outputs \
                 {:.1}; transfer wait {:.0} us, credit wait {:.0}, multicast {:.0}, settle {:.0}, \
                 credit {:.0}, copy {:.0}, transfer pop {:.0}, output wait {:.0}, write {:.0}, \
                 output pop {:.0}, other {:.0}, idle {:.0}",
                c.records as f64 / n,
                c.lost,
                c.strips as f64 / n,
                c.outputs as f64 / n,
                us(c.transfer_wait) / n,
                us(c.credit_wait) / n,
                us(c.multicast) / n,
                us(c.settle) / n,
                us(c.credit) / n,
                us(c.copy) / n,
                us(c.transfer_pop) / n,
                us(c.output_wait) / n,
                us(c.write) / n,
                us(c.output_pop) / n,
                us(c.other) / n,
                us(c.idle) / n,
            );
        };
        for samples in &t.pipes {
            let Some(sample) = samples.first() else {
                continue;
            };
            line("slowest unit", &sample.slowest, 1);
            line(
                &format!("mean of {} units", sample.units),
                &sample.sum,
                sample.units,
            );
            if sample.sender_units > 0 {
                line("slowest sender", &sample.slowest_sender, 1);
                line(
                    &format!("mean of {} senders", sample.sender_units),
                    &sample.senders,
                    sample.sender_units,
                );
                let mut readers = sample.sum;
                for (a, b) in [
                    (&mut readers.work, sample.senders.work),
                    (&mut readers.starve, sample.senders.starve),
                    (&mut readers.kernel, sample.senders.kernel),
                    (&mut readers.issue, sample.senders.issue),
                    (&mut readers.credit_wait, sample.senders.credit_wait),
                    (&mut readers.credit, sample.senders.credit),
                ] {
                    *a -= b;
                }
                let n = (sample.units - sample.sender_units).max(1) as f64;
                println!(
                    "MEASURE pipeline {what} mean of {} readers: work {:.0} us, starve {:.0}, \
                     kernel {:.0}, issue {:.0}, credit wait {:.0}, credit {:.0}",
                    sample.units - sample.sender_units,
                    us(readers.work) / n,
                    us(readers.starve) / n,
                    us(readers.kernel) / n,
                    us(readers.issue) / n,
                    us(readers.credit_wait) / n,
                    us(readers.credit) / n,
                );
            }
        }
        // `TT_CONTRACT_PIPELINE_UNITS=0,1,12`: those units' own batches.
        let picked: Vec<usize> = std::env::var("TT_CONTRACT_PIPELINE_UNITS")
            .map(|v| v.split(',').filter_map(|u| u.trim().parse().ok()).collect())
            .unwrap_or_default();
        for op in &t.pipe_batches {
            for (u, since, arrive, batches, nc) in op {
                if picked.contains(&(*u as usize)) {
                    let p = PipeStats::of(*since, *arrive, batches).with_nc(*nc);
                    line(&format!("unit {u}"), &p, 1);
                }
            }
        }
    }
}

fn prefill_shapes() -> Vec<[usize; 3]> {
    std::env::var("TT_CONTRACT_PREFILL").map_or(PREFILL_SHAPES.to_vec(), |v| {
        v.split(';')
            .map(|s| {
                let d: Vec<usize> = s.split(',').map(|x| x.trim().parse().unwrap()).collect();
                [d[0], d[1], d[2]]
            })
            .collect()
    })
}

/// `TT_CONTRACT_PREFILL_CONFIGS` (`a:b:fidelity,...`, e.g. `fp32:bfp8:hifi4,bf16:bfp8:hifi4`), or
/// `PREFILL_CONFIGS`.
fn prefill_configs() -> Vec<(TileFormat, TileFormat, Fidelity)> {
    std::env::var("TT_CONTRACT_PREFILL_CONFIGS").map_or(PREFILL_CONFIGS.to_vec(), |v| {
        v.split(',')
            .map(|c| {
                let p: Vec<&str> = c.trim().split(':').collect();
                assert_eq!(
                    p.len(),
                    3,
                    "TT_CONTRACT_PREFILL_CONFIGS: a:b:fidelity, not {c}"
                );
                (format_named(p[0]), format_named(p[1]), fidelity_named(p[2]))
            })
            .collect()
    })
}

fn prefill(skip_reload: bool) {
    fork_scope(|| {
        // In the child, before its session builds any program.
        tt_kernels::matmul::probe_skip_reload(skip_reload);
        let mut s = open();
        conditions(
            if skip_reload {
                "prefill_products_without_the_reload"
            } else {
                "prefill_products"
            },
            PREFILL_REPS,
        );
        for [m, k, n] in prefill_shapes() {
            let (av, bv) = (integers(m * k, 1), integers(k * n, 3));
            let flops = 2.0 * (m * k * n) as f64;
            for &(fa, fb, fidelity) in &prefill_configs() {
                let what = format!(
                    "prefill [{m},{k}]@[{k},{n}] A {} B {} {}",
                    name(fa),
                    name(fb),
                    fid(fidelity)
                );
                let (a, a_dec) = operand(&mut s, fa, false, &av, m, k);
                let (b, b_dec) = operand(&mut s, fb, true, &bv, k, n);
                use tt_kernels::tensor::Elem;
                // A BF16 result (roadmap W1): each output rounded in `Dst`, packed as BF16.
                let multicast = std::env::var("TT_OPERAND_REUSE")
                    .is_ok_and(|v| v.starts_with("mcast"));
                let variants: &[(Skip, Elem, &str)] = if skip_reload {
                    &[(Skip::None, Elem::F32, ", without the reload")]
                } else if multicast {
                    &[
                        (Skip::None, Elem::F32, ""),
                        (Skip::A, Elem::F32, ", without A's traffic"),
                        (Skip::ASenders, Elem::F32, ", without A senders' reads"),
                        (Skip::Senders, Elem::F32, ", without any sender's reads"),
                        (Skip::All, Elem::F32, ", without any gathers"),
                        (Skip::None, Elem::BF16, ", a BF16 result"),
                    ]
                } else {
                    &[
                        (Skip::None, Elem::F32, ""),
                        (Skip::A, Elem::F32, ", without A's gathers"),
                        (Skip::All, Elem::F32, ", without any gathers"),
                        (Skip::None, Elem::BF16, ", a BF16 result"),
                    ]
                };
                for &(skip, out, variant) in variants {
                    skip.set();
                    let mut outs = Vec::new();
                    let us = trace_slope_us(&mut s, PREFILL_REPS, 1, SAMPLES, |s| {
                        outs.push(product_as(s, &a, &b, fidelity, out))
                    });
                    let (units, [read, read_a, read_b]) =
                        traced_reads(&mut s, |s| product_as(s, &a, &b, fidelity, out));
                    Skip::None.set();
                    if skip == Skip::None && !skip_reload && out == Elem::F32 {
                        let got = s.download(outs.last().unwrap()).unwrap();
                        check_exact(&what, &got, &a_dec, &b_dec, [m, k, n]);
                    }
                    for t in outs {
                        s.free(t).unwrap();
                    }
                    let tflops = flops / us / 1e6;
                    // A K-tile pair is 2 * 32^3 flops; each unit's share of the product's pairs.
                    let pairs = (m * k * n) as f64 / 32768.0;
                    let ns_a_pair = us * 1e3 * units.max(1) as f64 / pairs;
                    println!(
                        "MEASURE contract {what}{variant}: {us:.1} us, {tflops:.2} TFLOPS on {units} \
                         units ({ns_a_pair:.1} ns a K-tile pair a unit); GDDR read {read:.1} MB \
                         (A {read_a:.1}, B {read_b:.1})"
                    );
                    bench(&format!("contract {what}{variant}"), "TFLOPS", tflops);
                }
                if !skip_reload && std::env::var("TT_CONTRACT_PIPELINE").as_deref() == Ok("1") {
                    // `TT_CONTRACT_PIPELINE_SKIP=a|a-senders|senders|all`: the meter on that variant.
                    let skip = match std::env::var("TT_CONTRACT_PIPELINE_SKIP").as_deref() {
                        Err(_) => Skip::None,
                        Ok("a") => Skip::A,
                        Ok("a-senders") => Skip::ASenders,
                        Ok("senders") => Skip::Senders,
                        Ok("all") => Skip::All,
                        Ok(v) => panic!("TT_CONTRACT_PIPELINE_SKIP: a, a-senders, senders or all, not {v:?}"),
                    };
                    skip.set();
                    pipeline(&mut s, &what, |s| product(s, &a, &b, fidelity));
                    Skip::None.set();
                }
                for t in [a, b] {
                    s.free(t).unwrap();
                }
                if !skip_reload {
                    let (pcc, err) = read_accuracy(&mut s, (fa, fb, fidelity), [m, k, n]);
                    println!(
                        "MEASURE contract accuracy {what}: PCC {pcc:.7} against the source, \
                         largest error {err:.3e} of the decoded product's largest"
                    );
                }
            }
        }
        // The blocks this process measured and chose (`BlockStream::Measured`): a choice among
        // blocks timed alike can differ from one process to the next, and moves a product's
        // TFLOPS with it, so each run says which it ran.
        let mut chosen = tt_kernels::tensor::measured();
        chosen.sort_by_key(|(q, _, _)| format!("{q:?}"));
        for (q, choice, times) in chosen {
            println!("MEASURE contract block {q:?}: {choice:?}, [Auto, chosen] us {times:?}");
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_performance_contract"]
fn prefill_products() {
    prefill(false);
}

/// Every block a measured choice can reach for each prefill shape and configuration (its
/// candidates, then their neighbours until none is new: every climb's path), each timed as the
/// measurement times a candidate (`Session::time_product`, at the copies it would take). A block
/// that does not capture is skipped by the measurement (it once ended it, leaving the product on
/// `Auto`'s block in some processes, 2026-11-17); this lists each, with the cause. Lines:
/// `CAPTURE <what> <block> <reuse>: <error>`, then `MEASURE capture <what>: ...`.
/// Alone, all 3,310 blocks of the 1.7B's `down` at 128 / 256 rows and `gate|up` at 128 captured
/// (`1794882561`, ~20 minutes a shape; give one or two shapes an hour): a refusal depends on what
/// the model holds while it measures, not on the block.
#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_performance_contract::prefill_blocks_capture"]
fn prefill_blocks_capture() {
    use tt_kernels::session::{MEASURE_COPIES_MOST, MEASURE_SPAN_US};
    use tt_kernels::tensor::{self, BlockStream, Reuse};
    fork_scope(|| {
        let mut s = open();
        let pull = Some(Reuse::Pull {
            holders: tt_kernels::tile_op::reuse::AUTO_HOLDERS,
            b_holders: None,
        });
        for [m, k, n] in prefill_shapes() {
            let (av, bv) = (integers(m * k, 1), integers(k * n, 3));
            for &(fa, fb, fidelity) in &prefill_configs() {
                let what = format!(
                    "[{m},{k}]@[{k},{n}] A {} B {} {}",
                    name(fa),
                    name(fb),
                    fid(fidelity)
                );
                let (a, _) = operand(&mut s, fa, false, &av, m, k);
                let (b, _) = operand(&mut s, fb, true, &bv, k, n);
                let Some(q) = s
                    .block_question_of((&a, false), (&b, false), fidelity)
                    .unwrap()
                else {
                    println!("MEASURE capture {what}: not a blocked product");
                    continue;
                };
                let mut reach = tensor::block_stream_candidates(&q, pull);
                let mut i = 0;
                while i < reach.len() {
                    for c in tensor::block_stream_neighbours(&q, reach[i], pull) {
                        if !reach.contains(&c) {
                            reach.push(c);
                        }
                    }
                    i += 1;
                }
                let time = |s: &mut Card, c: tensor::BlockChoice, copies: usize| {
                    s.time_product(
                        (&a, false),
                        (&b, false),
                        SrcRoute::Tf32FromFp32,
                        fidelity,
                        BUDGET,
                        BlockStream::Fixed(c.block),
                        c.reuse,
                        copies,
                    )
                };
                let copies = time(&mut s, reach[0], 1).map_or(1, |us| {
                    ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
                });
                let mut failed = 0;
                for &c in &reach {
                    if let Err(e) = time(&mut s, c, copies) {
                        failed += 1;
                        println!("CAPTURE {what} {:?} {:?}: {e}", c.block, c.reuse);
                    }
                }
                println!(
                    "MEASURE capture {what}: {} blocks reachable, {failed} did not capture \
                     ({copies} copies; {q:?})",
                    reach.len()
                );
                s.free(a).unwrap();
                s.free(b).unwrap();
            }
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The units a block of `[mb, kq, nb]` tiles runs on for a question's `[mt, kt, nt]`: one
/// block a unit, as many as there are, at most the question's units.
fn block_units(q: &tt_kernels::tensor::BlockQuestion, [mb, _, nb]: [usize; 3]) -> usize {
    (q.tiles[0].div_ceil(mb) * q.tiles[2].div_ceil(nb)).min(q.units)
}

/// A product's span in a trace of `copies` of it, on the card (the profile mode, a `--profile`
/// build): `(the first copy's, the median of the others')`, us, each the median over replays. A
/// later copy pays its own fill and barrier after another op, as a product does in a model's
/// chunk; the first also pays the replay's start. `None` without the profile feature.
fn copy_spans(
    s: &mut Card,
    copies: usize,
    op: impl Fn(&mut Card) -> DramTensor,
) -> Option<(f64, f64)> {
    use tt_kernels::profile_mode::ProfileOptions;
    let options = ProfileOptions::default();
    s.profile_mode(Some(options)).ok()?;
    // Copies that do not depend on each other would be one op of the trace, no barrier between
    // them (`Session::set_barrier_prune`): a chunk's products follow ops they depend on.
    s.set_barrier_prune(false);
    s.begin_trace().unwrap();
    let outs: Vec<DramTensor> = (0..copies).map(|_| op(s)).collect();
    let id = s.end_trace().unwrap();
    s.set_barrier_prune(std::env::var("TT_BARRIER_PRUNE").as_deref() != Ok("0"));
    // The capture's own stamps are not a replay's.
    s.profile_mode(None).unwrap();
    s.profile_mode(Some(options)).unwrap();
    for _ in 0..5 {
        s.replay(id).unwrap();
    }
    s.sync().unwrap();
    let report = s.profile_mode(None).unwrap().expect("the mode was on");
    s.release_trace(id).unwrap();
    for t in outs {
        s.free(t).unwrap();
    }
    let t = report.traces.values().next()?;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let spans: Vec<f64> = t
        .samples
        .iter()
        .map(|reps| {
            median(
                reps.iter()
                    .map(|r| r.span as f64 / report.ticks_per_us)
                    .collect(),
            )
        })
        .collect();
    let first = *spans.first()?;
    Some((first, median(spans[1..].to_vec())))
}

/// Roadmap W2's short-chunk products, P0 (bounded before anything is built): what holds a
/// prefill chunk's products back at 128-256 rows. For each shape (`TT_CONTRACT_PREFILL`) at the
/// performance contract (`TT_CONTRACT_PREFILL_CONFIGS`, BF16 `A` x BFP8 `B` at HiFi2 by
/// default):
/// - **every block a measured choice can reach**, each timed as the measurement times it (the
///   slope of `Session::time_product`): `MAP <what> reach ...`, the best of them, and the best
///   on at least `TT_CONTRACT_WIDE` units (88): whether the candidate set misses a block;
/// - **a shortlist** (the session's own measured choice, the best reachable, the best three
///   wide, and `TT_CONTRACT_MAP_BLOCKS=mb,kq,nb;...`), each with nothing, `A`'s gathers and
///   every gather skipped (`Skip`): its slope; the span of a later copy in a trace of
///   `MAP_COPIES` (a `--profile` build: a product's cost after another op, as in a chunk, which
///   the slope leaves out); and its GDDR reads (`A`, `B`), which show each skip removes what it
///   claims. `MAP <what> <tag> [mb,kq,nb] <units>u <skip>: slope .. us, first .. later .. us, A
///   .. MB, B .. MB`.
///
/// `cargo xtask bench --profile --device 0 --timeout-secs 3600 --filter
/// silicon_probe_performance_contract::prefill_map` with one or two shapes a run (a shape's
/// reach is ~1,000-1,600 blocks, ~1.3 s each).
#[test]
#[ignore = "a probe: cargo xtask bench --profile --filter silicon_probe_performance_contract::prefill_map"]
fn prefill_map() {
    use tt_kernels::session::{MEASURE_COPIES_MOST, MEASURE_SPAN_US};
    use tt_kernels::tensor::{self, BlockChoice, BlockStream, Reuse};
    const MAP_COPIES: usize = 4;
    let wide: usize = std::env::var("TT_CONTRACT_WIDE").map_or(88, |v| v.parse().unwrap());
    let named: Vec<[usize; 3]> = std::env::var("TT_CONTRACT_MAP_BLOCKS").map_or(vec![], |v| {
        v.split(';')
            .map(|b| {
                let d: Vec<usize> = b.split(',').map(|x| x.trim().parse().unwrap()).collect();
                [d[0], d[1], d[2]]
            })
            .collect()
    });
    let configs = if std::env::var("TT_CONTRACT_PREFILL_CONFIGS").is_ok() {
        prefill_configs()
    } else {
        vec![(TileFormat::BF16, TileFormat::BFP8, Fidelity::HiFi2)]
    };
    fork_scope(|| {
        let mut s = open();
        let pull = Some(Reuse::Pull {
            holders: tt_kernels::tile_op::reuse::AUTO_HOLDERS,
            b_holders: None,
        });
        for [m, k, n] in prefill_shapes() {
            let (av, bv) = (integers(m * k, 1), integers(k * n, 3));
            for &(fa, fb, fidelity) in &configs {
                let what = format!(
                    "[{m},{k}]@[{k},{n}] A {} B {} {}",
                    name(fa),
                    name(fb),
                    fid(fidelity)
                );
                let (a, a_dec) = operand(&mut s, fa, false, &av, m, k);
                let (b, b_dec) = operand(&mut s, fb, true, &bv, k, n);
                let Some(q) = s
                    .block_question_of((&a, false), (&b, false), fidelity)
                    .unwrap()
                else {
                    println!("MAP {what}: not a blocked product");
                    continue;
                };
                // The session's own choice, as a model's capture makes it.
                s.set_block_stream(BlockStream::Measured);
                s.begin_trace().unwrap();
                let out = product(&mut s, &a, &b, fidelity);
                let id = s.end_trace().unwrap();
                s.release_trace(id).unwrap();
                s.free(out).unwrap();
                let today = tensor::measured()
                    .into_iter()
                    .find(|(asked, _, _)| *asked == q)
                    .and_then(|(_, c, times)| c.map(|c| (c, times)));
                println!("MAP {what}: {q:?}; measured {today:?}");

                let time = |s: &mut Card, c: BlockChoice, copies: usize| {
                    s.time_product(
                        (&a, false),
                        (&b, false),
                        SrcRoute::Tf32FromFp32,
                        fidelity,
                        BUDGET,
                        BlockStream::Fixed(c.block),
                        c.reuse,
                        copies,
                    )
                };
                let mut reach = tensor::block_stream_candidates(&q, pull);
                let mut i = 0;
                while i < reach.len() {
                    for c in tensor::block_stream_neighbours(&q, reach[i], pull) {
                        if !reach.contains(&c) {
                            reach.push(c);
                        }
                    }
                    i += 1;
                }
                let copies = time(&mut s, reach[0], 1).map_or(1, |us| {
                    ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
                });
                let mut timed: Vec<(BlockChoice, f64)> = reach
                    .iter()
                    .filter_map(|&c| time(&mut s, c, copies).ok().map(|us| (c, us)))
                    .collect();
                timed.sort_by(|x, y| x.1.total_cmp(&y.1));
                let line = |tag: &str, (c, us): (BlockChoice, f64)| {
                    println!(
                        "MAP {what} reach {tag}: {:?} {:?} on {} units, slope {us:.1} us",
                        c.block,
                        c.reuse,
                        block_units(&q, c.block)
                    )
                };
                println!(
                    "MAP {what} reach: {} blocks, {} timed ({copies} copies)",
                    reach.len(),
                    timed.len()
                );
                for &t in timed.iter().take(5) {
                    line("best", t);
                }
                let widest: Vec<(BlockChoice, f64)> = timed
                    .iter()
                    .copied()
                    .filter(|(c, _)| block_units(&q, c.block) >= wide)
                    .collect();
                for &t in widest.iter().take(5) {
                    line(&format!("best on {wide}+ units"), t);
                }
                // By occupancy: the best block at each count of units.
                let mut by_units: Vec<(usize, BlockChoice, f64)> = vec![];
                for &(c, us) in &timed {
                    let u = block_units(&q, c.block);
                    if !by_units.iter().any(|(v, _, _)| *v == u) {
                        by_units.push((u, c, us));
                    }
                }
                by_units.sort_by_key(|t| t.0);
                for (u, c, us) in by_units {
                    println!(
                        "MAP {what} reach by units: {u} units, best {:?} {:?}, slope {us:.1} us",
                        c.block, c.reuse
                    );
                }

                let mut short: Vec<(String, BlockChoice)> = vec![];
                let mut add = |tag: &str, c: BlockChoice| {
                    if !short.iter().any(|(_, d)| *d == c) {
                        short.push((tag.to_string(), c));
                    }
                };
                if let Some((c, _)) = today {
                    add("today", c);
                }
                if let Some(&(c, _)) = timed.first() {
                    add("best", c);
                }
                for &(c, _) in widest.iter().take(3) {
                    add("wide", c);
                }
                for &block in &named {
                    add(
                        "named",
                        BlockChoice {
                            block,
                            reuse: Reuse::Off,
                        },
                    );
                }
                for (tag, c) in short {
                    for (skip, label) in
                        [(Skip::None, "all"), (Skip::A, "no A"), (Skip::All, "none")]
                    {
                        skip.set();
                        let slope = time(&mut s, c, copies);
                        s.set_block_stream(BlockStream::Fixed(c.block));
                        s.set_operand_reuse(c.reuse).unwrap();
                        let spans =
                            copy_spans(&mut s, MAP_COPIES, |s| product(s, &a, &b, fidelity));
                        let (units, [_, read_a, read_b]) =
                            traced_reads(&mut s, |s| product(s, &a, &b, fidelity));
                        if skip == Skip::None {
                            let out = product(&mut s, &a, &b, fidelity);
                            let got = s.download(&out).unwrap();
                            s.free(out).unwrap();
                            check_exact(&what, &got, &a_dec, &b_dec, [m, k, n]);
                        }
                        s.set_operand_reuse(Reuse::Off).unwrap();
                        s.set_block_stream(BlockStream::Measured);
                        Skip::None.set();
                        let slope =
                            slope.map_or_else(|e| format!("({e})"), |us| format!("{us:.1}"));
                        let spans = spans.map_or("(no profile)".to_string(), |(f, l)| {
                            format!("first {f:.1} later {l:.1}")
                        });
                        println!(
                            "MAP {what} {tag} {:?} {:?} {units}u {label}: slope {slope} us, \
                             {spans} us, A {read_a:.1} MB, B {read_b:.1} MB",
                            c.block, c.reuse
                        );
                    }
                }
                s.free(a).unwrap();
                s.free(b).unwrap();
            }
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_performance_contract"]
fn prefill_products_without_the_reload() {
    prefill(true);
}
