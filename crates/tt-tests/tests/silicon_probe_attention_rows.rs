//! What a decode step's attention as one op (`Session::attention_rows`) spends its time on, kernel
//! by kernel: `docs/guide/attention.md`.
//!
//! `cargo xtask silicon --release --device 0 --include-ignored --filter silicon_probe_attention_rows`
//!
//! A SmolLM2-1.7B layer's attention (32 heads of `head_dim` 64, one query row each, keys and
//! values column blocks of position-major `[l, 2048]` caches) on every tile of the card, traced
//! (so the time is the card's): the whole op, then the op with each of its seven kernels left out
//! in turn (`attention::probe_stages`; the result is then wrong, its time is the point), and the
//! op with only its first kernel. A trace holds `REPS` copies of the op; the op's time is the
//! difference from a trace of one, over `REPS - 1`.
//!
//! Validated outside the timing: the whole op's replay equals its eager run bit for bit.
#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_kernels::attention::{probe_stages, Item, Stage, Stages};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::profile_mode::OpBytes;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem};
use tt_kernels::trace::TraceId;
use tt_tests::backend::device_index;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

type Card = Session<tt_kmd::Kmd>;

const WARMUPS: usize = 2;
const SAMPLES: usize = 9;
const REPS: usize = 8;
const KERNELS: [&str; 7] = ["qk", "scale+mask", "max", "sub_exp", "sum", "div", "pv"];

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

fn replay_us(s: &mut Card, trace: TraceId) -> f64 {
    let mut v: Vec<f64> = (0..WARMUPS + SAMPLES)
        .map(|_| {
            let t = Instant::now();
            s.replay(trace).unwrap();
            s.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6
        })
        .skip(WARMUPS)
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// What `op` moves through GDDR, as its capture's records count it (`trace::OpRecord::bytes`):
/// slots and every list's reads, not the operands' data.
fn op_bytes(s: &mut Card, op: impl FnOnce(&mut Card) -> DramTensor) -> OpBytes {
    s.set_count_trace_bytes(true);
    s.begin_trace().unwrap();
    let out = op(s);
    let id = s.end_trace().unwrap();
    s.set_count_trace_bytes(false);
    let mut bytes = OpBytes::default();
    for o in s.trace_ops(id).unwrap() {
        bytes.add(&o.bytes);
    }
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    bytes
}

fn op_us(s: &mut Card, mut op: impl FnMut(&mut Card) -> DramTensor) -> (f64, DramTensor) {
    let mut last = Vec::new();
    let mut trace = |s: &mut Card, n: usize, last: &mut Vec<DramTensor>| {
        s.begin_trace().unwrap();
        for _ in 0..n {
            last.push(op(s));
        }
        s.end_trace().unwrap()
    };
    let one = trace(s, 1, &mut last);
    let many = trace(s, REPS, &mut last);
    let (t1, tn) = (replay_us(s, one), replay_us(s, many));
    let out = last.pop().unwrap();
    for t in last {
        s.free(t).unwrap();
    }
    ((tn - t1) / (REPS - 1) as f64, out)
}

#[test]
#[ignore = "benchmark"]
fn attention_rows_kernel_by_kernel() {
    let card = device_index();
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let (heads, d) = (32usize, 64usize);
        for l in [64usize, 512] {
            let q = s.upload(&floats(1, heads * d), heads, d).unwrap();
            let k = s.upload(&floats(2, l * heads * d), l, heads * d).unwrap();
            let v = s.upload(&floats(3, l * heads * d), l, heads * d).unwrap();
            let later: Vec<u32> = (0..l).map(|p| u32::from(p + 1 == l)).collect();
            let mask = s.upload_bits(&later, 1, l, Elem::Bool).unwrap();
            let items: Vec<Item> = (0..heads)
                .map(|h| Item::stacked(h, 1, d, [h, 0], [0, h * d], [0, h * d]))
                .collect();
            let mut op = |s: &mut Card| {
                s.attention_rows(
                    &tt_kernels::attention::Rows {
                        of: tt_kernels::attention::Operands {
                            q: &q,
                            k: &k,
                            v: &v,
                            mask: &mask,
                        },
                        items: &items,
                        place: tt_kernels::attention::Placement::stacked(items.len(), 1, d),
                        dims: [1, d, l, d],
                        scale: 0.125,
                        how: (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into(),
                        sinks: None,
                    },
                    BUDGET,
                )
                .unwrap()
            };
            let eager = op(&mut s);
            let want = s.download(&eager).unwrap();
            s.free(eager).unwrap();
            let (whole, out) = op_us(&mut s, &mut op);
            let got = s.download(&out).unwrap();
            s.free(out).unwrap();
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "l {l}: the replay is the eager op"
            );
            println!("MEASURE attention-rows l {l}: whole op {whole:.1} us");
            for (stage, name) in Stage::ALL.into_iter().zip(KERNELS).skip(1) {
                probe_stages(Stages::Without(stage));
                let (us, out) = op_us(&mut s, &mut op);
                s.free(out).unwrap();
                println!(
                    "MEASURE attention-rows l {l}: without {name} {us:.1} us ({:.1} us its own)",
                    whole - us
                );
            }
            probe_stages(Stages::Only(&[Stage::Scores]));
            let (us, out) = op_us(&mut s, &mut op);
            s.free(out).unwrap();
            println!("MEASURE attention-rows l {l}: reads, qk and writes only {us:.1} us");
            // Which kernel before `SUB_EXP` or `DIV` makes it slow, if any.
            for set in [
                &[Stage::SubExp][..],
                &[Stage::Div],
                &[Stage::ScaleMask, Stage::Div],
                &[Stage::Sum, Stage::Div],
                &[Stage::Max, Stage::SubExp],
                &[Stage::ScaleMask, Stage::SubExp],
                &[Stage::SubExp, Stage::Div],
            ] {
                probe_stages(Stages::Only(set));
                let (with, out) = op_us(&mut s, &mut op);
                s.free(out).unwrap();
                let names: Vec<_> = set.iter().map(|&s| KERNELS[s as usize]).collect();
                println!(
                    "MEASURE attention-rows l {l}: qk, {names:?}: {with:.1} us ({:.1} over qk alone)",
                    with - us
                );
            }
            probe_stages(Stages::All);
            // The same kinds as ordinary element-wise ops on one unit: `[1, l]` by a `[1, 1]`
            // column, row-limited, as RMSNorm's `DIV` runs.
            s.set_spread(tt_kernels::session::Spread::Fixed(1));
            let row = s.upload(&floats(4, l), 1, l).unwrap();
            let col = s.upload(&[3.0], 1, 1).unwrap();
            for (name, kind) in [
                ("mul", tt_kernels::kind::MUL),
                ("div", tt_kernels::sfpu::ops::kind_sfpu::DIV),
                ("sub_exp", tt_kernels::sfpu::ops::kind_sfpu::SUB_EXP),
            ] {
                let e = tt_kernels::tensor::Eltwise {
                    kind,
                    scalar: 0.0,
                    scalar2: 0.0,
                };
                let (us, out) = op_us(&mut s, |s| s.eltwise(e, &row, Some(&col)).unwrap());
                s.free(out).unwrap();
                println!(
                    "MEASURE attention-rows l {l}: element-wise {name} [1, {l}] by [1, 1] on one unit {us:.1} us"
                );
            }
            // `DIV` by special divisors, the column's other rows as the upload leaves them.
            for (name, d) in [
                ("0", 0.0f32),
                ("denormal", f32::from_bits(0x0000_1234)),
                ("nan", f32::NAN),
                ("inf", f32::INFINITY),
                ("2^-140 normalish", 1e-38),
            ] {
                let dcol = s.upload(&[d], 1, 1).unwrap();
                let e = tt_kernels::tensor::Eltwise {
                    kind: tt_kernels::sfpu::ops::kind_sfpu::DIV,
                    scalar: 0.0,
                    scalar2: 0.0,
                };
                let (us, out) = op_us(&mut s, |s| s.eltwise(e, &row, Some(&dcol)).unwrap());
                s.free(out).unwrap();
                s.free(dcol).unwrap();
                println!(
                    "MEASURE attention-rows l {l}: element-wise div [1, {l}] by {name} on one unit {us:.1} us"
                );
            }
            s.set_spread(tt_kernels::session::Spread::All);
            s.free(row).unwrap();
            s.free(col).unwrap();
            for t in [q, k, v, mask] {
                s.free(t).unwrap();
            }
        }
    }) {
        panic!("{e}");
    }
}

/// The 1.7B's batch-32 decode attention operands (`attention_rows_batched`): 32 sequences of 32
/// heads of `head_dim` 64, the queries as RoPE leaves them, the keys and values each sequence's
/// block of a BF16 `[32 x 512, 2048]` cache, the context where the queries lay.
struct Batch32 {
    d: usize,
    q: DramTensor,
    k: DramTensor,
    v: DramTensor,
    place: tt_kernels::attention::Placement,
    all: Vec<Item>,
}

impl Batch32 {
    fn upload(s: &mut Card) -> Self {
        use tt_kernels::attention::Placement;
        use tt_kernels::tensor::Pad;
        let (batch, heads, d, max_len) = (32usize, 32usize, 64usize, 512usize);
        let width = heads * d;
        let q = s.upload(&floats(1, batch * width), batch, width).unwrap();
        let bf16 = |s: &mut Card, seed: u64| {
            let wide = s
                .upload(
                    &floats(seed, batch * max_len * width),
                    batch * max_len,
                    width,
                )
                .unwrap();
            let narrow = s.bf16_from_f32(&wide).unwrap();
            s.free(wide).unwrap();
            DramTensor::from_bf16(narrow, Pad::Zero)
        };
        let k = bf16(s, 2);
        let v = bf16(s, 3);
        let place = Placement {
            q_step: [1, 0],
            o_step: [1, 0],
            out: [batch, width],
        };
        let all: Vec<Item> = (0..batch * heads)
            .map(|i| {
                let (b, h) = (i / heads, i % heads);
                Item {
                    q: [b, h * d],
                    k: [b * max_len, h * d],
                    v: [b * max_len, h * d],
                    o: [b, h * d],
                }
            })
            .collect();
        Batch32 {
            d,
            q,
            k,
            v,
            place,
            all,
        }
    }
}

/// A batch-32 decode step's attention (`docs/guide/attention.md`): 32 sequences of 32 heads
/// of `head_dim` 64, 1,024 items, the queries as RoPE leaves them (sequence `b` on row `b`, head `h`
/// at column `h d`) and the context where they lay (`Placement`), the keys and values each
/// sequence's block of a BF16 `[32 x 512, 2048]` cache, as `traced_batched_generation` runs it. At
/// each length bucket: the whole op, each kernel left out, the reads with `qk` alone; then a unit's
/// items against its time (120 / 480 / 1,024 items on every unit: 1 / 4 / ~9 a unit), which splits
/// what an item costs from what a unit's op costs once.
#[test]
#[ignore = "benchmark"]
fn attention_rows_batched() {
    let card = device_index();
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let Batch32 {
            d,
            q,
            k,
            v,
            place,
            all,
        } = Batch32::upload(&mut s);
        for l in [64usize, 128, 256, 512] {
            let later: Vec<u32> = (0..l).map(|p| u32::from(p + 1 == l)).collect();
            let mask = s.upload_bits(&later, 1, l, Elem::Bool).unwrap();
            let kv_mb = (all.len() * 2 * l * d * 2) as f64 / 1e6;
            let op = |s: &mut Card, items: &[Item]| {
                s.attention_rows(
                    &tt_kernels::attention::Rows {
                        of: tt_kernels::attention::Operands {
                            q: &q,
                            k: &k,
                            v: &v,
                            mask: &mask,
                        },
                        items,
                        place,
                        dims: [1, d, l, d],
                        scale: 0.125,
                        how: (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into(),
                        sinks: None,
                    },
                    BUDGET,
                )
                .unwrap()
            };
            let eager = op(&mut s, &all);
            let want = s.download(&eager).unwrap();
            s.free(eager).unwrap();
            let (whole, out) = op_us(&mut s, |s| op(s, &all));
            let got = s.download(&out).unwrap();
            s.free(out).unwrap();
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "l {l}: the replay is the eager op"
            );
            println!(
                "MEASURE attention-batched l {l}: 1,024 items, whole op {whole:.1} us \
                 ({kv_mb:.1} MB of keys and values, {:.0} GB/s)",
                kv_mb * 1e3 / whole
            );
            for (stage, name) in Stage::ALL.into_iter().zip(KERNELS).skip(1) {
                probe_stages(Stages::Without(stage));
                let (us, out) = op_us(&mut s, |s| op(s, &all));
                s.free(out).unwrap();
                println!(
                    "MEASURE attention-batched l {l}: without {name} {us:.1} us ({:.1} us its own)",
                    whole - us
                );
            }
            probe_stages(Stages::Only(&[Stage::Scores]));
            let (us, out) = op_us(&mut s, |s| op(s, &all));
            s.free(out).unwrap();
            println!("MEASURE attention-batched l {l}: reads, qk and writes only {us:.1} us");
            probe_stages(Stages::All);
            // Batch 1, 4, 8 and 32's items (32 heads a sequence), as many heads a job as fit and
            // one a job.
            for n in [32usize, 120, 256, 480, 1024] {
                for cap in [0usize, 1] {
                    tt_kernels::attention::probe_heads_a_job(cap);
                    let (us, out) = op_us(&mut s, |s| op(s, &all[..n]));
                    s.free(out).unwrap();
                    let per = if cap == 1 {
                        "one head a job"
                    } else {
                        "heads a job as fit"
                    };
                    println!(
                        "MEASURE attention-batched l {l}: {n} items on every unit, {per} {us:.1} us \
                         ({:.2} a unit)",
                        n as f64 / 120.0
                    );
                }
            }
            tt_kernels::attention::probe_heads_a_job(0);
            s.free(mask).unwrap();
        }
        for t in [q, k, v] {
            s.free(t).unwrap();
        }
    }) {
        panic!("{e}");
    }
}

/// The bound of reading ahead (`docs/guide/attention.md`): how much of the batched op a unit could save by
/// reading its next job's keys and values while its current job's kernels run. For batch 32's and
/// batch 8's items (1,024 and 256) at each length (`TT_ATTENTION_LENGTHS`, default `256,512`):
/// - the whole op;
/// - its reads and writes beside one small kernel (the maximum; `probe_stages`): what the reads
///   alone take;
/// - its kernels and writes with no reads (`probe_skip_gathers`): what the kernels alone take;
/// - the regions (packets) and batches a unit runs (`DataflowStats`), which say how often a job
///   waits for the previous one's writes as well as its kernels.
///
/// The overlap's ceiling is the whole op less the larger of the two. `TT_ATTENTION_ARENA=capture`
/// plans every traced op in a model capture's arena (96 KiB kept for a residency region), so its
/// heads a job are the model's. `TT_ATTENTION_PIPELINE=1` (a `--profile` build) also meters each
/// variant in the profile mode's pipeline detail (`tt_tests::pipeline_meter`), its units ranked
/// by their reads' issue time against their grid position and channels.
///
/// Attention's read rate (`docs/guide/attention.md`): each variant also reports the
/// bytes its capture's records read (slots, the mask's runs and the query rows), and the whole op
/// and the reads alone run again without the mask's reads (`probe_skip_mask`), which bounds what
/// reading the mask once a job costs. `TT_IN_FLIGHT_CAP` (B's own cap) is swept by process;
/// `TT_ATTENTION_ITEMS` picks the item counts (default `1024,256`).
#[test]
#[ignore = "benchmark"]
fn attention_rows_read_ahead_bound() {
    use tt_kernels::attention::{probe_skip_gathers, probe_skip_mask};
    let card = device_index();
    let counts: Vec<usize> = std::env::var("TT_ATTENTION_ITEMS").map_or_else(
        |_| vec![1024, 256],
        |v| v.split(',').map(|x| x.trim().parse().unwrap()).collect(),
    );
    // B's own reads' cap, as `DataMover` sets it (`TT_IN_FLIGHT_CAP`, a development knob).
    let cap = std::env::var("TT_IN_FLIGHT_CAP")
        .unwrap_or_else(|_| tt_isa::dm::TILE_IN_FLIGHT_CAP.to_string());
    let lengths: Vec<usize> = std::env::var("TT_ATTENTION_LENGTHS").map_or_else(
        |_| vec![256, 512],
        |v| v.split(',').map(|x| x.trim().parse().unwrap()).collect(),
    );
    let capture_arena = std::env::var("TT_ATTENTION_ARENA").is_ok_and(|v| v == "capture");
    let metered = std::env::var("TT_ATTENTION_PIPELINE").is_ok_and(|v| v == "1");
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let Batch32 {
            d,
            q,
            k,
            v,
            place,
            all,
        } = Batch32::upload(&mut s);
        if capture_arena {
            s.set_l1_region(96 * 1024);
        }
        let arena = if capture_arena {
            "capture arena"
        } else {
            "eager arena"
        };
        for &l in &lengths {
            let later: Vec<u32> = (0..l).map(|p| u32::from(p + 1 == l)).collect();
            let mask = s.upload_bits(&later, 1, l, Elem::Bool).unwrap();
            let op = |s: &mut Card, items: &[Item]| {
                s.attention_rows(
                    &tt_kernels::attention::Rows {
                        of: tt_kernels::attention::Operands {
                            q: &q,
                            k: &k,
                            v: &v,
                            mask: &mask,
                        },
                        items,
                        place,
                        dims: [1, d, l, d],
                        scale: 0.125,
                        how: (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into(),
                        sinks: None,
                    },
                    BUDGET,
                )
                .unwrap()
            };
            for &n in &counts {
                let items = &all[..n];
                // The replay keeps the eager op's bits (the variants below do not: timing only).
                let eager = op(&mut s, items);
                let want = s.download(&eager).unwrap();
                s.free(eager).unwrap();
                let (whole, out) = op_us(&mut s, |s| op(s, items));
                let got = s.download(&out).unwrap();
                s.free(out).unwrap();
                // Only the items' sequences' rows are written (32 heads a sequence); the rest of
                // the `[32, 2048]` result is undefined.
                let written = n / 32 * 32 * d;
                assert_eq!(
                    got[..written]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    want[..written]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    "l {l}, {n} items: the replay is the eager op"
                );
                // (name, kernels kept, reads skipped, mask skipped)
                let maximum = Stages::Only(&[Stage::Max]);
                let variants: [(&str, Stages<'_>, bool, bool); 5] = [
                    ("whole op", Stages::All, false, false),
                    ("reads and writes, the maximum alone", maximum, false, false),
                    ("kernels and writes, no reads", Stages::All, true, false),
                    ("whole op, no mask", Stages::All, false, true),
                    (
                        "reads and writes, the maximum alone, no mask",
                        maximum,
                        false,
                        true,
                    ),
                ];
                let mut times = [0.0f64; 5];
                for (t, &(name, stages, skip, no_mask)) in times.iter_mut().zip(&variants) {
                    probe_stages(stages);
                    probe_skip_gathers(skip);
                    probe_skip_mask(no_mask);
                    let before = s.dataflow_stats().clone();
                    let out = op(&mut s, items);
                    s.free(out).unwrap();
                    let after = s.dataflow_stats().clone();
                    let bytes = op_bytes(&mut s, |s| op(s, items));
                    let (us, out) = op_us(&mut s, |s| op(s, items));
                    s.free(out).unwrap();
                    *t = us;
                    // `b`: the gathers' `B`, the keys and values in their slots; the rest of the
                    // reads are the mask's runs and the query rows.
                    let (kv, rest) = (bytes.b, bytes.read - bytes.b);
                    println!(
                        "MEASURE attention-ahead l {l} {n} items {arena} cap {cap}: {name} {us:.1} us; \
                         reads {:.1} MB ({:.1} keys and values, {:.1} mask and queries) in {} \
                         entries, {:.0} GB/s; eager: {} regions, {} batches, {} pack waits, {} \
                         release waits",
                        bytes.read as f64 / 1e6,
                        kv as f64 / 1e6,
                        rest as f64 / 1e6,
                        bytes.reads,
                        bytes.read as f64 / 1e3 / us,
                        after.regions - before.regions,
                        after.batches - before.batches,
                        after.pack_waits - before.pack_waits,
                        after.release_waits - before.release_waits,
                    );
                    if metered {
                        tt_tests::pipeline_meter::pipeline(
                            &mut s,
                            &format!("attention l {l} {n} items {arena} cap {cap} {name}"),
                            &[],
                            8,
                            |s| op(s, items),
                        );
                    }
                }
                probe_stages(Stages::All);
                probe_skip_gathers(false);
                probe_skip_mask(false);
                let [whole_t, reads, kernels, no_mask, reads_no_mask] = times;
                println!(
                    "MEASURE attention-ahead l {l} {n} items {arena} cap {cap}: bound {:.1} us a \
                     layer (whole {whole_t:.1}, reads {reads:.1}, kernels {kernels:.1}; the first \
                     replay of the whole op {whole:.1})",
                    whole_t - reads.max(kernels),
                );
                println!(
                    "MEASURE attention-ahead l {l} {n} items {arena} cap {cap}: the mask's bound \
                     {:.1} us a layer (whole {whole_t:.1} against {no_mask:.1} without it; reads \
                     alone {reads:.1} against {reads_no_mask:.1})",
                    whole_t - no_mask,
                );
            }
            s.free(mask).unwrap();
        }
        for t in [q, k, v] {
            s.free(t).unwrap();
        }
    }) {
        panic!("{e}");
    }
}

/// A decode row's RMSNorm as one op (`Session::rms_norm`) against the statistic op and its `DIV`,
/// at `K` 2048 on 64 units, traced: the time a norm takes each way.
#[test]
#[ignore = "benchmark"]
fn rms_norm_one_op_against_two() {
    let card = device_index();
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_spread(tt_kernels::session::Spread::Fixed(64));
        let k = 2048;
        let raw = s.upload(&floats(5, k), 1, k).unwrap();
        let one = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::MUL_SCALAR,
            scalar: 1.0,
            scalar2: 0.0,
        };
        let x = s.eltwise(one, &raw, None).unwrap();
        for fused in [true, false] {
            s.set_rms_divide(fused);
            for units in [8usize, 16, 32, 64] {
                s.set_spread(tt_kernels::session::Spread::Fixed(units));
                let (us, out) = op_us(&mut s, |s| s.rms_norm(&x, None, 1e-5).unwrap());
                s.free(out).unwrap();
                println!("MEASURE rms-norm K {k} on {units} units, one op {fused}: {us:.1} us");
            }
        }
        s.set_rms_divide(true);
        s.set_spread(tt_kernels::session::Spread::Fixed(64));
        let (us, out) = op_us(&mut s, |s| s.rms(&x, 1e-5).unwrap());
        s.free(out).unwrap();
        println!("MEASURE rms-norm K {k}: the statistic op alone {us:.1} us");
        let (us, out) = op_us(&mut s, |s| s.eltwise(one, &x, None).unwrap());
        s.free(out).unwrap();
        println!("MEASURE rms-norm K {k}: an element-wise op on 64 units {us:.1} us");
    }) {
        panic!("{e}");
    }
}

/// Flash-decode's probe (P0, no order change): the reads and kernels of a head's positions split
/// in two, each half its own item, so `2 x heads` units each attend `l / 2` positions. The result
/// is not attention (each half normalizes alone); its time is the point. Against today's op, one
/// head a unit over all `l`, and the same halves on only `heads` units (a unit's rate alone).
/// Isolated: nothing else reads GDDR beside it, unlike a replayed step.
#[test]
#[ignore = "benchmark"]
fn attention_rows_split_in_half() {
    let card = device_index();
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let (heads, d) = (32usize, 64usize);
        for l in [128usize, 256, 512, 1024, 2048] {
            let q = s.upload(&floats(1, heads * d), heads, d).unwrap();
            let k = s.upload(&floats(2, l * heads * d), l, heads * d).unwrap();
            let v = s.upload(&floats(3, l * heads * d), l, heads * d).unwrap();
            let time = |s: &mut Card, items: &[Item], len: usize, units: usize| {
                let later: Vec<u32> = (0..len).map(|p| u32::from(p + 1 == len)).collect();
                let mask = s.upload_bits(&later, 1, len, Elem::Bool).unwrap();
                s.set_spread(tt_kernels::session::Spread::Fixed(units));
                let fits = tt_kernels::attention::fits([1, d, len, d], 0);
                let us = fits.then(|| {
                    let (us, out) = op_us(s, |s| {
                        s.attention_rows(
                            &tt_kernels::attention::Rows {
                                of: tt_kernels::attention::Operands {
                                    q: &q,
                                    k: &k,
                                    v: &v,
                                    mask: &mask,
                                },
                                items,
                                place: tt_kernels::attention::Placement::stacked(items.len(), 1, d),
                                dims: [1, d, len, d],
                                scale: 0.125,
                                how: (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into(),
                                sinks: None,
                            },
                            BUDGET,
                        )
                        .unwrap()
                    });
                    s.free(out).unwrap();
                    us
                });
                s.free(mask).unwrap();
                s.set_spread(tt_kernels::session::Spread::All);
                us
            };
            let whole: Vec<Item> = (0..heads)
                .map(|h| Item::stacked(h, 1, d, [h, 0], [0, h * d], [0, h * d]))
                .collect();
            let halves: Vec<Item> = (0..2 * heads)
                .map(|j| {
                    let (h, r) = (j % heads, (j / heads) * (l / 2));
                    Item::stacked(j, 1, d, [h, 0], [r, h * d], [r, h * d])
                })
                .collect();
            let today = time(&mut s, &whole, l, heads);
            let split = time(&mut s, &halves, l / 2, 2 * heads);
            let one_rate = time(&mut s, &halves[..heads], l / 2, heads);
            let mb = (2 * l * heads * d * 4) as f64 / 1e6;
            let show =
                |t: Option<f64>| t.map_or_else(|| "does not fit".into(), |t| format!("{t:.1} us"));
            println!(
                "MEASURE attention-split l {l} ({mb:.2} MB): today {} on {heads} units, \
                 halves {} on {} units, one half a head on {heads} units {}",
                show(today),
                show(split),
                2 * heads,
                show(one_rate)
            );
            for t in [q, k, v] {
                s.free(t).unwrap();
            }
        }
    }) {
        panic!("{e}");
    }
}
