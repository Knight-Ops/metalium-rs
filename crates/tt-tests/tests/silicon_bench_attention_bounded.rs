//! Bounded attention alone (`Session::attention_bounded`), at the shapes a model of long context brings:
//!
//! - **a chunk:** 960 rows of 16 query heads on one key/value head, over a cache of `TT_ATTN_KEYS`
//!   keys (one bias column) and the chunk's own 960 (a column a position);
//! - **a step:** one row of 16 heads (32 rows of queries) for each of `TT_ATTN_SLOTS` sequences, each
//!   over its own cache of as many keys;
//! - **a round:** eight rows a sequence, laid as 160 rows of one head (`TT_ATTN_ROWS` tiles of them),
//!   a mask column a row of a tile.
//!
//! Heads of 128, keys and values BF16, queries F32, HiFi2: the performance contract. The time is a
//! traced replay's, of `REPS` ops less one's, at each placement of the keys ([`STARTS`]), each
//! reported. Outside the timing, every result is checked whole against
//! the op's with no unit sharing its reads, and a row of each chain against the exact softmax in `f64`
//! and the one of a key fewer.
//!
//! `cargo xtask bench --device 0 --filter silicon_bench_attention_bounded`; `TT_ATTN_KEYS`
//! (`4800,17280,66240,263040`), `TT_ATTN_FORMS` (`chunk,step,round`), `TT_ATTN_SHAPE` (`g,lb`: not the
//! op's own), `TT_ATTN_STARTS` (`tiles,0`), `TT_ATTN_SLOTS` (`4`), `TT_ATTN_ROWS` (`5`),
//! `TT_ATTN_APART` (`0`; `1`: a round's tile rows a chain each, whatever the op would choose).
#![cfg(feature = "silicon")]

use tt_kernels::attention_bounded::{shape, shape_of_rows, Bias, Block, Chain, Segment, MASKED};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad, Reuse};
use tt_tests::backend::device_index;
use tt_tests::bench::{report as record, trace_slope_us, Stats};
use tt_ttsim::fork_scope;

type Card = Session<tt_kmd::Kmd>;

const D: usize = 128;
const HEADS: usize = 16;
const ROWS: usize = 960;
const WARMUPS: usize = 2;
const SAMPLES: usize = 7;
const REPS: usize = 4;
const BUDGET: u64 = 20_000_000_000;
/// How the keys lie in GDDR: `tiles`, a tile a channel in turn, as a model's cache made on the card; or
/// by column, as a stored weight, from the channel named: four of the eight then hold the keys, the next
/// four the values, and one the whole mask. Which channel moved a kernel bound by its reads by 20%
/// (card 0, 263,040 keys, `1798117335`, `1798117373`: 40.7 ms from channel 0, 48.8 from 3).
const STARTS: &str = "tiles,0";

fn list(name: &str, default: &str) -> Vec<String> {
    let v = std::env::var(name).unwrap_or_else(|_| default.into());
    v.split(',').map(|x| x.trim().to_string()).collect()
}

/// Uniform on `[-amplitude, amplitude]`, BF16 numbers.
fn values(seed: u64, n: usize, amplitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * amplitude;
            f32::from_bits(x.to_bits() & 0xffff_0000)
        })
        .collect()
}

/// By column where the keys start at a channel (`start`), else a tile a channel in turn.
fn put(s: &mut Card, x: &[f32], cols: usize, start: Option<usize>) -> DramTensor {
    let halves: Vec<u16> = x.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let rows = x.len() / cols;
    match start {
        Some(_) => s.upload_bf16_weight(&halves, rows, cols).unwrap(),
        None => DramTensor::from_bf16(s.upload_bf16(&halves, rows, cols).unwrap(), Pad::Zero),
    }
}

/// One-tile tensors up to the channel before `start`, so that the next tensor's first column lies there.
fn spacers(s: &mut Card, start: Option<usize>) -> Vec<DramTensor> {
    let mut held = Vec::new();
    let Some(start) = start else { return held };
    while held.last().map(first_channel) != Some((start + 7) % 8) {
        assert!(held.len() < 16, "no tile landed before channel {start}");
        held.push(put(s, &[0.0; 32 * 32], 32, Some(start)));
    }
    held
}

fn first_channel(t: &DramTensor) -> usize {
    t.slot(0).channel().index() as usize
}

/// `[op us, its result]`: every traced copy's, and an untraced run's, whole and bit for bit the result
/// of units that each read their own keys and values.
fn op_us(s: &mut Card, op: &mut impl FnMut(&mut Card) -> DramTensor) -> (f64, Vec<f32>) {
    let mut made = Vec::new();
    let us = trace_slope_us(s, REPS, WARMUPS, SAMPLES, |s| made.push(op(s)));
    made.push(op(s));
    s.begin_trace().unwrap();
    made.push(op(s));
    let id = s.end_trace().unwrap();
    s.replay(id).unwrap();
    s.sync().unwrap();
    let units = s.trace_footprint(id).unwrap();
    let mb = |f: fn(&tt_kernels::trace::UnitFootprint) -> u64| {
        units.iter().flatten().map(f).sum::<u64>() as f64 / 1e6
    };
    println!(
        "a trace of it: {:.2} MB of lists, {:.2} MB of programs in GDDR",
        mb(|u| u.gddr_bytes),
        mb(|u| u.program_store_bytes)
    );
    s.release_trace(id).unwrap();
    s.set_operand_reuse(Reuse::Off).unwrap();
    made.push(op(s));
    s.set_operand_reuse(Reuse::Auto).unwrap();
    let mut whole = |t: DramTensor| {
        let got = s.download(&t).unwrap();
        s.free(t).unwrap();
        got
    };
    let alone = whole(made.pop().unwrap());
    for (n, t) in made.into_iter().enumerate() {
        let got = whole(t);
        let off = got
            .iter()
            .zip(&alone)
            .filter(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            off.count(),
            0,
            "result {n} is not the one of units reading alone"
        );
    }
    (us, alone)
}

/// Row `q` against `keys` of `(key, value)`: the exact softmax's result, and without its heaviest key.
fn exact<'a>(q: &[f32], keys: impl Iterator<Item = (&'a [f32], &'a [f32])>) -> [Vec<f64>; 2] {
    let (mut o, mut l) = (vec![0f64; D], 0f64);
    let mut top = (0f64, None);
    for (k, v) in keys {
        let s: f64 = q
            .iter()
            .zip(k)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let p = s.exp();
        l += p;
        o.iter_mut()
            .zip(v)
            .for_each(|(o, v)| *o += p * f64::from(*v));
        if p > top.0 {
            top = (p, Some(v));
        }
    }
    let (p, v) = (top.0, top.1.unwrap());
    let whole = o.iter().map(|o| o / l).collect();
    let fewer = o
        .iter()
        .zip(v)
        .map(|(o, v)| (o - p * f64::from(*v)) / (l - p));
    [whole, fewer.collect()]
}

fn worst(got: &[f32], want: &[f64]) -> f64 {
    let pairs = got.iter().zip(want);
    pairs.fold(0.0, |w, (&g, &e)| w.max((f64::from(g) - e).abs()))
}

/// The most any of `rows` is off the exact softmax, and the least off the one a key fewer.
fn off_exact(
    rows: Vec<(usize, usize)>,
    off: impl Fn((usize, usize)) -> [f64; 2] + Sync,
) -> [f64; 2] {
    std::thread::scope(|scope| {
        let each = rows.len().div_ceil(8);
        let parts: Vec<_> = rows
            .chunks(each)
            .map(|part| scope.spawn(|| part.iter().map(|&row| off(row)).collect::<Vec<_>>()))
            .collect();
        let all = parts.into_iter().flat_map(|p| p.join().unwrap());
        all.fold([0f64, f64::INFINITY], |w, o| {
            [w[0].max(o[0]), w[1].min(o[1])]
        })
    })
}

/// `at` a placement of the keys each: the op's times there, and its result, the same at all.
fn placed(mut at: impl FnMut(Option<usize>) -> (f64, Vec<f32>)) -> (Vec<f64>, Vec<f32>) {
    let mut times = Vec::new();
    let mut first: Option<Vec<f32>> = None;
    for start in list("TT_ATTN_STARTS", STARTS) {
        let (us, got) = at((start != "tiles").then(|| start.parse().unwrap()));
        times.push(us);
        let want = first.get_or_insert_with(|| got.clone());
        let same = want
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "another result with the keys from channel {start}");
    }
    (times, first.unwrap())
}

fn report(form: &str, keys: usize, [g, lb]: [usize; 2], us: &[f64], off: [f64; 2]) {
    let [e, fewer] = off;
    let each: Vec<String> = us.iter().map(|us| format!("{us:.1}")).collect();
    let each = each.join(" / ");
    println!("{form}, {keys} keys, {g} heads by {lb} keys: {each} us; {e:.2e} off the exact softmax, {fewer:.2e} off a key fewer");
    record(
        &format!("attention_bounded {form} {keys}"),
        "us",
        "host",
        Stats::of(us.iter().copied()),
    );
    assert!(
        e < fewer,
        "{form}, {keys} keys: {e} off, {fewer} from a key fewer"
    );
}

fn chosen(groups: usize, rows: usize, keys: &[usize]) -> [usize; 2] {
    if let Ok(v) = std::env::var("TT_ATTN_SHAPE") {
        let v: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect();
        return [v[0].min(groups), v[1]];
    }
    let (g, lb) = shape([D, D], groups, rows, keys, Elem::BF16, 120).unwrap();
    [g, lb]
}

fn blocks(segment: usize, keys: usize, lb: usize, row: usize, col: usize) -> Vec<Block> {
    let at = (0..keys).step_by(lb);
    at.map(|at| Block {
        segment,
        keys: lb.min(keys - at),
        k: [row + at, 0],
        v: [row + at, 0],
        bias: [at, col],
    })
    .collect()
}

fn chunk(s: &mut Card, keys: usize) {
    // Scores of deviation 3.9, as a norm of 3.87 sqrt(d) on both sides brings.
    let q = values(1, HEADS * ROWS * D, 0.6);
    let [k, v] = [2, 3].map(|n| values(n, (keys + ROWS) * D, 1.7));
    let seen = |key: usize, t: usize| key >= 7 && (key < keys || key - keys <= t);
    let mask = |s: bool| if s { 0.0 } else { MASKED };
    let one: Vec<f32> = (0..keys).map(|key| mask(seen(key, 0))).collect();
    let each: Vec<f32> = (0..ROWS * ROWS)
        .map(|i| mask(seen(keys + i / ROWS, i % ROWS)))
        .collect();
    let [g, lb] = chosen(HEADS, ROWS / 32, &[keys, ROWS]);
    let mut chains = Vec::new();
    for tr in (0..ROWS).step_by(32) {
        for first in (0..HEADS).step_by(g) {
            let mut b = blocks(0, keys, lb, 0, 0);
            b.extend(blocks(1, ROWS, lb, 0, tr));
            chains.push(Chain {
                q: (first..first + g).map(|h| [h * ROWS + tr, 0]).collect(),
                o: (first..first + g).map(|h| [tr, h * D]).collect(),
                blocks: b,
                partial: None,
            });
        }
    }
    let (us, got) = placed(|start| {
        let held = spacers(s, start);
        let tq = s.upload(&q, HEADS * ROWS, D).unwrap();
        let [ck, cv] = [&k, &v].map(|x| put(s, &x[..keys * D], D, start));
        let [ok, ov] = [&k, &v].map(|x| put(s, &x[keys * D..], D, start));
        let (cb, ob) = (put(s, &one, 1, start), put(s, &each, ROWS, start));
        let segments = [
            Segment {
                k: &ck,
                v: &cv,
                bias: Some((&cb, Bias::One)),
            },
            Segment {
                k: &ok,
                v: &ov,
                bias: Some((&ob, Bias::Each)),
            },
        ];
        assert!(start.is_none_or(|c| first_channel(&ck) == c));
        let mut op = |s: &mut Card| {
            s.attention_bounded(
                &tq,
                &segments,
                &chains,
                &tt_kernels::attention::OnlineHeads {
                    dims: [D, lb, D],
                    scale: 1.0,
                    fidelity: Fidelity::HiFi2,
                },
                [ROWS, HEADS * D],
                BUDGET,
            )
            .unwrap()
        };
        let timed = op_us(s, &mut op);
        for t in [tq, ck, cv, ok, ov, cb, ob].into_iter().chain(held) {
            s.free(t).unwrap();
        }
        timed
    });
    // A row of every chain of up to eight heads.
    let rows = (0..ROWS / 32).flat_map(|tr| [0, 8].map(|h| (h + tr % 8, tr * 32 + tr * 7 % 32)));
    let off = off_exact(rows.collect(), |(h, t)| {
        let all = (0..keys + ROWS).filter(|&key| seen(key, t));
        let rows = all.map(|key| (&k[key * D..][..D], &v[key * D..][..D]));
        let want = exact(&q[(h * ROWS + t) * D..][..D], rows);
        let got = &got[(t * HEADS + h) * D..][..D];
        want.map(|want| worst(got, &want))
    });
    report("chunk", keys, [g, lb], &us, off);
}

/// `slots` sequences of `rows` tile rows of queries, each over a cache of `keys` of its own: a mask
/// column a sequence for a step's one row, a column a row of a tile for a round's several.
fn step(s: &mut Card, form: &str, keys: usize, [slots, rows]: [usize; 2]) {
    let t = rows * 32;
    let q = values(1, slots * t * D, 0.6);
    let [k, v] = [2, 3].map(|n| values(n, slots * keys * D, 1.7));
    let cols = if rows == 1 { 1 } else { 32 };
    // Sequence `n` has written all but `n` of its keys, its row `r` sees `r` fewer.
    let seen = |key: usize, n: usize, r: usize| key + n + r % cols < keys;
    let bias: Vec<f32> = (0..keys * slots * cols)
        .map(|i| (i / (slots * cols), i % (slots * cols)))
        .map(|(key, c)| match seen(key, c / cols, c % cols) {
            true => 0.0,
            false => MASKED,
        })
        .collect();
    let apart = std::env::var("TT_ATTN_APART").is_ok_and(|v| v == "1");
    let [g, lb] = match std::env::var("TT_ATTN_SHAPE") {
        Err(_) if !apart => {
            let of = shape_of_rows([D, D], [1, rows], slots, &[keys], Elem::BF16, 120);
            let (_, g, lb) = of.unwrap();
            [g, lb]
        }
        Ok(_) if !apart => chosen(rows, slots, &[keys]),
        _ => chosen(1, slots * rows, &[keys]),
    };
    let chains: Vec<Chain> = (0..slots)
        .flat_map(|n| (0..rows).step_by(g).map(move |first| (n, first)))
        .map(|(n, first)| {
            let at: Vec<_> = (first..first + g).map(|r| [n * t + r * 32, 0]).collect();
            Chain {
                q: at.clone(),
                o: at,
                blocks: blocks(0, keys, lb, n * keys, n * cols),
                partial: None,
            }
        })
        .collect();
    let kind = if rows == 1 { Bias::One } else { Bias::Each };
    let (us, got) = placed(|start| {
        let held = spacers(s, start);
        let tq = s.upload(&q, slots * t, D).unwrap();
        let [tk, tv] = [&k, &v].map(|x| put(s, x, D, start));
        let tb = put(s, &bias, slots * cols, start);
        let segments = [Segment {
            k: &tk,
            v: &tv,
            bias: Some((&tb, kind)),
        }];
        assert!(start.is_none_or(|c| first_channel(&tk) == c));
        let mut op = |s: &mut Card| {
            s.attention_bounded(
                &tq,
                &segments,
                &chains,
                &tt_kernels::attention::OnlineHeads {
                    dims: [D, lb, D],
                    scale: 1.0,
                    fidelity: Fidelity::HiFi2,
                },
                [slots * t, D],
                BUDGET,
            )
            .unwrap()
        };
        let timed = op_us(s, &mut op);
        for t in [tq, tk, tv, tb].into_iter().chain(held) {
            s.free(t).unwrap();
        }
        timed
    });
    // A row of every tile row of queries.
    let asked = (0..slots).flat_map(|n| (0..rows).map(move |r| (n, r * 32 + (n * 5 + r * 7) % 32)));
    let off = off_exact(asked.collect(), |(n, r)| {
        let row = n * t + r;
        let all = (0..keys).filter(|&key| seen(key, n, r));
        let at = |key: usize| (n * keys + key) * D;
        let rows = all.map(|key| (&k[at(key)..][..D], &v[at(key)..][..D]));
        let want = exact(&q[row * D..][..D], rows);
        let got = &got[row * D..][..D];
        want.map(|want| worst(got, &want))
    });
    report(&format!("{form} {slots}x{rows}"), keys, [g, lb], &us, off);
}

#[test]
#[ignore = "benchmark"]
fn attention_bounded_at_a_model_s_shapes() {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(device_index(), tt_firmware_images::ROLES, TileChoice::All)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        let numbers = |name: &str, default: &str| -> Vec<usize> {
            let all = list(name, default);
            all.iter().map(|x| x.parse().unwrap()).collect()
        };
        for form in list("TT_ATTN_FORMS", "chunk,step,round") {
            for keys in numbers("TT_ATTN_KEYS", "4800,17280,66240,263040") {
                if form == "chunk" {
                    chunk(&mut s, keys);
                    continue;
                }
                let rows = match form.as_str() {
                    "step" => vec![1],
                    "round" => numbers("TT_ATTN_ROWS", "5"),
                    other => panic!("TT_ATTN_FORMS: {other}"),
                };
                for slots in numbers("TT_ATTN_SLOTS", "4") {
                    for &rows in &rows {
                        step(&mut s, &form, keys, [slots, rows]);
                    }
                }
            }
        }
    }) {
        panic!("{e}");
    }
}
