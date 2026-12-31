//! A prompt chunk's rows, each attending the keys it chose, as one op
//! (`tt_kernels::chosen_attention`, ADR 0009): the cache laid by block, a chosen block of a head
//! one read, tileized on the core, one softmax over the row.
//!
//! The claim: for every position and query head the output is `softmax(q K^T scale, masked) V` over
//! the row's own blocks, within a derived bound of the same computed in `f64`
//! (performance contract, ADR 0008).
//!
//! **The bound.** Queries, keys and values are multiples of 1/16 below 4 (six bits), which TF32 and
//! BF16 hold, and the scale is a power of two, so every product is exact, every score's sum is below
//! 2^24 of its smallest unit and exact in 32-bit `Dst`, and the scaled score is exact. What is left:
//! the exponential and the division on the SFPU (within 2^-18 together, `sfpu::approx`), and the
//! weight, truncated to TF32's ten bits where a product reads it (2^-10), the product's own
//! alignment the same again. So `|out - want| <= 2^-9 (1 + 2^-6) sum(p |v|)`.
//!
//! Negative controls: the same op with each row's ids one block on, and with nothing masked, both
//! fall outside the bound.
//!
//! F32 caches on ttsim, which refuses a BF16 pack; BF16 ones, as a model holds them, on a card.

use tt_kernels::chosen_attention::{Operands, Shape};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_tests::kept::runs_again;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

#[cfg(not(feature = "silicon"))]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        let index = tt_tests::backend::device_index();
        let mut s = Session::open_card(index, tt_firmware_images::ROLES, tiles).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

/// A deterministic stream: splitmix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// A multiple of 1/16 in `-limit..=limit`.
    fn coarse(&mut self, limit: i64) -> f32 {
        ((self.next() % (32 * limit as u64 + 1)) as i64 - 16 * limit) as f32 / 16.0
    }
}

struct Case {
    x: Shape,
    /// Positions, blocks in the cache, blocks a row chooses.
    t: usize,
    blocks: usize,
    n: usize,
}

struct Data {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ids: Vec<u32>,
    skip: Vec<bool>,
}

impl Case {
    fn data(&self) -> Data {
        let Case { x, t, blocks, n } = *self;
        let mut rng = Rng(7 + n as u64);
        let mut some = |n: usize, limit| (0..n).map(|_| rng.coarse(limit)).collect::<Vec<f32>>();
        let cache = blocks * x.block * x.kv * x.d;
        let (q, k, v) = (
            some(t * x.kv * x.per * x.d, 1),
            some(cache, 1),
            some(cache, 3),
        );
        let ids = (0..t * n)
            .map(|i| ((i % n * 5 + i / n * 11 + i % n % 3) % blocks) as u32)
            .collect();
        // Every seventh key skipped, and a row's last run of keys (a chunk's later positions).
        let keys = n * x.block;
        let skip = (0..t * keys)
            .map(|i| i % 7 == 3 || i % keys + i / keys % 5 >= keys)
            .collect();
        Data { q, k, v, ids, skip }
    }

    /// `(position, key/value head, column)` of a cache, `[block, head]` tiles' memory order.
    fn cache_at(&self, block: usize, h: usize, p: usize, c: usize) -> usize {
        ((block * self.x.block + p) * self.x.kv + h) * self.x.d + c
    }

    /// The outputs in `f64`, and each one's bound.
    fn want(&self, d: &Data, ids: &[u32], masked: bool) -> (Vec<f64>, Vec<f64>) {
        let Case { x, t, n, .. } = *self;
        let (mut out, mut bound) = (Vec::new(), Vec::new());
        for h in 0..x.kv {
            for g in 0..x.per {
                for p in 0..t {
                    let q = &d.q[((h * x.per + g) * t + p) * x.d..][..x.d];
                    let keys: Vec<usize> = (0..n * x.block)
                        .filter(|i| !masked || !d.skip[p * n * x.block + i])
                        .map(|i| {
                            self.cache_at(ids[p * n + i / x.block] as usize, h, i % x.block, 0)
                        })
                        .collect();
                    let s: Vec<f64> = keys
                        .iter()
                        .map(|&at| {
                            let dot: f64 = (0..x.d)
                                .map(|c| f64::from(q[c]) * f64::from(d.k[at + c]))
                                .sum();
                            dot * f64::from(x.scale)
                        })
                        .collect();
                    let top = s.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                    let w: Vec<f64> = s.iter().map(|s| (s - top).exp()).collect();
                    let sum: f64 = w.iter().sum();
                    for c in 0..x.d {
                        let at = |i: usize| f64::from(d.v[keys[i] + c]);
                        let o: f64 = (0..keys.len()).map(|i| w[i] * at(i)).sum::<f64>() / sum;
                        let a: f64 = (0..keys.len()).map(|i| w[i] * at(i).abs()).sum::<f64>() / sum;
                        out.push(o);
                        bound.push(a * (1.0 + 1.0 / 64.0) / 512.0);
                    }
                }
            }
        }
        (out, bound)
    }

    /// A cache as a row-major matrix whose tile `(block, head)` holds datum `p d + c` in memory order.
    fn laid(&self, values: &[f32]) -> Vec<f32> {
        let Shape { kv, block, d, .. } = self.x;
        let cols = kv * 32;
        let mut m = vec![0f32; self.blocks * 32 * cols];
        for b in 0..self.blocks {
            for h in 0..kv {
                for at in 0..block * d {
                    let (face, r, c) = (at / 256, at / 16 % 16, at % 16);
                    let (row, col) = (b * 32 + face / 2 * 16 + r, h * 32 + face % 2 * 16 + c);
                    m[row * cols + col] = values[self.cache_at(b, h, at / d, at % d)];
                }
            }
        }
        m
    }
}

/// `Operands::rows`: each position's row of every query head.
fn rows_of(t: usize, heads: usize) -> Vec<u32> {
    (0..t * heads)
        .map(|i| (i % heads * t + i / heads) as u32)
        .collect()
}

fn cache<T: tt_device::Transport>(
    s: &mut Session<T>,
    m: &[f32],
    cols: usize,
    kv: Elem,
) -> DramTensor {
    let rows = m.len() / cols;
    if kv == Elem::BF16 {
        let bits: Vec<u16> = m.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        DramTensor::from_bf16(s.upload_bf16(&bits, rows, cols).unwrap(), Pad::Zero)
    } else {
        s.upload(m, rows, cols).unwrap()
    }
}

/// How many of `got` lie outside, and the largest error over its bound.
fn outside(got: &[f32], (want, bound): &(Vec<f64>, Vec<f64>)) -> (usize, f64) {
    let ratio = got.iter().zip(want).zip(bound).map(|((&g, w), b)| {
        if g.is_finite() {
            (f64::from(g) - w).abs() / b
        } else {
            f64::INFINITY
        }
    });
    ratio.fold((0, 0.0), |(n, worst), r| {
        (n + usize::from(r > 1.0), r.max(worst))
    })
}

fn check(tiles: TileChoice, kv: Elem, cases: &[Case]) {
    open(tiles, |s| {
        for c in cases {
            let (d, x) = (c.data(), c.x);
            let heads = x.kv * x.per;
            let q = s.upload(&d.q, c.t * heads, x.d).unwrap();
            let k = cache(s, &c.laid(&d.k), x.kv * 32, kv);
            let v = cache(s, &c.laid(&d.v), x.kv * 32, kv);
            let ids = s.upload_bits(&d.ids, c.t, c.n, Elem::I32).unwrap();
            let bits: Vec<u32> = d.skip.iter().map(|&b| u32::from(b)).collect();
            let skip = s
                .upload_bits(&bits, c.t, c.n * x.block, Elem::Bool)
                .unwrap();
            let rows = s
                .upload_bits(&rows_of(c.t, heads), c.t, heads, Elem::I32)
                .unwrap();
            let of = Operands {
                q: &q,
                k: &k,
                v: &v,
                ids: &ids,
                skip: &skip,
                rows: &rows,
            };
            let y = runs_again(s, "chosen attention", |s| {
                s.attention_chosen(of, &x, Fidelity::HiFi4, 1 << 32)
                    .unwrap()
            });
            let got = s.download(&y).unwrap();
            let want = c.want(&d, &d.ids, true);
            let (n, worst) = outside(&got, &want);
            println!(
                "MEASURE {x:?} {} of {} blocks, {kv:?}: worst {worst:.3} of the bound",
                c.n, c.blocks
            );
            assert_eq!(
                n,
                0,
                "{x:?}: {n} of {} outside the bound, worst {worst}",
                got.len()
            );
            let next: Vec<u32> = d.ids.iter().map(|i| (i + 1) % c.blocks as u32).collect();
            for (what, other) in [
                ("the next blocks", c.want(&d, &next, true)),
                ("no mask", c.want(&d, &d.ids, false)),
            ] {
                assert!(
                    outside(&got, &other).0 > got.len() / 2,
                    "{x:?}: {what} not told apart"
                );
            }
            for t in [q, k, v, ids, skip, rows, y] {
                s.free(t).unwrap();
            }
        }
    });
}

fn shape(kv: usize, per: usize, block: usize) -> Shape {
    let d = 1024 / block;
    Shape {
        kv,
        per,
        block,
        d,
        scale: if d > 128 { 1.0 / 16.0 } else { 1.0 / 8.0 },
    }
}

/// Qwen4's heads over nine key tiles (two runs), heads of 128 columns in blocks of eight, and one
/// query head a key head.
#[test]
#[cfg_attr(feature = "silicon", ignore = "the F32 cache's gate is ttsim's")]
fn every_row_attends_its_own_blocks_from_f32_caches() {
    let cases = [
        Case {
            x: shape(2, 8, 4),
            t: 3,
            blocks: 100,
            n: 72,
        },
        Case {
            x: shape(1, 4, 8),
            t: 5,
            blocks: 40,
            n: 12,
        },
        Case {
            x: shape(2, 1, 16),
            t: 2,
            blocks: 40,
            n: 10,
        },
    ];
    check(TileChoice::Count(1), Elem::F32, &cases);
}

/// The same from BF16 caches, and Qwen4's whole row: 520 blocks, 2,080 keys.
#[test]
#[cfg_attr(not(feature = "silicon"), ignore = "ttsim refuses a BF16 pack")]
fn every_row_attends_its_own_blocks_from_bf16_caches() {
    let cases = [
        Case {
            x: shape(2, 8, 4),
            t: 3,
            blocks: 100,
            n: 72,
        },
        Case {
            x: shape(1, 4, 8),
            t: 5,
            blocks: 40,
            n: 12,
        },
        Case {
            x: shape(2, 1, 16),
            t: 2,
            blocks: 40,
            n: 10,
        },
        Case {
            x: shape(2, 8, 4),
            t: 37,
            blocks: 2304,
            n: 520,
        },
    ];
    check(TileChoice::All, Elem::BF16, &cases);
}

/// What 1,024 rows of Qwen4's cost over a cache of 2,304 blocks and one of 32,768: a time, not a
/// claim.
#[test]
#[cfg_attr(not(feature = "silicon"), ignore = "a card's time")]
fn how_long_a_chunk_takes() {
    open(TileChoice::All, |s| {
        let x = shape(2, 8, 4);
        let (t, n) = (1024usize, 520usize);
        for blocks in [2304usize, 32768] {
            let zeros = |rows: usize, cols: usize| vec![0u16; rows * cols];
            let mut cache = || {
                let z = zeros(blocks * 32, 64);
                DramTensor::from_bf16(s.upload_bf16(&z, blocks * 32, 64).unwrap(), Pad::Zero)
            };
            let (k, v) = (cache(), cache());
            let mut rng = Rng(3);
            let ids: Vec<u32> = (0..t * n)
                .map(|_| (rng.next() % blocks as u64) as u32)
                .collect();
            let ids = s.upload_bits(&ids, t, n, Elem::I32).unwrap();
            let skip = s
                .upload_bits(&vec![0; t * n * 4], t, n * 4, Elem::Bool)
                .unwrap();
            let q = s.upload(&vec![0.5; t * 16 * 256], t * 16, 256).unwrap();
            let rows = s.upload_bits(&rows_of(t, 16), t, 16, Elem::I32).unwrap();
            let of = Operands {
                q: &q,
                k: &k,
                v: &v,
                ids: &ids,
                skip: &skip,
                rows: &rows,
            };
            for fidelity in [Fidelity::HiFi2, Fidelity::Lo] {
                s.begin_trace().unwrap();
                let y = s.attention_chosen(of, &x, fidelity, 1 << 34).unwrap();
                let id = s.end_trace().unwrap();
                let us = (0..8)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        s.replay(id).unwrap();
                        s.sync().unwrap();
                        start.elapsed().as_secs_f64() * 1e6
                    })
                    .skip(2)
                    .fold(f64::INFINITY, f64::min);
                println!(
                    "MEASURE [host] {t} rows of {n} blocks of {blocks}, {fidelity:?}: {us:.0} us"
                );
                s.release_trace(id).unwrap();
                s.free(y).unwrap();
            }
            for t in [q, k, v, ids, skip, rows] {
                s.free(t).unwrap();
            }
        }
    });
}
