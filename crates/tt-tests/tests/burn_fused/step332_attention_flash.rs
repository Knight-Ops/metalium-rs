//! Flash-style attention with sinks (`docs/guide/attention.md`):
//! the keys in blocks of `tt_models::attention_sinks::flash_block` positions, each block's maximum,
//! exponentials, sum and product with its values as one op on the card (`burn_tt::attention_partials`,
//! `tt_kernels::attention::Softmax::BiasPartials`), one job a key/value head and block spread over the
//! grid, then the blocks combined with the sink in Burn's ops.
//!
//! **Bit for bit the composition** (`burn_tt::set_attention_rows(false)`): grouped query heads folded
//! a key/value head, `head_dim` 32 and 128, one block (64 positions), two and four blocks of 256,
//! a decode step's one row a head and a chunk's rows each with its own causal end (a head's rows a
//! job, and whole tile rows a job, read and written as whole tiles),
//! keys and values F32 (and BF16, a BF16 cache read as it lies, on silicon: ttsim refuses the BF16
//! pack that makes them). The data has full mantissas, signed zeros, subnormals and extremes; a
//! block whose every position is masked (its `m_b` clamped, `w_b` zero, no NaN); masked positions
//! hold large finite values (a cache's stale rows: a block's `p = 0` times them is `0`); the sinks
//! include ones that dominate their row and `-inf` (no sink term). Compared as bits.
//!
//! **The op is the one that ran:** the report charges `attention/partials` with it on, nothing off.
//!
//! **Blocks the card chooses** (a sliding layer's window, item 3): with an index, each job reads its
//! keys and values at the block its register names (`tt_isa::dm::record::GATHER_INDEXED`, the keys
//! transposed by the unpacker), bit for bit the composition over those blocks' rows; another index
//! gives other bits (the index is read on the card, not ignored).
//!
//! **Negative control:** today's attention (one softmax over every key) gives other bits: equal bits
//! above say the blocks' partials and combine ran, not merely an attention.

use burn::tensor::{Bool, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_models::attention_sinks::attention_sinks_flash;
use tt_tests::burn_device::{assert_native_model, made_resident, with_device, Config};
use tt_tests::compare::bits_of;
use tt_tests::data::attention_floats;

use crate::sink_support;
use sink_support::{case, Case};

/// The attention's bits and the jobs charged to `attention/partials`.
fn run(c: &Case, one_op: bool) -> (Vec<u32>, u64) {
    burn_tt::set_attention_rows(one_op);
    let call = || attention_sinks_flash(c.reads());
    if one_op {
        // What the op uploads once is not the model's work.
        let _ = bits_of(call());
    }
    let (out, report) = burn_tt::with_report(call);
    burn_tt::set_attention_rows(true);
    assert_native_model(&report);
    (
        bits_of(out),
        report.op("attention/partials").map_or(0, |s| s.jobs),
    )
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    }
}

#[test]
fn flash_attention_is_its_composition_bit_for_bit() {
    with_device(config(), |d| {
        let bf16 = cfg!(feature = "silicon");
        let mut seed = 1;
        for (heads, kv, dim, len, t, seen, bf16) in [
            (6, 2, 32, 64, 1, [0, 40], false),
            (6, 2, 128, 512, 1, [0, 300], false),
            // The first block all masked (a sliding window's start), the last partly.
            (3, 1, 128, 1024, 1, [300, 900], false),
            (24, 8, 128, 512, 1, [0, 512], false),
            // Nothing seen: the sink alone.
            (3, 1, 32, 256, 1, [0, 0], false),
            // A chunk's rows, each its own causal end: a head's rows a job (face rows) ...
            (4, 2, 64, 256, 3, [0, 200], false),
            // ... and tile rows of them, whole tiles (two a head), BF16 on silicon.
            (4, 2, 128, 512, 64, [0, 400], false),
            (2, 1, 128, 512, 32, [100, 480], bf16),
        ]
        .into_iter()
        // On silicon the second case again with BF16 keys and values, and long caches (ttsim would
        // take hours): Inkling's 24 heads over 8, a decode step and a chunk at 4,096 and 8,192
        // positions, BF16 as its cache is kept.
        .chain(
            [
                (6, 2, 128, 512, 1, [0, 300], true),
                (24, 8, 128, 4096, 1, [0, 4000], true),
                (24, 8, 128, 4096, 32, [0, 4050], true),
                (24, 8, 128, 8192, 1, [3000, 8100], true),
                (24, 8, 128, 8192, 32, [0, 8192], false),
            ]
            .into_iter()
            .filter(|_| cfg!(feature = "silicon")),
        ) {
            seed += 10;
            let c = case(&d, heads, kv, dim, len, t, seen, seed, bf16);
            let (fused, ran) = run(&c, true);
            let (composed, ran_off) = run(&c, false);
            assert!(ran > 0, "{}: the op ran", c.what);
            assert_eq!(ran_off, 0, "{}: turned off", c.what);
            assert!(
                fused.iter().all(|&b| f32::from_bits(b).is_finite()),
                "{}: a non-finite output",
                c.what
            );
            if let Some(i) = fused.iter().zip(&composed).position(|(a, b)| a != b) {
                panic!(
                    "{}: element {i}: {:#010x} against the composition's {:#010x}",
                    c.what, fused[i], composed[i]
                );
            }
        }
    });
}

/// The negative control: today's attention (`attention_sinks`, one softmax over every key, no
/// blocks) gives other bits on the same operands, so the equality above holds the blocks' partials
/// and their combine, not merely an attention.
#[test]
fn the_blocks_change_the_bits() {
    with_device(config(), |d| {
        let c = case(&d, 6, 2, 64, 512, 1, [0, 450], 7, false);
        let (fused, _) = run(&c, true);
        burn_tt::set_attention_rows(false);
        let whole = bits_of(tt_models::attention_sinks::attention_sinks(c.reads()));
        burn_tt::set_attention_rows(true);
        assert_ne!(fused, whole, "the blocks' attention is today's to the bit");
    });
}

/// Every query row its own mask (`[1, 1, groups t, l]`, the same for each key/value head): the
/// causal ends ORed with each row's unselected groups of 4 keys, as Qwen4's selected attention
/// gives (16 query heads over 2, `head_dim` 256). The op's three partials are its composition's
/// (`burn_tt::attention_partials_folded`) bit for bit, decode rows (face rows) and a chunk's tile
/// rows.
#[test]
fn every_row_its_own_mask_is_the_composition_bit_for_bit() {
    with_device(config(), |d| {
        for (heads, kv, dim, len, t) in [(16, 2, 256, 512, 1), (4, 2, 64, 512, 32)] {
            let groups = heads / kv;
            let m = groups * t;
            let seed = 90 + t as u64;
            let q = made_resident(
                &d,
                [1, kv, m, dim],
                attention_floats(seed, kv * m * dim, false),
            );
            let k = made_resident(
                &d,
                [1, kv, len, dim],
                attention_floats(seed + 1, kv * len * dim, false),
            );
            let v = made_resident(
                &d,
                [1, kv, len, dim],
                attention_floats(seed + 2, kv * len * dim, true),
            );
            let bias = made_resident(
                &d,
                [1, kv, m, len],
                attention_floats(seed + 3, kv * m * len, true),
            );
            let keep = attention_floats(seed + 4, m * len / 4, false);
            let hi = len - 37;
            let masked: Vec<bool> = (0..m * len)
                .map(|i| {
                    let (row, p) = (i / len, i % len);
                    let end = hi - (t - 1 - row % t);
                    p >= end || (p + 64 < end && keep[row * len / 4 + p / 4] < 0.0)
                })
                .collect();
            let mask = Tensor::<TtBackend, 4, Bool>::from_data(
                TensorData::new(masked, [1, 1, m, len]),
                &d,
            );
            let scale = (dim as f64).powf(-0.5);
            let bits3 = |x: [Tensor<TtBackend, 4>; 3]| x.map(bits_of);
            let asked = burn_tt::PartialAttention {
                q,
                k,
                v,
                mask,
                bias,
                blocks: None,
                scale,
                lb: 256,
                t,
            };
            let call = || burn_tt::attention_partials(&asked).expect("the op takes the shapes");
            let _ = bits3(call());
            let (fused, report) = burn_tt::with_report(call);
            assert_native_model(&report);
            assert!(report.op("attention/partials").is_some_and(|s| s.jobs > 0));
            let composed = bits3(burn_tt::attention_partials_folded(asked.clone()));
            let fused = bits3(fused);
            for (name, (a, b)) in ["o", "m", "l"].iter().zip(fused.iter().zip(&composed)) {
                if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                    panic!(
                        "{heads} heads, t {t}: {name} element {i}: {:#010x} against {:#010x}",
                        a[i], b[i]
                    );
                }
            }
        }
    });
}

/// Blocks the card chooses (`[1, n]` I32, out of order on purpose): the op's partials are its
/// composition's (`burn_tt::attention_partials_folded`) over those blocks' rows, taken on the host, bit
/// for bit, decode rows and a chunk's tile rows, F32 keys; another index, other bits. On silicon the
/// composition also takes the rows by the index itself, a row at a time, which takes ttsim minutes.
#[test]
fn blocks_the_card_chooses_are_the_composition_bit_for_bit() {
    with_device(config(), |d| {
        for (heads, kv, dim, t) in [(6, 2, 128, 1), (4, 2, 64, 32)] {
            let (len, lb) = (1024, 256);
            let groups = heads / kv;
            let m = groups * t;
            let seed = 120 + t as u64;
            let pick = [3i32, 1, 2];
            let w = pick.len() * lb;
            let q = made_resident(
                &d,
                [1, kv, m, dim],
                attention_floats(seed, kv * m * dim, false),
            );
            // Whole, and the picked blocks' rows alone.
            let cache = |data: Vec<f32>| {
                let rows: Vec<f32> = data
                    .chunks(len * dim)
                    .flat_map(|head| pick.map(|p| &head[p as usize * lb * dim..][..lb * dim]))
                    .flatten()
                    .copied()
                    .collect();
                let picked = made_resident(&d, [1, kv, w, dim], rows);
                (made_resident(&d, [1, kv, len, dim], data), picked)
            };
            let (k, k_picked) = cache(attention_floats(seed + 1, kv * len * dim, false));
            let (v, v_picked) = cache(attention_floats(seed + 2, kv * len * dim, true));
            let bias = made_resident(
                &d,
                [1, kv, m, w],
                attention_floats(seed + 3, kv * m * w, true),
            );
            let mrows = if t == 1 { 1 } else { t };
            let masked: Vec<bool> = (0..mrows * w)
                .map(|i| (i % w) % 7 == 3 || (i % w) + (i / w) * 5 >= w - 40)
                .collect();
            let mask = Tensor::<TtBackend, 4, Bool>::from_data(
                TensorData::new(masked, [1, 1, mrows, w]),
                &d,
            );
            let index = |p: &[i32]| {
                Tensor::<TtBackend, 2, burn::tensor::Int>::from_data(
                    TensorData::new(p.to_vec(), [1, p.len()]),
                    &d,
                )
            };
            let scale = (dim as f64).powf(-0.5);
            let bits3 = |x: [Tensor<TtBackend, 4>; 3]| x.map(bits_of);
            let asked = |k: &Tensor<TtBackend, 4>, v: &Tensor<TtBackend, 4>, blocks| {
                burn_tt::PartialAttention {
                    q: q.clone(),
                    k: k.clone(),
                    v: v.clone(),
                    mask: mask.clone(),
                    bias: bias.clone(),
                    blocks,
                    scale,
                    lb,
                    t,
                }
            };
            let call = |p: &[i32]| {
                burn_tt::attention_partials(&asked(&k, &v, Some(index(p))))
                    .expect("the op takes the shapes")
            };
            let _ = bits3(call(&pick));
            let (fused, report) = burn_tt::with_report(|| call(&pick));
            assert_native_model(&report);
            assert!(report.op("attention/partials").is_some_and(|s| s.jobs > 0));
            let folded = |k: &Tensor<TtBackend, 4>, v: &Tensor<TtBackend, 4>, ix| {
                bits3(burn_tt::attention_partials_folded(asked(k, v, ix)))
            };
            let composed = folded(&k_picked, &v_picked, None);
            if cfg!(feature = "silicon") {
                let by_index = folded(&k, &v, Some(index(&pick)));
                assert!(
                    by_index == composed,
                    "{heads} heads, t {t}: the composition by the index"
                );
            }
            let fused = bits3(fused);
            for (name, (a, b)) in ["o", "m", "l"].iter().zip(fused.iter().zip(&composed)) {
                if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                    panic!(
                        "{heads} heads, t {t}: {name} element {i}: {:#010x} against {:#010x}",
                        a[i], b[i]
                    );
                }
            }
            let other = bits3(call(&[3, 0, 2]));
            assert_ne!(
                other[0], fused[0],
                "{heads} heads, t {t}: the index was not read"
            );
        }
    });
}
