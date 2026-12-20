//! Flash attention's block part at any length (`docs/plans/operand-reuse.md` R0): with every block
//! read in order (no chosen blocks), `burn_tt::attention_partials`' one op takes any number of key
//! blocks. Before, it refused more than 32, the limit of a chosen-block index's registers, so
//! Inkling's full-attention layers were composed at 8k (33 blocks of 256 at a cache of 8,448).
//!
//! **Bit for bit the composition** (`burn_tt::attention_partials_folded`) at 33 and 65 blocks, on
//! `Tt` with the one op charged its jobs, nothing charged to `burn_tt::ATTENTION_COMPOSED` and
//! nothing named. The model's path (`tt_models::attention_sinks::attention_sinks_flash`, the blocks'
//! op then the combine with the sink) over 33 blocks of 256 is today's composed path's bits, with
//! the op on and off.
//!
//! **Negative control:** the composition over keys whose last block differs (a block past the old
//! limit) gives other bits, so the equality holds the blocks past 32, not only the first 32.

use burn::tensor::{Bool, Tensor, TensorData};
use burn_tt::{TileChoice, Tt, TtBackend};
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 97 {
                5 => -0.0,
                23 => f32::from_bits(0x0000_1234),
                41 => 37.5,
                _ => ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn bits<B: burn::tensor::backend::Backend>(y: Tensor<B, 4>) -> Vec<u32> {
    y.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// Each row's causal end near the cache's (a chunk's last rows), and some earlier keys masked.
fn mask_rows(rows: usize, t: usize, len: usize) -> Vec<bool> {
    (0..rows * len)
        .map(|i| {
            let (r, p) = (i / len, i % len);
            p > len - t + r % t || (p % 7 == 3 && p < len / 2)
        })
        .collect()
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    }
}

#[test]
fn the_blocks_op_takes_any_number_of_blocks() {
    with_device(config(), |d| {
        let (lb, t, dim) = (64, 32, 32);
        for nb in [33, 65] {
            let len = nb * lb;
            let tensor = |shape: [usize; 4], seed| {
                Tensor::<Tt, 4>::from_data(
                    TensorData::new(values(seed, shape.iter().product()), shape),
                    &d,
                )
            };
            let q = tensor([1, 1, t, dim], 1);
            let k = tensor([1, 1, len, dim], 2);
            let v = tensor([1, 1, len, dim], 3);
            let bias = tensor([1, 1, t, len], 4);
            let mask = Tensor::<Tt, 4, Bool>::from_data(
                TensorData::new(mask_rows(t, t, len), [1, 1, t, len]),
                &d,
            );
            let scale = (dim as f64).powf(-0.5);
            burn_tt::report_reset();
            let op: Vec<Vec<u32>> =
                burn_tt::attention_partials(&q, &k, &v, &mask, &bias, None, scale, lb, t)
                    .expect("on Tt one custom op")
                    .into_iter()
                    .map(bits)
                    .collect();
            let report = burn_tt::report();
            let jobs = |name| report.op(name).map_or(0, |s| s.jobs);
            println!(
                "MEASURE {nb} blocks: one-op jobs {}, composed jobs {}",
                jobs("attention/partials"),
                jobs(burn_tt::ATTENTION_COMPOSED)
            );
            assert!(
                jobs("attention/partials") > 0,
                "{nb} blocks: the one op ran"
            );
            assert_eq!(
                jobs(burn_tt::ATTENTION_COMPOSED),
                0,
                "{nb} blocks: not composed"
            );
            assert!(
                burn_tt::attention_fallbacks_named().is_empty(),
                "{nb} blocks: {:?}",
                burn_tt::attention_fallbacks_named()
            );
            let folded = |k: Tensor<Tt, 4>| -> Vec<Vec<u32>> {
                burn_tt::attention_partials_folded(
                    q.clone(),
                    k,
                    v.clone(),
                    mask.clone(),
                    bias.clone(),
                    None,
                    scale,
                    lb,
                    t,
                )
                .into_iter()
                .map(bits)
                .collect()
            };
            assert_eq!(op, folded(k.clone()), "{nb} blocks: the composition's bits");
            // The negative control: the last block's keys changed.
            let other = k
                .clone()
                .slice([0..1, 0..1, (len - lb)..len, 0..dim])
                .mul_scalar(0.5);
            let k2 = k
                .clone()
                .slice_assign([0..1, 0..1, (len - lb)..len, 0..dim], other);
            assert_ne!(op, folded(k2), "{nb} blocks: the last block is read");
        }
    });
}

#[test]
fn the_model_path_over_33_blocks_is_the_composed_one() {
    with_device(config(), |d| {
        // Two query heads over one key/value head, a chunk's 32 rows, 33 blocks of 256.
        let (h, kv, t, dim) = (2, 1, 32, 32);
        let len = 33 * tt_models::attention_sinks::flash_block(33 * 256);
        assert_eq!(len, 33 * 256);
        let tensor = |shape: [usize; 4], seed| {
            Tensor::<TtBackend, 4>::from_data(
                TensorData::new(values(seed, shape.iter().product()), shape),
                &d,
            )
        };
        let q = tensor([1, h, t, dim], 11);
        let k = tensor([1, kv, len, dim], 12);
        let v = tensor([1, kv, len, dim], 13);
        let bias = tensor([1, h, t, len], 14);
        let sink = tensor([1, h, t, 1], 15);
        let mask = Tensor::<TtBackend, 4, Bool>::from_data(
            TensorData::new(mask_rows(t, t, len), [1, 1, t, len]),
            &d,
        );
        let scale = (dim as f64).powf(-0.5);
        let call = || {
            tt_models::attention_sinks::attention_sinks_flash(
                q.clone(),
                k.clone(),
                v.clone(),
                mask.clone(),
                bias.clone(),
                sink.clone(),
                scale,
            )
        };
        let (on, report) = burn_tt::with_report(|| bits(call()));
        assert_native_model(&report);
        let jobs = report.op("attention/partials").map_or(0, |s| s.jobs);
        println!("MEASURE model path, 33 blocks of 256: one-op jobs {jobs}");
        assert!(jobs > 0, "the model path took the one op");
        burn_tt::set_attention_rows(false);
        let off = bits(call());
        burn_tt::set_attention_rows(true);
        assert_eq!(on, off, "the one op and the composed path, bit for bit");
    });
}
