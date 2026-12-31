//! What a stream's sum and norms cost as one op (`burn_tt::sum_norm_add`), by its rows.
//!
//! `cargo xtask bench --device 0 --filter silicon_probe_sandwich`
#![cfg(feature = "silicon")]

use burn::tensor::{DType, Tensor, TensorData, TensorPrimitive};
use burn_tt::storage::{StorageFormat, TensorStorageExt};
use burn_tt::{
    InputPayload, NormScale, Numerics, StreamSum, TileChoice, TracedInference, TtBackend,
};
use tt_tests::burn_device::{with_device, Config};
use tt_tests::data::floats_in;

const COLS: usize = 6656;
/// Ops in a trace, each the next one's stream.
const OPS: usize = 40;
const SAMPLES: usize = 9;

#[test]
#[ignore = "benchmark"]
fn a_stream_s_sum_and_norms() {
    let config = Config {
        tiles: Some(TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let scale = |seed| {
            let v = floats_in(seed, COLS, -2.0..2.0).repeat(32);
            Tensor::<TtBackend, 2>::from_data(TensorData::new(v, [32, COLS]), (&d, DType::F32))
        };
        let (g, h) = (scale(1), scale(2));
        for rows in [1, 4, 8, 16, 32, 128, 960] {
            let stream = |seed| {
                let v = TensorData::new(floats_in(seed, rows * COLS, -2.0..2.0), [1, rows, COLS]);
                Tensor::<TtBackend, 3>::from_data(v, (&d, DType::F32))
            };
            let [a, b] = [3, 4].map(|s| stream(s).with_storage(StorageFormat::Bfp8));
            let x = stream(5);
            let run = || {
                let norm = |scale, eps| NormScale { scale, eps };
                let mut x = x.clone();
                let mut n = None;
                for _ in 0..OPS {
                    let then = Some((norm(&h, 1e-6), DType::BF16));
                    let made = burn_tt::sum_norm_add([&a, &b], norm(&g, 1e-5), &x, then);
                    StreamSum { sum: x, normed: n } = made.expect("one op");
                }
                n.expect("the next norm")
            };
            let native = |t: Tensor<TtBackend, 3>| match t.into_primitive() {
                TensorPrimitive::Float(t) => t,
                TensorPrimitive::QFloat(_) => unreachable!(),
            };
            let input = native(x.clone());
            let last = || native(run().narrow(1, 0, 1).cast(DType::F32));
            let (trace, _) = burn_tt::with_numerics(Numerics::Performance, || {
                TracedInference::capture(&[&input], || vec![last()]).unwrap()
            });
            let values = floats_in(5, rows * COLS, -2.0..2.0);
            let mut times: Vec<f64> = (0..SAMPLES)
                .map(|_| {
                    let r = trace.run_timed(vec![InputPayload::F32(values.clone())]);
                    r.unwrap().replay.as_secs_f64() * 1e6 / OPS as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "MEASURE sum_norm_add [{rows}, {COLS}]: {:.1} us an op ({:.1} to {:.1})",
                times[SAMPLES / 2],
                times[0],
                times[SAMPLES - 1]
            );
        }
    });
}
