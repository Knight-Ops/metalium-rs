//! `burn_tt::sigmoid`: `TtBackend`'s own sigmoid on `Tt` wherever burn-fusion's stream puts it.
//!
//! burn-fusion 0.21 hands `Tt` Burn's composed `sigmoid` (`exp(-log(exp(-x) + 1))` between two
//! casts). The chain fusers run it as the native sigmoid only where it opens a block they take. A
//! block opened by an op no fuser takes (a product, a slice) closes every fuser, yet goes on taking
//! the ops that read what it made while another block of the stream is still open: the
//! composition then runs as its eight ops, with other bits (`docs/plans/roadmap.md`, the sigmoid
//! item). Qwen4's hyper-connection injection weights did, on `Tt`, eight times a 4-layer chunk.
//!
//! The claims, on the simulator (single ops; no model):
//! - **The hook is the native sigmoid:** in such a stream (a graph left open, then a slice, then
//!   the sigmoid of the slice) `burn_tt::sigmoid` on `Tt` equals `sigmoid` on `TtBackend` bit for
//!   bit over signed zeros, subnormals, NaN payloads, infinities, `±f32::MAX` and a ragged shape,
//!   as one `sigmoid` op and no `exp` or `log`.
//! - **Negative control:** Burn's `sigmoid` in the same stream on `Tt` runs the composition as its
//!   ops (a `log` runs) and differs from the native bits on these values: the stream does strand
//!   it, and the gate tells the two apart.
//! - **Qwen4's hyper read and write** on `Tt` at a chunk's rows run no composed sigmoid.

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_tt::{Tt, TtBackend, TtDevice};
use std::collections::HashMap;
use tt_tests::burn_device::{with_device, Config};

/// Two rows past one tile and a ragged width (`step194`'s).
const SHAPE: [usize; 2] = [33, 37];

/// Every special value, then a spread of ordinary ones (`step194_fused_sigmoid_silu::values`).
fn values(seed: u32) -> Vec<f32> {
    const SPECIAL: [u32; 16] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x0080_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0x7fc1_2345,
        0xffc0_0001,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x42b0_0000,
        0xc2b0_0000,
        0x41a0_0000,
        0xc1a0_0000,
    ];
    let n = SHAPE[0] * SHAPE[1];
    (0..n as u32)
        .map(|i| {
            let k = i.wrapping_mul(2_654_435_761).wrapping_add(seed);
            if i % 5 == 0 {
                f32::from_bits(SPECIAL[(k >> 7) as usize % SPECIAL.len()])
            } else {
                ((k >> 8) as f32 / (1u32 << 24) as f32) * 24.0 - 12.0
            }
        })
        .collect()
}

fn bits<B: Backend>(t: Tensor<B, 2>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// The calls of each Burn op `f` ran, on every thread (as `step194`'s).
fn reported<R>(f: impl FnOnce() -> R) -> (R, HashMap<&'static str, u64>) {
    burn_tt::report_reset();
    let r = f();
    let ops = burn_tt::report()
        .0
        .iter()
        .map(|s| (s.op, s.calls))
        .collect();
    (r, ops)
}

/// The stream that strands a composition: a graph left open (`(a + b) / 4`), then a slice (an op
/// no fuser takes) of `big`, then `act` of the slice, which reads only the slice's result.
fn stranded<B: Backend<Device = TtDevice>>(
    act: impl Fn(Tensor<B, 2>) -> Tensor<B, 2>,
    d: &TtDevice,
) -> (Vec<u32>, Vec<u32>) {
    let [r, c] = SHAPE;
    let w = c + 27;
    let wide = |seed| {
        let v = values(seed);
        let mut big = vec![0.5f32; r * w];
        for i in 0..r {
            big[i * w..i * w + c].copy_from_slice(&v[i * c..(i + 1) * c]);
        }
        Tensor::<B, 2>::from_data(TensorData::new(big, [r, w]), d)
    };
    let (a, b, big) = (wide(3), wide(5), wide(1));
    let open = (a + b).div_scalar(4.0);
    let y = act(big.slice([0..r, 0..c]));
    (bits(y), bits(open))
}

fn assert_bits(what: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
        panic!(
            "{what}: {differ} of {} differ; first at {i}: {:#010x} for {:#010x}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

#[test]
fn the_hook_is_tt_backends_sigmoid_wherever_the_stream_puts_it() {
    with_device(Config::default(), |d| {
        let (want, open) = stranded::<TtBackend>(sigmoid, &d);
        // The hook on `Tt`: the native bits, one `sigmoid`, no composition.
        let ((got, got_open), ops) = reported(|| stranded::<Tt>(burn_tt::sigmoid, &d));
        assert_bits("burn_tt::sigmoid on Tt", &got, &want);
        assert_bits("the open graph beside it", &got_open, &open);
        let calls = |op: &str| ops.get(op).copied().unwrap_or(0);
        assert_eq!(calls("sigmoid"), 1, "one native sigmoid: {ops:?}");
        assert_eq!(
            (calls("float_exp"), calls("float_log")),
            (0, 0),
            "no composition: {ops:?}"
        );
        // The hook on `TtBackend` is its own sigmoid.
        let (on_backend, _) = stranded::<TtBackend>(burn_tt::sigmoid, &d);
        assert_bits("burn_tt::sigmoid on TtBackend", &on_backend, &want);

        // Negative control: Burn's sigmoid in the same stream is stranded as its ops, and its bits
        // are not the native ones, so a composition in the hook's place would fail above.
        let ((composed, _), ops) = reported(|| stranded::<Tt>(sigmoid, &d));
        let calls = |op: &str| ops.get(op).copied().unwrap_or(0);
        assert!(
            calls("float_log") >= 1 && calls("sigmoid") == 0,
            "the control's composition ran fused, so this stream no longer strands it: {ops:?}"
        );
        let differ = composed.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert!(
            differ > 0,
            "the composition's bits equal the native sigmoid's on these values: no control"
        );
        eprintln!(
            "control: the stranded composition differs in {differ} of {} values",
            want.len()
        );
    });
}

/// Qwen4's hyper read and write (`tt_models::qwen4::hyper`) on `Tt` at a chunk's rows (from
/// `SLICED_ROWS`, the column-slice form): no sigmoid runs composed.
#[test]
fn qwen4s_hyper_read_runs_no_composed_sigmoid_on_tt() {
    use tt_models::qwen4::hyper::{write, HyperConnection};
    with_device(Config::default(), |d| {
        let (s, h, t) = (4, 64, 64);
        let data = |seed: u32| -> Vec<f32> {
            (0..(t * s * h) as u32)
                .map(|i| {
                    let k = i.wrapping_mul(2_654_435_761).wrapping_add(seed);
                    ((k >> 8) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0
                })
                .collect()
        };
        let hc = HyperConnection::<Tt>::new(s, h, 16, 1e-6, true, &d);
        let x = Tensor::<Tt, 3>::from_data(TensorData::new(data(3), [1, t, s * h]), &d);
        let streams = Tensor::<Tt, 3>::from_data(TensorData::new(data(4), [1, t, s * h]), &d);
        let (_, ops) = reported(|| {
            let (mixed, w) = hc.read(x);
            let y = write(streams, mixed, w.expect("a block's read has weights"));
            y.into_data().to_vec::<f32>().unwrap()
        });
        let calls = |op: &str| ops.get(op).copied().unwrap_or(0);
        assert_eq!(
            (calls("float_exp"), calls("float_log")),
            (0, 0),
            "a sigmoid ran composed: {ops:?}"
        );
    });
}
