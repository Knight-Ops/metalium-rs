//! The free-op probe (`burn_tt::probe_free`; review G2.0, `docs/plans/kernel-ceiling-and-l2-graph.md`):
//! a fusion family's bound is only as good as the probe's reach, so this gate holds what it frees.
//!
//! - **An op it names is left out, on `TtBackend` and on `Tt`:** `x + y` with `float_add` named is
//!   `y`'s bits, with `y` whole and with `y` a slice of a wider tensor (a view, which takes another
//!   path through `device_op_as`); the probe counts each.
//! - **Only an op Burn called:** RoPE where its one-op form does not apply (a 32-wide head) is
//!   composed of Burn's own `float_mul`s and `float_add` inside the `rope` op; with `float_add`
//!   named it is still bit for bit the unprobed RoPE, and nothing is counted.
//! - **A result no operand fits gets a stand-in:** a BF16 cast of an F32 tensor, `float_cast` named,
//!   is zeros of the result's shape and dtype.
//! - **Negative control:** with only `float_mul` named, `x + y` runs (its bits are the sum's) and
//!   nothing is counted.
//! - **Index labels are refused by name** (a garbage index addresses out of bounds).
//! - **`norm_tail`, inside the norm's op:** `burn_tt::rms_norm_as` of two rows keeps its statistic
//!   and leaves out the division and the scale (counted once, the result's shape and dtype). A
//!   decode row's norm runs, bit for bit. An F32 result (ttsim does not pack the BF16 one's
//!   rounding, `pack_fmt_conv_mode` 0x105); the probe is the same for both. Negative control: with `float_add` named instead, the
//!   two-row norm runs bit for bit and nothing is counted.

use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::TtBackend;
use tt_tests::burn_device::{with_device, Config};

fn data(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2_654_435_761) ^ seed) as f32 / u32::MAX as f32 - 0.5)
        .collect()
}

fn bits<B: burn::tensor::backend::Backend>(t: Tensor<B, 3>) -> Vec<u32> {
    t.into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn adds_left_out<B: burn::tensor::backend::Backend>(d: &B::Device, what: &str) {
    let shape = [1, 2, 64];
    let (xs, ys) = (data(1, 128), data(2, 128));
    let x = Tensor::<B, 3>::from_data(TensorData::new(xs.clone(), shape), d);
    let y = Tensor::<B, 3>::from_data(TensorData::new(ys.clone(), shape), d);
    let wide = Tensor::<B, 3>::from_data(
        TensorData::new([ys.clone(), data(3, 128)].concat(), [1, 4, 64]),
        d,
    );
    let sum: Vec<u32> = xs.iter().zip(&ys).map(|(a, b)| (a + b).to_bits()).collect();
    let y_bits: Vec<u32> = ys.iter().map(|v| v.to_bits()).collect();

    // Negative control first: another label named, the add runs.
    burn_tt::probe_free(&["float_mul"]);
    assert_eq!(
        bits(x.clone() + y.clone()),
        sum,
        "{what}: the add with float_mul named"
    );
    assert_eq!(burn_tt::probe_free_count(), 0, "{what}: nothing left out");

    burn_tt::probe_free(&["float_add"]);
    assert_eq!(
        bits(x.clone() + y.clone()),
        y_bits,
        "{what}: a free add is its operand"
    );
    let view = wide.slice([0..1, 0..2, 0..64]);
    assert_eq!(
        bits(x.clone() + view),
        y_bits,
        "{what}: a free add of a view"
    );
    assert_eq!(burn_tt::probe_free_count(), 2, "{what}: both adds left out");

    // RoPE's composition: its adds are inside the `rope` op, so they run.
    let head = |seed| Tensor::<B, 4>::from_data(TensorData::new(data(seed, 64), [1, 1, 2, 32]), d);
    let (q, cos, sin) = (head(4), head(5), head(6));
    let rope = || {
        burn_tt::rope(&q, &cos, &sin)
            .expect("RoPE on the device")
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<u32>>()
    };
    burn_tt::probe_free(&[]);
    let want = rope();
    burn_tt::probe_free(&["float_add"]);
    assert_eq!(rope(), want, "{what}: RoPE's own add runs");
    assert_eq!(
        burn_tt::probe_free_count(),
        0,
        "{what}: nothing inside an op left out"
    );

    burn_tt::probe_free(&["float_cast"]);
    let cast = x.clone().cast(DType::BF16);
    assert_eq!(cast.dtype(), DType::BF16, "{what}: the stand-in's dtype");
    assert!(
        bits(cast).iter().all(|&b| b == 0),
        "{what}: a free cast is a zero stand-in"
    );
    assert_eq!(burn_tt::probe_free_count(), 1, "{what}: the cast left out");
    burn_tt::probe_free(&[]);
}

#[test]
fn a_named_op_is_left_out_and_only_it() {
    with_device(Config::default(), |d| {
        adds_left_out::<TtBackend>(&d, "TtBackend");
        adds_left_out::<burn_tt::Tt>(&d, "Tt");
    });
}

#[test]
fn index_labels_are_refused() {
    for label in [
        "argmax/row",
        "float_gather",
        "float_scatter_nd",
        "float_select",
    ] {
        let refused = std::panic::catch_unwind(|| burn_tt::probe_free(&[label]));
        assert!(refused.is_err(), "{label} was accepted");
    }
    burn_tt::probe_free(&[]);
}

#[test]
fn norm_tail_leaves_out_only_a_prefill_norm_s_tail() {
    with_device(Config::default(), |d| {
        let gamma = Tensor::<burn_tt::Tt, 1>::from_data(TensorData::new(data(7, 64), [64]), &d);
        let norm = |rows: usize| {
            let x = Tensor::<burn_tt::Tt, 3>::from_data(
                TensorData::new(data(8, rows * 64), [1, rows, 64]),
                &d,
            );
            burn_tt::rms_norm_as(&x, &gamma, 1e-5, DType::F32).expect("the norm on the device")
        };
        burn_tt::probe_free(&[]);
        let (two, one) = (bits(norm(2)), bits(norm(1)));

        burn_tt::probe_free(&["float_add"]);
        assert_eq!(bits(norm(2)), two, "the norm with float_add named");
        assert_eq!(burn_tt::probe_free_count(), 0, "nothing left out");

        burn_tt::probe_free(&["norm_tail"]);
        let left = norm(2);
        assert_eq!(
            (left.dims(), left.dtype()),
            ([1, 2, 64], DType::F32),
            "the stand-in's shape and dtype"
        );
        let _ = bits(left);
        assert_eq!(burn_tt::probe_free_count(), 1, "the two-row tail left out");
        assert_eq!(bits(norm(1)), one, "a decode row's norm runs");
        assert_eq!(burn_tt::probe_free_count(), 1, "only the two-row tail");
        burn_tt::probe_free(&[]);
    });
}
