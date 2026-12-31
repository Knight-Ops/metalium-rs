//! The chain fuser (`burn_tt::fusion::chain`): Burn's default `sigmoid`, `silu` and
//! `silu(gate) * up` on `Tt` (burn-fusion over `TtBackend`). See
//! `docs/guide/kernel-fusion.md`.
//!
//! burn-fusion 0.21 does not forward `ActivationOps` to the backend, so `sigmoid` on `Tt` reaches
//! the stream as Burn's composition: a cast to F32, `x -1`, `exp`, `+ 1`, `log`, `x -1`, `exp`
//! and a cast back. The fuser recognises it and runs `TtBackend`'s own sigmoid. The claims:
//! - **Parity:** `sigmoid`, `silu` and `silu(gate) * up` on `Tt` equal the same on `TtBackend`
//!   bit for bit, over signed zeros, subnormals, NaN payloads, infinities, `±f32::MAX` and a
//!   ragged shape, in F32 (and BF16 on silicon), and the fused path ran (`burn_tt::fused_count`).
//! - **One op:** on plain F32 operands `silu(gate) * up` (and `silu`) is one SFPU pass
//!   (`SILU_MUL`, `SILU`) and runs no `sigmoid` or `float_mul`, also where `gate` and `up` are
//!   the column halves of one fused projection read in place (ragged rows); BF16 runs the
//!   separate ops, which keep their intermediate roundings.
//! - **Negative controls**, each also asserting it did not run fused, with the oracle the same
//!   composition run op by op on `TtBackend`:
//!   - the composition with `+ 2` for `+ 1`, after the plan for `+ 1` exists (the scalar is bound
//!     only at execution, so the cached plan must check it);
//!   - the composition with `exp(-x)` kept and read afterwards (fusing would drop its handle);
//!   - the same functions written through the tensor API, with no casts;
//!   - `up * silu(gate)`, whose operand order is not Burn's: only its `silu` fuses.
//!
//!   The controls first require the composition's bits to differ from the native sigmoid's on
//!   these values, so a fused control could not pass.

use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, FloatDType, Tensor, TensorData, TensorPrimitive};
use burn_tt::{Tt, TtBackend, TtDevice};
use tt_tests::burn_device::{reported, with_device, Config};
use tt_tests::compare::assert_same_words;
use tt_tests::data::floats_with_specials;

/// Two rows past one tile and a ragged width.
const SHAPE: [usize; 2] = [33, 37];

fn tensor<B: Backend<Device = TtDevice>>(v: &[f32], dtype: DType, d: &TtDevice) -> Tensor<B, 2> {
    Tensor::<B, 2>::from_data(TensorData::new(v.to_vec(), SHAPE), d).cast(dtype)
}

fn bits<B: Backend>(t: Tensor<B, 2>) -> Vec<u32> {
    t.into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// A cast through the backend, as Burn's default sigmoid casts (`Tensor::cast` skips a cast to
/// the same dtype; the backend's `float_cast` does not).
fn cast<B: Backend>(t: Tensor<B, 2>, dtype: FloatDType) -> Tensor<B, 2> {
    Tensor::from_primitive(TensorPrimitive::Float(B::float_cast(
        t.into_primitive().tensor(),
        dtype,
    )))
}

/// Burn's default sigmoid (`burn-backend` `ActivationOps::sigmoid`) with `one` for its `1`, and
/// `exp(-x)` returned too when `keep`.
fn composed<B: Backend>(
    x: Tensor<B, 2>,
    one: f32,
    keep: bool,
) -> (Tensor<B, 2>, Option<Tensor<B, 2>>) {
    let dtype: FloatDType = x.dtype().into();
    let e = cast(x, FloatDType::F32).neg().exp();
    let kept = keep.then(|| e.clone());
    let s = (e + one).log().neg().exp();
    (cast(s, dtype), kept)
}

/// The same functions through the tensor API: no casts.
fn written<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    (x.neg().exp() + 1.0).log().neg().exp()
}

#[test]
fn the_compositions_run_as_tt_backends_own_ops() {
    with_device(Config::default(), |d| parity(DType::F32, &d));
}

/// Silicon-only, like every BF16 narrowing gate: the result's F32 -> BF16 pack is PACR mode
/// `0x105`, which ttsim refuses (`ttsim-divergence.md`, "BF16 late narrowing").
#[cfg(feature = "silicon")]
#[test]
fn bf16_compositions_run_as_tt_backends_own_ops() {
    with_device(Config::default(), |d| parity(DType::BF16, &d));
}

fn parity(dtype: DType, d: &TtDevice) {
    let (x, y) = (
        floats_with_specials(1, SHAPE[0] * SHAPE[1]),
        floats_with_specials(7, SHAPE[0] * SHAPE[1]),
    );
    burn_tt::reset_fusion_counters();

    let want = bits(sigmoid(tensor::<TtBackend>(&x, dtype, d)));
    assert_same_words(
        &bits(sigmoid(tensor::<Tt>(&x, dtype, d))),
        &want,
        &format!("{dtype:?} sigmoid"),
    );
    // Burn's composition written out with its casts is the same graph: it fuses too.
    assert_same_words(
        &bits(composed(tensor::<Tt>(&x, dtype, d), 1.0, false).0),
        &want,
        &format!("{dtype:?} composed sigmoid"),
    );
    assert_eq!(
        burn_tt::fused_count("tt_sigmoid"),
        2,
        "{dtype:?}: sigmoid fused"
    );

    assert_same_words(
        &bits(silu(tensor::<Tt>(&x, dtype, d))),
        &bits(silu(tensor::<TtBackend>(&x, dtype, d))),
        &format!("{dtype:?} silu"),
    );
    assert_eq!(burn_tt::fused_count("tt_silu"), 1, "{dtype:?}: silu fused");

    let silu_mul = |g: Tensor<Tt, 2>, u: Tensor<Tt, 2>| silu(g) * u;
    let (got, ops) = reported(|| bits(silu_mul(tensor(&x, dtype, d), tensor(&y, dtype, d))));
    assert_same_words(
        &got,
        &bits(silu(tensor::<TtBackend>(&x, dtype, d)) * tensor::<TtBackend>(&y, dtype, d)),
        &format!("{dtype:?} silu(gate) * up"),
    );
    assert_eq!(
        burn_tt::fused_count("tt_silu_mul"),
        1,
        "{dtype:?}: silu * up fused"
    );
    let calls = |op: &str| ops.get(op).map_or(0, |s| s.0);
    if dtype == DType::F32 {
        assert_eq!(calls("tt_silu_mul"), 1, "one SFPU pass");
        assert_eq!(
            (calls("sigmoid"), calls("float_mul")),
            (0, 0),
            "and no other op"
        );
    } else {
        assert_eq!(
            (calls("sigmoid"), calls("float_mul")),
            (1, 2),
            "{dtype:?}: the ops"
        );
    }
}

/// Llama's MLP on a fused `gate|up` product: `gate` and `up` are column blocks of one buffer
/// (`Llama::fused`), which the fused pass reads where they lie, as `TtBackend`'s ops do.
#[test]
fn silu_mul_reads_a_fused_projections_halves_in_place() {
    with_device(Config::default(), |d| {
        const ROWS: usize = 33;
        const FF: usize = 64;
        let v: Vec<f32> = floats_with_specials(5, SHAPE[0] * SHAPE[1])
            .into_iter()
            .cycle()
            .take(ROWS * 2 * FF)
            .collect();
        fn halves<B: Backend>(h: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 2>) {
            let gate = h.clone().slice([0..ROWS, 0..FF]);
            let up = h.slice([0..ROWS, FF..2 * FF]);
            (gate, up)
        }
        let data = || TensorData::new(v.clone(), [ROWS, 2 * FF]);
        let h = Tensor::<TtBackend, 2>::from_data(data(), &d);
        let (native, ops) = reported(|| {
            let (gate, up) = halves(h);
            bits(silu(gate) * up)
        });
        eprintln!("TtBackend: {ops:?}");
        burn_tt::reset_fusion_counters();
        let (gate, up) = halves(Tensor::<Tt, 2>::from_data(data(), &d));
        let (got, ops) = reported(|| bits(silu(gate) * up));
        eprintln!("Tt: {ops:?}");
        assert_same_words(&got, &native, "silu(gate) * up on a fused projection");
        assert_eq!(burn_tt::fused_count("tt_silu_mul"), 1);
        let calls = |op: &str| ops.get(op).map_or(0, |s| s.0);
        assert_eq!(
            (calls("tt_silu_mul"), calls("sigmoid"), calls("float_mul")),
            (1, 0, 0)
        );
    });
}

#[test]
fn near_misses_run_as_their_operations() {
    with_device(Config::default(), |d| {
        let x = floats_with_specials(3, SHAPE[0] * SHAPE[1]);
        let y = floats_with_specials(11, SHAPE[0] * SHAPE[1]);
        let native = bits(sigmoid(tensor::<TtBackend>(&x, DType::F32, &d)));
        let composition = bits(composed(tensor::<TtBackend>(&x, DType::F32, &d), 1.0, false).0);
        assert_ne!(
            native, composition,
            "control: the composition's bits must differ from the native sigmoid's"
        );
        burn_tt::reset_fusion_counters();

        // The plan for `+ 1`, then the same graph with `+ 2`, then `+ 1` again.
        let on_tt = |one: f32| bits(composed(tensor::<Tt>(&x, DType::F32, &d), one, false).0);
        assert_same_words(&on_tt(1.0), &native, "+ 1");
        let two = bits(composed(tensor::<TtBackend>(&x, DType::F32, &d), 2.0, false).0);
        assert_same_words(&on_tt(2.0), &two, "+ 2");
        assert_same_words(&on_tt(1.0), &native, "+ 1 again");
        assert_eq!(
            burn_tt::fused_count("tt_sigmoid"),
            2,
            "only the two `+ 1` chains fuse"
        );

        // `exp(-x)` kept and read afterwards.
        let (s, e) = composed(tensor::<Tt>(&x, DType::F32, &d), 1.0, true);
        let e_want = composed(tensor::<TtBackend>(&x, DType::F32, &d), 1.0, true).1;
        assert_same_words(&bits(e.unwrap()), &bits(e_want.unwrap()), "kept exp(-x)");
        assert_same_words(&bits(s), &composition, "sigmoid beside a kept exp(-x)");

        // No casts.
        assert_same_words(
            &bits(written(tensor::<Tt>(&x, DType::F32, &d))),
            &bits(written(tensor::<TtBackend>(&x, DType::F32, &d))),
            "written without casts",
        );
        assert_eq!(
            burn_tt::fused_count("tt_sigmoid"),
            2,
            "no control fuses a sigmoid"
        );

        // `up * silu(gate)` (not `silu_mul`'s order): one element-wise chain, `silu` then the
        // product (roadmap G2.2: the graph removes more ops than the fixed `silu`, and outscores
        // it); `TT_CHAIN_REACH=0` or `TT_CHAIN_FUSION=0`, the silu fused and the product as
        // itself.
        burn_tt::reset_fusion_counters();
        let swapped = |g: Tensor<Tt, 2>, u: Tensor<Tt, 2>| u * silu(g);
        assert_same_words(
            &bits(swapped(
                tensor(&x, DType::F32, &d),
                tensor(&y, DType::F32, &d),
            )),
            &bits(
                tensor::<TtBackend>(&y, DType::F32, &d)
                    * silu(tensor::<TtBackend>(&x, DType::F32, &d)),
            ),
            "up * silu(gate)",
        );
        let reach = std::env::var("TT_CHAIN_REACH").map_or(true, |v| v != "0")
            && std::env::var("TT_CHAIN_FUSION").map_or(true, |v| v != "0");
        assert_eq!(burn_tt::fused_count("tt_silu"), usize::from(!reach));
        assert_eq!(burn_tt::fused_count("tt_chain_ops"), usize::from(reach));
        assert_eq!(burn_tt::fused_count("tt_silu_mul"), 0);
    });
}
