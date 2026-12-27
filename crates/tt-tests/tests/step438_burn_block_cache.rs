//! Through Burn, a key/value cache laid by block (`burn_tt::write_block_cache`, `take_blocks`,
//! `attention_chosen`; ADR 0009), on `TtBackend` and in `Tt`'s fusion stream, against the same calls
//! on burn-flex, where they are Burn's operations.
//!
//! The claims, for F32 and BF16 caches of Qwen4's heads:
//! - chunks and steps written, from values as a projection and as a rotary embedding leave them, then
//!   blocks taken: burn-flex's bits;
//! - under the performance contract a chunk's attention over its rows' own blocks, within
//!   `step436_chosen_attention`'s bound of burn-flex's.
//!
//! Negative control: another row's blocks are outside that bound.

use burn::tensor::{backend::Backend, Bool, DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::ChosenShape;

const KV: usize = 2;
const PER: usize = 2;
const D: usize = 256;
const BLOCK: usize = 4;
const LEN: usize = 256;

fn values(shape: [usize; 4], seed: usize) -> TensorData {
    let n = shape.iter().product();
    // Exact in BF16, of both signs, none equal to its neighbours.
    let v: Vec<f32> = (0..n)
        .map(|i| ((i * 37 + seed * 101 + i / 251) % 255) as f32 / 64.0 - 2.0)
        .collect();
    TensorData::new(v, shape)
}

fn cache<B: Backend>(d: &B::Device, dtype: DType, seed: usize) -> Tensor<B, 4> {
    let [a, b, rows, cols] = burn_tt::block_cache_shape(LEN, BLOCK, KV);
    // Uploaded in its dtype: ttsim refuses the pack a cast to BF16 ends in.
    let mut c = Tensor::<B, 4>::from_data(
        values([a, b, rows, cols], 9).convert_dtype(dtype),
        (d, dtype),
    );
    for (n, (start, t)) in [(0usize, 160usize), (160, 64), (224, 1), (225, 1), (227, 5)]
        .into_iter()
        .enumerate()
    {
        let at: Vec<i32> = (start..start + t).map(|p| p as i32).collect();
        let at = Tensor::<B, 1, Int>::from_data(TensorData::new(at, [t]), d).reshape([t, 1]);
        // Heads along a row, as a projection's; or one after another.
        let new = if n % 2 == 0 {
            let x = values([1, t, KV, D], seed + n).convert_dtype(dtype);
            Tensor::<B, 4>::from_data(x, (d, dtype)).swap_dims(1, 2)
        } else {
            let x = values([1, KV, t, D], seed + n).convert_dtype(dtype);
            Tensor::from_data(x, (d, dtype))
        };
        c = burn_tt::write_block_cache(c, &at, new);
    }
    c
}

fn taken<B: Backend>(d: &B::Device, dtype: DType) -> Vec<f32> {
    let ids: Vec<i32> = (0..24).map(|i| i * 11 % 64).collect();
    let ids = Tensor::<B, 1, Int>::from_data(TensorData::new(ids, [24]), d);
    let y = burn_tt::take_blocks(cache::<B>(d, dtype, 1), &ids, D);
    assert_eq!((y.dims(), y.dtype()), ([1, KV, 96, D], dtype));
    y.into_data().convert::<f32>().to_vec().unwrap()
}

/// `[t, ids]` chosen blocks and `[t, 4 ids]` skipped positions.
fn choice<B: Backend>(
    d: &B::Device,
    t: usize,
    shift: usize,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Bool>) {
    let ids: Vec<i32> = (0..t * 16)
        .map(|i| (((i / 16 + shift) * 5 + i % 16 * 3) % 64) as i32)
        .collect();
    let skip: Vec<bool> = (0..t * 64).map(|i| i % 64 > 40 + i / 64 % 20).collect();
    (
        Tensor::from_data(TensorData::new(ids, [t, 16]), d),
        Tensor::from_data(TensorData::new(skip, [t, 64]), d),
    )
}

fn attended<B: Backend>(d: &B::Device, dtype: DType, shift: usize) -> Vec<f32> {
    let t = 64;
    let q = Tensor::<B, 4>::from_data(values([1, KV, PER * t, D], 5), (d, DType::F32));
    let kv = [cache::<B>(d, dtype, 1), cache::<B>(d, dtype, 2)];
    let (ids, skip) = choice::<B>(d, t, shift);
    let y = burn_tt::attention_chosen(q.mul_scalar(0.25), kv, &ids, &skip, 1.0 / 16.0);
    assert_eq!(y.dims(), [1, KV, PER * t, D]);
    y.into_data().to_vec().unwrap()
}

fn on_card(f: impl FnOnce(burn_tt::TtDevice) + Send + 'static) {
    tt_tests::burn_device::with_device(Default::default(), f);
}

#[test]
fn what_is_written_is_what_blocks_hold() {
    on_card(|d| {
        for dtype in [DType::F32, DType::BF16] {
            // ttsim refuses the BF16 pack a take ends in.
            if dtype == DType::BF16 && !cfg!(feature = "silicon") {
                continue;
            }
            let want = taken::<Flex>(&FlexDevice, dtype);
            assert!(taken::<burn_tt::TtBackend>(&d, dtype) == want, "{dtype:?}");
            assert!(taken::<burn_tt::Tt>(&d, dtype) == want, "{dtype:?}, fused");
        }
    });
}

#[test]
fn a_chunk_attends_its_rows_own_blocks_as_flex_composes_it() {
    on_card(|d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let dtype = match cfg!(feature = "silicon") {
                true => DType::BF16,
                false => DType::F32,
            };
            let shape = ChosenShape {
                kv: KV,
                per: PER,
                d: D,
                ids: 16,
            };
            assert!(burn_tt::attention_chosen_runs::<burn_tt::Tt>(
                &d, shape, dtype
            ));
            assert!(!burn_tt::attention_chosen_runs::<Flex>(
                &FlexDevice,
                shape,
                dtype
            ));
            // Values within 2: `2^-9 (1 + 2^-6)` of a weighted mean of at most 2.
            let bound = 2.0 * 2f32.powi(-9) * (1.0 + 2f32.powi(-6));
            let want = attended::<Flex>(&FlexDevice, dtype, 0);
            let far = |got: Vec<f32>| {
                let each = got.iter().zip(&want).map(|(a, b)| (a - b).abs());
                each.fold(0.0, f32::max)
            };
            let eager = far(attended::<burn_tt::TtBackend>(&d, dtype, 0));
            let fused = far(attended::<burn_tt::Tt>(&d, dtype, 0));
            println!("MEASURE worst {eager:.2e} eagerly, {fused:.2e} fused, of {bound:.2e}");
            assert!(eager <= bound && fused <= bound);
            let other = far(attended::<burn_tt::TtBackend>(&d, dtype, 1));
            assert!(other > 10.0 * bound, "the control: {other:.2e}");
        });
    });
}
