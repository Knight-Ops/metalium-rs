//! A prompt chunk's grouped experts (`tt_models::moe::grouped_experts`) with their unused pages'
//! reads skipped and their pages of several tile rows (`docs/plans/operand-reuse.md` R1, R2), from
//! the route table to the layer's result.
//!
//! The claims, on one card over the halves' layout (a zero block for unused pages to name):
//! - **Nothing reads a skipped page's rows.** With 1e30 run through the same layer first, so every
//!   L1 slot, `Dst` and freed result holds values far past the layer's, the layer is bit for bit the
//!   one that reads every page: the used picks' slots, the sentinel slot of the picks a half does
//!   not hold, the activation, the weights' product and the combine's gathers all stay off them.
//! - **Any page size is the same layer**, `G` of 1, 2, 4, 8 and the cost rule's: a pick's row is its
//!   `K` chain alone, and the combine adds picks in their order.
//! - **Traced**, a capture over the 1e30 tokens replayed over others is the eager layer.
//!
//! Negative control: the skip started at expert 1 (every later expert's pages wrongly skipped)
//! reads the poison and differs. `step352` holds the two-card layer to the same bits.

use burn::tensor::activation::silu;
use burn::tensor::{Int, Tensor, TensorData};
use tt_kernels::session::TileChoice;
use tt_models::moe::{
    probe_page_tiles, probe_skip_from, routed_experts, set_grouped_rows, DenseExperts,
    ExpertLayout, Routing,
};
use tt_tests::grouped::{values, POISON};

const EXPERTS: usize = 8;
const K: usize = 4;
const FF: usize = 64;
const HIDDEN: usize = 96;
const TOKENS: usize = 70;
const LAYOUT: ExpertLayout = ExpertLayout {
    experts: EXPERTS,
    ff: FF,
    halves: true,
};

/// Distinct experts a token, ascending, uneven: expert 0 in every row (70 picks, several pages of
/// one tile row), expert 7 in none.
fn routing<B: burn::tensor::backend::Backend>(d: &B::Device) -> Routing<B> {
    let ids: Vec<i32> = (0..TOKENS as i32)
        .flat_map(|t| {
            let mut row = vec![0, 1 + t % 2, 3 + t % 3, 6];
            row.sort();
            row
        })
        .collect();
    Routing {
        ids: Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [TOKENS, K]), d),
        weights: Tensor::<B, 2>::from_data(TensorData::new(values(34, TOKENS * K), [TOKENS, K]), d),
        experts: EXPERTS,
    }
}

/// `[E0..4, Z, E4..8, Z]`, `gate` and `up` by columns, `down` by rows.
fn experts<B: burn::tensor::backend::Backend>(d: &B::Device) -> DenseExperts<B> {
    let blocks = EXPERTS + 2;
    let zero = |b: usize| b == EXPERTS / 2 || b == EXPERTS + 1;
    let of = |seed: u64, rows: usize, cols: usize, by_col: bool| {
        let mut v = values(seed, rows * cols);
        for (i, x) in v.iter_mut().enumerate() {
            if zero(if by_col { i % cols } else { i / cols } / FF) {
                *x = 0.0;
            }
        }
        Tensor::<B, 2>::from_data(TensorData::new(v, [rows, cols]), d)
    };
    DenseExperts::new(
        of(31, HIDDEN, blocks * FF, true),
        of(32, HIDDEN, blocks * FF, true),
        of(33, blocks * FF, HIDDEN, false),
    )
}

fn layer<B: burn::tensor::backend::Backend>(
    e: &DenseExperts<B>,
    x: Tensor<B, 2>,
    r: &Routing<B>,
) -> Tensor<B, 2> {
    routed_experts(LAYOUT, e, x, r, &|g, u| silu(g) * u).expect("the card takes the layer")
}

fn tokens<B: burn::tensor::backend::Backend>(v: Vec<f32>, d: &B::Device) -> Tensor<B, 2> {
    Tensor::from_data(TensorData::new(v, [TOKENS, HIDDEN]), d)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn device(f: impl FnOnce(burn_tt::TtDevice)) {
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, f);
}

#[test]
fn nothing_reads_a_skipped_page_whatever_the_page_size() {
    device(|d| {
        type B = burn_tt::TtBackend;
        let (e, r) = (experts::<B>(&d), routing::<B>(&d));
        set_grouped_rows(1);
        let run = |x: Vec<f32>| {
            let y = layer::<B>(&e, tokens::<B>(x, &d), &r);
            y.into_data().to_vec::<f32>().unwrap()
        };
        let poison = || {
            let stale = run(vec![POISON; TOKENS * HIDDEN]);
            assert!(
                stale.iter().any(|v| v.is_nan() || v.abs() >= 1e20),
                "the poison reached the slots"
            );
        };
        let x = values(35, TOKENS * HIDDEN);
        // Slice 9's form: pages of one tile row, every one read.
        probe_page_tiles(Some(1));
        probe_skip_from(Some(usize::MAX));
        let want = bits(&run(x.clone()));
        assert!(want.iter().any(|&b| b << 1 != 0));
        probe_skip_from(None);
        for size in [Some(1), Some(2), Some(4), Some(8), None] {
            probe_page_tiles(size);
            poison();
            assert_eq!(bits(&run(x.clone())), want, "pages of {size:?} tile rows");
        }
        probe_page_tiles(Some(1));
        poison();
        probe_skip_from(Some(1));
        assert_ne!(bits(&run(x)), want, "used pages skipped are caught");
        probe_skip_from(None);
        probe_page_tiles(None);
        set_grouped_rows(usize::MAX);
    });
}

#[test]
fn a_replay_after_poisoned_tokens_is_the_eager_layer() {
    device(|d| {
        type B = burn_tt::Tt;
        let x = values(36, TOKENS * HIDDEN);
        set_grouped_rows(1);
        for size in [1, 2] {
            probe_page_tiles(Some(size));
            probe_skip_from(Some(usize::MAX));
            let want = {
                type P = burn_tt::TtBackend;
                let y = layer::<P>(&experts::<P>(&d), tokens::<P>(x.clone(), &d), &routing(&d));
                bits(&y.into_data().to_vec::<f32>().unwrap())
            };
            probe_skip_from(None);
            let (e, r) = (experts::<B>(&d), routing::<B>(&d));
            let poison = tokens::<B>(vec![POISON; TOKENS * HIDDEN], &d);
            let input = burn_tt::resolve_float_tensor(&poison.clone().into_primitive().tensor());
            let (trace, _) = burn_tt::TracedInference::capture(&[&input], || {
                let y = layer::<B>(&e, poison.clone(), &r);
                vec![burn_tt::resolve_float_tensor(&y.into_primitive().tensor())]
            })
            .unwrap();
            let got = trace
                .run(vec![burn_tt::InputPayload::F32(x.clone())])
                .unwrap();
            assert_eq!(
                bits(got[0].as_f32().unwrap()),
                want,
                "pages of {size} tile rows"
            );
        }
        probe_page_tiles(None);
        set_grouped_rows(usize::MAX);
    });
}
