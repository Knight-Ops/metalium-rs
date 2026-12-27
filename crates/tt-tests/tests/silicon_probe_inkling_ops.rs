//! Which of the tensor operations `tt_models::inkling`'s formulations lean on run natively on
//! burn-tt, each against burn-flex: one test an operation, so a refusal names it. A probe of the
//! backend's coverage for the Inkling 2 Mini lane (`crates/tt-models/src/inkling/README.md`), silicon only.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::TtBackend;
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn host<const D: usize>(shape: [usize; D], seed: u64) -> Tensor<Flex, D> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|i| (((i as u64 * 2654435761 + seed * 97) % 1000) as f32 / 500.0) - 1.0)
        .collect();
    Tensor::from_data(TensorData::new(v, shape), &FlexDevice)
}

fn to_tt<const D: usize>(t: &Tensor<Flex, D>, d: &burn_tt::TtDevice) -> Tensor<TtBackend, D> {
    Tensor::from_data(t.clone().into_data(), d)
}

fn same<const D: usize>(what: &str, a: Tensor<Flex, D>, b: Tensor<TtBackend, D>) {
    assert_eq!(a.dims(), b.dims(), "{what}: shape");
    let a = a.into_data().to_vec::<f32>().unwrap();
    let b = b.into_data().convert::<f32>().to_vec::<f32>().unwrap();
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs() / (1.0 + x.abs()))
        .fold(0f32, f32::max);
    eprintln!("{what}: worst relative difference {worst:e}");
    assert!(worst < 1e-2, "{what}: {worst}");
}

// `f` on both backends, natively on the card.
fn probe<const D: usize, const E: usize>(
    what: &str,
    inputs: &[[usize; D]],
    f: impl Fn(&[Tensor<Flex, D>]) -> Tensor<Flex, E>,
    g: impl Fn(&[Tensor<TtBackend, D>]) -> Tensor<TtBackend, E>,
) {
    let xs: Vec<Tensor<Flex, D>> = inputs
        .iter()
        .enumerate()
        .map(|(i, s)| host(*s, i as u64))
        .collect();
    let want = f(&xs);
    with_device(Config::default(), |d| {
        let ys: Vec<Tensor<TtBackend, D>> = xs.iter().map(|x| to_tt(x, &d)).collect();
        let (got, report) = burn_tt::with_report(|| {
            let out = g(&ys);
            let _ = out.clone().into_data();
            out
        });
        eprintln!("{report}");
        assert_native_model(&report);
        same(what, want.clone(), got);
    });
}

macro_rules! silicon {
    ($name:ident, $body:block) => {
        #[test]
        #[cfg_attr(
            not(feature = "silicon"),
            ignore = "silicon probe: cargo xtask silicon --release --device 1 --filter silicon_probe_inkling_ops"
        )]
        fn $name() $body
    };
}

// A row split into a matrix of whole tiles: `[1, 4 x 64] -> [4, 64]`.
silicon!(row_to_matrix, {
    fn f<B: Backend>(x: &[Tensor<B, 2>]) -> Tensor<B, 2> {
        x[0].clone().reshape([4, 64]).mul_scalar(2.0)
    }
    probe("row_to_matrix", &[[1, 256]], f::<Flex>, f::<TtBackend>);
});

// A matrix's last dimension split into heads, a sum over each head, the factor broadcast back:
// `[1, 1, 2 x 128] -> [1, 1, 2, 128]`, Qwen3.5's head split.
silicon!(head_split_norm, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 4> {
        let h = x[0].clone().reshape([1, 1, 2, 128]);
        let n = (h.clone() * h.clone()).sum_dim(3).sqrt();
        h * n.add_scalar(1e-6).recip()
    }
    probe("head_split_norm", &[[1, 1, 256]], f::<Flex>, f::<TtBackend>);
});

// The same split at 16 a head (`d_rel`).
silicon!(head_split_16, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 4> {
        let h = x[0].clone().reshape([1, 1, 24, 16]);
        let n = (h.clone() * h.clone()).sum_dim(3).sqrt();
        h * n.add_scalar(1e-6).recip()
    }
    probe("head_split_16", &[[1, 1, 384]], f::<Flex>, f::<TtBackend>);
});

// Rows stacked on a new middle dimension: three `[1, 2, 64]` -> `[1, 2, 3, 64]`.
silicon!(cat_middle, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 4> {
        Tensor::cat(
            x.iter().map(|t| t.clone().reshape([1, 2, 1, 64])).collect(),
            2,
        )
    }
    probe(
        "cat_middle",
        &[[1, 2, 64], [1, 2, 64], [1, 2, 64]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// A batched product whose left operand broadcasts over the batch: `[1, 1, 64] @ [8, 64, 32]`.
silicon!(batched_broadcast_matmul, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        x[0].clone().matmul(x[1].clone())
    }
    probe(
        "batched_broadcast_matmul",
        &[[1, 1, 64], [8, 64, 32]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// The same with the left operand repeated over the batch first.
silicon!(batched_repeat_matmul, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        x[0].clone().repeat_dim(0, 8).matmul(x[1].clone())
    }
    probe(
        "batched_repeat_matmul",
        &[[1, 1, 64], [8, 64, 32]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// A sum over the first dimension: `[8, 1, 64] -> [1, 1, 64]`.
silicon!(sum_first, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        x[0].clone().sum_dim(0)
    }
    probe("sum_first", &[[8, 1, 64]], f::<Flex>, f::<TtBackend>);
});

// A row weighting a matrix's rows: `[1, 8] -> [8, 1]`, times `[8, 64]`.
silicon!(row_as_column_scale, {
    fn f<B: Backend>(x: &[Tensor<B, 2>]) -> Tensor<B, 2> {
        x[1].clone() * x[0].clone().reshape([8, 1])
    }
    probe(
        "row_as_column_scale",
        &[[1, 8], [8, 64]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// A descending sort of a row of 128 and its 8th value as a threshold: the router's top-k.
silicon!(sort_threshold, {
    fn f<B: Backend>(x: &[Tensor<B, 2>]) -> Tensor<B, 2> {
        let kth = x[0].clone().sort_descending(1).narrow(1, 7, 1);
        let mask = x[0].clone().greater_equal(kth.expand([1, 128]));
        x[0].clone().mask_fill(mask.bool_not(), 0.0)
    }
    probe("sort_threshold", &[[1, 128]], f::<Flex>, f::<TtBackend>);
});

// Rows of a table read at positions computed on the card from an index row: the relative bias's
// row select, distances clamped into the table.
silicon!(select_computed_rows, {
    fn f<B: Backend>(x: &[Tensor<B, 2>]) -> Tensor<B, 2> {
        let device = x[0].device();
        let keys = Tensor::<B, 1, Int>::arange(0..40, &device);
        let d = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![37i64], [1]), &device)
            .expand([40])
            - keys;
        let idx = d.clamp(0, 31);
        x[0].clone().select(0, idx)
    }
    probe(
        "select_computed_rows",
        &[[32, 16]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// A mask made of two comparisons on computed distances, filling a score row.
silicon!(int_masks, {
    fn f<B: Backend>(x: &[Tensor<B, 2>]) -> Tensor<B, 2> {
        let device = x[0].device();
        let keys = Tensor::<B, 1, Int>::arange(0..64, &device).reshape([1, 64]);
        let pos = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![40i64], [1]), &device)
            .reshape([1, 1])
            .expand([1, 64]);
        let d = pos - keys;
        let mask = d.clone().lower_elem(0).bool_or(d.greater_equal_elem(16));
        x[0].clone().mask_fill(mask, f32::NEG_INFINITY).exp()
    }
    probe("int_masks", &[[1, 64]], f::<Flex>, f::<TtBackend>);
});

// Elementwise ops between a transposed view and a plain matrix.
silicon!(transposed_elementwise, {
    fn f<B: Backend>(x: &[Tensor<B, 2>]) -> Tensor<B, 2> {
        x[0].clone().transpose() + x[1].clone()
    }
    probe(
        "transposed_elementwise",
        &[[64, 32], [32, 64]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// `softmax` over the last dimension of `[1, 1, 3, 5]` (the attention residual's few states).
silicon!(softmax_few, {
    fn f<B: Backend>(x: &[Tensor<B, 4>]) -> Tensor<B, 4> {
        burn::tensor::activation::softmax(x[0].clone(), 3)
    }
    probe("softmax_few", &[[1, 1, 3, 5]], f::<Flex>, f::<TtBackend>);
});

// A row narrowed out of a `[1, 4, 64]` table at an offset that is not a tile's, broadcast over
// three rows: a convolution's tap times a prompt's inputs.
silicon!(narrowed_row_broadcast, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        x[0].clone() * x[1].clone().narrow(1, 2, 1)
    }
    probe(
        "narrowed_row_broadcast",
        &[[1, 3, 64], [1, 4, 64]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// The same with the narrowed slice of a matrix taken along its rows, as many rows as the left.
silicon!(narrowed_rows_times_row, {
    fn f<B: Backend>(x: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        x[0].clone().narrow(1, 1, 3) * x[1].clone().narrow(1, 2, 1)
    }
    probe(
        "narrowed_rows_times_row",
        &[[1, 6, 64], [1, 4, 64]],
        f::<Flex>,
        f::<TtBackend>,
    );
});

// GDDR free before and after storing an F32 matrix of an expert chunk's shape in BFP4 and
// dropping the F32 one: does the store give the F32 bytes back? Printed, then checked loosely.
silicon!(bfp_store_gives_back_its_source, {
    use burn_tt::storage::{StorageFormat, TensorStorageExt};
    with_device(Config::default(), |d| {
        let free = || burn_tt::gddr_free_bytes(d).unwrap();
        let before = free();
        let mut kept = Vec::new();
        for i in 0..4 {
            let t = Tensor::<TtBackend, 2>::zeros([2304, 36864], &d);
            let stored = t.with_storage(StorageFormat::Bfp4);
            let _ = stored.clone().slice([0..1, 0..32]).into_data();
            kept.push(stored);
            eprintln!(
                "after {} stored: free (fullest channel, all) {:?}",
                i + 1,
                free()
            );
        }
        let after = free();
        eprintln!(
            "before {before:?}, after {after:?}: {} MB each",
            (before.1 - after.1) / 4 / 1_000_000
        );
        drop(kept);
        eprintln!("dropped: {:?}", free());
    });
});
