//! QSA's skip mask expanded from groups to positions without the padded copy
//! (`tt_models::qwen4::qsa::expand_groups`): `[t, groups]` flags, each group's flag on its `c`
//! positions, `false` past the last complete group. From 32 rows the flags' `[groups, t]` rows are
//! selected by `j / c` (one row select) and transposed back, where `[t, groups, c]` put `c` in a
//! tile's columns, padded from 4 to 32: an eight-times copy and six ops that moved it, 5.8 ms a
//! full-attention layer a 128-row chunk on the card (profile `1797728200`).
//!
//! The claims, on the card's backend (ttsim here):
//! - **The same flags** as the padded expand on the card, flag for flag, at 1 row (the padded
//!   path), 32 (the first row-select size), 40 and 100 (ragged), 64 and 128 rows, group counts that
//!   are and are not multiples of 32, and lengths with and without positions past the last
//!   complete group.
//! - **As burn-flex gives them** (the padded expand on the host).
//! - **The comparison sees a misplaced flag** (negative control): the same row select with each
//!   position's group one over (`(j + 1) / c`, the last clamped) differs from the oracle in every
//!   case.
//!
//! Watched failing (2026-12-20): with `expand_groups`' row index `(j + 1) / c` (clamped), the first
//! row-select case (32 rows) fails against the padded expand.

use burn::tensor::{Bool, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_models::qwen4::qsa::expand_groups;
use tt_tests::burn_device::{with_device, Config};

/// `n` pseudo-random flags.
fn flags(seed: u64, n: usize) -> Vec<bool> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 41) & 1 == 1
        })
        .collect()
}

fn tt(v: &[bool], shape: [usize; 2], d: &TtDevice) -> Tensor<TtBackend, 2, Bool> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d)
}

fn flex(v: &[bool], shape: [usize; 2]) -> Tensor<Flex, 2, Bool> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), &FlexDevice)
}

fn bools<B: burn::tensor::backend::Backend>(t: Tensor<B, 2, Bool>) -> Vec<bool> {
    t.into_data().to_vec::<bool>().unwrap()
}

/// `false` on `rest` positions past `e`'s columns.
fn tail<B: burn::tensor::backend::Backend>(
    e: Tensor<B, 2, Bool>,
    rest: usize,
) -> Tensor<B, 2, Bool> {
    let [t, _] = e.dims();
    let device = e.device();
    match rest {
        0 => e,
        r => Tensor::cat(
            vec![e, Tensor::<B, 2, Bool>::full([t, r], false, &device)],
            1,
        ),
    }
}

/// The padded expand, as `QsaIndexer::unselected` built it before.
fn padded<B: burn::tensor::backend::Backend>(
    skipped: Tensor<B, 2, Bool>,
    c: usize,
    len: usize,
) -> Tensor<B, 2, Bool> {
    let [t, groups] = skipped.dims();
    let e = skipped
        .reshape([t, groups, 1])
        .expand([t, groups, c])
        .reshape([t, groups * c]);
    tail(e, len - groups * c)
}

/// Negative control: `expand_groups`' row select with each position's group one over,
/// `(j + 1) / c`, the last clamped to the last group.
fn shifted(
    skipped: Tensor<TtBackend, 2, Bool>,
    c: usize,
    len: usize,
) -> Tensor<TtBackend, 2, Bool> {
    let [_, groups] = skipped.dims();
    let device = skipped.device();
    let by_position = Tensor::<TtBackend, 1, Int>::arange(1..(groups * c) as i64 + 1, &device)
        .div_scalar(c as i64)
        .clamp_max(groups as i64 - 1);
    let e = skipped
        .float()
        .swap_dims(0, 1)
        .select(0, by_position)
        .swap_dims(0, 1)
        .not_equal_elem(0.0);
    tail(e, len - groups * c)
}

#[test]
fn the_row_select_expand_is_the_padded_expand_on_the_card() {
    with_device(Config::default(), |d| {
        for (i, (t, groups, c, rest)) in [
            (1, 37, 4, 0),
            (32, 33, 4, 2),
            (40, 37, 4, 3),
            (64, 64, 4, 0),
            (100, 45, 4, 5),
            (128, 70, 4, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let len = groups * c + rest;
            let f = flags(7 + i as u64, t * groups);
            let what = format!("t {t}, groups {groups}, c {c}, rest {rest}");
            let got = bools(expand_groups(tt(&f, [t, groups], &d), c, len));
            let want = bools(padded(tt(&f, [t, groups], &d), c, len));
            assert_eq!(got.len(), t * len, "{what}: shape");
            assert_eq!(got, want, "{what}: against the padded expand");
            assert_eq!(
                got,
                bools(padded(flex(&f, [t, groups]), c, len)),
                "{what}: against burn-flex"
            );
            assert_ne!(
                bools(shifted(tt(&f, [t, groups], &d), c, len)),
                want,
                "{what}: the negative control (a group one over) is not caught"
            );
        }
    });
}
