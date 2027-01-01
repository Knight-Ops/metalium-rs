//! The mask of an attention whose every query keeps its `k` best-scored blocks of positions
//! (`Session::unselected_positions`, `tt_kernels::choice_mask`): Qwen4's QSA indexer chooses 512 of a long context's
//! groups of four for every query row.
//!
//! The claims, over one tile row and several, the last part full, on one unit and on four:
//! - each row masks the blocks that `sfpu::choose::reference` leaves out, the sort-and-compare composition the model
//!   runs elsewhere, bit for bit: distinct scores, ties across the cut, all equal, both zeros at the threshold,
//!   infinities, subnormals and NaNs;
//! - each row sees its own number of positions: whole blocks and some of the next, more of them than are kept,
//!   exactly as many, fewer, none; and masks every position past them;
//! - rows of one tile, and of three (9,216 positions);
//! - through Burn (`burn_tt::unselected_positions`) it is the same, eagerly and fused.
//!
//! Negative controls: one block more kept, and one position fewer seen by every row, each give another mask.

use tt_kernels::choice_mask::Choice;
use tt_kernels::session::TileChoice;
use tt_kernels::sfpu::choose::MAX_TILES;
use tt_kernels::tensor::Elem;
use tt_tests::backend::with_session;

fn scores(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 22) as f32
        })
        .collect()
}

/// Rows of `n` scores with their limits, `k` kept.
fn rows(n: usize, k: usize) -> Vec<(&'static str, Vec<f32>, usize)> {
    let few = |seed| {
        scores(seed, n)
            .iter()
            .map(|x| x.floor())
            .collect::<Vec<_>>()
    };
    let zeros = (0..n)
        .map(|i| match i % 5 {
            1 => -0.0,
            2 if i < k => 2.0,
            _ => 0.0,
        })
        .collect();
    let mut extremes = scores(11, n);
    extremes[n / 2] = f32::INFINITY;
    extremes[n / 3] = f32::INFINITY;
    extremes[0] = f32::from_bits(1);
    extremes[n / 5] = f32::MIN_POSITIVE;
    extremes[n - 1] = f32::MAX;
    let mut nans = scores(13, n);
    for i in [2, n / 4, n - 2] {
        nans[i] = f32::NAN;
    }
    vec![
        ("distinct", scores(1, n), n),
        ("ties across the cut", few(5), n),
        ("ties, not all complete", few(7), n - 3),
        ("all equal", vec![1.5; n], n),
        ("both zeros at the threshold", zeros, n),
        ("infinities and subnormals", extremes, n),
        ("NaNs", nans, n - 1),
        ("one more than is kept", scores(17, n), k + 1),
        ("as many as are kept", scores(19, n), k),
        ("fewer than are kept", scores(23, n), k - 1),
        ("none complete", scores(29, n), 0),
        ("all zero", vec![0.0; n], n),
    ]
}

/// [`rows`]' cases over and over to `t` rows of `n` scores, how many positions each row sees, and the mask it makes.
fn many(t: usize, n: usize, choice: Choice) -> (Vec<f32>, Vec<u32>, Vec<bool>) {
    let cases = rows(n, choice.k);
    let (mut flat, mut seen, mut want) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..t {
        // Started one further along each time round, so no two tile rows hold the same rows.
        let (_, row, whole) = &cases[(r + r / cases.len()) % cases.len()];
        // Some of the positions of the block after the whole ones.
        let sees = (whole * choice.block + r % choice.block).min(n * choice.block);
        flat.extend_from_slice(row);
        seen.push(sees as u32);
        want.extend(choice.reference(row, sees));
    }
    (flat, seen, want)
}

fn check(tiles: TileChoice) {
    with_session(tiles, |s| {
        for (t, n, k, block) in [
            (1, 2176, 512, 4),
            (45, 1024, 100, 4),
            (34, 2304, 512, 4),
            (70, 96, 7, 2),
            (33, 64, 7, 4),
        ] {
            let choice = Choice { k, block };
            let (flat, seen, want) = many(t, n, choice);
            let want: Vec<u32> = want.into_iter().map(u32::from).collect();
            let wide = n * block;
            let x = s.upload(&flat, t, n).unwrap();
            let mut mask = |seen: &[u32], choice: Choice| {
                let visible = s.upload_bits(seen, t, 1, Elem::I32).unwrap();
                let out = s.unselected_positions(&x, &visible, choice).unwrap();
                assert_eq!((out.rows, out.cols, out.elem), (t, wide, Elem::Bool));
                let bits = s.download_bits(&out).unwrap();
                for b in [visible, out] {
                    s.free(b).unwrap();
                }
                bits
            };
            let got = mask(&seen, choice);
            let bad = (0..t * wide).find(|&i| got[i] != want[i]);
            let at = bad.map(|i| (i / wide, i % wide));
            assert_eq!(at, None, "[{t}, {n}], {k} kept of {block} each");
            let more = mask(&seen, Choice { k: k + 1, block });
            assert_ne!(more, want, "the control that keeps one more");
            let fewer: Vec<u32> = seen.iter().map(|&v| v.saturating_sub(1)).collect();
            assert_ne!(
                mask(&fewer, choice),
                want,
                "the control that sees one fewer"
            );
            s.free(x).unwrap();
        }
    });
}

#[test]
fn each_row_masks_all_but_its_best_blocks_on_one_unit() {
    check(TileChoice::First);
}

#[test]
fn each_row_masks_all_but_its_best_blocks_on_four_units() {
    check(TileChoice::Count(4));
}

/// Through Burn the mask is the same on `TtBackend` and in `Tt`'s fusion stream, its operands computed on the card, and
/// a use of it reads no undefined padding. Shapes it does not take are the caller's to compose.
#[test]
fn burn_s_op_is_the_same_mask_eagerly_and_fused() {
    use burn::tensor::{backend::Backend, Int, Tensor, TensorData};
    /// The mask, and how many positions each row masks, counted on the card.
    fn run<B: Backend>(d: &B::Device, (t, n, of): (usize, usize, Choice)) -> (Vec<bool>, Vec<i32>) {
        let (flat, seen, _) = many(t, n, of);
        let seen: Vec<i32> = seen.into_iter().map(|x| x as i32).collect();
        let x = Tensor::<B, 2>::from_data(TensorData::new(flat, [t, n]), d);
        let seen = Tensor::<B, 2, Int>::from_data(TensorData::new(seen, [t, 1]), d);
        let seen = seen.add_scalar(3).sub_scalar(3);
        let mask = burn_tt::unselected_positions(&x, &seen, of.k, of.block)
            .expect("a choice the card takes");
        let counts = mask.clone().int().sum_dim(1).into_data();
        (mask.into_data().to_vec().unwrap(), counts.to_vec().unwrap())
    }
    tt_tests::burn_device::with_device(Default::default(), |d| {
        for (t, n, k) in [(1, 2176, 512), (45, 1024, 100)] {
            let case = (t, n, Choice { k, block: 4 });
            let (_, _, mask) = many(t, n, case.2);
            let count = |r: &[bool]| r.iter().filter(|&&m| m).count() as i32;
            let counts = mask.chunks(n * 4).map(count).collect();
            let want = (mask, counts);
            assert!(
                run::<burn_tt::TtBackend>(&d, case) == want,
                "{case:?}, TtBackend"
            );
            assert!(run::<burn_tt::Tt>(&d, case) == want, "{case:?}, Tt");
        }
        let none = |n: usize, k: usize, block: usize| {
            let x = Tensor::<burn_tt::TtBackend, 2>::zeros([2, n], &d);
            let seen = Tensor::<burn_tt::TtBackend, 2, Int>::zeros([2, 1], &d);
            burn_tt::unselected_positions(&x, &seen, k, block).is_none()
        };
        assert!(none(40, 8, 4), "not whole tiles");
        assert!(none(MAX_TILES * 1024 + 32, 8, 4), "too wide");
        assert!(none(64, 0, 4) && none(64, 2048, 4), "keeps too few or many");
        assert!(none(64, 8, 3), "blocks it does not lay");
    });
}

/// The mask's time, us, for a prompt chunk's rows over the grid: a trace of 16 against one of 8, the difference over
/// 8, each the median of nine synced replays.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_mask_takes() {
    let (n, choice) = (2304, Choice { k: 512, block: 4 });
    for rows in [1, 32, 1024] {
        with_session(TileChoice::Count(120), |s| {
            let (flat, seen, want) = many(rows, n, choice);
            let x = s.upload(&flat, rows, n).unwrap();
            let visible = s.upload_bits(&seen, rows, 1, Elem::I32).unwrap();
            let mut time = |copies: usize| {
                s.begin_trace().unwrap();
                let outs: Vec<_> = (0..copies)
                    .map(|_| s.unselected_positions(&x, &visible, choice).unwrap())
                    .collect();
                let id = s.end_trace().unwrap();
                let mut us: Vec<f64> = (0..12)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        s.replay(id).unwrap();
                        s.sync().unwrap();
                        start.elapsed().as_secs_f64() * 1e6
                    })
                    .skip(3)
                    .collect();
                us.sort_by(f64::total_cmp);
                let last = s.download_bits(&outs[copies - 1]).unwrap();
                assert!(last.iter().zip(&want).all(|(&g, &w)| g == u32::from(w)));
                s.release_trace(id).unwrap();
                for t in outs {
                    s.free(t).unwrap();
                }
                us[us.len() / 2]
            };
            let (few, many) = (time(8), time(16));
            println!(
                "MEASURE [host] a mask of {n} blocks of 4, {rows} rows: {:.2} us (8 in {few:.1}, 16 in {many:.1})",
                (many - few) / 8.0
            );
            for t in [x, visible] {
                s.free(t).unwrap();
            }
        });
    }
}
