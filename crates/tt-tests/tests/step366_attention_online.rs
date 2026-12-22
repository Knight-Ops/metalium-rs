//! A flash-style attention's whole rows as one op (`burn_tt::attention_online`,
//! `tt_kernels::attention::Softmax::Online`, `docs/plans/qwen4-flash-attention.md`): each chain of
//! `g` query heads of one key/value head, one tile row of positions each, runs its blocks in order on
//! one unit, each block's keys, values and mask read once for all `g` heads, the running maximum,
//! sum and output kept in L1: after each block `M' = max_pair(M, m_b)`, `a = exp(M - M')`,
//! `c = exp(m_b - M')`, `O' = O a + o_b c`, `L' = L a + l_b c`, from `M = -f32::MAX`, `O = L = 0`;
//! the last block writes `O / L`.
//!
//! **Under the performance contract (ADR 0008), within a derived bound.** Each block's steps are
//! `burn_tt::attention_partials`' over a zero bias (the same products, maximum, exponentials and
//! sum), so the op is held to the exact combine (`f64`) of the card's own partials: each block's
//! weight `w_j = exp(m_j - top)` off by under `w_j ((1 + u)^r e^(D_j u) (1 + EXP_BOUND)^k - 1)`
//! (`tt_models::attention_sinks`' derivation: `k = nb` exponentials and `r = 2 nb` roundings along
//! a chain of `nb` blocks, `D_j = top - m_j`), the quotient `3u`, and `2^-126` a flushed rounding.
//!
//! Cases: four and two query heads a key/value head (chains of 4 and 2), two key/value heads, a
//! chunk's causal rows at a position (a row a position of the mask) and one mask row for every row,
//! a block every key of which is masked for every row, two tile rows of positions.
//!
//! A refused shape is named (`attention_fallbacks_named`), never composed silently.
//!
//! **Negative controls:** the mask's rows shifted by one (each row then sees one key more or
//! fewer) fails the bound, as does the exact combine with one block left out: the op reads every
//! block and each row its own mask row.

use burn::tensor::{Bool, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_kernels::sfpu::ops::EXP_BOUND;
use tt_tests::burn_device::{assert_native_model, with_device, Config};

const U: f64 = 1.0 / 16_777_216.0;
/// A rounding's loss where its result flushes to zero (a subnormal), absolute.
const FLUSH: f64 = 1.1754943508222875e-38;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 97 {
                5 => -0.0,
                11 => 0.0,
                23 => f32::from_bits(0x0000_1234),
                _ => ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn host(t: Tensor<TtBackend, 4>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

/// A weight `exp(-gap)`'s largest error after `k` exponentials and `r` roundings along its chain
/// (whose arguments sum to `-gap`), absolute.
fn weight_error(gap: f64, k: usize, r: usize) -> f64 {
    let w = (-gap).exp();
    let hi = (-gap * (1.0 - U) + k as f64 * EXP_BOUND.ln_1p() + r as f64 * U.ln_1p()).exp();
    hi - w
}

struct Case {
    what: String,
    kv: usize,
    groups: usize,
    t: usize,
    dim: usize,
    lb: usize,
    len: usize,
    q: Tensor<TtBackend, 4>,
    k: Tensor<TtBackend, 4>,
    v: Tensor<TtBackend, 4>,
    /// The mask the op reads, and the same rows shifted by one (the negative control).
    mask: Tensor<TtBackend, 4, Bool>,
    shifted: Tensor<TtBackend, 4, Bool>,
}

impl Case {
    fn nb(&self) -> usize {
        self.len / self.lb
    }
    fn scale(&self) -> f64 {
        (self.dim as f64).powf(-0.5)
    }
}

/// `kv` key/value heads of `groups` query heads, `t` rows each at position `at` (row `r` sees
/// positions `0..=at + r`), `len` cached positions in blocks of `lb`; the mask a row a position, or
/// (`one_row`) the last row's for every row.
#[allow(clippy::too_many_arguments)]
fn case(
    d: &burn_tt::TtDevice,
    kv: usize,
    groups: usize,
    t: usize,
    len: usize,
    lb: usize,
    at: usize,
    one_row: bool,
    seed: u64,
) -> Case {
    case_dim(d, kv, groups, t, len, lb, at, one_row, seed, 32)
}

/// [`case`] with heads of `dim`.
#[allow(clippy::too_many_arguments)]
fn case_dim(
    d: &burn_tt::TtDevice,
    kv: usize,
    groups: usize,
    t: usize,
    len: usize,
    lb: usize,
    at: usize,
    one_row: bool,
    seed: u64,
    dim: usize,
) -> Case {
    let m = groups * t;
    // Resident before the op (as `step332`'s): an op reads what the device holds.
    let f = |x: Vec<f32>, s: [usize; 4]| {
        let x = Tensor::<TtBackend, 4>::from_data(TensorData::new(x, s), d);
        let _ = (x.clone() * 1.0).sum().into_data();
        x
    };
    let rows = if one_row { 1 } else { t };
    let mask_of = |shift: usize| {
        let data: Vec<bool> = (0..rows * len)
            .map(|i| {
                let (r, p) = (i / len, i % len);
                let r = if one_row { t - 1 } else { r };
                p > at + r + shift
            })
            .collect();
        Tensor::<TtBackend, 4, Bool>::from_data(TensorData::new(data, [1, 1, rows, len]), d)
    };
    Case {
        what: format!(
            "{kv} key/value heads of {groups} of {dim}, {t} rows at {at}, {len} positions in blocks of {lb}{}",
            if one_row { ", one mask row" } else { "" }
        ),
        kv,
        groups,
        t,
        dim,
        lb,
        len,
        q: f(values(seed, kv * m * dim), [1, kv, m, dim]),
        k: f(values(seed + 1, kv * len * dim), [1, kv, len, dim]),
        v: f(values(seed + 2, kv * len * dim), [1, kv, len, dim]),
        mask: mask_of(0),
        shifted: mask_of(1),
    }
}

/// The op's result, `[kv m, dim]` row-major, and the jobs charged to `attention/online`.
fn online(c: &Case, mask: &Tensor<TtBackend, 4, Bool>) -> (Vec<f32>, u64) {
    let call = || {
        burn_tt::attention_online(&c.q, &c.k, &c.v, mask, c.scale(), c.lb, c.t)
            .expect("attention as one op")
    };
    let _ = host(call());
    let (out, report) = burn_tt::with_report(call);
    assert_native_model(&report);
    (
        host(out),
        report.op("attention/online").map_or(0, |s| s.jobs),
    )
}

/// The card's own blocks' partials over a zero bias: `[o, m, l]`, each `[kv groups, nb, t, _]`.
fn partials(c: &Case, d: &burn_tt::TtDevice) -> [Vec<f32>; 3] {
    let m = c.groups * c.t;
    let bias = Tensor::<TtBackend, 4>::zeros([1, c.kv, m, c.len], d);
    let parts =
        burn_tt::attention_partials(&c.q, &c.k, &c.v, &c.mask, &bias, None, c.scale(), c.lb, c.t)
            .expect("the partials as one op");
    parts.map(host)
}

/// The exact combine (`f64`) of the partials with block `skip` left out (`None`: every block), each
/// element's bound for a chain of every block, `[kv groups t, dim]`.
fn exact(c: &Case, [o, mm, ll]: &[Vec<f32>; 3], skip: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let (n, nb, t, dv) = (c.kv * c.groups, c.nb(), c.t, c.dim);
    let (k, r) = (nb, 2 * nb);
    let mut want = vec![0f64; n * t * dv];
    let mut bound = vec![0f64; n * t * dv];
    let blocks: Vec<usize> = (0..nb).filter(|&j| Some(j) != skip).collect();
    for i in 0..n {
        for row in 0..t {
            let at = |j: usize| (i * nb + j) * t + row;
            let top = blocks
                .iter()
                .map(|&j| mm[at(j)] as f64)
                .fold(-f64::from(f32::MAX), f64::max);
            let gap = |j: usize| top - mm[at(j)] as f64;
            let den: f64 = blocks
                .iter()
                .map(|&j| (-gap(j)).exp() * ll[at(j)] as f64)
                .sum();
            let e_den: f64 = blocks
                .iter()
                .map(|&j| weight_error(gap(j), k, r) * ll[at(j)] as f64)
                .sum();
            for col in 0..dv {
                let ov = |j: usize| o[at(j) * dv + col] as f64;
                let num: f64 = blocks.iter().map(|&j| (-gap(j)).exp() * ov(j)).sum();
                let e_num: f64 = blocks
                    .iter()
                    .map(|&j| weight_error(gap(j), k, r) * ov(j).abs())
                    .sum();
                let out = num / den;
                let x = (i * t + row) * dv + col;
                want[x] = out;
                bound[x] = (e_num + out.abs() * e_den) / (den - e_den) * (1.0 + 3.0 * U)
                    + 3.0 * U * out.abs()
                    + (4 * nb + 2 * r + 8) as f64 * FLUSH * (1.0 + out.abs()) / den.min(1.0);
            }
        }
    }
    (want, bound)
}

/// The elements of `got` outside their bound around `want`, and the worst ratio of error to bound.
fn outside(got: &[f32], want: &[f64], bound: &[f64]) -> (usize, f64) {
    let mut worst = 0f64;
    let mut n = 0;
    for ((&g, &w), &b) in got.iter().zip(want).zip(bound) {
        let e = (g as f64 - w).abs();
        worst = worst.max(e / b.max(f64::MIN_POSITIVE));
        if e.is_nan() || e > b {
            n += 1;
        }
    }
    (n, worst)
}

fn check(c: &Case, d: &burn_tt::TtDevice) {
    let parts = partials(c, d);
    let (got, jobs) = online(c, &c.mask);
    assert!(jobs > 0, "{}: the op did not run as one op", c.what);
    let named = burn_tt::attention_fallbacks_named();
    assert!(named.is_empty(), "{}: refused as one op: {named:?}", c.what);
    let (want, bound) = exact(c, &parts, None);
    // The bound must be able to fail: a ten-thousandth of the output's scale.
    let scale = want.iter().fold(0f64, |a, x| a.max(x.abs()));
    let loose = bound.iter().fold(0f64, |a, &x| a.max(x));
    assert!(
        loose <= 1e-4 * scale,
        "{}: a bound too loose to mean anything: {loose:e} of {scale:e}",
        c.what
    );
    let (n, worst) = outside(&got, &want, &bound);
    assert_eq!(
        n, 0,
        "{}: {n} elements outside the bound (worst {worst:.3} of it)",
        c.what
    );
    eprintln!("{}: worst error {worst:.3} of the bound", c.what);
    // Negative controls: another mask, and a block left out, each fall outside.
    let (moved, _) = online(c, &c.shifted);
    let (n, _) = outside(&moved, &want, &bound);
    assert!(n > 0, "{}: the shifted mask gave the same rows", c.what);
    let (fewer, _) = exact(c, &parts, Some(0));
    let (n, _) = outside(&got, &fewer, &bound);
    assert!(n > 0, "{}: block 0 left out changed nothing", c.what);
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(4)),
        ..Config::default()
    }
}

#[test]
fn a_chunks_rows_are_their_blocks_combined_within_the_bound() {
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            // Chains of four heads, two tile rows at position 120 of 256 in blocks of 64: the last
            // block (192..256) masked for every row.
            check(&case(&d, 2, 4, 64, 256, 64, 120, false, 3), &d);
            // Chains of two, one mask row for every row.
            check(&case(&d, 2, 2, 32, 256, 64, 150, true, 7), &d);
            // A shape the op does not take (rows not whole tiles) is refused by name, never
            // composed silently.
            let c = case(&d, 2, 2, 32, 256, 64, 150, true, 7);
            let q = c.q.clone().narrow(2, 0, 40);
            let refused = burn_tt::attention_online(&q, &c.k, &c.v, &c.mask, c.scale(), c.lb, 20);
            assert!(refused.is_none(), "rows not whole tiles taken as one op");
            let named = burn_tt::attention_fallbacks_named();
            assert!(
                named.iter().any(|w| w.starts_with("online attention")),
                "the refusal was not named: {named:?}"
            );
        })
    })
}

/// The balance (`Session::attention_online`): six chains on four units,
/// the two past the units' whole round each cut into two pieces of its blocks, dealt one a unit after
/// the whole chains, and a second op merging each chain's pieces with the op's own combine steps.
/// Held to the same derived bound as a whole chain: a block's weight goes through no more
/// exponentials and roundings (its piece's combines and the merge's, at most the chain's `nb`).
///
/// **Negative control:** a merge that leaves its last piece out falls outside the bound.
#[test]
fn chains_split_over_the_units_are_combined_within_the_bound() {
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            use tt_kernels::attention::{online_merges, probe_online_merge_drop_last};
            // Chains of four heads, three tile rows each of two key/value heads: six chains on
            // four units, four blocks of 64 each.
            let c = case(&d, 2, 4, 96, 256, 64, 120, false, 11);
            let before = online_merges();
            check(&c, &d);
            assert!(online_merges() > before, "{}: no chain was split", c.what);
            probe_online_merge_drop_last(true);
            let parts = partials(&c, &d);
            let (want, bound) = exact(&c, &parts, None);
            let (dropped, _) = online(&c, &c.mask);
            probe_online_merge_drop_last(false);
            let (n, _) = outside(&dropped, &want, &bound);
            assert!(
                n > 0,
                "{}: a merge without its last piece gave the same rows",
                c.what
            );
        })
    })
}

/// The online steps' SFPU trim (`tt_kernels::attention::OnlineTrim`, always taken): the scale
/// folded into the queries where it is a power of two (heads of 64: `1/8`), the combine's column
/// steps in column 0 alone, the exponentials over non-positive arguments with their lower range
/// check alone, `a` and `c` made whole tiles once a head (the `O` rescale and `L`'s update hold
/// each head's tile). Each case within the op's bound of the exact combine ([`check`]), heads of
/// 64 among them (the folded scale) and the split chains. (Bit for bit the untrimmed steps: held
/// against them in all five cases, and by identical tokens in every arm of the card A/B, before the
/// untrimmed steps and their knob were deleted; `docs/learnings/performance-log.md`.)
///
/// **Negative controls** (`probe_attn_trim_wrong`): the `O` rescale, whose every column is read,
/// computed in column 0 alone, and by the first head's `c` for every head, change the bits.
#[test]
fn the_trimmed_steps_hold_the_bound_and_their_negative_controls_do_not() {
    use tt_kernels::attention::probe_attn_trim_wrong;
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let cases = [
                case(&d, 2, 4, 64, 256, 64, 120, false, 3),
                case(&d, 2, 2, 32, 256, 64, 150, true, 7),
                case(&d, 2, 4, 96, 256, 64, 120, false, 11),
                case_dim(&d, 2, 4, 64, 256, 64, 120, false, 13, 64),
                case_dim(&d, 2, 2, 96, 256, 64, 150, true, 17, 64),
            ];
            let bits = |c: &Case, mode| {
                probe_attn_trim_wrong(mode);
                let (out, jobs) = online(c, &c.mask);
                probe_attn_trim_wrong(0);
                assert!(jobs > 0, "{}: not one op", c.what);
                out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            for c in &cases {
                check(c, &d);
                let right = bits(c, 0);
                for (mode, what) in [
                    (1, "the O rescale in column 0 alone"),
                    (2, "the O rescale by the first head's c for every head"),
                ] {
                    let wrong = bits(c, mode);
                    let changed = wrong.iter().zip(&right).filter(|(a, b)| a != b).count();
                    println!(
                        "MEASURE {}: {what} changed {changed} of {}",
                        c.what,
                        wrong.len()
                    );
                    assert!(changed > 0, "{}: {what} left the bits", c.what);
                }
            }
        })
    })
}

/// Dead blocks skipped (`burn_tt::attention_online_dead`, `tt_isa::dm::op::SKIP_IF`): two tile rows
/// at positions 120..184 of 256 keys in blocks of 64, so block 3 (keys 192..256) is past every row
/// and each chain's tile row counts one dead block (`burn_tt::online_dead_counts` from the rows'
/// positions); its blocks in descending order, its state started in both parities. Within the op's
/// bound of the exact combine, with NaN values in block 3 too, and with no block dead. Every
/// block job but a chain's last is gated. Negative controls: a count one too high skips a live
/// block and leaves the bound (the gates do skip); a key masked at row 31, column 0 of a live block (not causal) leaves that block
/// live (the gate reads positions, never the mask).
#[test]
fn dead_blocks_past_every_rows_position_are_skipped_within_the_bound() {
    use burn::tensor::Int;
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let at = 120;
            let c = case(&d, 2, 4, 64, 256, 64, at, false, 3);
            let positions = Tensor::<TtBackend, 2, Int>::from_data(
                TensorData::new(
                    (0..c.t).map(|r| (at + r) as i32).collect::<Vec<_>>(),
                    [c.t, 1],
                ),
                &d,
            );
            let dead = burn_tt::online_dead_counts(positions, c.len, c.lb);
            let counts = dead.clone().into_data().to_vec::<i32>().unwrap();
            let want_counts: Vec<i32> = (0..c.t)
                .map(|r| (c.nb() as i32 - 1 - ((at + r) / c.lb) as i32).max(0))
                .collect();
            assert_eq!(counts, want_counts, "the dead counts");
            assert_eq!(
                [counts[31], counts[63]],
                [1, 1],
                "each tile row's last row counts block 3"
            );
            let run = |v: &Tensor<TtBackend, 4>,
                       mask: &Tensor<TtBackend, 4, Bool>,
                       dead: Option<&Tensor<TtBackend, 2, Int>>| {
                let y = match dead {
                    Some(dead) => burn_tt::attention_online_dead(
                        &c.q,
                        &c.k,
                        v,
                        mask,
                        dead,
                        c.scale(),
                        c.lb,
                        c.t,
                    ),
                    None => burn_tt::attention_online(&c.q, &c.k, v, mask, c.scale(), c.lb, c.t),
                };
                host(y.expect("attention as one op"))
            };
            let (want, bound) = exact(&c, &partials(&c, &d), None);
            let got = run(&c.v, &c.mask, Some(&dead));
            let (n, worst) = outside(&got, &want, &bound);
            assert_eq!(n, 0, "skipping: {n} outside the bound (worst {worst:.3})");
            // NaN values in the dead block: skipped, they are never read.
            let nan = Tensor::<TtBackend, 4>::full([1, c.kv, 64, c.dim], f32::NAN, &d);
            let v_nan =
                c.v.clone()
                    .slice_assign([0..1, 0..c.kv, 192..256, 0..c.dim], nan);
            let got = run(&v_nan, &c.mask, Some(&dead));
            let (n, _) = outside(&got, &want, &bound);
            assert_eq!(n, 0, "NaN values in a skipped block reached the result");
            // Nothing dead (counts of 0, the same descending order): within the bound too.
            let none = dead.clone().mul_scalar(0);
            let got = run(&c.v, &c.mask, Some(&none));
            assert_eq!(outside(&got, &want, &bound).0, 0, "no block dead");
            // Every block but each chain's last (it writes) was gated: chains x (nb - 1).
            let gated = tt_kernels::attention::online_gated_jobs();
            let chains = c.kv * (c.t / 32) * (c.groups / 4);
            println!(
                "MEASURE gated block jobs {gated} (chains {chains}, {} blocks each)",
                c.nb()
            );
            assert!(
                gated >= (chains * (c.nb() - 1)) as u64,
                "{gated} gated block jobs"
            );
            // A count one too high skips block 2, which is live.
            let over = dead.clone().add_scalar(1);
            let got = run(&c.v, &c.mask, Some(&over));
            let (n, _) = outside(&got, &want, &bound);
            assert!(
                n > 0,
                "a live block skipped left the result within the bound"
            );
            // Row 31's key 128 (block 2's first) masked though causal would see it: block 2 stays
            // live, held to the partials of that mask.
            let data: Vec<bool> = (0..c.t * c.len)
                .map(|i| {
                    let (r, p) = (i / c.len, i % c.len);
                    p > at + r || (r, p) == (31, 128)
                })
                .collect();
            let mask = Tensor::<TtBackend, 4, Bool>::from_data(
                TensorData::new(data, [1, 1, c.t, c.len]),
                &d,
            );
            let m = c.groups * c.t;
            let bias = Tensor::<TtBackend, 4>::zeros([1, c.kv, m, c.len], &d);
            let parts = burn_tt::attention_partials(
                &c.q,
                &c.k,
                &c.v,
                &mask,
                &bias,
                None,
                c.scale(),
                c.lb,
                c.t,
            )
            .expect("the partials as one op")
            .map(host);
            let (want, bound) = exact(&c, &parts, None);
            let got = run(&c.v, &mask, Some(&dead));
            let (n, worst) = outside(&got, &want, &bound);
            assert_eq!(
                n, 0,
                "a non-causal mask at (31, 0) of a live block: {n} outside (worst {worst:.3})"
            );
        })
    })
}
