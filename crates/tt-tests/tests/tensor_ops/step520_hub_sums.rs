//! Sums over the units of one op, made on its spare units while it runs (`tt_kernels::hub_sums`).
//!
//! - Each sum is its parts added in order, bit for bit `numerics::fma_bh`'s, and every part's unit gets
//!   every sum: odd and even parts, one row and half a tile's.
//! - Run twice on other values, it gives the second values' sums: no unit takes what an earlier op left.
//! - Negative controls: sums sent 16 bytes past their slots change every part's; without the round each
//!   unit has its own part.

use tt_isa::numerics::fma_bh;
use tt_kernels::session::Session;
use tt_kernels::tensor::TensorError;
use tt_kernels::HubRound;
use tt_tests::compare::bits;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
    };
    (0..n).map(|_| next()).collect()
}

/// `[rows, parts sums 32]` with each part's run the sum over the parts.
fn summed(x: &[f32], [rows, parts, sums]: [usize; 3]) -> Vec<f32> {
    let (run, one) = (32 * sums, 1f32.to_bits());
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(parts * run).take(rows) {
        let sum = |c: usize| {
            let of = |p: usize| row[p * run + c].to_bits();
            let add = |sum, p| fma_bh(sum, one, of(p));
            f32::from_bits((1..parts).fold(of(0), add))
        };
        let sums: Vec<f32> = (0..run).map(sum).collect();
        out.extend(sums.repeat(parts));
    }
    out
}

fn run<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &[f32],
    [rows, parts, sums]: [usize; 3],
    round: HubRound,
) -> Result<Vec<f32>, TensorError> {
    let t = s.upload(x, rows, 32 * parts * sums)?;
    let out = s.probe_hub_sums(&t, sums, round)?;
    s.download(&out)
}

fn check<T: tt_device::Transport>(s: &mut Session<T>, shape: [usize; 3]) {
    let n = 32 * shape.iter().product::<usize>();
    for seed in [3, 5] {
        let x = values(seed, n);
        let got = run(s, &x, shape, HubRound::Sums).unwrap();
        assert_eq!(bits(&got), bits(&summed(&x, shape)), "{shape:?} of {seed}");
    }
    let x = values(7, n);
    for first in 1..shape[2] {
        let got = run(s, &x, shape, HubRound::Staged(first)).unwrap();
        let what = format!("{shape:?}, {first} first");
        assert_eq!(bits(&got), bits(&summed(&x, shape)), "{what}");
    }
    let own = run(s, &x, shape, HubRound::Own).unwrap();
    assert_eq!(bits(&own), bits(&x), "{shape:?} without the round");
    Session::<T>::probe_hub_misroute(true);
    let sent = run(s, &x, shape, HubRound::Sums);
    Session::<T>::probe_hub_misroute(false);
    let (sent, want) = (sent.unwrap(), summed(&x, shape));
    let [rows, parts, sums] = shape;
    for (r, (a, b)) in sent
        .chunks(32 * sums)
        .zip(want.chunks(32 * sums))
        .enumerate()
    {
        assert_ne!(bits(a), bits(b), "run {r} of {} sent astray", rows * parts);
    }
}

#[cfg(not(feature = "silicon"))]
#[test]
fn every_part_gets_every_sum_bit_for_bit() {
    tt_tests::backend::with_tiles(14, |s| {
        for shape in [[3, 8, 4], [16, 5, 2], [1, 2, 1]] {
            check(s, shape);
        }
        let few = run(s, &values(3, 32 * 12 * 4), [1, 12, 4], HubRound::Sums);
        assert!(matches!(few, Err(TensorError::Shape(_))), "too few units");
        let many = run(s, &values(3, 32 * 17 * 4), [17, 4, 1], HubRound::Sums);
        assert!(matches!(many, Err(TensorError::Shape(_))), "too many rows");
    });
}

#[cfg(feature = "silicon")]
#[test]
fn every_part_gets_every_sum_bit_for_bit() {
    use tt_kernels::session::TileChoice;
    tt_tests::backend::with_session(TileChoice::All, |s| {
        for shape in [[3, 8, 4], [16, 5, 2], [1, 2, 1], [3, 32, 9], [3, 32, 13]] {
            check(s, shape);
        }
    });
}

/// What a round costs: the op with it less the op without, a trace of 20 against a trace of one.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter step520_hub_sums::a_round_s_time"]
fn a_round_s_time() {
    use tt_kernels::session::TileChoice;
    use tt_tests::bench::{report, trace_slope_us, Stats};
    tt_tests::backend::with_session(TileChoice::All, |s| {
        for (parts, rounds) in [(32, [4, 9]), (64, [4, 9])] {
            let sums = rounds.iter().sum();
            let shape = [3, parts, sums];
            let x = s
                .upload(&values(3, 96 * parts * sums), 3, 32 * parts * sums)
                .unwrap();
            let mut time = |round| {
                let op = |s: &mut Session<_>| {
                    let out = s.probe_hub_sums(&x, sums, round).unwrap();
                    s.free(out).unwrap();
                };
                trace_slope_us(s, 20, 5, 31, op)
            };
            let [own, one, two] = [HubRound::Own, HubRound::Sums, HubRound::Staged(rounds[0])];
            let [a, b, c, d, e, f] = [own, one, two, two, one, own].map(&mut time);
            for (key, us) in [("without", [a, f]), ("one round", [b, e]), ("two", [c, d])] {
                let key = format!("sums {shape:?}: {key}");
                report(&key, "us", "host", Stats::of(us));
            }
        }
    });
}
