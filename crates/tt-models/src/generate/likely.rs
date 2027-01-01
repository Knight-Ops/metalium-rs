//! What a request can ask of the logits after a token, read back whole
//! ([`TracedDecoder::logits_after`](super::TracedDecoder::logits_after)): how likely a token was, and a
//! penalty on those already said.

use super::sampler::kth_of_parts;

/// The natural logarithm of a token's probability by the model itself: the softmax of its logits, before any
/// temperature, cut-off or penalty.
#[derive(Clone, Debug, PartialEq)]
pub struct Likely {
    pub token: f32,
    /// The likeliest tokens with theirs, the likeliest first, of equals the lower id.
    pub top: Vec<(u32, f32)>,
}

/// What a token is given that is less likely still, or that has no logit that is a number: a JSON reply can
/// hold no infinity.
pub const LEAST_LIKELY: f32 = -9999.0;

/// How likely `token` and the `most` likeliest of `row` are, `row` a logit for each token of the vocabulary.
pub fn likely(row: &[f32], token: u32, most: usize) -> Likely {
    let largest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let above = |x: f32| f64::from(x) - f64::from(largest);
    let numbers = row.iter().filter(|x| !x.is_nan());
    let whole = numbers.map(|&x| above(x).exp()).sum::<f64>().ln();
    // `max` takes the other where one is no number.
    let of = |x: f32| ((above(x) - whole) as f32).max(LEAST_LIKELY);
    let mut top: Vec<(u32, f32)> = Vec::new();
    if most > 0 {
        let edge = kth_of_parts(&[row], most);
        let of_row = row.iter().enumerate().filter(|(_, &x)| x >= edge);
        top.extend(of_row.map(|(i, &x)| (i as u32, x)));
        // Stable: equals stay by id.
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(most);
        top.iter_mut().for_each(|t| t.1 = of(t.1));
    }
    Likely {
        token: row.get(token as usize).map_or(LEAST_LIKELY, |&x| of(x)),
        top,
    }
}

/// Take `penalty` from the logit of each token in `said`, once each: OpenAI's `presence_penalty`, before
/// any temperature or cut-off.
pub fn penalise(row: &mut [f32], said: impl IntoIterator<Item = u32>, penalty: f32) {
    for token in said {
        if let Some(x) = row.get_mut(token as usize) {
            *x -= penalty;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the definition, in F64 a token at a time, over rows with ties, `-inf` and no number.
    #[test]
    fn a_token_is_as_likely_as_the_softmax_of_every_logit_says() {
        let mut row: Vec<f32> = (0..5000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 20) as f32 / 128.0 - 20.0)
            .collect();
        (row[17], row[18], row[40]) = (30.0, 30.0, 29.5);
        (row[3], row[4]) = (f32::NEG_INFINITY, f32::NAN);
        let whole: f64 = row
            .iter()
            .filter(|x| !x.is_nan())
            .map(|&x| f64::from(x).exp())
            .sum();
        let by_hand = |t: usize| (f64::from(row[t]).exp() / whole).ln();
        let got = likely(&row, 999, 3);
        // The logarithm's own rounding in F64 and the one to F32: far below 1e-5 of values up to 50.
        let near = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-5;
        assert!(near(got.token, by_hand(999)), "{got:?}");
        let ids: Vec<u32> = got.top.iter().map(|t| t.0).collect();
        assert_eq!(ids, [17, 18, 40]);
        for (t, p) in got.top {
            assert!(near(p, by_hand(t as usize)), "{t}: {p}");
        }
        for never in [3, 4, 5000] {
            assert_eq!(likely(&row, never, 0).token, LEAST_LIKELY);
        }
        // Every token's together make one, and a token list as long as the vocabulary is all of it.
        let all = likely(&row, 0, row.len()).top;
        let one: f64 = all.iter().map(|t| f64::from(t.1).exp()).sum();
        assert!((one - 1.0).abs() < 1e-5, "{one}");
        assert!(all.windows(2).all(|w| w[0].1 >= w[1].1));
    }

    #[test]
    fn a_penalty_is_taken_once_from_each_token_said() {
        let mut row = vec![1.0, 2.0, 3.0];
        penalise(&mut row, [2, 0, 9], 1.5);
        assert_eq!(row, [-0.5, 2.0, 1.5]);
        penalise(&mut row, [1], -0.5);
        assert_eq!(row, [-0.5, 2.5, 1.5]);
    }
}
