//! The texts a model is calibrated and scored on.

use std::path::Path;

use tt_models::prompt_sets::Case;
use tt_quant::calibrate::{self, leak, Sequence};

use crate::cli::Args;

/// Tokens shared with the prompt set that count as a leak: more than a chat template's own.
const LEAK: usize = 24;

/// The texts of a file and its digest; one that shares text with the prompt set is refused.
pub(super) fn sequences(path: &Path, cases: &[Case]) -> Result<(Vec<Sequence>, String), String> {
    let (set, digest) = calibrate::read(path)?;
    // What every prompt begins with (the template and its system message) is nobody's text.
    let common = (0..)
        .take_while(|&i| {
            let first = cases[0].prompt.get(i);
            first.is_some() && cases.iter().all(|c| c.prompt.get(i) == first)
        })
        .count();
    let scored: Vec<Vec<i32>> = cases
        .iter()
        .map(|c| [&c.prompt[common..], c.continuation].concat())
        .collect();
    let scored: Vec<&[i32]> = scored.iter().map(Vec::as_slice).collect();
    match leak(&set, &scored, LEAK) {
        Some(run) => Err(format!(
            "{} holds text of the scored prompt set: tokens {run:?}",
            path.display()
        )),
        None => Ok((set, digest)),
    }
}

/// `n` sequences evenly over the file, so over its sources.
pub(super) fn spread(set: &[Sequence], n: usize) -> Vec<Sequence> {
    let n = n.min(set.len());
    (0..n).map(|i| set[i * set.len() / n].clone()).collect()
}

pub(super) fn held_out(a: &Args) -> Result<Vec<Sequence>, String> {
    let (set, _) = sequences(&a.data.join("held-out.jsonl"), a.model.cases())?;
    scored(&set, a)
}

/// The held-out texts a mix is chosen by.
pub(super) fn scored(set: &[Sequence], a: &Args) -> Result<Vec<Sequence>, String> {
    match a.held_out {
        0 => Err("--held-out 0: a mix is chosen by at least one text".into()),
        n => Ok(spread(set, n)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args;

    #[test]
    fn a_mix_is_not_chosen_by_no_text() {
        let of = |line: &str| args(line.split_whitespace().map(String::from));
        assert!(of("--data d --text 0").is_err());
        let set = [Sequence {
            source: "prose".into(),
            tokens: vec![1, 2],
        }];
        let texts = |line: &str| scored(&set, &of(line).unwrap()).map(|s| s.len());
        assert!(texts("--data d --held-out 0").is_err());
        assert_eq!(texts("--data d"), Ok(1));
    }
}
