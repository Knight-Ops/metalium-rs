//! Calibration: what the inputs of every matrix look like, a layer at a time.
//!
//! Every sequence goes through layer `l` before any goes through `l + 1`, so only one layer's
//! second moments and one hidden state a token are held, whatever the model's depth.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::Tensor;
use burn_flex::Flex;
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::linalg::add_second_moment;
use crate::stages::Stages;

/// A tokenized sequence of a set `reference/calibration_set.py` wrote.
#[derive(Clone, Debug, Deserialize)]
pub struct Sequence {
    /// Where its text is from: `prose`, `chat` or `code`.
    pub source: String,
    pub tokens: Vec<i32>,
}

/// A JSONL file's sequences and the file's SHA-256.
pub fn read(path: &Path) -> Result<(Vec<Sequence>, String), String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(e.to_string()))?;
    let sequences = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<Vec<Sequence>, _>>()
        .map_err(|e| at(e.to_string()))?;
    if sequences.iter().all(|s| s.tokens.is_empty()) {
        return Err(at("no tokens".into()));
    }
    Ok((sequences, digest(text.as_bytes())))
}

/// SHA-256 as lower-case hex.
pub fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A run of `window` tokens of `scored` that `sequences` also hold, if any: a set that shares text
/// with what it is judged on proves nothing.
pub fn leak(sequences: &[Sequence], scored: &[&[i32]], window: usize) -> Option<Vec<i32>> {
    let seen: std::collections::HashSet<&[i32]> = sequences
        .iter()
        .flat_map(|s| s.tokens.windows(window))
        .collect();
    scored
        .iter()
        .flat_map(|s| s.windows(window))
        .find(|w| seen.contains(w))
        .map(<[i32]>::to_vec)
}

/// `X^T X` over the inputs of one site, lower triangle, and their width.
pub struct Moment {
    pub width: usize,
    pub tokens: usize,
    pub sum: Vec<f32>,
}

/// Input rows added to a second moment at once: each addition passes over all of it.
const ROWS: usize = 4096;

/// Runs `model` over `sequences`, handing `each` every layer's index and its sites' [`Moment`]s
/// from layer `from` on. The layers run with the model's own weights.
pub fn run<M: Stages>(
    model: &M,
    sequences: &[Sequence],
    from: usize,
    mut each: impl FnMut(usize, BTreeMap<String, Moment>),
) {
    let mut hidden: Vec<Tensor<Flex, 3>> =
        sequences.iter().map(|s| model.embed(&s.tokens)).collect();
    for layer in 0..model.depth() {
        let mut moments: BTreeMap<String, Moment> = BTreeMap::new();
        let mut waiting: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let started = std::time::Instant::now();
        let mut running = std::time::Duration::ZERO;
        // Sequences side by side, their inputs added in order, so the sums do not depend on it.
        for some in hidden.chunks_mut(rayon::current_num_threads()) {
            let since = std::time::Instant::now();
            let seen: Vec<_> = some
                .par_iter_mut()
                .map(|x| {
                    let (y, sites) = model.layer(layer, x.clone());
                    *x = y;
                    sites
                })
                .collect();
            running += since.elapsed();
            for (site, t) in seen.into_iter().filter(|_| layer >= from).flatten() {
                let [n, t_, width] = t.dims();
                let values = t.into_data().to_vec::<f32>().expect("F32 activations");
                let m = moments.entry(site.clone()).or_insert_with(|| Moment {
                    width,
                    tokens: 0,
                    sum: vec![0.0; width * width],
                });
                m.tokens += n * t_;
                let rows = waiting.entry(site).or_default();
                rows.extend_from_slice(&values);
                if rows.len() >= ROWS * width {
                    add_second_moment(rows, width, &mut m.sum);
                    rows.clear();
                }
            }
        }
        for (site, rows) in &waiting {
            if let Some(m) = moments.get_mut(site) {
                add_second_moment(rows, m.width, &mut m.sum);
            }
        }
        eprintln!(
            "layer {layer}: run in {running:.1?}, moments in {:.1?}",
            started.elapsed() - running
        );
        if layer >= from {
            each(layer, moments);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_run_of_tokens_is_a_leak() {
        let s = |tokens: &[i32]| Sequence {
            source: "chat".into(),
            tokens: tokens.to_vec(),
        };
        let set = [s(&[1, 2, 3, 4, 5]), s(&[9, 8])];
        assert_eq!(leak(&set, &[&[7, 3, 4, 5, 6]], 3), Some(vec![3, 4, 5]));
        assert_eq!(leak(&set, &[&[7, 4, 5, 6]], 3), None);
    }
}
