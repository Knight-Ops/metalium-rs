//! Mixes of formats: their scores, the smallest within a goal, and the one an export takes.

use std::path::{Path, PathBuf};

use tt_models::prompt_sets::Case;
use tt_models::quant::Kept;
use tt_quant::bank::FORMATS;
use tt_quant::calibrate::Sequence;
use tt_quant::checkpoint;
use tt_quant::goal::Scores;
use tt_quant::solve::{frontier, measured, Mix, Unit};
use tt_quant::stages::Matrix;

use super::texts::held_out;
use crate::cli::Args;

pub(super) fn sensitivity_file(a: &Args) -> PathBuf {
    a.bank.join("sensitivity.json")
}

/// The mixes scored, from all BFP8 to all BFP2.
const POINTS: usize = 16;

/// Matrices in BFP8, BFP4 and BFP2.
fn counts(mix: &Mix) -> [usize; 3] {
    FORMATS.map(|f| mix.formats.values().filter(|g| **g == f).count())
}

/// The mixes' scores kept in the bank, of these costs and texts.
pub(super) fn scores(a: &Args, units: &[Unit], texts: &[&[i32]]) -> Result<Scores, String> {
    let costs = serde_json::to_vec(units).map_err(|e| e.to_string())?;
    let texts = serde_json::to_vec(texts).map_err(|e| e.to_string())?;
    let file = if a.prompts {
        "prompt-scores.json"
    } else {
        "scores.json"
    };
    Ok(Scores::open(&a.bank.join(file), &[&costs, &texts]))
}

pub(super) fn tokens(set: &[Sequence]) -> Vec<&[i32]> {
    set.iter().map(|s| s.tokens.as_slice()).collect()
}

/// Finds the smallest mix that meets the goal, and prints every one measured so far.
pub(super) fn search(
    a: &Args,
    mixes: &[Mix],
    scores: &mut Scores,
    mut measure: impl FnMut(&Mix) -> Result<Kept, String>,
) -> Result<(), String> {
    for p in 0..=POINTS {
        scores.of(p * (mixes.len() - 1) / POINTS, mixes, &mut measure)?;
    }
    let goal = a.goal();
    let found = scores.search(&goal, mixes, &mut measure)?;
    println!(
        "| GB | BFP8 / 4 / 2 | predicted KL | KL | PCC | top-1 | |\n|--:|---|--:|--:|--:|--:|---|"
    );
    for (at, kept) in scores.kept() {
        let mix = &mixes[*at];
        let [eight, four, two] = counts(mix);
        println!(
            "| {:.3} | {eight} / {four} / {two} | {:.4} | {:.4} | {:.5} | {:.2}% | {} |",
            mix.bytes as f64 / 1e9,
            mix.predicted,
            kept.kl,
            kept.pcc,
            100.0 * kept.top1,
            if found == Some(*at) {
                "smallest within the goal"
            } else {
                ""
            },
        );
    }
    match found {
        Some(_) => println!("goal: {goal}"),
        None => println!("no mix meets {goal}, not even BFP8 alone"),
    }
    Ok(())
}

/// The mix the goal or `--target-gb` asks for, with the goal and what was measured of it.
pub(super) fn chosen(
    a: &Args,
    cases: &[Case],
    matrices: &[Matrix],
) -> Result<(Mix, checkpoint::Chosen), String> {
    let units = measured(&sensitivity_file(a), matrices)?;
    let mut mixes = frontier(&units);
    let scores = scores(a, &units, &tokens(&held_out(a, cases)?))?;
    let limits = [a.min_pcc, a.min_top1, a.max_kl];
    let (at, goal) = match a.target_gb {
        Some(_) if limits.iter().any(Option::is_some) => {
            return Err("--target-gb takes the best mix of that size, whatever it keeps".into())
        }
        Some(x) => {
            let at = mixes.iter().position(|m| m.bytes as f64 <= x * 1e9);
            (at.ok_or("no mix is that small")?, format!("at most {x} GB"))
        }
        None => (scores.found(&a.goal(), mixes.len())?, a.goal().to_string()),
    };
    let kept = scores.kept().get(&at).map(|kept| (goal, *kept));
    Ok((mixes.swap_remove(at), kept))
}

pub(super) fn describe(out: &Path, mix: &Mix, chosen: &checkpoint::Chosen) {
    let [eight, four, two] = counts(mix);
    println!(
        "{}: {eight} BFP8, {four} BFP4, {two} BFP2, matrices {:.3} GB",
        out.display(),
        mix.bytes as f64 / 1e9
    );
    match chosen {
        Some((goal, kept)) => println!(
            "{goal}: kept PCC {:.5}, top-1 {:.2}%, KL {:.4} over {} positions",
            kept.pcc,
            100.0 * kept.top1,
            kept.kl,
            kept.positions
        ),
        None => println!("not measured whole: predicted KL {:.4}", mix.predicted),
    }
}
