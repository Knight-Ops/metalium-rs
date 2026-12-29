//! `moments` and `quantize`: what mixes are made of, for a model held whole or a layer at a time.

use burn_tt::TtDevice;
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::prompt_sets::{muse_glimmer_1_5, smollm2_1_7b, Case};
use tt_quant::bank::{self, format_name, Bank, Method, METHODS};
use tt_quant::calibrate::{self, Sequence};
use tt_quant::card::{batch_of, SIDE};
use tt_quant::glimmer::{calibrator, Streamed};
use tt_quant::moments::{Index, Moments};
use tt_quant::stages::{Matrix, Stages};

use super::cards::GLIMMER;
use super::texts::sequences;
use super::whole::{model, NAME};
use crate::cli::{Args, USAGE};

/// What takes any model, one held whole or not.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Task {
    Moments,
    Quantize,
}

pub(crate) fn on_model(a: &Args, task: Task) -> Result<(), String> {
    match a.model.as_str() {
        NAME => {
            if a.card.is_some() {
                return Err("--card: only refine takes it for this model".into());
            }
            let model = model(a.equalize)?;
            let (set, held) = calibration(a, &smollm2_1_7b::CASES)?;
            run(a, task, &model, &set, &held)
        }
        GLIMMER if a.equalize => Err("--equalize does not know Glimmer's layers".into()),
        GLIMMER => {
            let model = Streamed::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers)?;
            let (set, held) = calibration(a, &muse_glimmer_1_5::CASES)?;
            match (task, a.card) {
                (Task::Moments, Some(card)) => {
                    let device = TtDevice::new(card);
                    let guard = burn_tt::attach_with(device, burn_tt::TtConfig::default());
                    let _guard = guard.map_err(|e| e.to_string())?;
                    let mut on = calibrator(&model, device, batch_of(set.len()), SIDE)?;
                    let to = a.layers.unwrap_or(model.depth()).min(model.depth());
                    held.fill(&model, &set, to, &mut on)
                }
                (Task::Quantize, Some(_)) => Err("--card: moments takes it".into()),
                (_, None) => run(a, task, &model, &set, &held),
            }
        }
        other => Err(format!("no model {other}\n\n{USAGE}")),
    }
}

/// The calibration set and its moments kept so far.
fn calibration(a: &Args, cases: &[Case]) -> Result<(Vec<Sequence>, Moments), String> {
    let (set, digest) = sequences(&a.data.join("calibration.jsonl"), cases)?;
    let name = if a.equalize {
        "moments-equalized"
    } else {
        "moments"
    };
    let index = Index {
        model: a.model.clone(),
        calibration: digest,
    };
    Ok((set, Moments::open(&a.data.join(name), index)?))
}

fn run<M: Stages>(
    a: &Args,
    task: Task,
    model: &M,
    set: &[Sequence],
    held: &Moments,
) -> Result<(), String> {
    let to = a.layers.unwrap_or(model.depth()).min(model.depth());
    let mut on = calibrate::Host(model);
    if task == Task::Moments {
        return held.fill(model, set, to, &mut on);
    }
    let of = bank::Index {
        model: held.index.model.clone(),
        calibration: held.index.calibration.clone(),
        calibration_tokens: set.iter().map(|s| s.tokens.len()).sum(),
        equalized: a.equalize,
        ..Default::default()
    };
    let bank = Bank::build(&a.bank, of, model, to, &a.formats, |layer| {
        held.fill(model, set, layer + 1, &mut on)?;
        held.read(layer)
    })?;
    let matrices: Vec<Matrix> = model.matrices();
    let matrices: Vec<&Matrix> = matrices.iter().filter(|m| m.layer < to).collect();
    // The squared error of a product as a share of its square, by kind (geometric mean).
    let kinds = kinds(matrices.iter().copied());
    println!("| matrix | format | packer | nearest | gptq |\n|---|---|--:|--:|--:|");
    for kind in kinds {
        for format in a.formats.iter().map(|f| format_name(*f)) {
            let mean = |method: Method| {
                let key = format!("{format}/{}", method.name());
                let logs: Vec<f64> = matrices
                    .iter()
                    .filter(|m| m.kind == kind)
                    .map(|m| bank.index.losses[&m.name][&key].ln())
                    .collect();
                (logs.iter().sum::<f64>() / logs.len() as f64).exp()
            };
            let [p, n, g] = METHODS.map(mean);
            println!("| {kind} | {format} | {p:.2e} | {n:.2e} | {g:.2e} |");
        }
    }
    Ok(())
}

pub(super) fn kinds<'a>(matrices: impl IntoIterator<Item = &'a Matrix>) -> Vec<&'static str> {
    let mut out = Vec::new();
    for m in matrices {
        if !out.contains(&m.kind) {
            out.push(m.kind);
        }
    }
    out
}
