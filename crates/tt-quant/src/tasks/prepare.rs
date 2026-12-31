//! `moments` and `quantize`: what mixes are made of, for a model held whole or a layer at a time.

use tt_layout::bfp::BfpFormat;
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_quant::bank::{self, format_name, Bank, Method, METHODS};
use tt_quant::calibrate::{self, Sequence};
use tt_quant::card::{batch_of, SIDE};
use tt_quant::glimmer::{calibrator, Streamed};
use tt_quant::moments::{Index, Moments};
use tt_quant::stages::{Matrix, Stages};

use super::attach;
use super::texts::sequences;
use crate::cli::Args;
use crate::models::Model;

/// What each matrix's inputs look like, kept in DIR/moments.
pub(crate) fn moments(a: &Args) -> Result<(), String> {
    on_model(a, Task::Moments)
}

/// Every matrix in every format, kept in the bank.
pub(crate) fn quantize(a: &Args) -> Result<(), String> {
    on_model(a, Task::Quantize)
}

#[derive(Clone, Copy, PartialEq)]
enum Task {
    Moments,
    Quantize,
}

fn on_model(a: &Args, task: Task) -> Result<(), String> {
    match (a.model, a.card) {
        (Model::Host(_), Some(_)) => Err("--card: only refine takes it for this model".into()),
        (Model::Host(m), None) => on_host(a, task, &m.load(a.equalize)?),
        (Model::Glimmer, _) if a.equalize => {
            Err("--equalize does not know Glimmer's layers".into())
        }
        (Model::Glimmer, None) => on_host(
            a,
            task,
            &Streamed::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers)?,
        ),
        (Model::Glimmer, Some(_)) if task == Task::Quantize => {
            Err("--card: moments takes it".into())
        }
        (Model::Glimmer, Some(card)) => {
            let model = Streamed::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers)?;
            let (set, held) = calibration(a)?;
            let (device, _guard) = attach(card)?;
            let mut on = calibrator(&model, device, batch_of(set.len()), SIDE)?;
            held.fill(&model, &set, layers(a, &model), &mut on)
        }
    }
}

/// Layers asked for, of those there are.
fn layers<M: Stages>(a: &Args, model: &M) -> usize {
    a.layers.unwrap_or_else(|| model.depth()).min(model.depth())
}

/// The calibration set and its moments kept so far.
fn calibration(a: &Args) -> Result<(Vec<Sequence>, Moments), String> {
    let (set, digest) = sequences(&a.data.join("calibration.jsonl"), a.model.cases())?;
    let name = if a.equalize {
        "moments-equalized"
    } else {
        "moments"
    };
    let index = Index {
        model: a.model.name().into(),
        calibration: digest,
    };
    Ok((set, Moments::open(&a.data.join(name), index)?))
}

fn on_host<M: Stages>(a: &Args, task: Task, model: &M) -> Result<(), String> {
    let (set, held) = calibration(a)?;
    let to = layers(a, model);
    let mut on = calibrate::Host(model);
    if task == Task::Moments {
        return held.fill(model, &set, to, &mut on);
    }
    let of = bank::Index {
        model: held.index.model.clone(),
        calibration: held.index.calibration.clone(),
        calibration_tokens: set.iter().map(|s| s.tokens.len()).sum(),
        equalized: a.equalize,
        ..Default::default()
    };
    let bank = Bank::build(&a.bank, of, model, to, &a.formats, |layer| {
        held.fill(model, &set, layer + 1, &mut on)?;
        held.read(layer)
    })?;
    let mut matrices = model.matrices();
    matrices.retain(|m| m.layer < to);
    print_losses(&bank, &matrices, &a.formats);
    Ok(())
}

/// The squared error of a product as a share of its square, by kind (geometric mean).
fn print_losses(bank: &Bank, matrices: &[Matrix], formats: &[BfpFormat]) {
    println!("| matrix | format | packer | nearest | gptq |\n|---|---|--:|--:|--:|");
    for kind in kinds(matrices) {
        for format in formats.iter().map(|f| format_name(*f)) {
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
}

/// The kinds of `matrices`, each once.
pub(super) fn kinds(matrices: &[Matrix]) -> Vec<&'static str> {
    let mut out = Vec::new();
    for m in matrices {
        if !out.contains(&m.kind) {
            out.push(m.kind);
        }
    }
    out
}
