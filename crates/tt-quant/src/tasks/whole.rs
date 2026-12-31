//! The tasks of a model the host holds whole.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use burn_flex::Flex;
use tt_layout::bfp::BfpFormat;
use tt_models::llama::Llama;
use tt_models::load::weights_path;
use tt_quant::bank::{format_name, Bank, Method, FORMATS, METHODS};
use tt_quant::bench::{held_name, hold, Held, Judge, Score};
use tt_quant::card::{batch_of, Card};
use tt_quant::checkpoint;
use tt_quant::files::{self, at, write_json};
use tt_quant::refine::{refine, Host, Options};
use tt_quant::solve::{frontier, sensitivity, unmeasured, Unit};
use tt_quant::stages::{Matrix, Stages, Whole};

use super::attach;
use super::mixes::{chosen, describe, scores, search, sensitivity_file, tokens};
use super::prepare::kinds;
use super::texts::{held_out, sequences, spread};
use crate::cli::Args;
use crate::models::HostModel;

pub(crate) fn solve(a: &Args, m: &HostModel) -> Result<(), String> {
    let (text, _) = sequences(&a.data.join("calibration.jsonl"), m.cases)?;
    let set = held_out(a)?;
    let bank = Bank::open(&a.bank)?;
    let model = m.load(bank.index.equalized)?;
    let path = sensitivity_file(a);
    let matrices = model.matrices();
    let kept: Option<Vec<Unit>> = files::kept(&path)?;
    let units = match kept.filter(|u| unmeasured(u, &matrices).is_empty()) {
        Some(units) => units,
        None => {
            let units = sensitivity(&model, &bank, &spread(&text, a.text))?;
            write_json(&path, &units)?;
            units
        }
    };
    let judge = Judge::new(&model, m.cases, &set);
    let mixes = frontier(&units);
    let mut scores = scores(a, &units, &tokens(&set))?;
    search(a, &mixes, &mut scores, |mix| {
        let held = hold(&model, &matrices, &bank, |m| {
            Some((mix.formats[&m.stored], Method::Gptq))
        })?;
        Ok(judge.score(&held).kept())
    })
}

/// `model` as a checkpoint in `out`.
fn write(
    out: &Path,
    m: &HostModel,
    model: &Llama<Flex>,
    formats: &BTreeMap<String, BfpFormat>,
    calibration: String,
    chosen: checkpoint::Chosen,
) -> Result<(), String> {
    // HuggingFace's names; its projections lie `[outputs, inputs]`.
    let file_name = |name: &str| {
        let turned = name.ends_with("_proj.weight") || name == "lm_head.weight";
        let file = match name.strip_suffix(".gamma") {
            Some(norm) => format!("model.{norm}.weight"),
            None if name == "lm_head.weight" => name.to_string(),
            None => format!("model.{name}"),
        };
        (file, turned)
    };
    let source = weights_path(m.name);
    let origin = checkpoint::Origin {
        source: &source,
        model: m.name.into(),
        calibration,
    };
    checkpoint::write(out, origin, file_name, model, formats, chosen)
}

pub(crate) fn export(a: &Args, m: &HostModel) -> Result<(), String> {
    let out = a.out.as_ref().ok_or("--out is needed")?;
    let (mix, kept) = chosen(a, &m.matrices())?;
    let bank = Bank::open(&a.bank)?;
    let model = m.load(bank.index.equalized)?;
    let held = hold(&model, &model.matrices(), &bank, |m| {
        Some((mix.formats[&m.stored], Method::Gptq))
    })?;
    write(
        out,
        m,
        &held,
        &mix.formats,
        bank.index.calibration,
        kept.clone(),
    )?;
    describe(out, &mix, &kept);
    Ok(())
}

/// Parts of the calibration set `--fold` can leave out.
const FOLDS: usize = 24;

pub(crate) fn refined(a: &Args, m: &HostModel) -> Result<(), String> {
    let (mut set, mut digest) = sequences(&a.data.join("calibration.jsonl"), m.cases)?;
    if let Some(fold) = a.fold {
        if fold >= FOLDS {
            return Err(format!("--fold {fold}: there are {FOLDS}"));
        }
        let mut at = 0..;
        set.retain(|_| at.next().is_some_and(|i: usize| i % FOLDS != fold));
        digest = format!("{digest} without fold {fold} of {FOLDS}");
    }
    let (held_out, _) = sequences(&a.data.join("held-out.jsonl"), m.cases)?;
    let held_out = spread(&held_out, a.held_out);
    let original = m.load(false)?;
    // Scoring takes the host minutes: not while this process holds a card.
    let judge = match (a.card, &a.out) {
        (None, _) => Some(Judge::new(&original, m.cases, &held_out)),
        (Some(_), Some(_)) => None,
        (Some(_), None) => return Err("--card needs --out: score that with bench".into()),
    };
    let (formats, name) = match a.all {
        Some(f) => {
            let all = original.matrices().into_iter().map(|m| (m.stored, f));
            (all.collect(), format!("all {}", format_name(f)))
        }
        None => {
            let (mix, _) = chosen(a, &original.matrices())?;
            (mix.formats, format!("{:.3} GB", mix.bytes as f64 / 1e9))
        }
    };
    let options = Options {
        align: a.align,
        tune: a.tune,
    };
    let from = if a.equalize {
        original.equalized()
    } else {
        original
    };
    let model = match a.card {
        None => refine(&from, &set, &formats, options, &mut Host::new(a.align))?,
        Some(card) => {
            let (device, _guard) = attach(card)?;
            let mut on = Card::new(from.config(), device, batch_of(set.len()), a.align)?;
            refine(&from, &set, &formats, options, &mut on)?
        }
    };
    if let Some(out) = &a.out {
        write(out, m, &model, &formats, digest.clone(), None)?;
    }
    let Some(judge) = judge else {
        return Ok(());
    };
    let mut how = vec!["in order".to_string()];
    how.extend(a.equalize.then(|| "equalized".into()));
    how.extend(a.align.then(|| "aligned".into()));
    how.extend((a.tune > 0).then(|| format!("tuned {}", a.tune)));
    let how = how.join(", ");
    let score = judge.score(&model);
    print_row(&name, &how, &score);
    record(a, &digest, &name, &how, &score)
}

/// A line of DIR/bench.jsonl.
fn record(a: &Args, digest: &str, name: &str, held: &str, score: &Score) -> Result<(), String> {
    let path = a.data.join("bench.jsonl");
    let line = serde_json::json!({
        "model": a.model.name(), "calibration": digest, "matrices": name, "held": held, "score": score,
    });
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| writeln!(f, "{line}"))
        .map_err(at(&path))
}

pub(crate) fn bench(a: &Args, m: &HostModel) -> Result<(), String> {
    let (set, _) = sequences(&a.data.join("held-out.jsonl"), m.cases)?;
    let set = spread(&set, a.held_out);
    let bank = Bank::open(&a.bank)?;
    let model = m.load(bank.index.equalized)?;
    let judge = Judge::new(&model, m.cases, &set);
    if let Some(dir) = &a.checkpoint {
        return bench_checkpoint(a, m, dir, &bank, &judge);
    }
    println!(
        "| matrices | held | top-1 | top-5 | PCC (least) | KL | text top-1 | text loss | first KL |\n\
         |---|---|--:|--:|--:|--:|--:|--:|--:|"
    );
    let matrices = model.matrices();
    for Row { name, parts, held } in rows(&matrices) {
        let row = format!("{name} {}", held_name(held));
        if a.only.as_ref().is_some_and(|o| !row.contains(o.as_str())) {
            continue;
        }
        let changed = |m: &Matrix| parts.iter().any(|p| m.name.contains(p));
        // The rest are the performance contract's: BFP8, as the packer makes it.
        let contract = Some((BfpFormat::Bfp8, Method::Packer));
        let held_as = |m: &Matrix| if changed(m) { held } else { contract };
        let score = judge.score(&hold(&model, &matrices, &bank, held_as)?);
        let mut held = held_name(held);
        print_row(name, &held, &score);
        if bank.index.equalized {
            held += ", equalized";
        }
        record(a, &bank.index.calibration, name, &held, &score)?;
    }
    Ok(())
}

/// What `export` or `refine` wrote into `dir`, and its score by source.
fn bench_checkpoint(
    a: &Args,
    m: &HostModel,
    dir: &Path,
    bank: &Bank,
    judge: &Judge<'_>,
) -> Result<(), String> {
    let dir = dir.canonicalize().map_err(at(dir))?;
    let model = m.read(dir.to_str().ok_or("a directory whose name is not text")?)?;
    let score = judge.score(&model);
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    print_row(&name, "checkpoint", &score);
    record(a, &bank.index.calibration, &name, "checkpoint", &score)?;
    let sources = serde_json::to_string_pretty(&score).map_err(|e| e.to_string())?;
    println!("{sources}");
    Ok(())
}

/// A row of the benchmark: the matrices whose name has one of `parts`, `held` so.
struct Row {
    name: &'static str,
    parts: Vec<&'static str>,
    held: Held,
}

/// The original, then groups of matrices and each kind in every format by every method.
fn rows(matrices: &[Matrix]) -> Vec<Row> {
    let mut groups = vec![
        ("all", vec![""]),
        ("attention", vec!["self_attn."]),
        ("mlp", vec!["mlp."]),
        ("gate|up", vec!["gate_proj", "up_proj"]),
    ];
    groups.extend(kinds(matrices).into_iter().map(|k| (k, vec![k])));
    let mut rows = vec![Row {
        name: "all",
        parts: vec![""],
        held: None,
    }];
    for (name, parts) in groups {
        for format in FORMATS {
            // BFP8 differs too little by kind to be worth a row.
            if format == BfpFormat::Bfp8 && name != "all" {
                continue;
            }
            rows.extend(METHODS.map(|method| Row {
                name,
                parts: parts.clone(),
                held: Some((format, method)),
            }));
        }
    }
    rows
}

fn print_row(name: &str, held: &str, s: &Score) {
    println!(
        "| {} | {held} | {:.2}% | {:.2}% | {:.6} ({:.4}) | {:.5} | {:.2}% | {:+.4} | {:.2} |",
        name.replace('|', "\\|"),
        100.0 * s.prompt_top1,
        100.0 * s.prompt_top5,
        s.prompt_pcc,
        s.prompt_pcc_least,
        s.held_out.kl,
        100.0 * s.held_out.top1,
        s.held_out.loss,
        s.first.kl,
    );
}
