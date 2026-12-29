//! The tasks of a model the host holds whole.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use burn_flex::{Flex, FlexDevice};
use burn_tt::TtDevice;
use tt_layout::bfp::BfpFormat;
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::load::weights_path;
use tt_models::prompt_sets::smollm2_1_7b;
use tt_quant::bank::{format_name, Bank, Method, METHODS};
use tt_quant::bench::{held_name, hold, Held, Judge, Score};
use tt_quant::card::{batch_of, Card};
use tt_quant::checkpoint;
use tt_quant::refine::{refine, Host, Options};
use tt_quant::solve::{frontier, sensitivity, Unit};
use tt_quant::stages::{llama_matrices, Matrix, Stages, Whole};

use super::mixes::{chosen, describe, scores, search, sensitivity_file, tokens};
use super::prepare::kinds;
use super::texts::{scored, sequences, spread};
use crate::cli::Args;

pub(crate) const NAME: &str = "smollm2-1.7b-instruct";

pub(super) fn model(equalized: bool) -> Result<Llama<Flex>, String> {
    Llama::<Flex>::smollm2_1_7b_instruct(SMOLLM2_1_7B_INSTRUCT.layers, Precision::F32, &FlexDevice)
        .map(|(m, _)| if equalized { m.equalized() } else { m })
        .map_err(|e| e.to_string())
}

pub(crate) fn solve(a: &Args) -> Result<(), String> {
    let cases = &smollm2_1_7b::CASES;
    let (text, _) = sequences(&a.data.join("calibration.jsonl"), cases)?;
    let (held_out, _) = sequences(&a.data.join("held-out.jsonl"), cases)?;
    let bank = Bank::open(&a.bank)?;
    let model = model(bank.index.equalized)?;
    let path = sensitivity_file(a);
    let units: Vec<Unit> = match std::fs::read(&path) {
        Ok(kept) => serde_json::from_slice(&kept).map_err(|e| e.to_string())?,
        Err(_) => {
            let units = sensitivity(&model, &bank, &spread(&text, a.text))?;
            let kept = serde_json::to_vec_pretty(&units).map_err(|e| e.to_string())?;
            std::fs::write(&path, kept).map_err(|e| e.to_string())?;
            units
        }
    };
    let set = scored(&held_out, a)?;
    let matrices = model.matrices();
    let judge = Judge::new(&model, cases, &set);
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
    let source = weights_path(NAME);
    let origin = checkpoint::Origin {
        source: &source,
        model: NAME.into(),
        calibration,
    };
    checkpoint::write(out, origin, file_name, model, formats, chosen)
}

pub(crate) fn export(a: &Args) -> Result<(), String> {
    let out = a.out.as_ref().ok_or("--out is needed")?;
    let (mix, kept) = chosen(
        a,
        &smollm2_1_7b::CASES,
        &llama_matrices(SMOLLM2_1_7B_INSTRUCT.layers),
    )?;
    let bank = Bank::open(&a.bank)?;
    let model = model(bank.index.equalized)?;
    let held = hold(&model, &model.matrices(), &bank, |m| {
        Some((mix.formats[&m.stored], Method::Gptq))
    })?;
    write(
        out,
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

pub(crate) fn refined(a: &Args) -> Result<(), String> {
    let cases = &smollm2_1_7b::CASES;
    let (mut set, mut digest) = sequences(&a.data.join("calibration.jsonl"), cases)?;
    if let Some(fold) = a.fold {
        if fold >= FOLDS {
            return Err(format!("--fold {fold}: there are {FOLDS}"));
        }
        let mut at = 0..;
        set.retain(|_| at.next().is_some_and(|i: usize| i % FOLDS != fold));
        digest = format!("{digest} without fold {fold} of {FOLDS}");
    }
    let (held_out, _) = sequences(&a.data.join("held-out.jsonl"), cases)?;
    let held_out = spread(&held_out, a.held_out());
    let original = model(false)?;
    // Scoring takes the host minutes: not while this process holds a card.
    let judge = match (a.card, &a.out) {
        (None, _) => Some(Judge::new(&original, cases, &held_out)),
        (Some(_), Some(_)) => None,
        (Some(_), None) => return Err("--card needs --out: score that with bench".into()),
    };
    let (formats, name) = match a.all {
        Some(f) => {
            let all = original.matrices().into_iter().map(|m| (m.stored, f));
            (all.collect(), format!("all {}", format_name(f)))
        }
        None => {
            let (mix, _) = chosen(a, cases, &original.matrices())?;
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
            let device = TtDevice::new(card);
            let guard = burn_tt::attach_with(device, burn_tt::TtConfig::default());
            let _guard = guard.map_err(|e| e.to_string())?;
            let cfg = from.config();
            let mut on = Card::new(cfg, device, batch_of(set.len()), a.align)?;
            refine(&from, &set, &formats, options, &mut on)?
        }
    };
    if let Some(out) = &a.out {
        write(out, &model, &formats, digest.clone(), None)?;
    }
    let mut how = vec!["in order".to_string()];
    how.extend(a.equalize.then(|| "equalized".into()));
    how.extend(a.align.then(|| "aligned".into()));
    how.extend((a.tune > 0).then(|| format!("tuned {}", a.tune)));
    let how = how.join(", ");
    let Some(judge) = judge else {
        return Ok(());
    };
    let score = judge.score(&model);
    print_row(&name, &how, &score);
    record(a, &digest, &name, &how, &score)
}

/// A line of DIR/bench.jsonl.
fn record(a: &Args, digest: &str, name: &str, held: &str, score: &Score) -> Result<(), String> {
    let path = a.data.join("bench.jsonl");
    let line = serde_json::json!({
        "model": NAME, "calibration": digest, "matrices": name, "held": held, "score": score,
    });
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| writeln!(f, "{line}"))
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn bench(a: &Args) -> Result<(), String> {
    let cases = &smollm2_1_7b::CASES;
    let (set, _) = sequences(&a.data.join("held-out.jsonl"), cases)?;
    let set = spread(&set, a.held_out());
    let bank = Bank::open(&a.bank)?;
    let model = model(bank.index.equalized)?;
    let matrices = model.matrices();
    let judge = Judge::new(&model, cases, &set);

    // Each row: a name, which matrices it changes, and how it holds them; the rest are the
    // performance contract's (BFP8, as the packer makes it).
    let contract: Held = Some((BfpFormat::Bfp8, Method::Packer));
    if let Some(dir) = &a.checkpoint {
        let dir = dir
            .canonicalize()
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let (held, _) = Llama::<Flex>::pretrained(
            &SMOLLM2_1_7B_INSTRUCT,
            dir.to_str().ok_or("a directory whose name is not text")?,
            Precision::F32,
            &FlexDevice,
        )
        .map_err(|e| e.to_string())?;
        let score = judge.score(&held);
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        print_row(&name, "checkpoint", &score);
        record(a, &bank.index.calibration, &name, "checkpoint", &score)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&score).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let mut rows: Vec<(String, Vec<&str>, Held)> = vec![("all".into(), vec![""], None)];
    let mut groups: Vec<(&str, Vec<&str>)> = vec![
        ("all", vec![""]),
        ("attention", vec!["self_attn."]),
        ("mlp", vec!["mlp."]),
        ("gate|up", vec!["gate_proj", "up_proj"]),
    ];
    groups.extend(kinds(&matrices).into_iter().map(|k| (k, vec![k])));
    for (name, parts) in &groups {
        for format in [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2] {
            // BFP8 differs too little by kind to be worth a row.
            if format == BfpFormat::Bfp8 && *name != "all" {
                continue;
            }
            for method in METHODS {
                rows.push((name.to_string(), parts.clone(), Some((format, method))));
            }
        }
    }
    println!(
        "| matrices | held | top-1 | top-5 | PCC (least) | KL | text top-1 | text loss | first KL |\n\
         |---|---|--:|--:|--:|--:|--:|--:|--:|"
    );
    for (name, parts, held) in rows {
        let row = format!("{name} {}", held_name(held));
        if a.only.as_ref().is_some_and(|o| !row.contains(o.as_str())) {
            continue;
        }
        let changed = |m: &Matrix| parts.iter().any(|p| m.name.contains(p));
        let held_as = |m: &Matrix| if changed(m) { held } else { contract };
        let score = judge.score(&hold(&model, &matrices, &bank, held_as)?);
        print_row(&name, &held_name(held), &score);
        let mut held = held_name(held);
        if bank.index.equalized {
            held += ", equalized";
        }
        record(a, &bank.index.calibration, &name, &held, &score)?;
    }
    Ok(())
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
