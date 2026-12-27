//! `tt-quant`: a model's matrices quantized for the card, and what each format costs it.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use burn_flex::{Flex, FlexDevice};
use burn_tt::TtDevice;
use tt_layout::bfp::BfpFormat;
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::load::weights_path;
use tt_models::prompt_sets::{muse_glimmer_1_5, smollm2_1_7b, Case};
use tt_quant::bank::{format_name, Bank, Method, FORMATS, METHODS};
use tt_quant::bench::{held_name, hold, Held, Judge, Score};
use tt_quant::calibrate::{self, leak, Sequence};
use tt_quant::card::{batch_of, Card, SIDE};
use tt_quant::checkpoint;
use tt_quant::glimmer::{calibrator, costs, scores, Streamed};
use tt_quant::moments::{Index, Moments};
use tt_quant::refine::{refine, Host, Options};
use tt_quant::solve::{frontier, sensitivity, stored, Mix, Unit};
use tt_quant::stages::{Matrix, Stages, Whole};

const USAGE: &str = "\
tt-quant moments --data DIR [--model NAME] [--layers N] [--card N]
    What each matrix's inputs look like over DIR/calibration.jsonl, a file a layer in DIR/moments, going
    on from the first one missing. --layers: only the first N layers. --card: on card N (under
    /mnt/nvme/tt-lock.sh), for muse-glimmer-1.5.
tt-quant quantize --data DIR [--bank DIR] [--equalize] [--model NAME] [--layers N] [--formats LIST]
    Every matrix in BFP8, BFP4 and BFP2 (GPTQ against those moments, computed on the host where they
    are missing), into the bank. --formats: only these, as in bfp4,bfp2.
    --equalize: with outputs of a size put side by side first, which the other commands follow.
    --model: smollm2-1.7b-instruct (default) or muse-glimmer-1.5, read a layer at a time, which only
    moments, quantize, solve and export take so far. --layers: its first N layers, to time or try something.
tt-quant bench --data DIR [--bank DIR] [--held-out N] [--only TEXT | --checkpoint DIR]
    What each format and method costs, by kind of matrix, on the prompt set and on N sequences of
    DIR/held-out.jsonl (default 16). A row a line, and DIR/bench.jsonl. --only: rows whose name has TEXT.
    --checkpoint: what export or refine wrote there instead, by source too.
tt-quant solve --data DIR [--bank DIR] [--held-out N] [--text N]
    What each stored matrix costs in BFP4 and BFP2 over N calibration sequences (default 8; kept in
    BANK/sensitivity.json), and mixes from all BFP8 to all BFP2 scored as bench does.
    --model muse-glimmer-1.5: on both cards (under /mnt/nvme/tt-lock.sh all), against the model held in
    BFP8, a mix by its KL divergence alone. --minutes: stop after the first matrix past so many, for
    another call to go on from there: a card in use must not be interrupted.
tt-quant export --data DIR --out DIR --max-kl X | --target-gb X [--bank DIR]
    The smallest mix solve predicts under X nats, or the best that fits X GB, as a checkpoint
    and its quant_manifest.json. --model muse-glimmer-1.5: the BFP4 and BFP2 matrices alone, to be read
    over the model's own files.
tt-quant refine --data DIR --all FORMAT | --max-kl X | --target-gb X [--out DIR] [--bank DIR]
                [--equalize] [--align] [--tune STEPS] [--held-out N] [--card N] [--fold N]
    One mix (every matrix in FORMAT: bfp8, bfp4 or bfp2; or solve's, as export picks it) quantized
    again layer after layer, each against what the quantized layers before it give, and scored as
    bench does: a row, and a line of DIR/bench.jsonl. --align: towards the original products.
    --tune: each layer's rounding and norms then adjusted over STEPS steps. --out: as export.
    --card: its large products on card N (under /mnt/nvme/tt-lock.sh), the rest on the host. Needs
    --out, and leaves the scoring to bench --checkpoint. --fold: without the Nth of 24 parts of the
    calibration set, to see how far a score moves with it.

DIR is what crates/tt-quant/reference/calibration_set.py wrote. The bank is DIR/bank by default.
The weights are cargo xtask fetch-weights --model NAME's.";

struct Args {
    model: String,
    layers: Option<usize>,
    data: PathBuf,
    bank: PathBuf,
    held_out: usize,
    only: Option<String>,
    checkpoint: Option<PathBuf>,
    text: usize,
    equalize: bool,
    align: bool,
    tune: usize,
    all: Option<BfpFormat>,
    card: Option<u16>,
    fold: Option<usize>,
    out: Option<PathBuf>,
    formats: Vec<BfpFormat>,
    minutes: Option<f64>,
    max_kl: Option<f64>,
    target_gb: Option<f64>,
}

fn named(format: &str) -> Option<BfpFormat> {
    FORMATS.into_iter().find(|f| format_name(*f) == format)
}

fn args(mut rest: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        model: NAME.into(),
        layers: None,
        data: PathBuf::new(),
        bank: PathBuf::new(),
        held_out: 16,
        only: None,
        checkpoint: None,
        text: 8,
        equalize: false,
        align: false,
        tune: 0,
        all: None,
        card: None,
        fold: None,
        out: None,
        formats: FORMATS.to_vec(),
        minutes: None,
        max_kl: None,
        target_gb: None,
    };
    while let Some(flag) = rest.next() {
        match flag.as_str() {
            "--equalize" => {
                a.equalize = true;
                continue;
            }
            "--align" => {
                a.align = true;
                continue;
            }
            _ => {}
        }
        let value = rest.next().ok_or(format!("{flag} takes a value"))?;
        let bad = |e: String| format!("{flag} {value}: {e}");
        let number = || value.parse::<f64>().map_err(|e| bad(e.to_string()));
        let count = || value.parse::<usize>().map_err(|e| bad(e.to_string()));
        match flag.as_str() {
            "--data" => a.data = PathBuf::from(value),
            "--bank" => a.bank = PathBuf::from(value),
            "--out" => a.out = Some(PathBuf::from(value)),
            "--checkpoint" => a.checkpoint = Some(PathBuf::from(value)),
            "--model" => a.model = value,
            "--layers" => a.layers = Some(count()?),
            "--only" => a.only = Some(value),
            "--held-out" => a.held_out = count()?,
            "--text" => a.text = count()?,
            "--fold" => a.fold = Some(count()?),
            "--card" => a.card = Some(count()? as u16),
            "--tune" => a.tune = count()?,
            "--all" => a.all = Some(named(&value).ok_or(bad("no such format".into()))?),
            "--formats" => {
                let formats: Option<Vec<_>> = value.split(',').map(named).collect();
                a.formats = formats.ok_or(bad("no such format".into()))?;
            }
            "--minutes" => a.minutes = Some(number()?),
            "--max-kl" => a.max_kl = Some(number()?),
            "--target-gb" => a.target_gb = Some(number()?),
            _ => return Err(format!("no option {flag}\n\n{USAGE}")),
        }
    }
    if a.data.as_os_str().is_empty() {
        return Err(format!("--data is needed\n\n{USAGE}"));
    }
    if a.bank.as_os_str().is_empty() {
        a.bank = a.data.join("bank");
    }
    Ok(a)
}

fn main() {
    let mut argv = std::env::args().skip(1);
    let task = argv.next();
    let whole = |a: Args| match a.model.as_str() {
        NAME => Ok(a),
        other => Err(format!(
            "{other}: only moments, quantize, solve and export take it so far"
        )),
    };
    let done = match task.as_deref() {
        Some("moments") => args(argv).and_then(|a| on_model(&a, Task::Moments)),
        Some("quantize") => args(argv).and_then(|a| on_model(&a, Task::Quantize)),
        Some("bench") => args(argv).and_then(whole).and_then(|a| bench(&a)),
        Some("solve") => args(argv).and_then(|a| match a.model.as_str() {
            GLIMMER => solve_on_cards(&a),
            _ => whole(a).and_then(|a| solve(&a)),
        }),
        Some("refine") => args(argv).and_then(whole).and_then(|a| refined(&a)),
        Some("export") => args(argv).and_then(|a| match a.model.as_str() {
            GLIMMER => export_changed(&a),
            _ => whole(a).and_then(|a| export(&a)),
        }),
        _ => Err(USAGE.to_string()),
    };
    if let Err(e) = done {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

const NAME: &str = "smollm2-1.7b-instruct";

fn model(equalized: bool) -> Result<Llama<Flex>, String> {
    Llama::<Flex>::smollm2_1_7b_instruct(SMOLLM2_1_7B_INSTRUCT.layers, Precision::F32, &FlexDevice)
        .map(|(m, _)| if equalized { m.equalized() } else { m })
        .map_err(|e| e.to_string())
}

/// Tokens shared with the prompt set that count as a leak: more than a chat template's own.
const LEAK: usize = 24;

fn sequences(path: &Path, cases: &[Case]) -> Result<(Vec<Sequence>, String), String> {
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

const GLIMMER: &str = "muse-glimmer-1.5";

/// What takes any model, one held whole or not.
#[derive(Clone, Copy, PartialEq)]
enum Task {
    Moments,
    Quantize,
}

fn on_model(a: &Args, task: Task) -> Result<(), String> {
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
    let tokens = set.iter().map(|s| s.tokens.len()).sum();
    let of = (&*held.index.calibration, tokens);
    let bank = Bank::build(
        &a.bank,
        &a.model,
        model,
        to,
        &a.formats,
        of,
        a.equalize,
        |layer| {
            held.fill(model, set, layer + 1, &mut on)?;
            held.read(layer)
        },
    )?;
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

fn kinds<'a>(matrices: impl IntoIterator<Item = &'a Matrix>) -> Vec<&'static str> {
    let mut out = Vec::new();
    for m in matrices {
        if !out.contains(&m.kind) {
            out.push(m.kind);
        }
    }
    out
}

/// `n` sequences evenly over the file, so over its sources.
fn spread(set: &[Sequence], n: usize) -> Vec<Sequence> {
    let n = n.min(set.len());
    (0..n).map(|i| set[i * set.len() / n].clone()).collect()
}

fn sensitivity_file(a: &Args) -> PathBuf {
    a.bank.join("sensitivity.json")
}

/// The mixes scored, from all BFP8 to all BFP2.
const POINTS: usize = 16;

/// Matrices in BFP8, BFP4 and BFP2.
fn counts(mix: &Mix) -> [usize; 3] {
    FORMATS.map(|f| mix.formats.values().filter(|g| **g == f).count())
}

fn solve(a: &Args) -> Result<(), String> {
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
    let set = spread(&held_out, a.held_out);
    let matrices = model.matrices();
    let judge = Judge::new(&model, cases, &set);
    let mixes = frontier(&units);
    println!(
        "| GB | BFP8 / 4 / 2 | predicted KL | top-1 | top-5 | PCC (least) | KL | text top-1 |\n\
         |--:|---|--:|--:|--:|--:|--:|--:|"
    );
    for p in 0..=POINTS {
        let mix = &mixes[p * (mixes.len() - 1) / POINTS];
        let score = judge.score(&hold(&model, &matrices, &bank, |m| {
            Some((mix.formats[&m.stored], Method::Gptq))
        })?);
        let [eight, four, two] = counts(mix);
        println!(
            "| {:.3} | {eight} / {four} / {two} | {:.4} | {:.2}% | {:.2}% | {:.5} ({:.4}) | {:.4} | {:.2}% |",
            mix.bytes as f64 / 1e9,
            mix.predicted,
            100.0 * score.prompt_top1,
            100.0 * score.prompt_top5,
            score.prompt_pcc,
            score.prompt_pcc_least,
            score.held_out.kl,
            100.0 * score.held_out.top1,
        );
    }
    Ok(())
}

/// [`solve`] for Glimmer, on the two cards that hold it.
fn solve_on_cards(a: &Args) -> Result<(), String> {
    use burn_tt::mesh_pair::{attach_kmd, PairConfig};
    use tt_models::glimmer::traced::{card_storage, Ethernet, FIDELITY};

    let cases = &muse_glimmer_1_5::CASES;
    let depth = a.layers.unwrap_or(MUSE_GLIMMER_1_5.layers);
    let matrices = Streamed::muse_glimmer_1_5(depth)?.matrices();
    let bank = Bank::open(&a.bank)?;
    if let Some(m) = (matrices.iter()).find(|m| !bank.has(m, &[BfpFormat::Bfp4, BfpFormat::Bfp2])) {
        return Err(format!(
            "the bank lacks {} in BFP4 or BFP2: run quantize",
            m.name
        ));
    }
    let tokens = |set: Vec<Sequence>, n| -> Vec<Vec<i32>> {
        spread(&set, n).into_iter().map(|s| s.tokens).collect()
    };
    let text = tokens(
        sequences(&a.data.join("calibration.jsonl"), cases)?.0,
        a.text,
    );
    let held_out = tokens(
        sequences(&a.data.join("held-out.jsonl"), cases)?.0,
        a.held_out,
    );
    // A position in four, past the text's first ones.
    let rows = |text: &[Vec<i32>]| (0..text[0].len()).skip(3).step_by(4).collect::<Vec<_>>();
    let path = sensitivity_file(a);
    let kept: Vec<Unit> = match std::fs::read(&path) {
        Ok(kept) => serde_json::from_slice(&kept).map_err(|e| e.to_string())?,
        Err(_) => Vec::new(),
    };
    let base = Checkpoint::muse_glimmer_1_5(depth).map_err(|e| e.to_string())?;
    let devices = [0, 1].map(TtDevice::new);
    let config = PairConfig {
        fidelity: FIDELITY,
        ..PairConfig::default()
    };
    let _attached =
        attach_kmd(devices, burn_tt::TileChoice::All, config).map_err(|e| e.to_string())?;
    let storage = card_storage();
    burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
        let mut model = ShardedGlimmer::<burn_tt::Tt>::new(
            &MUSE_GLIMMER_1_5,
            depth,
            &base,
            &storage,
            &devices,
            std::sync::Arc::new(Ethernet),
        );
        let model = &mut model;
        let (on, at) = (&*text, rows(&text));
        let started = std::time::Instant::now();
        let all = stored(&matrices).len();
        let units = costs(
            model,
            &base,
            &bank,
            &matrices,
            &storage,
            on,
            &at,
            kept,
            |u| {
                let kept = serde_json::to_vec_pretty(u).map_err(|e| e.to_string())?;
                std::fs::write(&path, kept).map_err(|e| e.to_string())?;
                let spent = started.elapsed().as_secs_f64() / 60.0;
                match a.minutes {
                    Some(most) if spent > most && u.len() < all => Err(format!(
                        "stopped at {} of {all} matrices after {spent:.0} minutes: run it again",
                        u.len()
                    )),
                    _ => Ok(()),
                }
            },
        )?;
        let mixes = frontier(&units);
        let mixes: Vec<&Mix> = (0..=POINTS)
            .map(|p| &mixes[p * (mixes.len() - 1) / POINTS])
            .collect();
        let (on, at) = (&*held_out, rows(&held_out));
        let kl = scores(model, &base, &bank, &matrices, &storage, on, &at, &mixes);
        println!("| GB | BFP8 / 4 / 2 | predicted KL | KL |\n|--:|---|--:|--:|");
        for (mix, kl) in mixes.iter().zip(kl) {
            let [eight, four, two] = counts(mix);
            println!(
                "| {:.3} | {eight} / {four} / {two} | {:.4} | {kl:.4} |",
                mix.bytes as f64 / 1e9,
                mix.predicted
            );
        }
        Ok(())
    })
}

/// The mix `--max-kl` or `--target-gb` asks for.
fn chosen(a: &Args) -> Result<Mix, String> {
    let path = sensitivity_file(a);
    let kept = std::fs::read(&path).map_err(|e| format!("{}: {e}: run solve", path.display()))?;
    let units: Vec<Unit> = serde_json::from_slice(&kept).map_err(|e| e.to_string())?;
    let mut mixes = frontier(&units);
    let at = match (a.max_kl, a.target_gb) {
        (Some(x), None) => mixes.iter().rposition(|m| m.predicted <= x),
        (None, Some(x)) => mixes.iter().position(|m| m.bytes as f64 <= x * 1e9),
        _ => return Err("one of --max-kl and --target-gb".into()),
    };
    at.map(|i| mixes.swap_remove(i))
        .ok_or("no mix is that small".into())
}

/// `model` as a checkpoint in `out`.
fn write(
    out: &Path,
    model: &Llama<Flex>,
    formats: &BTreeMap<String, BfpFormat>,
    calibration: String,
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
    checkpoint::write(out, origin, file_name, model, formats)
}

fn export(a: &Args) -> Result<(), String> {
    let out = a.out.as_ref().ok_or("--out is needed")?;
    let mix = chosen(a)?;
    let bank = Bank::open(&a.bank)?;
    let model = model(bank.index.equalized)?;
    let held = hold(&model, &model.matrices(), &bank, |m| {
        Some((mix.formats[&m.stored], Method::Gptq))
    })?;
    write(out, &held, &mix.formats, bank.index.calibration)?;
    println!(
        "{}: matrices {:.3} GB, predicted KL {:.4}",
        out.display(),
        mix.bytes as f64 / 1e9,
        mix.predicted
    );
    Ok(())
}

/// [`export`] for Glimmer: the matrices that change alone, to be read over its own files.
fn export_changed(a: &Args) -> Result<(), String> {
    let out = a.out.as_ref().ok_or("--out is needed")?;
    let mix = chosen(a)?;
    let bank = Bank::open(&a.bank)?;
    let depth = a.layers.unwrap_or(MUSE_GLIMMER_1_5.layers);
    let matrices = Streamed::muse_glimmer_1_5(depth)?.matrices();
    let file_name = |name: &str| format!("model.language_model.{name}");
    checkpoint::write_changed(out, &bank, &matrices, file_name, &mix.formats)?;
    let [eight, four, two] = counts(&mix);
    println!(
        "{}: {eight} BFP8, {four} BFP4, {two} BFP2, matrices {:.3} GB, predicted KL {:.4}",
        out.display(),
        mix.bytes as f64 / 1e9,
        mix.predicted
    );
    Ok(())
}

/// Parts of the calibration set `--fold` can leave out.
const FOLDS: usize = 24;

fn refined(a: &Args) -> Result<(), String> {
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
    let held_out = spread(&held_out, a.held_out);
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
            let mix = chosen(a)?;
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
        write(out, &model, &formats, digest.clone())?;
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

fn bench(a: &Args) -> Result<(), String> {
    let cases = &smollm2_1_7b::CASES;
    let (set, _) = sequences(&a.data.join("held-out.jsonl"), cases)?;
    let set = spread(&set, a.held_out);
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
