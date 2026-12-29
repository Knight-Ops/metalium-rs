//! The tasks of Muse Glimmer, which no host holds whole.

use std::path::PathBuf;

use burn_flex::{Flex, FlexDevice};
use burn_tt::TtDevice;
use tt_layout::bfp::BfpFormat;
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::{Glimmer, MUSE_GLIMMER_1_5};
use tt_models::llama::Precision;
use tt_models::prompt_sets::muse_glimmer_1_5;
use tt_quant::bank::Bank;
use tt_quant::checkpoint;
use tt_quant::glimmer::{self, costs, every_fourth, Asked, Original, Scorer};
use tt_quant::solve::{frontier, stored, Unit};

use super::mixes::{chosen, describe, scores, search, sensitivity_file};
use super::texts::{held_out, sequences, spread};
use crate::cli::Args;

pub(crate) const GLIMMER: &str = "muse-glimmer-1.5";

/// What Glimmer's mixes are scored on: the held-out texts, or its prompt set.
fn asked(a: &Args) -> Result<Asked, String> {
    let cases = &muse_glimmer_1_5::CASES;
    if a.prompts {
        return Ok(Asked::cases(cases));
    }
    let text = held_out(a, cases)?;
    Ok(Asked::spread(text.into_iter().map(|s| s.tokens).collect()))
}

/// The original Glimmer's answers to them, which [`solve_on_cards`] holds mixes to.
pub(crate) fn original(a: &Args) -> Result<(), String> {
    let depth = a.layers.unwrap_or(MUSE_GLIMMER_1_5.layers);
    let asked = asked(a)?;
    let file = original_file(a);
    if Original::open(&file, &asked, depth).is_some() {
        return Ok(());
    }
    let (model, _) = Glimmer::<Flex>::muse_glimmer_1_5(0, Precision::F32, &FlexDevice)
        .map_err(|e| e.to_string())?;
    let layer = |l| {
        eprintln!("layer {l}");
        Glimmer::<Flex>::muse_glimmer_1_5_layer(l, Precision::F32, &FlexDevice).map(|(l, _)| l)
    };
    Original::write(&file, &asked, &model, depth, layer)
}

fn original_file(a: &Args) -> PathBuf {
    a.bank.join(if a.prompts {
        "prompts.safetensors"
    } else {
        "original.safetensors"
    })
}

/// [`solve`] for Glimmer, on the two cards that hold it.
pub(crate) fn solve_on_cards(a: &Args) -> Result<(), String> {
    use burn_tt::mesh_pair::{attach_kmd, PairConfig};
    use tt_models::glimmer::traced::{card_storage, TracedTexts, FIDELITY};
    use tt_models::parallel::RingLink;

    let cases = &muse_glimmer_1_5::CASES;
    let depth = a.layers.unwrap_or(MUSE_GLIMMER_1_5.layers);
    let matrices = glimmer::matrices(depth);
    let bank = Bank::open(&a.bank)?;
    if let Some(m) = (matrices.iter()).find(|m| !bank.has(m, &[BfpFormat::Bfp4, BfpFormat::Bfp2])) {
        return Err(format!(
            "the bank lacks {} in BFP4 or BFP2: run quantize",
            m.name
        ));
    }
    let (text, _) = sequences(&a.data.join("calibration.jsonl"), cases)?;
    let text = spread(&text, a.text).into_iter().map(|s| s.tokens);
    let text: Vec<Vec<i32>> = text.collect();
    let original = Original::open(&original_file(a), &asked(a)?, depth);
    let original =
        original.ok_or("the original's answers to these texts are missing: run original")?;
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
        let model = ShardedGlimmer::<burn_tt::Tt>::new(
            &MUSE_GLIMMER_1_5,
            depth,
            &base,
            &storage,
            &devices,
            std::sync::Arc::new(RingLink),
        );
        let texts = |tokens: usize, rows: &[usize]| {
            TracedTexts::new(&model, tokens, rows).map_err(|e| e.to_string())
        };
        let started = std::time::Instant::now();
        let in_time = |done: &str| {
            let spent = started.elapsed().as_secs_f64() / 60.0;
            match a.minutes {
                Some(most) if spent > most => Err(format!(
                    "stopped at {done} after {spent:.0} minutes: run it again"
                )),
                _ => Ok(()),
            }
        };
        let all = stored(&matrices).len();
        let units = costs(
            &mut texts(text[0].len(), &every_fourth(text[0].len()))?,
            &base,
            &bank,
            &matrices,
            &text,
            kept,
            |u| {
                let kept = serde_json::to_vec_pretty(u).map_err(|e| e.to_string())?;
                std::fs::write(&path, kept).map_err(|e| e.to_string())?;
                if u.len() < all {
                    in_time(&format!("{} of {all} matrices", u.len()))?;
                }
                Ok(())
            },
        )?;
        let mixes = frontier(&units);
        let asked = &original.asked;
        let tokens: Vec<&[i32]> = asked.text.iter().map(Vec::as_slice).collect();
        let mut scores = scores(a, &units, &tokens)?;
        let mut done = scores.kept().len();
        let mut reads = texts(asked.text[0].len(), &asked.rows)?;
        let mut scorer = Scorer::new(&mut reads, &base, &bank, &matrices, &original);
        search(a, &mixes, &mut scores, |mix| {
            in_time(&format!("{done} mixes"))?;
            done += 1;
            scorer.score(mix)
        })
    })
}

/// [`export`] for Glimmer: the matrices that change alone, to be read over its own files.
pub(crate) fn export_changed(a: &Args) -> Result<(), String> {
    let out = a.out.as_ref().ok_or("--out is needed")?;
    let matrices = glimmer::matrices(a.layers.unwrap_or(MUSE_GLIMMER_1_5.layers));
    let (mix, kept) = chosen(a, &muse_glimmer_1_5::CASES, &matrices)?;
    let bank = Bank::open(&a.bank)?;
    let file_name = |name: &str| format!("model.language_model.{name}");
    checkpoint::write_changed(out, &bank, &matrices, file_name, &mix.formats, kept.clone())?;
    describe(out, &mix, &kept);
    Ok(())
}
