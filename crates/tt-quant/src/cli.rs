//! The command line.

use std::path::PathBuf;

use tt_layout::bfp::BfpFormat;
use tt_quant::bank::{format_name, FORMATS};
use tt_quant::goal::Goal;

use crate::models::{Model, SMOLLM2};

pub(super) const USAGE: &str = "\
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
tt-quant original --model muse-glimmer-1.5 --data DIR [--bank DIR] [--held-out N | --prompts]
    What the original model answers to N texts of DIR/held-out.jsonl, on the host, for solve.
    --prompts: to the model's prompt set, for solve --prompts.
tt-quant solve --data DIR [GOAL] [--model NAME] [--bank DIR] [--held-out N | --prompts] [--text N]
               [--minutes X]
    What each stored matrix costs in BFP4 and BFP2 over N calibration sequences (default 8; kept in
    BANK/sensitivity.json), what mixes from all BFP8 to all BFP2 keep of the original model on N texts
    of DIR/held-out.jsonl (default 16, Glimmer's 32; kept in BANK/scores.json), and the smallest that
    meets GOAL. Another goal measures only what is missing.
    --model muse-glimmer-1.5: on both cards (under /mnt/nvme/tt-lock.sh all). --minutes: stop after the
    first matrix or mix past so many, for another call to go on from there: a card in use must not be
    interrupted. --prompts: mixes held to the prompt set the model's own gate scores (kept in
    BANK/prompt-scores.json), which export does not choose by.
tt-quant export --data DIR --out DIR [GOAL | --target-gb X] [--model NAME] [--bank DIR]
    The mix solve found for GOAL, or the best that fits X GB, as a checkpoint and its
    quant_manifest.json, which has the goal and what was measured. --model muse-glimmer-1.5: the BFP4
    and BFP2 matrices alone, to be read over the model's own files.
tt-quant refine --data DIR [--all FORMAT | GOAL | --target-gb X] [--out DIR] [--bank DIR]
                [--equalize] [--align] [--tune STEPS] [--held-out N] [--card N] [--fold N]
    One mix (every matrix in FORMAT: bfp8, bfp4 or bfp2; or solve's, as export picks it) quantized
    again layer after layer, each against what the quantized layers before it give, and scored as
    bench does: a row, and a line of DIR/bench.jsonl. --align: towards the original products.
    --tune: each layer's rounding and norms then adjusted over STEPS steps. --out: as export.
    --card: its large products on card N (under /mnt/nvme/tt-lock.sh), the rest on the host. Needs
    --out, and leaves the scoring to bench --checkpoint. --fold: without the Nth of 24 parts of the
    calibration set, to see how far a score moves with it.

GOAL is any of these, all of which a mix must meet, measured whole on text the calibration never saw:
    --min-pcc X    the mean correlation of the logits with the original's (default 0.995)
    --min-top1 X   the share of positions whose likeliest token is the original's, as 0.95
    --max-kl X     the mean KL divergence from the original's next-token distribution, in nats

DIR is what crates/tt-quant/reference/calibration_set.py wrote. The bank is DIR/bank by default.
The weights are cargo xtask fetch-weights --model NAME's.";

pub(super) struct Args {
    pub(super) model: Model,
    pub(super) layers: Option<usize>,
    pub(super) data: PathBuf,
    pub(super) bank: PathBuf,
    /// The held-out texts to score on, or with `prompts` the model's prompt set.
    pub(super) held_out: usize,
    pub(super) prompts: bool,
    pub(super) only: Option<String>,
    pub(super) checkpoint: Option<PathBuf>,
    pub(super) text: usize,
    pub(super) equalize: bool,
    pub(super) align: bool,
    pub(super) tune: usize,
    pub(super) all: Option<BfpFormat>,
    pub(super) card: Option<u16>,
    pub(super) fold: Option<usize>,
    pub(super) out: Option<PathBuf>,
    pub(super) formats: Vec<BfpFormat>,
    pub(super) minutes: Option<f64>,
    /// If any of its limits was given; the others are then the usual ones.
    pub(super) goal: Option<Goal>,
    pub(super) target_gb: Option<f64>,
}

fn named(format: &str) -> Option<BfpFormat> {
    FORMATS.into_iter().find(|f| format_name(*f) == format)
}

fn goal(a: &mut Args) -> &mut Goal {
    a.goal.get_or_insert_default()
}

pub(super) fn args(mut rest: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        model: Model::Host(&SMOLLM2),
        layers: None,
        data: PathBuf::new(),
        bank: PathBuf::new(),
        held_out: 0,
        prompts: false,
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
        goal: None,
        target_gb: None,
    };
    let mut held_out = None;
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
            "--prompts" => {
                a.prompts = true;
                continue;
            }
            _ => {}
        }
        let value = rest.next().ok_or_else(|| format!("{flag} takes a value"))?;
        let bad = |e: String| format!("{flag} {value}: {e}");
        let number = || value.parse::<f64>().map_err(|e| bad(e.to_string()));
        let share = || match number()? {
            x if (0.0..=1.0).contains(&x) => Ok(x),
            _ => Err(bad("a share from 0 to 1, as 0.99".into())),
        };
        let count = || value.parse::<usize>().map_err(|e| bad(e.to_string()));
        match flag.as_str() {
            "--data" => a.data = PathBuf::from(value),
            "--bank" => a.bank = PathBuf::from(value),
            "--out" => a.out = Some(PathBuf::from(value)),
            "--checkpoint" => a.checkpoint = Some(PathBuf::from(value)),
            "--model" => {
                a.model =
                    Model::named(&value).ok_or_else(|| format!("no model {value}\n\n{USAGE}"))?;
            }
            "--layers" => a.layers = Some(count()?),
            "--only" => a.only = Some(value),
            "--held-out" => held_out = Some(count()?),
            "--text" => match count()? {
                0 => return Err(bad("costs are measured over at least one".into())),
                n => a.text = n,
            },
            "--fold" => a.fold = Some(count()?),
            "--card" => a.card = Some(value.parse::<u16>().map_err(|e| bad(e.to_string()))?),
            "--tune" => a.tune = count()?,
            "--all" => a.all = Some(named(&value).ok_or_else(|| bad("no such format".into()))?),
            "--formats" => {
                let formats: Option<Vec<_>> = value.split(',').map(named).collect();
                a.formats = formats.ok_or_else(|| bad("no such format".into()))?;
            }
            "--minutes" => a.minutes = Some(number()?),
            "--min-pcc" => goal(&mut a).pcc = share()?,
            "--min-top1" => goal(&mut a).top1 = share()?,
            "--max-kl" => goal(&mut a).kl = number()?,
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
    if a.prompts && held_out.is_some() {
        return Err("--prompts scores the prompt set, --held-out other texts: one of them".into());
    }
    a.held_out = held_out.unwrap_or_else(|| a.model.held_out());
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(line: &str) -> Result<Args, String> {
        args(line.split_whitespace().map(String::from))
    }

    #[test]
    fn what_is_not_given_is_the_usual() {
        let a = of("--data d").unwrap();
        assert_eq!((a.model.name(), a.held_out), (SMOLLM2.name, 16));
        assert_eq!((a.bank, a.goal), (PathBuf::from("d/bank"), None));
        let a = of("--model muse-glimmer-1.5 --data d --bank b --max-kl 0.1").unwrap();
        assert_eq!((a.held_out, a.bank), (32, PathBuf::from("b")));
        let goal = a.goal.unwrap();
        assert_eq!((goal.kl, goal.pcc), (0.1, Goal::default().pcc));
    }

    #[test]
    fn what_cannot_be_meant_is_refused() {
        for (line, why) in [
            ("", "--data is needed"),
            ("--data", "--data takes a value"),
            ("--data d --model gpt", "no model gpt"),
            ("--data d --prompts --held-out 4", "one of them"),
            ("--data d --formats bfp4,bf16", "no such format"),
            ("--data d --min-pcc 99", "a share from 0 to 1"),
            ("--data d --fast yes", "no option --fast"),
        ] {
            let refused = of(line).err().unwrap_or_default();
            assert!(refused.contains(why), "{line}: {refused}");
        }
    }

    #[test]
    fn a_number_past_every_card_is_not_card_0() {
        assert_eq!(of("--data d --card 1").unwrap().card, Some(1));
        for card in ["65536", "-1", "one"] {
            assert!(of(&format!("--data d --card {card}")).is_err(), "{card}");
        }
    }
}
