//! `tt-quant`: a model's matrices quantized for the card, and what each format costs it.

mod cli;
mod tasks;

use cli::{args, Args, USAGE};
use tasks::cards::{export_changed, original, solve_on_cards, GLIMMER};
use tasks::prepare::{on_model, Task};
use tasks::whole::{bench, export, refined, solve, NAME};

fn main() {
    let mut argv = std::env::args().skip(1);
    let task = argv.next();
    let whole = |a: Args| match a.model.as_str() {
        NAME if a.prompts => Err("--prompts: bench scores this model's".into()),
        NAME => Ok(a),
        other => Err(format!(
            "{other}: only moments, quantize, solve and export take it so far"
        )),
    };
    let done = match task.as_deref() {
        Some("moments") => args(argv).and_then(|a| on_model(&a, Task::Moments)),
        Some("quantize") => args(argv).and_then(|a| on_model(&a, Task::Quantize)),
        Some("bench") => args(argv).and_then(whole).and_then(|a| bench(&a)),
        Some("original") => args(argv).and_then(|a| match a.model.as_str() {
            GLIMMER => original(&a),
            other => Err(format!("{other}: solve works it out by itself")),
        }),
        Some("solve") => args(argv).and_then(|a| match a.model.as_str() {
            GLIMMER => solve_on_cards(&a),
            _ => whole(a).and_then(|a| solve(&a)),
        }),
        Some("refine") => args(argv).and_then(whole).and_then(|a| refined(&a)),
        Some("export") => args(argv).and_then(|a| match a.model.as_str() {
            _ if a.prompts => Err("--prompts: a mix is chosen on held-out text".into()),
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
