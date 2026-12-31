//! `tt-quant`: a model's matrices quantized for the card, and what each format costs it.

#![forbid(unsafe_code)]

mod cli;
mod models;
mod tasks;

use cli::{args, Args, USAGE};
use models::{HostModel, Model};
use tasks::cards::{export_changed, original, solve_on_cards};
use tasks::prepare::{moments, quantize};
use tasks::whole::{bench, export, refined, solve};

fn main() {
    if let Err(e) = run(std::env::args().skip(1)) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run(mut argv: impl Iterator<Item = String>) -> Result<(), String> {
    let task: fn(&Args) -> Result<(), String> = match argv.next().as_deref() {
        Some("moments") => moments,
        Some("quantize") => quantize,
        Some("bench") => |a| bench(a, whole(a)?),
        Some("original") => |a| match a.model {
            Model::Glimmer => original(a),
            Model::Host(m) => Err(format!("{}: solve works it out by itself", m.name)),
        },
        Some("solve") => |a| match a.model {
            Model::Glimmer => solve_on_cards(a),
            Model::Host(_) => solve(a, whole(a)?),
        },
        Some("refine") => |a| refined(a, whole(a)?),
        Some("export") => |a| match a.model {
            _ if a.prompts => Err("--prompts: a mix is chosen on held-out text".into()),
            Model::Glimmer => export_changed(a),
            Model::Host(m) => export(a, m),
        },
        _ => return Err(USAGE.into()),
    };
    task(&args(argv)?)
}

/// The model of a task that scores one held whole, on held-out text.
fn whole(a: &Args) -> Result<&'static HostModel, String> {
    match a.model {
        Model::Host(_) if a.prompts => Err("--prompts: bench scores this model's".into()),
        Model::Host(m) => Ok(m),
        Model::Glimmer => Err(format!(
            "{}: only moments, quantize, solve and export take it so far",
            a.model.name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Before a file is read.
    #[test]
    fn a_task_refuses_the_model_it_does_not_take() {
        let glimmer = "--model muse-glimmer-1.5";
        for (line, why) in [
            ("".into(), "tt-quant moments --data"),
            ("tune --data d".into(), "tt-quant moments --data"),
            (format!("bench --data d {glimmer}"), "take it so far"),
            (format!("refine --data d {glimmer}"), "take it so far"),
            ("original --data d".into(), "solve works it out by itself"),
            ("solve --data d --prompts".into(), "bench scores"),
            ("bench --data d --prompts".into(), "bench scores"),
            ("export --data d --prompts".into(), "on held-out text"),
            (
                format!("export --data d --prompts {glimmer}"),
                "on held-out text",
            ),
            (
                format!("quantize --data d --equalize {glimmer}"),
                "Glimmer's layers",
            ),
        ] {
            let refused = run(line.split_whitespace().map(String::from)).unwrap_err();
            assert!(refused.contains(why), "{line}: {refused}");
        }
    }
}
