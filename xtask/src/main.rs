//! Build orchestration: fetching pinned specification inputs, generating the
//! tables `tt-isa` is built from, and the checks that keep those pins honest.
//!
//! `serde_json` is the one dependency. For a handful of calls it runs `curl`, `sha256sum` and `rustfmt` rather
//! than pulling an HTTP stack, a hash crate and a formatter into the workspace.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use cli::{Args, Command};

mod bench_diff;
mod burn_coverage;
mod burn_tests;
mod card_links;
mod cli;
mod cmd;
mod conformance;
mod features;
mod fetch;
mod fw_size;
mod gen_burn;
mod gen_cfg;
mod gen_isa;
mod json;
mod miri;
mod pin;
mod pipeline_report;
mod plan;
mod plan_score;
mod profile;
mod profile_diff;
mod quality;
mod ship;
mod silicon;
mod sim;
mod spec;
mod testrun;
mod toml;
mod util;

/// A task: what it accepts and what it does.
struct Task {
    command: Command,
    run: fn(&Args) -> Result<(), String>,
}

/// A task the overview describes in full: it takes no arguments, and the options `bare`.
const fn simple(
    name: &'static str,
    bare: &'static [&'static str],
    run: fn(&Args) -> Result<(), String>,
) -> Task {
    Task {
        command: Command {
            name,
            takes: 0..=0,
            valued: &[],
            bare,
            help: None,
        },
        run,
    }
}

const fn task(command: Command, run: fn(&Args) -> Result<(), String>) -> Task {
    Task { command, run }
}

/// Every task but the two that read their own arguments ([`run`]): `profile`, which has commands, and
/// `check-quality`, whose `--list` may have values.
const TASKS: &[Task] = &[
    simple("fetch-ttsim", &["--force"], |a| {
        fetch::fetch_ttsim(a.has("--force"))
    }),
    simple("fetch-spec", &["--force"], |a| {
        fetch::fetch_spec(a.has("--force"))
    }),
    simple("fetch-kmd", &["--force"], |a| {
        fetch::fetch_kmd(a.has("--force"))
    }),
    simple("fetch-mnist", &["--force"], |a| {
        fetch::fetch_mnist(a.has("--force"))
    }),
    task(
        Command {
            name: "fetch-weights",
            takes: 0..=0,
            valued: &["--model"],
            bare: &["--force"],
            help: None,
        },
        |a| fetch::fetch_weights(a.get("--model"), a.has("--force")),
    ),
    simple("fetch-burn-tests", &["--force"], |a| {
        fetch::fetch_burn_tests(a.has("--force"))
    }),
    simple("gen-cfg", &["--check"], |a| {
        gen_cfg::gen_cfg(a.has("--check"))
    }),
    simple("gen-isa", &["--check"], |a| {
        gen_isa::generate(a.has("--check"))
    }),
    simple("gen-burn-ops", &["--check"], |a| {
        gen_burn::generate(a.has("--check"))
    }),
    simple("burn-coverage", &["--check"], |a| {
        burn_coverage::run(a.has("--check"))
    }),
    simple("check-isa-sources", &[], |_| gen_isa::check_sources()),
    simple("check-no-sim-in-ship", &[], |_| {
        ship::check_no_sim_in_ship()
    }),
    simple("check-features", &[], |_| features::check()),
    simple("check-no-flex-in-backend", &[], |_| {
        ship::check_no_flex_in_backend()
    }),
    task(miri::COMMAND, miri::run),
    task(sim::COMMAND, sim::run),
    task(silicon::COMMAND, silicon::run),
    task(silicon::BENCH_COMMAND, silicon::bench),
    task(silicon::RESET_COMMAND, silicon::card_reset),
    task(conformance::COMMAND, conformance::run),
    task(bench_diff::COMMAND, bench_diff::run),
    task(plan::COMMAND, plan::run),
    task(plan::DIFF_COMMAND, plan::diff),
    task(plan::BUDGET_COMMAND, plan::budget),
    task(plan::FIT_COMMAND, plan::fit),
    task(plan::ESTIMATE_COMMAND, plan::estimate),
    task(plan_score::COMMAND, plan_score::run),
    task(profile_diff::COMMAND, profile_diff::run),
    task(fw_size::COMMAND, fw_size::run),
    task(pipeline_report::COMMAND, pipeline_report::run),
];

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let result = match args.next() {
        Some(name) => run(&name, args.collect()),
        None => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("xtask: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(name: &str, args: Vec<String>) -> Result<(), String> {
    let name = match name {
        "--help" | "-h" => return cli::print(&format!("{USAGE}\n")),
        "check-quality" => return quality::run(args.into_iter()),
        "profile" => return profile::run(args),
        "reset-cards" => "card-reset",
        name => name,
    };
    let task = TASKS
        .iter()
        .find(|t| t.command.name == name)
        .ok_or_else(|| format!("unknown task `{name}`\n\n{USAGE}"))?;
    if cli::asks_for_help(&args) {
        let help = task.command.help.unwrap_or_else(|| about(name));
        return cli::print(&format!("{}\n", help.trim_end()));
    }
    (task.run)(&task.command.parse(args)?)
}

/// The overview's lines on the task `name`.
fn about(name: &str) -> &'static str {
    let starts = |line: &str| line.starts_with("  ") && !line.starts_with("   ");
    let named = |line: &str| starts(line) && line.split_whitespace().next() == Some(name);
    let mut at = 0;
    let mut from = None;
    for line in USAGE.split_inclusive('\n') {
        if from.is_some() && starts(line) {
            break;
        }
        if named(line) {
            from = Some(at);
        }
        at += line.len();
    }
    from.map_or("", |from| &USAGE[from..at])
}

const USAGE: &str = "\
usage: cargo xtask <task>       `cargo xtask <task> --help` says what it takes

tasks:
  fetch-ttsim [--force]   download the pinned libttsim builds into vendor/
  fetch-spec [--force]    download the pinned ISA specification tree into vendor/
                          and verify it against the pinned content digest
  fetch-kmd [--force]     download the pinned tt-kmd ioctl.h into vendor/; this is
                          the driver ABI tt-kmd binds, not a specification
  fetch-mnist [--force]   download MNIST into vendor/mnist/, decompressed and
                          verified against the pinned hashes; tt-mnist and
                          the training gates read it
  fetch-weights [--model <name>] [--force]
                          download the pinned pretrained weights (resnet18,
                          vit-tiny, smollm2-135m, smollm2-1.7b-instruct) and test
                          images (images) into vendor/weights/<name>/ and verify
                          each against its pinned length and SHA-256; tt-models
                          reads them. The larger checkpoints (qwen3.5-4b,
                          nemotron-3.5-bolt-e4b, moss-image-base,
                          inkling-2-mini, qwen4-35b-a3b, muse-glimmer-1.5) are
                          fetched only when named with --model
  fetch-burn-tests [--force]
                          download Burn's backend test suite (the pinned tag's
                          crates/burn-backend-tests/tests) into
                          vendor/burn-backend-tests/ and verify it against the
                          pinned content digest; burn-tt-conformance runs it
  gen-cfg [--check]      regenerate tt-isa's backend-configuration field table
                          from the pinned cfg_defines.h; --check fails if the
                          committed file is out of date rather than rewriting it
  gen-isa [--check]       regenerate tt-isa's instruction table from the pinned
                          Bits32.py, cross-checked against the specification's
                          syntax blocks; --check fails if the committed file is
                          out of date rather than rewriting it
  gen-burn-ops [--check]
                          regenerate burn-tt's native dispatch and unsupported
                          operations from the pinned burn-backend source;
                          --check fails if the committed file is out of date
  burn-coverage [--check]
                          regenerate docs/guide/burn-op-coverage.md: each Burn
                          trait method native, composed or unsupported, with a
                          disposition for every unsupported one; --check also
                          fails on a missing or stale disposition
  check-isa-sources       parse the pinned Bits32.py and report what it holds,
                          without generating anything
  check-features          clippy on the builds that a check of the whole workspace does
                          not make: the shipped crates by themselves, and the crates
                          with the features listed in xtask/src/features.rs
  check-no-flex-in-backend assert burn-tt has no Flex dependency, including tests
  check-no-sim-in-ship    assert tt-ttsim is absent from shippable dependency graphs
  check-quality [--tighten | --list [<crate>]...]
                          each crate's lint allowances, environment reads, panics,
                          undocumented unsafe and file lengths against the ceilings in
                          xtask/quality-ratchet.toml, and dead references in the
                          documentation; `cargo xtask check-quality --help`
  miri [options]          the unit tests that prove the workspace's `unsafe` code,
                          under Miri; `cargo xtask miri --help` for options
  sim [options]           run the workspace's tests on the simulator, many at a
                          time; `cargo xtask sim --help` for options
  silicon [options]       run the silicon suite one test per process, with an
                          fsync'd log; `cargo xtask silicon --help` for options
  conformance [options]   Burn's own backend tests against burn-tt on the simulator,
                          one test per process, compared with the expected-failures
                          list; `cargo xtask conformance --help` for options
  bench [options]         the firmware benchmarks on silicon (release, ignored
                          tests included), collected into target/silicon/bench/;
                          `cargo xtask bench --help`
  card-reset [--dry-run]  reset the cards the job's card lock holds (TT_LOCK_PCI,
                          set by tt-lock.sh 0|1|all) and no other, in one tt-smi call;
                          under the lock of both, then check that their links' four
                          ends expect TT-link sequence 0 (resets again, at most twice)
  bench-diff <before.jsonl> <after.jsonl>
                          two bench collections side by side, each result's
                          ratio and whether it moved past its own spread
  plan --filter <test> [options]
                          build a model's traces on dummy cards (tt-dummy), no
                          card touched, and write each trace's ops, footprint and
                          digest to target/plan/<run>/; `cargo xtask plan --help`
  plan-diff <before> <after>
                          two plans op by op, then each trace's totals
  plan-budget [--config <name>]...
                          plan each configuration of xtask/trace-budgets.tsv and
                          check its traces' size against the limits there
  plan-fit --plan <dir> --profile <dir>
                          fit a plan's cost estimate to a card profile's ops.tsv
  plan-score --plan <dir> --profile <dir>
                          how far a plan's estimates are from a card's profile,
                          by class of op; --misses: the changes past estimates
                          got wrong, and whether a model does better
  plan-estimate --cost <file> <plan>...
                          plans' traces estimated with a plan-fit file, side by side
  profile <command> [options]
                          questions to a TT_PROFILE profile: its traces, the ops
                          that take longest, one op, or rows of its files;
                          `cargo xtask profile --help` for its commands
  profile-diff <A dir> <B dir>
                          two TT_PROFILE profiles, trace by trace: the time a
                          replay takes with the time before it, where the
                          difference sits, and the ops replaced or changed
  fw-size [options]       each firmware image's bytes against its slot in every
                          shipped feature set, and the B mover's hot path;
                          `cargo xtask fw-size --help`
  pipeline-report <profile dir> [options]
                          a decode step's products unit against unit from a
                          TT_PROFILE_DETAIL=pipeline profile: slowest and mean
                          unit, an even and a rate-weighted re-deal, and what
                          explains the spread; `cargo xtask pipeline-report --help`";

#[cfg(test)]
mod tests {
    use super::*;

    /// The overview lists the tasks there are, each once, and no other.
    #[test]
    fn the_overview_is_of_every_task() {
        let mut have: Vec<&str> = TASKS.iter().map(|t| t.command.name).collect();
        have.extend(["profile", "check-quality"]);
        let mut told: Vec<&str> = USAGE
            .lines()
            .filter(|l| l.starts_with("  ") && !l.starts_with("   "))
            .filter_map(|l| l.split_whitespace().next())
            .collect();
        have.sort_unstable();
        told.sort_unstable();
        assert_eq!(have, told);
    }

    /// Every option a task takes is in what its `--help` prints, or in the help that one names.
    #[test]
    fn help_names_every_option() {
        for t in TASKS {
            let c = &t.command;
            let help = c.help.unwrap_or_else(|| about(c.name));
            assert!(help.contains(c.name), "{}: {help}", c.name);
            let named = TASKS
                .iter()
                .filter(|t| help.contains(&format!("xtask {} --help`", t.command.name)))
                .filter_map(|t| t.command.help);
            let help: String = named.chain([help]).collect();
            for option in c.valued.iter().chain(c.bare) {
                assert!(help.contains(option), "{} {option}: {help}", c.name);
            }
        }
        assert!(about("gen-cfg").ends_with("rather than rewriting it\n"));
    }
}
