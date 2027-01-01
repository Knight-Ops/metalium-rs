//! `cargo xtask check-features`: the builds that a check of the whole workspace does not make.
//!
//! Cargo joins the features that a build's packages ask of each other, so with the gates in it (`--workspace`) every
//! crate has the features the gates turn on, and code that needs one of them compiles whether or not it says so.

use std::time::Instant;

use crate::cmd;
use crate::ship::SHIPPABLE;
use crate::util::workspace_root;

/// Cargo's arguments for every build beside that of the shipped crates. One that no other check makes is one more line.
/// A feature that only `#[ignore]`s tests (`tt-models`' `weights`) compiles nothing new and needs none.
const BUILDS: &[&str] = &[
    "--package burn-tt-conformance --all-targets --features run,fusion",
    "--package burn-tt-conformance --all-targets --features reference-flex",
    // Two of its tests' files.
    "--package tt-serve --all-targets --features weights",
    // The program `glimmer-acceptance`.
    "--package tt-models --bins --features oracle",
    // The backend without its fusion, without `std`, and with the features that no shipped crate turns on.
    "--package burn-tt --all-targets --no-default-features",
    "--package burn-tt --all-targets --no-default-features --features fusion",
    "--package burn-tt --all-targets --no-default-features --features std,distributed",
    "--package burn-tt --all-targets --features distributed,profile",
    // The gates for the cards with the profile's in them (`cargo xtask silicon --profile`).
    "--package tt-tests --all-targets --features silicon,profile",
    // The gate that writes the push experiment's programs, with the experiment's firmware.
    "--package tt-tests --test probe_ttinsn_push --features silicon,ttinsn-experiment",
];

/// The shipped crates as a user builds them: no gate beside them, and no feature that only a gate turns on.
fn shipped() -> String {
    let crates: Vec<String> = SHIPPABLE.iter().map(|c| format!("--package {c}")).collect();
    crates.join(" ")
}

/// Lint each build, and document the shipped crates. All of them are tried, so one run names every one that fails.
pub fn check() -> Result<(), String> {
    let mut failed = Vec::new();
    for args in std::iter::once(shipped().as_str()).chain(BUILDS.iter().copied()) {
        println!("cargo clippy {args}");
        let started = Instant::now();
        let mut clippy = cmd::cargo();
        clippy
            .arg("clippy")
            .args(args.split_whitespace())
            .args(["--quiet", "--", "-D", "warnings"])
            .current_dir(workspace_root());
        match cmd::run(&mut clippy) {
            Ok(()) => println!("  ok in {:.0} s", started.elapsed().as_secs_f64()),
            Err(_) => failed.push(args.to_string()),
        }
    }
    // Their documentation too: a link to an item that only a gate's feature builds leads nowhere in it.
    println!("cargo doc {}", shipped());
    let mut doc = cmd::cargo();
    doc.arg("doc")
        .args(shipped().split_whitespace())
        .args(["--quiet", "--no-deps", "--document-private-items"])
        .env("RUSTDOCFLAGS", "-Dwarnings")
        .current_dir(workspace_root());
    if cmd::run(&mut doc).is_err() {
        failed.push(format!("(cargo doc) {}", shipped()));
    }
    if failed.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{} builds failed, by their arguments to `cargo clippy`:\n  {}",
        failed.len(),
        failed.join("\n  ")
    ))
}
