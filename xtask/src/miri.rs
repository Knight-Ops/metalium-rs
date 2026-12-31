//! `cargo xtask miri`: the unit tests that prove the workspace's `unsafe` code, under Miri.
//!
//! Miri interprets a test and stops at the first access the language does not define: a pointer used after another
//! borrow ended it, memory read before it is written, a data race. It has no card, no simulator and no foreign
//! functions, and it is hundreds of times slower than the machine, so it runs the tests named here ([`PROVED`]), not
//! the workspace's.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command as Process, Stdio};
use std::time::Instant;

use crate::cli::{Args, Command};
use crate::cmd;
use crate::pin::MIRI_TOOLCHAIN;
use crate::util::workspace_root;

pub const COMMAND: Command = Command {
    name: "miri",
    takes: 0..=0,
    valued: &["--package", "--toolchain"],
    bare: &["--if-installed", "--list", "--print-toolchain"],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask miri [options]

  Runs the unit tests that prove the workspace's `unsafe` code under Miri, each
  under both of its models of borrows (Stacked Borrows and Tree Borrows) and
  over several orders of the threads. The tests are listed in PROVED, in
  xtask/src/miri.rs; a filter there that matches no test fails the run. Needs
  the nightly toolchain pinned in PINS.toml, which nothing else uses, and says
  how to install it. Touches no card and no simulator.

  --package P           only this package's tests; repeatable
  --list                print the tests' filters, and why the other crates with
                        `unsafe` code have none, and exit
  --if-installed        without the toolchain take the plain `nightly`, and
                        without Miri there too say so and succeed (the git hook)
  --toolchain NAME      an installed toolchain to use in place of the pinned one
  --print-toolchain     print the pinned toolchain's name and exit";

/// Unit tests (`--lib`) of one package, by the parts of their names that select them.
struct Proved {
    package: &'static str,
    /// Each with what its tests prove.
    filters: &'static [(&'static str, &'static str)],
}

/// Every test Miri runs. New `unsafe` code that keeps a pointer past the expression that made it needs one.
const PROVED: &[Proved] = &[
    // Its mappings of the card and of pinned memory need the driver, or files Miri cannot map.
    Proved {
        package: "tt-kmd",
        filters: &[(
            "ioctl::tests::mappings_",
            "the driver's answer is read from the bytes it wrote",
        )],
    },
    Proved {
        package: "tt-kernels",
        filters: &[
            (
                "mesh::workers::",
                "a job borrows its caller's data on another thread until the call returns",
            ),
            (
                "mesh::in_turns::",
                "a mesh and its cards' engines reach one session in turns",
            ),
            (
                "trace::sections::",
                "a trace's entries are read and written as bytes",
            ),
        ],
    },
    Proved {
        package: "burn-tt",
        filters: &[(
            "mesh_group::card::",
            "a group of cards, its buffers and the threads that take turns at them",
        )],
    },
];

/// Every other crate with `unsafe` blocks, and why Miri runs none of its tests.
const NOT_PROVED: &[(&str, &str)] = &[
    (
        "mflashkv",
        "its `unsafe` is the io_uring submission-queue push, which needs a real io_uring ring",
    ),
    (
        "tt-firmware",
        "it runs on the card's RISC-V cores, on registers and L1 at fixed addresses",
    ),
    (
        "tt-models",
        "its `unsafe` code maps files and advises the kernel on them",
    ),
    (
        "tt-nvme-kv",
        "its `unsafe` reaches staging host memory through the card's DMA, which needs a card",
    ),
    (
        "tt-quant",
        "`gemm` multiplies on rayon's threads, whose `crossbeam-epoch` breaks Stacked Borrows",
    ),
    ("tt-ttsim", "it forks, and calls the simulator's library"),
    ("tt-ttsim-sys", "it loads and calls the simulator's library"),
];

/// The two models of what a borrow allows. Neither accepts all that the other does.
const MODELS: [(&str, &str); 2] = [
    ("Stacked Borrows", ""),
    ("Tree Borrows", "-Zmiri-tree-borrows "),
];

/// A run of its own for each seed: another order of the threads, and other addresses.
const SEEDS: &str = "-Zmiri-many-seeds=0..8";

pub fn run(args: &Args) -> Result<(), String> {
    if args.has("--print-toolchain") {
        println!("{MIRI_TOOLCHAIN}");
        return Ok(());
    }
    if args.has("--list") {
        print!("{}", listing());
        return Ok(());
    }
    let selected = selected(&args.all("--package").collect::<Vec<_>>())?;
    let mut toolchain = args.get("--toolchain").unwrap_or(MIRI_TOOLCHAIN);
    if let Err(missing) = has_miri(toolchain) {
        if !args.has("--if-installed") {
            return Err(missing);
        }
        if has_miri("nightly").is_err() {
            println!("skipped: {missing}");
            return Ok(());
        }
        println!("with the installed nightly: {toolchain}, which CI runs, is not here");
        toolchain = "nightly";
    }
    let root = workspace_root();
    for p in selected {
        for (model, flag) in MODELS {
            let started = Instant::now();
            println!("{} under {model}", p.package);
            prove(&root, toolchain, p, flag)
                .map_err(|e| format!("{} under {model}: {e}", p.package))?;
            println!("ok in {:.0} s", started.elapsed().as_secs_f64());
        }
    }
    Ok(())
}

fn selected(packages: &[&str]) -> Result<Vec<&'static Proved>, String> {
    for p in packages {
        if !PROVED.iter().any(|q| q.package == *p) {
            return Err(format!(
                "Miri runs no test of {p}; `cargo xtask miri --list` says which it runs"
            ));
        }
    }
    let all = PROVED.iter();
    Ok(all
        .filter(|p| packages.is_empty() || packages.contains(&p.package))
        .collect())
}

/// `toolchain` is installed with what Miri needs, or how to install it. Asked of `rustup` without running the toolchain,
/// which could install it.
fn has_miri(toolchain: &str) -> Result<(), String> {
    let asked = cmd::text(
        Process::new("rustup")
            .args(["component", "list", "--installed", "--toolchain", toolchain])
            .env("RUSTUP_AUTO_INSTALL", "0"),
    );
    let has = |c: &str| {
        asked
            .as_ref()
            .is_ok_and(|a| a.lines().any(|l| l.starts_with(c)))
    };
    if has("miri") && has("rust-src") {
        return Ok(());
    }
    Err(format!(
        "Miri needs a toolchain of its own; install it with\n  \
         rustup toolchain install {toolchain} --profile minimal --component miri,rust-src"
    ))
}

/// Run `p`'s tests under Miri with `model`'s flag; every filter must have matched a test.
fn prove(root: &Path, toolchain: &str, p: &Proved, model: &str) -> Result<(), String> {
    // `rustup run`, as this program's own cargo has set the workspace's toolchain in the environment.
    let mut miri = Process::new("rustup");
    miri.args(["run", toolchain, "cargo", "miri", "test"])
        .args(["-p", p.package, "--lib", "--"])
        .args(p.filters.iter().map(|(f, _)| f))
        .env("MIRIFLAGS", format!("{model}{SEEDS}"))
        .env("RUSTUP_AUTO_INSTALL", "0")
        .current_dir(root)
        .stderr(Stdio::inherit());
    let out = miri.output().map_err(|e| format!("rustup: {e}"))?;
    let said = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() {
        // The runs of the seeds write at the same time, so their lines are mixed.
        let _ = std::io::stdout().write_all(&out.stdout);
        return Err("Miri found an error, or a test failed; it is above".into());
    }
    match unmatched(p, &said) {
        None => Ok(()),
        Some(f) => Err(format!(
            "no test matches {f:?}: correct PROVED in xtask/src/miri.rs"
        )),
    }
}

/// The first filter of `p` that selected none of the tests named in `said`.
fn unmatched(p: &Proved, said: &str) -> Option<&'static str> {
    let filters = p.filters.iter().map(|(f, _)| *f);
    filters
        .into_iter()
        .find(|f| !said.contains(&format!("test {f}")))
}

fn listing() -> String {
    let mut s = String::new();
    for p in PROVED {
        for (filter, proves) in p.filters {
            s += &format!("{} {filter}\n    {proves}\n", p.package);
        }
    }
    s += "\nwith `unsafe` code and no test under Miri:\n";
    for (package, why) in NOT_PROVED {
        s += &format!("{package}\n    {why}\n");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_unsafe_blocks(dir: &Path) -> bool {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return false;
        };
        entries.map(|e| e.unwrap().path()).any(|at| {
            if at.is_dir() {
                return has_unsafe_blocks(&at);
            }
            let text = String::from_utf8(std::fs::read(&at).unwrap()).unwrap_or_default();
            text.lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .any(|l| l.contains("unsafe {") || l.contains("unsafe impl "))
        })
    }

    /// A crate that gains `unsafe` code gets a test here or a reason, one that loses it leaves.
    #[test]
    fn every_crate_with_unsafe_code_is_named_once() {
        let mut named: Vec<&str> = PROVED.iter().map(|p| p.package).collect();
        named.extend(NOT_PROVED.iter().map(|(p, _)| p));
        named.sort_unstable();
        let crates = std::fs::read_dir(workspace_root().join("crates")).unwrap();
        let mut with: Vec<String> = crates
            .map(|e| e.unwrap().path())
            .filter(|c| has_unsafe_blocks(&c.join("src")))
            .map(|c| c.file_name().unwrap().to_str().unwrap().to_string())
            .collect();
        with.sort_unstable();
        assert_eq!(named, with);
    }

    #[test]
    fn the_pinned_toolchain_is_a_dated_nightly_and_the_one_in_pins_toml() {
        let pins = std::fs::read_to_string(workspace_root().join("PINS.toml")).unwrap();
        assert!(
            pins.contains(&format!("toolchain = \"{MIRI_TOOLCHAIN}\"")),
            "PINS.toml, [miri]"
        );
        assert!(MIRI_TOOLCHAIN.starts_with("nightly-20"), "{MIRI_TOOLCHAIN}");
    }

    /// The hook in `prek.toml` starts on a change to a crate Miri proves something of.
    #[test]
    fn the_hook_watches_the_crates_that_are_proved() {
        let prek = std::fs::read_to_string(workspace_root().join("prek.toml")).unwrap();
        let hook = prek
            .lines()
            .find(|l| l.contains("cargo xtask miri"))
            .unwrap();
        let of: Vec<&str> = PROVED.iter().map(|p| p.package).collect();
        let files = format!("^crates/({})/", of.join("|"));
        assert!(hook.contains(&files), "its files start with {files}");
    }

    #[test]
    fn a_filter_that_matches_nothing_is_named() {
        let p = &Proved {
            package: "p",
            filters: &[("a::", ""), ("b::", "")],
        };
        assert_eq!(unmatched(p, "test a::x ... test b::y ... ok\nok\n"), None);
        assert_eq!(unmatched(p, "test a::x ... ok\n"), Some("b::"));
    }

    #[test]
    fn packages_select_their_tests() {
        assert_eq!(selected(&[]).unwrap().len(), PROVED.len());
        assert_eq!(selected(&["burn-tt"]).unwrap()[0].package, "burn-tt");
        assert!(selected(&["burn-tt", "tt-isa"]).is_err());
    }
}
