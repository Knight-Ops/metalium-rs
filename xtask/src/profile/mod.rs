//! `cargo xtask profile`: questions to a profile (`TT_PROFILE`), answered from its files.
//!
//! Read only. The files, `trace.json` for Perfetto among them, are the profile mode's
//! (`burn_tt::profile`); [`tsv`] reads them for every task here that does, [`load`] finds a
//! profile and works out what it covers, and [`views`] holds the commands.
//!
//! Three rules hold for every command: the answer starts with how much of the trace it rests on; a
//! column this profile's version did not record is an error that names it; and an answer cut short
//! says how much was left out.

mod load;
pub(crate) mod tsv;
mod views;

use std::path::{Path, PathBuf};

use crate::cli::{self, print, Args, Command};
use load::{find, find_one, Profile};
use views::{Answer, By, Filter, Query, Shape};

/// The rate a card's GDDR is held against, GB/s: `tt_kernels::profile_mode`'s `CARD_READ_GBPS` (8 channels of GDDR6 at
/// 16 Gb/s a pin on a p150).
pub(crate) const CARD_READ_GBPS: f64 = 512.0;

/// How many rows are printed unless asked otherwise.
const ROWS: usize = 20;

const USAGE: &str = include_str!("help/profile.txt");

const COMMANDS: [Command; 5] = [
    Command {
        name: "profile ls",
        takes: 0..=0,
        valued: &["-n"],
        bare: &["--all", "--tsv"],
        help: Some(include_str!("help/ls.txt")),
    },
    Command {
        name: "profile show",
        takes: 1..=1,
        valued: &["--chip", "--trace"],
        bare: &["--tsv"],
        help: Some(include_str!("help/show.txt")),
    },
    Command {
        name: "profile top",
        takes: 1..=1,
        valued: &["--chip", "--trace", "--by", "--sort", "-n"],
        bare: &["--all", "--tsv"],
        help: Some(include_str!("help/top.txt")),
    },
    Command {
        name: "profile op",
        takes: 2..=2,
        valued: &["--chip", "--trace"],
        bare: &["--tsv"],
        help: Some(include_str!("help/op.txt")),
    },
    Command {
        name: "profile rows",
        takes: 2..=2,
        valued: &["--chip", "--trace", "--where", "--cols", "--sort", "-n"],
        bare: &["--all", "--tsv", "--columns", "--asc"],
        help: Some(include_str!("help/rows.txt")),
    },
];

fn shape(args: &Args) -> Result<Shape, String> {
    Ok(Shape {
        rows: if args.has("--all") {
            None
        } else {
            Some(args.number("-n")?.unwrap_or(ROWS))
        },
        tsv: args.has("--tsv"),
    })
}

/// Where `cargo xtask bench|silicon --profile` writes.
fn root() -> PathBuf {
    crate::util::workspace_root().join("target/silicon/profile")
}

/// `cargo xtask profile`.
pub fn run(mut args: Vec<String>) -> Result<(), String> {
    let help = cli::asks_for_help(&args) || args.iter().any(|a| a == "help");
    let name = args.iter().position(|a| !a.starts_with('-') && a != "help");
    let Some(at) = name else {
        return if help {
            print(USAGE)
        } else {
            Err(USAGE.into())
        };
    };
    let name = format!("profile {}", args.remove(at));
    let command = COMMANDS
        .iter()
        .find(|c| c.name == name)
        .ok_or_else(|| format!("no command `{name}`\n\n{USAGE}"))?;
    if help {
        return print(command.help.unwrap_or(USAGE));
    }
    let args = command.parse(args)?;
    let answer = answer(&root(), command.name, &args)?;
    // Rows for a script stay alone on stdout.
    if args.has("--tsv") {
        eprint!("{}", answer.head);
        print(&answer.body)
    } else {
        print(&(answer.head + &answer.body))
    }
}

fn answer(root: &Path, command: &str, args: &Args) -> Result<Answer, String> {
    let shape = shape(args)?;
    if command == "profile ls" {
        return views::ls(root, shape);
    }
    let (run, chip, trace) = (&args.own[0], args.get("--chip"), args.get("--trace"));
    if command == "profile show" {
        let mut all = Answer {
            head: String::new(),
            body: String::new(),
        };
        for (n, dir) in find(root, run, chip)?.iter().enumerate() {
            let a = views::show(root, &Profile::load(dir)?, trace, shape)?;
            if shape.tsv {
                all.head += &a.head;
                // One header for all of them.
                all.body += if n == 0 {
                    &a.body
                } else {
                    a.body.split_once('\n').map_or("", |b| b.1)
                };
            } else {
                all.body += &format!("{}{}{}", if n == 0 { "" } else { "\n" }, a.head, a.body);
            }
        }
        return Ok(all);
    }
    let p = Profile::load(&find_one(root, run, chip)?)?;
    match command {
        "profile top" => {
            let by = match args.get("--by") {
                None | Some("label") => By::Label,
                Some("op") => By::Op,
                Some("section") => By::Section,
                Some(b) => return Err(format!("--by {b}: label, op or section")),
            };
            views::top(
                &p,
                trace,
                by,
                args.get("--sort").unwrap_or("span_us"),
                shape,
            )
        }
        "profile op" => views::op(&p, trace, &args.own[1], shape.tsv),
        _ if args.has("--columns") => views::columns(&p, &args.own[1]),
        _ => {
            let q = Query {
                trace: trace.map(str::to_string),
                filters: args
                    .all("--where")
                    .map(Filter::parse)
                    .collect::<Result<_, _>>()?,
                cols: args
                    .all("--cols")
                    .flat_map(|c| c.split(','))
                    .map(|c| c.trim().to_string())
                    .filter(|c| !c.is_empty())
                    .collect(),
                sort: args.get("--sort").map(str::to_string),
                ascending: args.has("--asc"),
            };
            views::rows(&p, &args.own[1], &q, shape)
        }
    }
}
