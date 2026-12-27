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

use std::io::Write as _;
use std::path::{Path, PathBuf};

use load::{find, find_one, Profile};
use views::{Answer, By, Filter, Query, Shape};

/// How many rows are printed unless asked otherwise.
const ROWS: usize = 20;

pub const USAGE: &str = include_str!("help/profile.txt");

/// Each command, what it accepts, and its help.
struct Command {
    name: &'static str,
    /// How many arguments it takes besides options.
    takes: usize,
    /// Its options with a value, and those without.
    valued: &'static [&'static str],
    bare: &'static [&'static str],
    help: &'static str,
}

const COMMANDS: [Command; 5] = [
    Command {
        name: "ls",
        takes: 0,
        valued: &["-n"],
        bare: &["--all", "--tsv"],
        help: include_str!("help/ls.txt"),
    },
    Command {
        name: "show",
        takes: 1,
        valued: &["--chip", "--trace"],
        bare: &["--tsv"],
        help: include_str!("help/show.txt"),
    },
    Command {
        name: "top",
        takes: 1,
        valued: &["--chip", "--trace", "--by", "--sort", "-n"],
        bare: &["--all", "--tsv"],
        help: include_str!("help/top.txt"),
    },
    Command {
        name: "op",
        takes: 2,
        valued: &["--chip", "--trace"],
        bare: &["--tsv"],
        help: include_str!("help/op.txt"),
    },
    Command {
        name: "rows",
        takes: 2,
        valued: &["--chip", "--trace", "--where", "--cols", "--sort", "-n"],
        bare: &["--all", "--tsv", "--columns", "--asc"],
        help: include_str!("help/rows.txt"),
    },
];

/// A command's arguments, sorted into its own and its options.
struct Args {
    own: Vec<String>,
    options: Vec<(String, String)>,
}

impl Args {
    fn parse(c: &Command, args: Vec<String>) -> Result<Args, String> {
        let hint = format!("`cargo xtask profile {} --help` has an example", c.name);
        let mut out = Args {
            own: Vec::new(),
            options: Vec::new(),
        };
        let mut it = args.into_iter();
        while let Some(a) = it.next() {
            if c.valued.contains(&a.as_str()) {
                let v = it
                    .next()
                    .ok_or_else(|| format!("{a} needs a value; {hint}"))?;
                out.options.push((a, v));
            } else if c.bare.contains(&a.as_str()) {
                out.options.push((a, String::new()));
            } else if a.starts_with('-') {
                let all: Vec<&str> = c.valued.iter().chain(c.bare).copied().collect();
                return Err(format!(
                    "no option {a}; there are {}; {hint}",
                    all.join(", ")
                ));
            } else {
                out.own.push(a);
            }
        }
        if out.own.len() != c.takes {
            return Err(format!(
                "{} arguments where it takes {}; {hint}",
                out.own.len(),
                c.takes
            ));
        }
        Ok(out)
    }

    fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.options
            .iter()
            .filter(move |(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    fn get<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        self.all(name).last()
    }

    fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    fn shape(&self) -> Result<Shape, String> {
        let rows = match self.get("-n") {
            _ if self.has("--all") => None,
            Some(n) => Some(n.parse().map_err(|_| format!("-n {n}: not a count"))?),
            None => Some(ROWS),
        };
        Ok(Shape {
            rows,
            tsv: self.has("--tsv"),
        })
    }
}

/// Where `cargo xtask bench|silicon --profile` writes.
fn root() -> PathBuf {
    crate::util::workspace_root().join("target/silicon/profile")
}

/// `cargo xtask profile`.
pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut args: Vec<String> = args.collect();
    let help = args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help");
    let name = args
        .iter()
        .find(|a| !a.starts_with('-') && *a != "help")
        .cloned();
    let command = COMMANDS.iter().find(|c| Some(c.name) == name.as_deref());
    let Some(c) = command else {
        if help && name.is_none() {
            return print(USAGE);
        }
        return Err(match name {
            Some(n) => format!("no command `profile {n}`\n\n{USAGE}"),
            None => USAGE.into(),
        });
    };
    if help {
        return print(c.help);
    }
    if let Some(at) = args.iter().position(|a| a == c.name) {
        args.remove(at);
    }
    let args = Args::parse(c, args)?;
    let answer = answer(&root(), c.name, &args)?;
    // Rows for a script stay alone on stdout.
    if args.has("--tsv") {
        eprint!("{}", answer.head);
        print(&answer.body)
    } else {
        print(&(answer.head + &answer.body))
    }
}

/// To stdout; a reader that has seen enough (`| head`) is no error.
fn print(s: &str) -> Result<(), String> {
    match std::io::stdout().write_all(s.as_bytes()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(format!("stdout: {e}")),
        _ => Ok(()),
    }
}

fn answer(root: &Path, command: &str, args: &Args) -> Result<Answer, String> {
    let shape = args.shape()?;
    if command == "ls" {
        return views::ls(root, shape);
    }
    let (run, chip, trace) = (&args.own[0], args.get("--chip"), args.get("--trace"));
    if command == "show" {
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
        "top" => {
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
        "op" => views::op(&p, trace, &args.own[1], shape.tsv),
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
