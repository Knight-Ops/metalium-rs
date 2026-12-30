//! What a task accepts, declared once, and what was typed, sorted by it. Every task's options are read here, so a
//! misspelt one is refused and `--help` never starts anything.

use std::io::Write as _;
use std::ops::RangeInclusive;
use std::str::FromStr;

/// What a task accepts.
pub struct Command {
    /// As it is typed after `cargo xtask`.
    pub name: &'static str,
    /// How many arguments it takes besides options.
    pub takes: RangeInclusive<usize>,
    /// Its options with a value, and those without.
    pub valued: &'static [&'static str],
    pub bare: &'static [&'static str],
    /// None where the overview of the tasks says all there is.
    pub help: Option<&'static str>,
}

/// A command's arguments, sorted into its own and its options.
pub struct Args {
    command: &'static str,
    /// Those that are no options, as many as the command takes.
    pub own: Vec<String>,
    /// In the order typed; one without a value has "".
    options: Vec<(String, String)>,
}

/// Whether help is asked for, wherever it is typed.
pub fn asks_for_help(args: &[String]) -> bool {
    args.iter().any(|a| a == "--help" || a == "-h")
}

/// To stdout; a reader that has seen enough (`| head`) is no error.
pub fn print(s: &str) -> Result<(), String> {
    match std::io::stdout().write_all(s.as_bytes()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(format!("stdout: {e}")),
        _ => Ok(()),
    }
}

impl Command {
    pub fn parse(&self, args: impl IntoIterator<Item = String>) -> Result<Args, String> {
        let mut out = Args {
            command: self.name,
            own: Vec::new(),
            options: Vec::new(),
        };
        let mut args = args.into_iter();
        while let Some(a) = args.next() {
            if self.valued.contains(&a.as_str()) {
                let Some(v) = args.next() else {
                    return Err(out.wrong(&format!("{a} needs a value")));
                };
                out.options.push((a, v));
            } else if self.bare.contains(&a.as_str()) {
                out.options.push((a, String::new()));
            } else if a.starts_with('-') {
                let all: Vec<&str> = self.valued.iter().chain(self.bare).copied().collect();
                let has = if all.is_empty() {
                    "it takes none".to_string()
                } else {
                    format!("there are {}", all.join(", "))
                };
                return Err(out.wrong(&format!("no option {a}; {has}")));
            } else {
                out.own.push(a);
            }
        }
        if !self.takes.contains(&out.own.len()) {
            let least = self.takes.start();
            let more = if self.takes.end() > least {
                " or more"
            } else {
                ""
            };
            return Err(out.wrong(&format!(
                "{} arguments where it takes {least}{more}",
                out.own.len()
            )));
        }
        Ok(out)
    }
}

impl Args {
    /// Every value given to the option `name`, in order.
    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.options
            .iter()
            .filter(move |(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    /// The last value given to the option `name`.
    pub fn get<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        self.all(name).last()
    }

    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// [`Args::get`], for an option the command cannot do without.
    pub fn need<'a>(&'a self, name: &'a str) -> Result<&'a str, String> {
        self.get(name)
            .ok_or_else(|| self.wrong(&format!("it needs {name}")))
    }

    /// The option's value as a number.
    pub fn number<T: FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        let Some(v) = self.get(name) else {
            return Ok(None);
        };
        match v.parse() {
            Ok(n) => Ok(Some(n)),
            Err(_) => Err(self.wrong(&format!("{name} {v}: not a number it can take"))),
        }
    }

    /// `what` is wrong with what was typed, and where to read what is right.
    pub fn wrong(&self, what: &str) -> String {
        format!("{what}; see `cargo xtask {} --help`", self.command)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMAND: Command = Command {
        name: "weigh",
        takes: 1..=usize::MAX,
        valued: &["--in", "-n"],
        bare: &["--all"],
        help: None,
    };

    fn typed(line: &str) -> Result<Args, String> {
        COMMAND.parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn options_are_sorted_from_arguments_wherever_they_stand() {
        let a = typed("--in kg one --all --in g -n 3 two").unwrap();
        assert_eq!(a.own, ["one", "two"]);
        assert_eq!(a.all("--in").collect::<Vec<_>>(), ["kg", "g"]);
        assert_eq!(a.get("--in"), Some("g"));
        assert!(a.has("--all"));
        assert_eq!(a.number::<u8>("-n").unwrap(), Some(3));
        // A value is a value, whatever it looks like.
        assert_eq!(typed("x --in --all").unwrap().get("--in"), Some("--all"));
        let none = typed("x").unwrap();
        assert!(!none.has("--all") && none.number::<u8>("-n").unwrap().is_none());
    }

    #[test]
    fn what_is_wrong_is_named_with_where_to_read_on() {
        let e = |line: &str| typed(line).err().expect(line);
        assert_eq!(
            e("x --al"),
            "no option --al; there are --in, -n, --all; see `cargo xtask weigh --help`"
        );
        assert!(e("x --in").starts_with("--in needs a value;"));
        assert!(e("--all").starts_with("0 arguments where it takes 1 or more;"));
        let a = typed("x -n 300").unwrap();
        assert!(a.number::<u8>("-n").unwrap_err().starts_with("-n 300: "));
        assert!(a.need("--in").unwrap_err().starts_with("it needs --in;"));
    }
}
