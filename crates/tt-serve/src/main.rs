//! `tt-serve`: serve one model on one card, or on two, behind OpenAI's API.
//!
//! ```text
//! cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct
//! cargo run -p tt-serve --release -- --model inkling-2-mini --layout tp:0,1
//! cargo run -p tt-serve --release -- --model qwen4-35b-a3b
//! cargo run -p tt-serve --release -- --model muse-glimmer-1.5 --slots 4 --context 256k
//! ```

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use burn_tt::LayoutSpec;
use clap::error::ErrorKind;
use clap::{ArgAction, CommandFactory, FromArgMatches};
use tracing::{error, info, warn};
use tt_models::quant::Format;
use tt_serve::api::{open, router, AppState, Open, ServeError};
use tt_serve::models::{self, EngineConfig, Model};
use tt_serve::slots::Policy;
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::Text;
use tt_serve::watch::{Limits, Watch};
use tt_serve::{log, record, service};

/// An OpenAI-compatible server for a model on Blackhole cards
// An option given twice counts as it was given last: `--config`'s file comes before the command line.
#[derive(Debug, clap::Parser)]
#[command(name = "tt-serve", args_override_self = true)]
struct Args {
    /// The model: smollm2-1.7b-instruct, qwen3.5-4b, inkling-2-mini, qwen4-35b-a3b or muse-glimmer-1.5 (its
    /// checkpoint and tokenizer from `cargo xtask fetch-weights --model <name>`)
    #[arg(long, value_name = "name", value_parser = model)]
    model: Model,
    /// A card (`0`, the default), two computing as one (`tp:0,1`), or some of the layers on each of two or
    /// more (`pipeline:0,1`: qwen4's default, and only qwen4's)
    #[arg(long, visible_alias = "topology", value_name = "cards", value_parser = LayoutSpec::parse)]
    layout: Option<LayoutSpec>,
    /// The context in tokens, which a prompt and its reply share: `9216`, `32k`, `1m` (k is 1024); rounded to
    /// whole prompt chunks. The default is smollm2/qwen3.5 4096, inkling 2048, qwen4 9216, glimmer 256k. A
    /// longer one takes more card memory and makes every token slower
    #[arg(long, visible_alias = "max-len", value_name = "n", value_parser = context)]
    context: Option<usize>,
    /// Prompt chunk sizes (default: the cache's, Shapes::for_cache; 32 on two cards; inkling 8; qwen4
    /// 64,256,1024, and 1024 alone past a context of 24k, where the others may not fit; glimmer 128,960)
    #[arg(long, value_name = "a,b,..", value_parser = size, value_delimiter = ',', action = ArgAction::Set)]
    chunks: Option<Vec<usize>>,
    /// Inkling's experts: bfp8 (two cards) or bfp4
    #[arg(long, value_name = "format", value_parser = experts, default_value = "bfp8")]
    experts: Format,
    /// Muse-glimmer's matrices in fewer bits, as `tt-quant export` wrote them there: less memory and a faster
    /// token for some accuracy, which is said at the start (default: BFP8 throughout)
    #[arg(long, value_name = "dir")]
    quantized: Option<PathBuf>,
    /// Requests decoded at once, each with the whole context (muse-glimmer: 4; qwen4: 1, or more where the
    /// cards' memory holds a context each and one more; the other models serve one at a time)
    #[arg(long, value_name = "n")]
    slots: Option<usize>,
    /// The share of the cards' time replies keep while a prompt is read, 0 to 0.9 (with several slots)
    #[arg(long, value_name = "x", value_parser = decode_share, default_value = "0.5")]
    decode_share: Policy,
    /// Each card's memory for earlier conversations, so that several taking turns each go on from their own
    /// (default: what is free, less 2 GB; 0: only the last one; one request at a time and not `tp:`)
    #[arg(long, value_name = "GB", value_parser = gigabytes)]
    keep: Option<u64>,
    /// The host's memory for them as well, taken as they come: what the cards have no more room for comes
    /// back from there instead of being read again (default: a quarter of what is available at the start; 0:
    /// none; not `tp:`, but for muse-glimmer)
    #[arg(long, value_name = "GB", value_parser = gigabytes)]
    keep_host: Option<u64>,
    /// Guess a request's next tokens and have the model check them, n tokens a pass: the model's own choices
    /// in fewer passes (on for qwen4, by its own layer for it, 2 GB on one card; and for muse-glimmer, by its
    /// draft model: 8 a pass, or 4 or 16; `fetch-weights --model muse-glimmer-1.5-assistant`)
    #[arg(long, value_name = "on|off|n", value_parser = guess)]
    guess: Option<Guess>,
    /// The address to listen on
    #[arg(long, value_name = "addr", default_value = "127.0.0.1:8000")]
    bind: SocketAddr,
    /// How many seconds replies under way may go on once the server is stopped (Ctrl-C or SIGTERM); a second
    /// signal ends them at once
    #[arg(long, value_name = "seconds", default_value_t = 30)]
    grace: u64,
    /// Requests that may wait for their first token at once; one more is told to try again later (429)
    #[arg(long, value_name = "n", value_parser = count, default_value_t = Limits::default().waiting)]
    queue: usize,
    /// The longest reply, in tokens, of a request that does not say
    #[arg(long, value_name = "n", value_parser = count, default_value_t = Limits::default().reply)]
    reply: usize,
    /// Refuse a request whose agent has made the same calls n times in a row with the same results (default:
    /// only say so in the log)
    #[arg(long, value_name = "n", value_parser = count)]
    same_calls: Option<usize>,
    /// A file with the key that clients have to give, as OpenAI's or Anthropic's do; without it anyone who can
    /// reach the address is served
    #[arg(long = "api-key-file", value_name = "file", value_parser = |f: &str| service::key(Path::new(f)))]
    key: Option<String>,
    /// Keep every request and its reply there, all that they say, for `tt-serve-replay`; files only you can
    /// read (default: nothing is kept)
    #[arg(long, value_name = "dir")]
    record: Option<PathBuf>,
    /// What is said on standard error: error, warn (requests refused, and why), info (how each reply ended as
    /// well), debug (each request as it comes, without its text) or trace (its text too); or levels by module,
    /// tt_serve::log=trace
    #[arg(long, value_name = "what", default_value = "info")]
    log: log::Filter,
    /// Where the checkpoints are, a directory each (default: this repository's vendor/weights)
    #[arg(long, value_name = "dir", value_parser = directory)]
    weights: Option<PathBuf>,
    /// These options from a TOML file, `context = "128k"` for `--context 128k`; one given here as well counts
    // Its options are in its place by the time these are read ([`service::with_file`]).
    #[arg(long, value_name = "file", value_parser = one_file)]
    config: Option<PathBuf>,
    /// Say what is missing to start with these options, and end: the checkpoint's files, the cards' devices,
    /// the address
    #[arg(long)]
    check: bool,
}

/// `--guess`.
#[derive(Clone, Copy, Debug)]
enum Guess {
    On,
    Off,
    By(usize),
}

/// A count of tokens: `9216`, `32k` or `1m`, in units of 1,024 and 1,048,576.
fn tokens(s: &str) -> Option<usize> {
    let s = s.trim().to_ascii_lowercase();
    let (n, unit) = if let Some(n) = s.strip_suffix('k') {
        (n, 1 << 10)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 1 << 20)
    } else {
        (s.as_str(), 1)
    };
    n.parse::<usize>().ok()?.checked_mul(unit)
}

fn context(s: &str) -> Result<usize, &'static str> {
    tokens(s).ok_or("e.g. 9216 or 32k")
}

fn model(s: &str) -> Result<Model, String> {
    Model::from_name(s).ok_or_else(|| {
        let known: Vec<_> = Model::ALL.iter().map(|m| m.name()).collect();
        format!("served: {}", known.join(", "))
    })
}

/// One of a list's, which may have spaces after its commas.
fn size(s: &str) -> Result<usize, &'static str> {
    s.trim().parse().map_err(|_| "a list of sizes")
}

fn experts(s: &str) -> Result<Format, &'static str> {
    match s {
        "bfp8" => Ok(Format::Bfp8),
        "bfp4" => Ok(Format::Bfp4),
        _ => Err("bfp8 or bfp4"),
    }
}

fn decode_share(s: &str) -> Result<Policy, String> {
    let share = s.parse().ok().and_then(Policy::new);
    share.ok_or_else(|| format!("0 to {}", Policy::MAX_DECODE_SHARE))
}

/// Gigabytes, in bytes.
fn gigabytes(s: &str) -> Result<u64, &'static str> {
    let gb = s.parse().ok().filter(|gb| (0.0..=1024.0).contains(gb));
    gb.map(|gb: f64| (gb * 1e9) as u64)
        .ok_or("gigabytes, 0 to 1024")
}

fn guess(s: &str) -> Result<Guess, &'static str> {
    match s {
        "on" => Ok(Guess::On),
        "off" => Ok(Guess::Off),
        n => n.parse().map(Guess::By).map_err(|_| "on, off or a count"),
    }
}

fn count(s: &str) -> Result<usize, &'static str> {
    let n = s.parse().ok().filter(|&n| n > 0);
    n.ok_or("a count, at least 1")
}

fn directory(s: &str) -> Result<PathBuf, &'static str> {
    let dir = PathBuf::from(s);
    dir.is_dir().then_some(dir).ok_or("no such directory")
}

fn one_file(_: &str) -> Result<PathBuf, &'static str> {
    Err("one file, given as `--config <file>`")
}

impl Args {
    /// The options as typed, with those of `--config`'s file, and the engine they ask for.
    fn read(typed: impl Iterator<Item = String>) -> Result<(Self, EngineConfig), clap::Error> {
        let wrong = |why: String| Self::command().error(ErrorKind::ValueValidation, why);
        let all = service::with_file(typed.collect()).map_err(wrong)?;
        // A number below zero is refused as its option's value, by the option's name.
        let command = Self::command().mut_args(|a| {
            let valued = a.get_action().takes_values();
            a.allow_negative_numbers(valued)
        });
        let all = std::iter::once("tt-serve".to_owned()).chain(all);
        let args = Self::from_arg_matches(&command.try_get_matches_from(all)?)?;
        if let Some(dir) = &args.weights {
            tt_models::load::set_weights_dir(dir.clone());
        }
        let engine = args.engine();
        engine.check().map_err(|e| wrong(e.to_string()))?;
        Ok((args, engine))
    }

    /// What is not given is the model's default.
    fn engine(&self) -> EngineConfig {
        let model = self.model;
        let layout = self.layout.clone();
        let layout = layout.unwrap_or_else(|| model.default_layout());
        let max_len = self.context.unwrap_or_else(|| model.default_max_len());
        let chunks = self.chunks.clone();
        let usual = model.blocks().first().copied();
        EngineConfig {
            model,
            chunks: chunks.or_else(|| model.default_chunks(&layout, max_len)),
            layout,
            max_len,
            experts: self.experts,
            quantized: self.quantized.clone(),
            slots: self.slots.unwrap_or_else(|| model.default_slots()),
            policy: self.decode_share,
            keep: self.keep,
            keep_host: self.keep_host,
            guess: match self.guess {
                None => usual,
                // A model without one says so when the configuration is checked.
                Some(Guess::On) => Some(usual.unwrap_or(0)),
                Some(Guess::Off) => None,
                Some(Guess::By(n)) => Some(n),
            },
        }
        .with_whole_chunks()
    }

    fn limits(&self) -> Limits {
        Limits {
            waiting: self.queue,
            reply: self.reply,
            same_calls: self.same_calls,
        }
    }
}

fn main() {
    // What is wrong with them ends the program with `service::NOT_STARTED`, clap's own status for it.
    let (args, engine) = Args::read(std::env::args().skip(1)).unwrap_or_else(|e| e.exit());
    let asked = args
        .context
        .unwrap_or_else(|| engine.model.default_max_len());
    if engine.max_len != asked {
        eprintln!(
            "tt-serve: a context of {asked} rounded up to {} tokens, whole prompt chunks",
            engine.max_len
        );
    }
    log::start(args.log.clone());
    // A failure before a card is opened leaves the cards as they are; after, they may need a reset.
    let (why, status) = match before(&args, &engine) {
        Err(why) => (why, tt_serve::service::NOT_STARTED),
        Ok(None) => return,
        Ok(Some((text, open, stop))) => match serve(args, engine, text, open, stop) {
            Err(why) => (why, 1),
            Ok(()) => return written(),
        },
    };
    error!("{why}");
    std::process::exit(status);
}

/// The cards are closed, but the traces a first start keeps, up to 30 GB, may still be on their way to the disk:
/// a server that is soon stopped again, as by a switch between two models, would build them at every start.
fn written() {
    let began = std::time::Instant::now();
    burn_tt::snapshot::wait();
    let took = began.elapsed().as_secs_f64();
    if took > 1.0 {
        info!("the traces are written for the next start, {took:.0} s after the cards were closed");
    }
}

type Error = Box<dyn std::error::Error>;

/// What can be found wrong before a card is opened, and what serving takes; `None` where that is all that
/// was asked for (`--check`).
fn before(args: &Args, engine: &EngineConfig) -> Result<Option<(Text, Open, Stop)>, Error> {
    let model = engine.model;
    // The text first: a missing tokenizer is found before minutes of loading.
    let text = Text::open(&model.dir(), model.family()).map_err(|e| {
        format!(
            "{e} (fetch it with `cargo xtask fetch-weights --model {}`)",
            model.name()
        )
    })?;
    if args.check {
        let missing = service::missing(&model.dir(), &engine.layout.cards, args.bind);
        return match missing.is_empty() {
            true => {
                info!("nothing is missing to serve {}", model.name());
                Ok(None)
            }
            false => Err(missing.join("\nerror: ").into()),
        };
    }
    if args.key.is_none() && !args.bind.ip().is_loopback() {
        warn!(
            "anyone who can reach {} is served: give an --api-key-file",
            args.bind
        );
    }
    info!(
        "loading {} on {:?}, {} positions",
        model.name(),
        engine.layout,
        engine.max_len
    );
    if let Some(q) = engine.quantized()? {
        let goal = q.goal.unwrap_or_else(|| "no goal recorded".into());
        let kept = q.kept.map_or_else(String::new, |k| {
            format!(
                "; on text it was not made with, its likeliest token is the original's {:.1}% of the time, PCC {:.4}",
                100.0 * k.top1,
                k.pcc
            )
        });
        info!("with matrices in fewer bits ({goal}{kept})");
    }
    let stop = Stop::on_signals(Duration::from_secs(args.grace))?;
    // Before the minutes of loading: an address in use is found now, and clients are told to wait.
    let open = open(args.bind, stop.clone(), model.name())?;
    // Beside the checkpoints: as much is read of both at a start, so what is fast enough for one is for
    // the other. Not inside the model's own directory, whose files are the checkpoint's.
    if let Some(weights) = model.dir().parent() {
        burn_tt::snapshot::on_by_default(&weights.join(".trace-snapshots"));
    }
    let held = service::in_use(&engine.layout.cards);
    if !held.is_empty() {
        return Err(held.join("\nerror: ").into());
    }
    Ok(Some((text, open, stop)))
}

/// Load the model, and serve it until the stop.
fn serve(
    args: Args,
    config: EngineConfig,
    text: Text,
    open: Open,
    stop: Stop,
) -> Result<(), Error> {
    let model = config.model;
    let engine = match models::start(config, &stop) {
        Err(e) if stop.phase() >= Phase::Stopping => {
            info!("stopped before it served: {e}");
            return Ok(());
        }
        started => started?,
    };
    if stop.phase() >= Phase::Stopping {
        drop(engine.jobs);
        return Ok(engine.thread.join().map_err(|_| ServeError::Panicked)??);
    }
    info!(
        "loaded in {:.1} s, traces built in {:.1} s, {} positions",
        engine.ready.load_secs, engine.ready.build_secs, engine.ready.max_len
    );
    // Where that went, stage by stage and trace by trace.
    info!("{}", burn_tt::startup::report());
    if engine.ready.kept + engine.ready.kept_host > 0 {
        info!(
            "room for {} tokens of earlier conversations on the cards, {} in the host's memory",
            engine.ready.kept, engine.ready.kept_host
        );
    }
    // Now that this setup's own are in use.
    burn_tt::snapshot::prune();
    if engine.ready.captures_choices {
        info!(
            "the first sampled token after each decode length captures its choice \
             once (~0.6 s on inkling-2-mini over two cards); after that a sampled token costs \
             ~1-5 ms more than a greedy one (crates/tt-serve/README.md)"
        );
    }
    if engine.ready.chooses_again {
        // Made now, not while the first request waits.
        text.grammars().transpose()?;
    }
    let state = Arc::new(AppState {
        model: model.name().to_owned(),
        text,
        jobs: engine.jobs,
        max_len: engine.ready.max_len,
        chooses_again: engine.ready.chooses_again,
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        stop,
        watch: Watch::new(args.limits()),
    });
    let mut routes = router(state);
    if let Some(dir) = &args.record {
        info!("every request and reply is kept in {}", dir.display());
        routes = record::recorded(routes, dir)?;
    }
    if let Some(key) = args.key {
        routes = service::guarded(routes, key);
    }
    Ok(open.serve(routes, engine.thread)?)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[test]
    fn a_context_is_read_in_tokens_k_or_m() {
        assert_eq!(tokens("9216"), Some(9216));
        assert_eq!(tokens("32k"), Some(32_768));
        assert_eq!(tokens("1M"), Some(1_048_576));
        for bad in ["", "k", "1.5k", "-1", "32kb", "18446744073709551615k"] {
            assert_eq!(tokens(bad), None, "{bad}");
        }
    }

    fn read(line: &str) -> Result<(Args, EngineConfig), String> {
        let typed = line.split_whitespace().map(String::from);
        Args::read(typed).map_err(|e| e.to_string())
    }

    /// A file in a directory of this process's own, gone with it.
    struct Written(PathBuf);

    impl Written {
        fn new(name: &str, text: &str) -> Self {
            let name = format!("tt-serve-{}-{name}", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, text).unwrap();
            Written(path)
        }
    }

    impl Drop for Written {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn what_is_not_given_is_its_default() {
        let (a, e) = read("--model smollm2-1.7b-instruct").unwrap();
        assert_eq!(a.bind.to_string(), "127.0.0.1:8000");
        assert_eq!((a.grace, a.check, &a.config), (30, false, &None));
        let (l, usual) = (a.limits(), Limits::default());
        assert_eq!(
            (l.waiting, l.reply, l.same_calls),
            (usual.waiting, usual.reply, None)
        );
        assert_eq!((a.key, a.record), (None, None));
        assert_eq!(
            format!("{:?}", a.log),
            format!("{:?}", log::Filter::default())
        );
        let model = e.model;
        assert_eq!(
            (e.layout, e.max_len),
            (model.default_layout(), model.default_max_len())
        );
        assert_eq!((e.experts, e.quantized, e.slots), (Format::Bfp8, None, 1));
        assert_eq!(
            (e.policy, e.keep, e.keep_host),
            (Policy::default(), None, None)
        );
        assert_eq!(e.guess, None);
    }

    #[test]
    fn every_option_is_heard() {
        let key = Written::new("key", "s3cret\n");
        let of = |options: &str| read(&format!("--model qwen4-35b-a3b {options}")).unwrap();
        let (a, e) = of(
            "--layout pipeline:1,0 --context 32k --chunks 64,1024 --slots 2 --decode-share 0.25 \
                         --keep 1.5 --keep-host 0 --guess 3",
        );
        assert_eq!(e.layout, LayoutSpec::parse("pipeline:1,0").unwrap());
        assert_eq!(
            (e.max_len, e.chunks, e.slots),
            (32_768, Some(vec![64, 1024]), 2)
        );
        assert_eq!(Some(e.policy), Policy::new(0.25));
        assert_eq!(
            (e.keep, e.keep_host, e.guess),
            (Some(1_500_000_000), Some(0), Some(3))
        );
        assert!(!a.check);

        let dir = std::env::temp_dir();
        let (a, _) = of(&format!(
            "--bind 0.0.0.0:80 --grace 0 --queue 5 --reply 7 --same-calls 9 --api-key-file {} --record {} \
             --log debug --check",
            key.0.display(),
            dir.display()
        ));
        assert_eq!((a.bind.to_string().as_str(), a.grace), ("0.0.0.0:80", 0));
        let l = a.limits();
        assert_eq!((l.waiting, l.reply, l.same_calls), (5, 7, Some(9)));
        assert_eq!((a.key.as_deref(), a.record), (Some("s3cret"), Some(dir)));
        let debug: log::Filter = "debug".parse().unwrap();
        assert_eq!(format!("{:?}", a.log), format!("{debug:?}"));
        assert!(a.check);

        // Only read, not made the process's.
        let typed = [
            "tt-serve",
            "--model",
            "qwen4-35b-a3b",
            "--weights",
            "/tmp",
            "--quantized",
            "/q",
        ];
        let a = Args::try_parse_from(typed.map(String::from)).unwrap();
        assert_eq!(a.weights, Some(PathBuf::from("/tmp")));
        assert_eq!(a.quantized, Some(PathBuf::from("/q")));

        // Its own names, and the older ones.
        assert_eq!(
            of("--topology pipeline:1,0").1.layout,
            of("--layout pipeline:1,0").1.layout
        );
        assert_eq!(of("--max-len 32k").1.max_len, 32_768);
        let (_, e) = read("--model inkling-2-mini --experts bfp4 --layout 0").unwrap();
        assert_eq!(e.experts, Format::Bfp4);
        assert_eq!(of("--guess off").1.guess, None);
        assert_eq!(of("--guess on").1.guess, of("").1.guess);
        assert!(of("").1.guess.is_some());
    }

    #[test]
    fn what_cannot_be_is_refused_by_name() {
        let two_keys = Written::new("two-keys", "one\ntwo\n");
        for (options, said) in [
            ("--model gpt-2", "served: smollm2-1.7b-instruct, "),
            ("--layout tp:0,x", "tp:0,x"),
            ("--context 1.5k", "e.g. 9216 or 32k"),
            ("--chunks 64,big", "a list of sizes"),
            ("--experts bfp2", "bfp8 or bfp4"),
            ("--slots two", "two"),
            ("--decode-share 0.95", "0 to 0.9"),
            ("--decode-share half", "0 to 0.9"),
            ("--keep 2000", "gigabytes"),
            ("--keep-host lots", "gigabytes"),
            ("--keep -1", "gigabytes"),
            ("--slots -1", "'-1' for '--slots <n>'"),
            ("--guess maybe", "on, off or a count"),
            ("--bind 8000", "8000"),
            ("--grace 1.5", "1.5"),
            ("--queue 0", "a count, at least 1"),
            ("--reply 0", "a count, at least 1"),
            ("--same-calls no", "a count, at least 1"),
            ("--api-key-file /nowhere/key", "/nowhere/key"),
            (
                &format!("--api-key-file {}", two_keys.0.display()),
                "one line, the key",
            ),
            ("--log loud", "off, error, warn, info, debug or trace"),
            ("--weights /nowhere", "no such directory"),
            ("--config=file", "given as `--config <file>`"),
            ("--config /nowhere/file", "/nowhere/file"),
            // Of the options together.
            ("--context 2m", "a context of"),
            ("--slots 0", "0 slots"),
        ] {
            let e = read(&format!("--model qwen4-35b-a3b {options}")).unwrap_err();
            let option = options.split([' ', '=']).next().unwrap();
            let together = ["--context 2m", "--slots 0"].contains(&options);
            let named = together || e.contains(option) || e.contains("/nowhere");
            assert!(named && e.contains(said), "{options}: {e}");
        }
        for (line, said) in [
            ("", "--model <name>"),
            ("--model", "--model <name>"),
            ("--model qwen4-35b-a3b --contxt 5", "--contxt"),
            ("--model qwen4-35b-a3b 128k", "128k"),
        ] {
            let e = read(line).unwrap_err();
            assert!(e.contains(said), "{line}: {e}");
        }
    }

    #[test]
    fn help_is_no_failure_and_a_refusal_is_a_server_not_started() {
        for (line, status) in [
            ("--help", 0),
            ("-h", 0),
            ("--slots x", service::NOT_STARTED),
        ] {
            let e = Args::read(line.split(' ').map(String::from)).unwrap_err();
            assert_eq!(e.exit_code(), status, "{line}");
        }
        let (short, long) = (read("-h").unwrap_err(), read("--help").unwrap_err());
        assert_eq!(short, long);
        for a in Args::command().get_arguments() {
            let name = a.get_long().unwrap();
            assert!(long.contains(&format!("--{name}")), "{name}");
            assert!(a.get_help().is_some(), "{name} is explained");
        }
    }

    #[test]
    fn the_command_line_counts_over_the_file() {
        let file = Written::new(
            "options.toml",
            "model = \"qwen4-35b-a3b\"\ncontext = \"128k\"\ngrace = 7\nchunks = [64, 256]\nslots = 2\n",
        );
        let file = file.0.display();
        let (a, e) = read(&format!("--config {file}")).unwrap();
        assert_eq!((e.max_len, a.grace, e.slots), (131_072, 7, 2));
        assert_eq!(e.chunks, Some(vec![64, 256]));
        // Wherever `--config` stands, and by an option's other name too.
        for line in [
            format!("--max-len 32k --chunks 1024 --config {file} --check"),
            format!("--config {file} --check --context 32k --chunks 1024"),
        ] {
            let (a, e) = read(&line).unwrap();
            assert_eq!((e.max_len, a.check, a.grace), (32_768, true, 7));
            assert_eq!(e.chunks, Some(vec![1024]));
        }
        let misspelt = Written::new("misspelt.toml", "contxt = 5\n");
        let e = read(&format!("--config {}", misspelt.0.display())).unwrap_err();
        assert!(e.contains("contxt"), "{e}");
    }

    #[test]
    fn a_context_becomes_whole_chunks_and_is_refused_past_the_model_s() {
        let of = |a: &str| read(a).ok().map(|(_, e)| e.max_len);
        assert_eq!(of("--model qwen4-35b-a3b"), Some(9216));
        assert_eq!(of("--model qwen4-35b-a3b --context 10000"), Some(10_240));
        assert_eq!(of("--model qwen4-35b-a3b --max-len 32k"), Some(32_768));
        let chunks = |a: &str| read(a).ok().and_then(|(_, e)| e.chunks);
        let all = Some(vec![64, 256, 1024]);
        assert_eq!(chunks("--model qwen4-35b-a3b"), all);
        assert_eq!(chunks("--model qwen4-35b-a3b --context 24k"), all);
        // The order of the arguments does not matter, and a given `--chunks` is kept.
        assert_eq!(
            chunks("--context 128k --model qwen4-35b-a3b"),
            Some(vec![1024])
        );
        assert_eq!(
            chunks("--model qwen4-35b-a3b --chunks 64 --context 128k"),
            Some(vec![64])
        );
        assert!(read("--model smollm2-1.7b-instruct --context 16k").is_err());
    }
}
