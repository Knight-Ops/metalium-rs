//! `tt-serve-switch`: several models behind one address, as many of them at a time as there are cards for
//! (`tt_serve::switch`).

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use tt_serve::api::serve;
use tt_serve::stop::Stop;
use tt_serve::switch::{switch, Config};
use tt_serve::{log, service};

const USAGE: &str = "\
tt-serve-switch: several models behind one address, as many of them at a time as there are cards for

USAGE:
  tt-serve-switch --models <dir> [options]

A request's `model` says which it is for. If that one is not there it is loaded, which takes many
minutes the first time and about one from then on, on cards that are free, or else on those of models that
have been idle long enough to be stopped for it; the request waits.

OPTIONS:
  --models <dir>       a file for each model, *.toml, as tt-serve takes with --config
  --cards <a,b,..>     the cards there are for them, in the order they are neighbours (default: every card
                       of the machine). A model goes to the cards its file's `layout` names if they are
                       among these and free, or else to as many others, side by side
  --hold <seconds>     a model stays until it has been idle this long, or a request for another has
                       waited this long (default 300)
  --grace <seconds>    how long the replies under way may go on after a stop (default 30)
  --bind <addr>        the address to listen on (default 127.0.0.1:8000)
  --inner <addr>       where the models' own servers listen, the one on the first card here and each
                       further card's at the next port (default 127.0.0.1:8010)
  --api-key-file <f>   a file with the key that clients have to give
  --server <program>   the server (default: the tt-serve beside this program)
  --reset <command>    the shell's command that resets the cards, all of them in one call, such as
                       `tt-smi -r`. It is run after a model's server failed with its cards open, before
                       they are used again and once no other model is on any card (default: only say
                       that they may need it)
  --log <what>         what is said on standard error, as tt-serve's; a model's server goes by its own
                       file's `log`
  --config <file>      these options from a TOML file
  --help               this text
";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let (mut models, mut cards, mut server) = (None, None, None);
    let (mut key, mut reset) = (None, None);
    let mut bind: SocketAddr = ([127, 0, 0, 1], 8000).into();
    let mut inner: SocketAddr = ([127, 0, 0, 1], 8010).into();
    let (mut hold, mut grace) = (300, 30);
    let mut log = log::Filter::default();
    let mut args = service::with_file(std::env::args().skip(1).collect())?.into_iter();
    while let Some(a) = args.next() {
        if a == "--help" {
            print!("{USAGE}");
            return Ok(());
        }
        let v = args
            .next()
            .ok_or_else(|| format!("{a} needs a value\n\n{USAGE}"))?;
        let bad = || format!("{a} {v}: not a value it takes\n\n{USAGE}");
        match a.as_str() {
            "--models" => models = Some(Config::models(v.as_ref())?),
            "--cards" => {
                let all: Result<Vec<u16>, _> = v.split(',').map(|c| c.trim().parse()).collect();
                cards = Some(all.map_err(|_| bad())?);
            }
            "--hold" => hold = v.parse().map_err(|_| bad())?,
            "--grace" => grace = v.parse().map_err(|_| bad())?,
            "--bind" => bind = v.parse().map_err(|_| bad())?,
            "--inner" => inner = v.parse().map_err(|_| bad())?,
            "--api-key-file" => key = Some(service::key(v.as_ref())?),
            "--reset" => reset = Some(v),
            "--log" => log = v.parse().map_err(|e| format!("--log {e}"))?,
            "--server" => server = Some(PathBuf::from(v)),
            _ => return Err(format!("unknown argument {a}\n\n{USAGE}").into()),
        }
    }
    let models = models.ok_or_else(|| format!("--models is required\n\n{USAGE}"))?;
    let cards = cards.map_or_else(service::cards, Ok)?;
    let beside = || std::env::current_exe().map(|p| p.with_file_name("tt-serve"));
    let server = match server {
        Some(s) => s,
        None => beside().map_err(|e| format!("finding tt-serve: {e}"))?,
    };
    if !server.is_file() {
        return Err(format!("{}: no such program", server.display()).into());
    }
    log::start(log);
    if key.is_none() && !bind.ip().is_loopback() {
        tracing::warn!("anyone who can reach {bind} is served: give an --api-key-file");
    }
    let stop = Stop::on_signals(Duration::from_secs(grace))?;
    let config = Config {
        models,
        cards,
        server,
        inner,
        hold: Duration::from_secs(hold),
        silence: Duration::from_secs(15),
        reset,
    };
    let (mut routes, keeper) = switch(config, stop.clone())?;
    if let Some(key) = key {
        routes = service::guarded(routes, key);
    }
    Ok(serve(bind, routes, keeper, stop)?)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
