//! `tt-serve`: serve one model on one card, or two computing as one, behind OpenAI's API.
//!
//! ```text
//! cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct
//! cargo run -p tt-serve --release -- --model inkling-2-mini --topology tp:0,1
//! ```

use std::net::SocketAddr;
use std::sync::Arc;

use burn_tt::Topology;
use tt_models::quant::Format;
use tt_serve::api::{router, AppState};
use tt_serve::models::{self, EngineConfig, Model};
use tt_serve::text::Text;

const USAGE: &str = "\
tt-serve: an OpenAI-compatible server for a model on Blackhole cards

USAGE:
  tt-serve --model <name> [options]

OPTIONS:
  --model <name>       smollm2-1.7b-instruct, qwen3.5-4b or inkling-2-mini (its checkpoint and
                       tokenizer from `cargo xtask fetch-weights --model <name>`)
  --topology <cards>   a card (`0`, the default) or two computing as one (`tp:0,1`)
  --max-len <n>        the cache's positions: a prompt and its reply fit in them (default: the
                       model's, smollm2/qwen 4096, inkling 2048)
  --chunks <a,b,..>    prompt chunk sizes (default: the cache's, Shapes::for_cache; 32 on two
                       cards; inkling 8)
  --experts <format>   inkling's experts: bfp8 (the default, two cards) or bfp4
  --bind <addr>        the address to listen on (default 127.0.0.1:8000)
  --help               this text
";

struct Args {
    config: EngineConfig,
    bind: SocketAddr,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut model = None;
    let mut topology = Topology::single(0);
    let mut max_len = None;
    let mut chunks = None;
    let mut experts = Format::Bfp8;
    let mut bind: SocketAddr = "127.0.0.1:8000".parse().expect("a literal address");
    let list = |v: &str| -> Result<Vec<usize>, String> {
        v.split(',')
            .map(|s| {
                s.trim()
                    .parse()
                    .map_err(|_| format!("`{v}`: a list of sizes"))
            })
            .collect()
    };
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model" => {
                let v = value()?;
                model = Some(Model::from_name(&v).ok_or_else(|| {
                    let known: Vec<_> = Model::ALL.iter().map(|m| m.name()).collect();
                    format!("no model `{v}`; served: {}", known.join(", "))
                })?);
            }
            "--topology" => {
                topology = Topology::parse(&value()?).map_err(|e| e.to_string())?;
            }
            "--max-len" => {
                let v = value()?;
                max_len = Some(v.parse().map_err(|_| format!("--max-len {v}: a number"))?);
            }
            "--chunks" => chunks = Some(list(&value()?)?),
            "--experts" => {
                experts = match value()?.as_str() {
                    "bfp8" => Format::Bfp8,
                    "bfp4" => Format::Bfp4,
                    v => return Err(format!("--experts {v}: bfp8 or bfp4")),
                }
            }
            "--bind" => {
                let v = value()?;
                bind = v
                    .parse()
                    .map_err(|_| format!("--bind {v}: an address and port"))?;
            }
            "--help" | "-h" => return Err(String::new()),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    let model = model.ok_or("--model is required")?;
    let chunks = chunks.or_else(|| model.default_chunks(&topology));
    Ok(Args {
        config: EngineConfig {
            model,
            topology,
            max_len: max_len.unwrap_or(model.default_max_len()),
            chunks,
            experts,
        },
        bind,
    })
}

fn main() {
    let args = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("error: {e}\n");
            }
            eprint!("{USAGE}");
            std::process::exit(if e.is_empty() { 0 } else { 2 });
        }
    };
    if let Err(e) = run(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), String> {
    let model = args.config.model;
    // The text first: a missing tokenizer is found before minutes of loading.
    let text = Text::open(&model.dir(), model.family()).map_err(|e| {
        format!(
            "{e} (fetch it with `cargo xtask fetch-weights --model {}`)",
            model.name()
        )
    })?;
    eprintln!(
        "tt-serve: loading {} on {:?}, {} positions",
        model.name(),
        args.config.topology,
        args.config.max_len
    );
    let engine = models::start(args.config)?;
    eprintln!(
        "tt-serve: loaded in {:.1} s, traces built in {:.1} s, {} positions",
        engine.ready.load_secs, engine.ready.build_secs, engine.ready.max_len
    );
    eprintln!(
        "tt-serve: note: the first sampled token after each decode length captures its choice once \
         (~0.6 s on inkling-2-mini over two cards); after that a sampled token costs ~1-5 ms more \
         than a greedy one (docs/plans/serving.md)"
    );
    let state = Arc::new(AppState {
        model: model.name().to_owned(),
        text,
        jobs: engine.jobs,
        max_len: engine.ready.max_len,
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    });
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("starting the runtime: {e}"))?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(args.bind)
            .await
            .map_err(|e| format!("binding {}: {e}", args.bind))?;
        eprintln!("tt-serve: listening on http://{}/v1", args.bind);
        axum::serve(listener, router(state))
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .map_err(|e| format!("serving: {e}"))
    })
}
