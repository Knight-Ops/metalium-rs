//! Several models behind one address, each with a server (`tt-serve`) in a process of its own on cards of its
//! own: started when a request names its model, and stopped, its cards closed, when another's needs them.
//!
//! A load takes minutes, so a model is not taken off at the first request for another (`pool`): it stays
//! while it answers, and until it has been idle for the `hold` or another has waited that long. From then
//! on its own new requests wait too, behind the other's. Models there are cards for do not disturb each
//! other.
//!
//! A server is only ever asked to stop and then waited for, however long: killed, it can leave its cards
//! in need of a reset (`keeper`). Cards whose server failed are reset before they are used again, where the
//! switch was told how ([`Config::reset`]). A reset is of every card at once, for cards reset apart lose
//! their links (docs/learnings/silicon-operating-notes.md, "Reset both cards in one call"), and it takes
//! the cards from whoever has them. So it waits until no model is on any: those on other cards go on, and
//! give way as they would to a request for their own cards.

use std::collections::BTreeMap;
use std::error::Error;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{Request, State};
use axum::http::header::{
    CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, EXPECT, HOST, TRANSFER_ENCODING,
};
use axum::http::{request, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use burn_tt::LayoutSpec;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{sleep, timeout, Instant};
use tokio_stream::StreamExt;
use tracing::{warn, Instrument, Span};

use crate::api::{anthropic_body, either_body, Kind};
use crate::log::Why;
use crate::models::Model;
use crate::service;
use crate::stop::{Phase, Stop};

mod keeper;
mod pool;

pub use keeper::KeeperError;
use keeper::{Ask, Keeper, Lease, Placed};

/// A model that is served.
#[derive(Clone, Debug)]
pub struct Served {
    /// What its server takes with `--config`.
    pub file: PathBuf,
    /// The layout in the file, or the model's default: it is started in the same on other cards too.
    pub layout: LayoutSpec,
}

/// What is served, and how.
pub struct Config {
    /// By name.
    pub models: BTreeMap<String, Served>,
    /// The cards there are for them, in the order they are neighbours.
    pub cards: Vec<u16>,
    /// The server's program.
    pub server: PathBuf,
    /// Where the server listens whose first card is the first of `cards`. That of each further card is at
    /// the next port.
    pub inner: SocketAddr,
    pub hold: Duration,
    /// How long a client that streams waits in silence for its model before it is told that it waits.
    pub silence: Duration,
    /// The shell's command that resets the cards, all of them in one call, after a server that ended with
    /// its own open.
    pub reset: Option<String>,
}

impl Config {
    /// The models of the `*.toml` files in `dir`, each its server's options.
    pub fn models(dir: &Path) -> Result<BTreeMap<String, Served>, String> {
        let files = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut out = BTreeMap::new();
        for file in files.flatten().map(|f| f.path()) {
            if file.extension().is_none_or(|e| e != "toml") {
                continue;
            }
            let at = |e: String| format!("{}: {e}", file.display());
            let read = std::fs::read_to_string(&file).map_err(|e| at(e.to_string()))?;
            let options = service::arguments(&read).map_err(at)?;
            // The last one counts, as it does for the server.
            let given = |names: &[&str]| {
                let mut given = options.chunks_exact(2).rev();
                let found = given.find(|option| names.contains(&&*option[0]));
                found.map(|option| option[1].as_str())
            };
            let name = given(&["--model"]).ok_or_else(|| at("no `model` in it".into()))?;
            let model = Model::from_name(name);
            let model = model.ok_or_else(|| at(format!("no model is called {name}")))?;
            let layout = match given(&["--layout", "--topology"]) {
                Some(l) => LayoutSpec::parse(l).map_err(|e| at(e.to_string()))?,
                None => model.default_layout(),
            };
            let served = Served { file, layout };
            if let Some(other) = out.insert(name.to_owned(), served) {
                let other = other.file.display();
                return Err(format!("{name} is in two files, {other} one of them"));
            }
        }
        match out.is_empty() {
            true => Err(format!("{}: no *.toml file in it", dir.display())),
            false => Ok(out),
        }
    }

    /// The port of the server whose first card is the `i`-th of the cards.
    fn port(&self, i: usize) -> Option<u16> {
        self.inner.port().checked_add(u16::try_from(i).ok()?)
    }

    /// Refuse what could not work: cards named twice, and a model that needs more than there are.
    fn check(&self) -> Result<(), String> {
        let cards = &self.cards;
        if let Some(twice) = (1..cards.len()).find(|&i| cards[..i].contains(&cards[i])) {
            return Err(format!("card {} is named twice", cards[twice]));
        }
        if self.port(cards.len()).is_none() {
            return Err(format!("{}: no ports after it for {cards:?}", self.inner));
        }
        for (name, served) in &self.models {
            let needs = served.layout.cards.len();
            if needs > cards.len() {
                return Err(format!(
                    "{name} in the layout {} needs {needs} cards, and there are {cards:?}",
                    served.layout
                ));
            }
        }
        Ok(())
    }
}

/// A request for what is at `path`.
fn asking(path: &'static str) -> Request {
    let mut r = Request::new(Body::empty());
    *r.uri_mut() = Uri::from_static(path);
    r
}

/// Ask the server at `at`.
async fn send(at: SocketAddr, mut r: Request) -> Result<Response, Box<dyn Error + Send + Sync>> {
    let host = HeaderValue::try_from(at.to_string())?;
    r.headers_mut().insert(HOST, host);
    let s = TcpStream::connect(at).await?;
    let shaken = hyper::client::conn::http1::handshake(TokioIo::new(s)).await;
    let (mut sender, connection) = shaken?;
    tokio::spawn(connection);
    Ok(sender.send_request(r).await?.map(Body::new))
}

async fn healthy(at: SocketAddr) -> bool {
    let r = send(at, asking("/health"));
    matches!(timeout(Duration::from_secs(5), r).await, Ok(Ok(r)) if r.status() == 200)
}

struct Front {
    config: Arc<Config>,
    asks: mpsc::UnboundedSender<Ask>,
    now: watch::Receiver<Vec<Placed>>,
    stop: Stop,
}

/// The routes, and the thread that keeps the servers: it ends once `stop` has come and every server is
/// gone.
pub fn switch(
    config: Config,
    stop: Stop,
) -> Result<(Router, JoinHandle<Result<(), KeeperError>>), KeeperError> {
    config.check().map_err(KeeperError::Config)?;
    let config = Arc::new(config);
    let (tx, asks) = mpsc::unbounded_channel();
    let (now_tx, now) = watch::channel(Vec::new());
    let keeper = Keeper::new(config.clone(), stop.clone(), asks, now_tx);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let keeps = std::thread::Builder::new()
        .name("servers".into())
        .spawn(move || rt.block_on(keeper.run()))?;
    let front = Arc::new(Front {
        config,
        asks: tx,
        now,
        stop,
    });
    let mut routes = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models));
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ] {
        routes = routes.route(path, post(pass));
    }
    Ok((routes.with_state(front), keeps))
}

async fn models(State(f): State<Arc<Front>>) -> Json<Value> {
    let now = f.now.borrow().clone();
    let one = |id: &String| {
        let placed = now.iter().find(|p| p.model == *id);
        json!({"id": id, "object": "model", "created": 0, "owned_by": "tt-serve",
               "loaded": placed.is_some_and(|p| p.loaded),
               "cards": placed.map_or(&[][..], |p| &p.cards)})
    };
    let data: Vec<Value> = f.config.models.keys().map(one).collect();
    Json(json!({"object": "list", "data": data}))
}

/// Those of every server that is there, each with its model as a label; none is started for it.
async fn metrics(State(f): State<Arc<Front>>) -> Response {
    let mut now = f.now.borrow().clone();
    now.retain(|p| p.loaded);
    now.sort_by(|a, b| a.model.cmp(&b.model));
    let mut all = Metrics::default();
    for Placed { model, at, .. } in &now {
        let asked = async {
            let r = send(*at, asking("/metrics")).await?;
            let text = to_bytes(r.into_body(), 1 << 20).await?;
            Ok::<_, Box<dyn Error + Send + Sync>>(text)
        };
        match timeout(METRICS, asked).await {
            Ok(Ok(text)) => all.add(model, &String::from_utf8_lossy(&text)),
            // Stopped since, or about to: the others are told all the same.
            Ok(Err(e)) => warn!("the metrics of {model}: {e}"),
            Err(_) => warn!("the metrics of {model}: none in {} s", METRICS.as_secs()),
        }
    }
    ([(CONTENT_TYPE, "text/plain; version=0.0.4")], all.text()).into_response()
}

/// How long a server may take to tell its metrics.
const METRICS: Duration = Duration::from_secs(5);

/// Several servers' metrics as one text in Prometheus' format, which has each name's lines together.
#[derive(Default)]
struct Metrics(Vec<Metric>);

#[derive(Default)]
struct Metric {
    name: String,
    /// What is said of it, which is the same in every server.
    about: String,
    values: String,
}

impl Metrics {
    fn add(&mut self, model: &str, text: &str) {
        let mut at = None;
        for line in text.lines() {
            if let Some(about) = line.strip_prefix("# ") {
                let Some(name) = about.split(' ').nth(1) else {
                    continue;
                };
                let known = self.0.iter().position(|m| m.name == name);
                let i = known.unwrap_or(self.0.len());
                if known.is_none() {
                    self.0.push(Metric {
                        name: name.to_owned(),
                        ..Metric::default()
                    });
                }
                at = Some(i);
                let m = &mut self.0[i];
                if !m.about.lines().any(|l| l == line) {
                    m.about += &format!("{line}\n");
                }
            } else if let Some((name, value)) = line.rsplit_once(' ') {
                let label = match name.split_once('{') {
                    Some((name, labels)) => format!("{name}{{model=\"{model}\",{labels}"),
                    None => format!("{name}{{model=\"{model}\"}}"),
                };
                if let Some(m) = at.and_then(|i| self.0.get_mut(i)) {
                    m.values += &format!("{label} {value}\n");
                }
            }
        }
    }

    fn text(&self) -> String {
        let all = self.0.iter().flat_map(|m| [&*m.about, &*m.values]);
        all.collect()
    }
}

fn fault(status: StatusCode, kind: Kind, message: &str) -> Response {
    let body = Json(either_body(kind, None, message));
    Why(message.into()).of((status, body).into_response())
}

/// The largest request taken; a server's own limit goes by its context.
const BODY: usize = 64 << 20;

async fn pass(State(f): State<Arc<Front>>, r: Request) -> Response {
    let (head, body) = r.into_parts();
    let Ok(body) = to_bytes(body, BODY).await else {
        let message = "the request is too long";
        return fault(StatusCode::PAYLOAD_TOO_LARGE, Kind::InvalidRequest, message);
    };
    let asked: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let model = asked["model"].as_str().unwrap_or_default().to_owned();
    if !f.config.models.contains_key(&model) {
        let all: Vec<&str> = f.config.models.keys().map(String::as_str).collect();
        let message = format!(
            "model {model:?} is not served here; there are {}",
            all.join(", ")
        );
        return fault(StatusCode::NOT_FOUND, Kind::NotFound, &message);
    }
    if f.stop.phase() >= Phase::Stopping {
        return fault(StatusCode::SERVICE_UNAVAILABLE, Kind::Server, STOPPING);
    }
    let (leave, answer) = oneshot::channel();
    let at = Instant::now();
    if f.asks.send(Ask { model, leave, at }).is_err() {
        return fault(StatusCode::SERVICE_UNAVAILABLE, Kind::Server, STOPPING);
    }
    let path = head.uri.path().to_owned();
    let mut reply = Box::pin(answered(head, body, answer));
    if asked["stream"] != true {
        return reply.await;
    }
    // A client that hears nothing for some minutes gives up, and a load takes longer.
    if let Ok(r) = timeout(f.config.silence, &mut reply).await {
        return r;
    }
    let (tx, rx) = mpsc::channel::<Result<Bytes, axum::Error>>(16);
    let silence = f.config.silence;
    let told = async move {
        // At once: that there is a stream says the server is there.
        if tx.send(Ok(idle(&path).into())).await.is_err() {
            return;
        }
        let r = loop {
            tokio::select! {
                r = &mut reply => break r,
                () = sleep(silence) => {
                    // The client has left: so does its place in the line, with `reply`.
                    if tx.send(Ok(idle(&path).into())).await.is_err() {
                        return;
                    }
                }
                () = tx.closed() => return,
            }
        };
        if r.status() != StatusCode::OK {
            // The client has had its 200 with the stream's beginning: only here is it told.
            let status = r.status();
            match r.extensions().get::<Why>() {
                Some(Why(why)) => warn!("refused in its stream: {status}: {why}"),
                None => warn!("refused in its stream, by the model's server: {status}"),
            }
            let why = to_bytes(r.into_body(), 1 << 20).await.unwrap_or_default();
            let why = serde_json::from_slice(&why).unwrap_or(Value::Null);
            let _ = tx.send(Ok(failed(&path, &why).into())).await;
            return;
        }
        let mut pieces = r.into_body().into_data_stream();
        while let Some(piece) = pieces.next().await {
            if tx.send(piece).await.is_err() {
                return;
            }
        }
    };
    tokio::spawn(told.instrument(Span::current()));
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    ([(CONTENT_TYPE, "text/event-stream")], body).into_response()
}

const STOPPING: &str = "the server is stopping";

/// The reply of the model's server to a request, once there is leave to ask it.
async fn answered(
    mut head: request::Parts,
    body: Bytes,
    leave: oneshot::Receiver<Result<Lease, String>>,
) -> Response {
    let unavailable = |why: &str| fault(StatusCode::SERVICE_UNAVAILABLE, Kind::Server, why);
    let lease = match leave.await {
        Ok(Ok(lease)) => lease,
        Ok(Err(why)) => return unavailable(&why),
        Err(_) => return unavailable(STOPPING),
    };
    // Of the client's connection, not of this one; the body's length is known.
    for h in [CONTENT_LENGTH, TRANSFER_ENCODING, CONNECTION, EXPECT] {
        head.headers.remove(h);
    }
    match send(lease.at, Request::from_parts(head, Body::from(body))).await {
        Ok(r) => {
            let (mut head, body) = r.into_parts();
            head.headers.remove(TRANSFER_ENCODING);
            head.headers.remove(CONNECTION);
            // The model stays until its reply has been sent, or the client has left.
            let pieces = body.into_data_stream().map(move |piece| {
                let _until_the_end = &lease;
                piece
            });
            Response::from_parts(head, Body::from_stream(pieces))
        }
        Err(e) => {
            let why = format!("asking the model's server: {e}");
            fault(StatusCode::BAD_GATEWAY, Kind::Server, &why)
        }
    }
}

/// An event that says nothing, as the servers send while they read a prompt (`api::reply`).
fn idle(path: &str) -> &'static str {
    match path {
        "/v1/messages" => "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        "/v1/responses" => "event: keepalive\ndata: {\"type\":\"keepalive\"}\n\n",
        _ => ": waiting for the model\n\n",
    }
}

/// The end of a stream whose request failed with the body `why`.
fn failed(path: &str, why: &Value) -> String {
    let message = why["error"]["message"].as_str().unwrap_or("no reply");
    match path {
        "/v1/messages" => {
            let e = anthropic_body(Kind::Api, message);
            format!("event: error\ndata: {e}\n\n")
        }
        "/v1/responses" => {
            let e = json!({"type": "response.failed", "sequence_number": 0, "response": {
                "id": "resp_0", "object": "response", "status": "failed", "output": [],
                "error": {"code": Kind::Server.as_str(), "message": message}}});
            format!("event: response.failed\ndata: {e}\n\n")
        }
        _ => format!("data: {}\n\n", either_body(Kind::Server, None, message)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_s_files_are_its_models() {
        let dir = std::env::temp_dir().join(format!("tt-serve-switch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |n: &str, s: &str| std::fs::write(dir.join(n), s).unwrap();
        assert!(Config::models(&dir).unwrap_err().contains("no *.toml"));
        put("q.toml", "model = \"qwen4-35b-a3b\"\ncontext = \"128k\"\n");
        put("notes.txt", "nothing");
        let all = Config::models(&dir).unwrap();
        assert_eq!(all.keys().collect::<Vec<_>>(), ["qwen4-35b-a3b"]);
        for (file, said) in [
            ("model = \"qwen4-35b-a3b\"", "is in two files"),
            ("context = 5", "no `model`"),
            ("model = \"gpt-5\"", "no model is called gpt-5"),
            (
                "model = \"qwen3.5-4b\"\nlayout = \"0,1\"",
                "as shards (\"tp:0,1\")",
            ),
        ] {
            put("r.toml", file);
            let e = Config::models(&dir).unwrap_err();
            assert!(e.contains(said), "{file}: {e}");
        }
        // The cards of its layout, however the option is written, or else of the model's own.
        for (options, cards) in [
            ("layout = 1", vec![1]),
            ("topology = \"tp:2,3\"", vec![2, 3]),
            ("", vec![0]),
        ] {
            put("r.toml", &format!("model = \"qwen3.5-4b\"\n{options}\n"));
            let all = Config::models(&dir).unwrap();
            assert_eq!(all["qwen3.5-4b"].layout.cards, cards, "{options}");
            assert_eq!(all["qwen4-35b-a3b"].layout.cards, [0, 1]);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cards_that_cannot_do_are_refused_at_the_start() {
        let config = |cards: &[u16], inner: &str| Config {
            models: [("q", "0"), ("two", "tp:0,1")]
                .map(|(name, layout)| {
                    let layout = LayoutSpec::parse(layout).unwrap();
                    let file = PathBuf::new();
                    (name.to_owned(), Served { file, layout })
                })
                .into(),
            cards: cards.to_vec(),
            server: PathBuf::new(),
            inner: inner.parse().unwrap(),
            hold: Duration::ZERO,
            silence: Duration::ZERO,
            reset: None,
        };
        let inner = "127.0.0.1:8010";
        assert_eq!(config(&[2, 3], inner).check(), Ok(()));
        for (cards, inner, said) in [
            (&[0][..], inner, "two in the layout tp:0,1 needs 2 cards"),
            (&[], inner, "needs 1 cards, and there are []"),
            (&[0, 1, 0], inner, "card 0 is named twice"),
            (&[0, 1], "127.0.0.1:65534", "no ports after it"),
        ] {
            let e = config(cards, inner).check().unwrap_err();
            assert!(e.contains(said), "{cards:?}: {e}");
        }
    }

    #[test]
    fn metrics_of_several_servers_are_one_text() {
        let one = |n: u32| {
            format!(
                "# HELP a Of a.\n# TYPE a counter\na{{end=\"left\"}} {n}\na{{end=\"stop\"}} 0\n\
                 # HELP b Of b.\n# TYPE b gauge\nb {n}.5\n"
            )
        };
        let mut all = Metrics::default();
        assert_eq!(all.text(), "");
        all.add("x", &one(1));
        all.add("y", &one(2));
        all.add("z", "# HELP c Of c.\n# TYPE c gauge\nc 3\n");
        let want = "\
# HELP a Of a.
# TYPE a counter
a{model=\"x\",end=\"left\"} 1
a{model=\"x\",end=\"stop\"} 0
a{model=\"y\",end=\"left\"} 2
a{model=\"y\",end=\"stop\"} 0
# HELP b Of b.
# TYPE b gauge
b{model=\"x\"} 1.5
b{model=\"y\"} 2.5
# HELP c Of c.
# TYPE c gauge
c{model=\"z\"} 3
";
        assert_eq!(all.text(), want);
    }
}
