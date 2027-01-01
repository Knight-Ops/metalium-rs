//! `tt-serve-switch` over real servers (`crates/tt-serve/README.md`, "Several models behind one address"): the
//! switch in this process, and `tt-serve` in processes of its own, as the program runs them.
//!
//! The claims:
//! * two models of two cards take turns, each answering every time as it did the first time, and the times
//!   of a switch are printed (`MEASURE`): the first start of each builds its traces, the later ones put them
//!   back from disk, though each was stopped right after its first replies;
//! * two models of one card, both written for card 0, are there at once on cards 0 and 1, and each answers
//!   beside the other as it does alone.
//!
//! What the switch does without a card, its tests have with scripted servers (`crates/tt-serve/tests/switch.rs`).

use std::future::Future;
use std::os::unix::fs::DirEntryExt;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;
use tt_serve::models::Model;
use tt_serve::stop::{Phase, Stop};
use tt_serve::switch::{switch, Config, KeeperError};

/// The built server: beside the tests' own directories.
fn server() -> PathBuf {
    let here = std::env::current_exe().unwrap();
    let mut beside = here.ancestors().map(|d| d.join("tt-serve"));
    beside
        .find(|p| p.is_file())
        .expect("cargo build --release -p tt-serve first")
}

/// A switch whose servers are asked to stop, and waited for, however the test ends: one left over would keep
/// its cards.
struct Switch {
    app: axum::Router,
    end: tokio::sync::watch::Sender<Phase>,
    keeper: Option<JoinHandle<Result<(), KeeperError>>>,
}

impl Switch {
    /// Over `models`, each with its options beside it. Its checkpoints are those of the repository, but the saved
    /// traces are its own, in `dir`, so that no other server's are replaced.
    fn new(dir: &Path, models: &[(Model, &str)], hold: Duration) -> Self {
        let weights = dir.join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        for (model, options) in models {
            let name = model.name();
            // What belongs to it is beside it under its name: Muse Glimmer's `-assistant`, which guesses.
            for its in std::fs::read_dir(model.dir().parent().unwrap()).unwrap() {
                let its = its.unwrap();
                let link = weights.join(its.file_name());
                if its.file_name().to_str().unwrap().starts_with(name) && !link.exists() {
                    std::os::unix::fs::symlink(its.path().canonicalize().unwrap(), link).unwrap();
                }
            }
            let text = format!("model = {name:?}\nweights = {weights:?}\n{options}\n");
            std::fs::write(dir.join(format!("{name}.toml")), text).unwrap();
        }
        let config = Config {
            models: Config::models(dir).unwrap(),
            cards: vec![0, 1],
            server: server(),
            inner: ([127, 0, 0, 1], 8310).into(),
            hold,
            silence: Duration::from_secs(15),
            reset: None,
        };
        let (end, stop) = Stop::channel();
        let (app, keeper) = switch(config, stop).unwrap();
        Switch {
            app,
            end,
            keeper: Some(keeper),
        }
    }

    async fn sent(&self, r: Request<Body>) -> Value {
        let r = self.app.clone().oneshot(r).await.unwrap();
        let status = r.status();
        let bytes = r.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(status.is_success(), "{status}: {v}");
        v
    }

    /// `model`'s greedy reply to `say`, its tokens, and the seconds until it was there.
    async fn ask(&self, model: Model, say: &str, tokens: usize) -> (Value, u64, f64) {
        let body = json!({"model": model.name(), "temperature": 0, "max_tokens": tokens,
            "messages": [{"role": "user", "content": say}]});
        let r = Request::post("/v1/chat/completions").header("content-type", "application/json");
        let begun = Instant::now();
        let v = self.sent(r.body(Body::from(body.to_string())).unwrap());
        let mut v = v.await;
        let got = v["usage"]["completion_tokens"].as_u64().unwrap();
        let message = v["choices"][0]["message"].take();
        (message, got, begun.elapsed().as_secs_f64())
    }

    /// The models that are there, and the cards of each.
    async fn placed(&self) -> Vec<(String, Value)> {
        let all = self.sent(Request::get("/v1/models").body(Body::empty()).unwrap());
        let all = all.await;
        let there = all["data"].as_array().unwrap().iter();
        let there = there.filter(|m| m["loaded"] == true);
        let named = there.map(|m| (m["id"].as_str().unwrap().to_owned(), m["cards"].clone()));
        named.collect()
    }

    /// Stop it, its cards closed.
    fn end(mut self) {
        self.stop().unwrap().unwrap();
    }

    fn stop(&mut self) -> Option<Result<(), KeeperError>> {
        self.end.send_replace(Phase::Stopping);
        let keeper = self.keeper.take()?;
        Some(keeper.join().expect("the servers' keeper panicked"))
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        if let Some(Err(e)) = self.stop() {
            eprintln!("the servers' keeper: {e}");
        }
    }
}

fn run(of: impl Future<Output = ()>) {
    // The keeper says when each server was stopped, was gone, and answered.
    tt_serve::log::start(Default::default());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    rt.unwrap().block_on(of);
}

/// An empty directory of the gate's own under the build's, which is on the drive of the weights.
fn dir(name: &str) -> PathBuf {
    let dir = server().parent().unwrap().join("step488").join(name);
    // Of a run that failed: saved traces among them, and the first start is to build its own.
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.canonicalize().unwrap()
}

/// The saved traces of the servers of `dir`, by name; the number is another where a file was written anew since the
/// last look.
fn saved(dir: &Path) -> Vec<(String, u64)> {
    let all = std::fs::read_dir(dir.join("weights/.trace-snapshots")).unwrap();
    let all = all.map(|f| f.unwrap());
    let named = all.map(|f| (f.file_name().into_string().unwrap(), f.ino()));
    let mut all: Vec<_> = named.filter(|f| f.0.ends_with(".traces")).collect();
    all.sort();
    all
}

const QUESTION: &str = "Name the largest planet of the solar system.";

#[test]
#[ignore = "probe (cards 0 and 1, model workload): cargo build --release -p tt-serve, then cargo xtask \
            silicon --release --device 0 --include-ignored --filter \
            step488_model_switch::qwen4_and_glimmer_take_turns_on_two_cards"]
fn qwen4_and_glimmer_take_turns_on_two_cards() {
    let models = [
        (Model::Qwen4_35bA3b, "context = \"128k\""),
        (Model::MuseGlimmer1_5, ""),
    ];
    let dir = dir("turns");
    run(async {
        // Each gives way at once.
        let s = Switch::new(&dir, &models, Duration::ZERO);
        let mut first = Vec::new();
        let mut kept = Vec::new();
        for turn in 0..4 {
            for (i, (model, _)) in models.iter().enumerate() {
                let (said, tokens, took) = s.ask(*model, QUESTION, 32).await;
                println!(
                    "MEASURE switch turn {turn}: {} answered {tokens} tokens {took:.1} s after it was asked for",
                    model.name()
                );
                assert_eq!(s.placed().await, [(model.name().into(), json!([0, 1]))]);
                // Asked again, it is there.
                let (again, _, took) = s.ask(*model, QUESTION, 32).await;
                println!("MEASURE switch turn {turn}: asked again, {took:.2} s");
                // Each has given way, right after its first replies: what it built is all there, a file a card of
                // Qwen4's pipeline and one of Glimmer's pair, and stays as it is.
                if turn > 0 && i == 0 {
                    let now = saved(&dir);
                    assert_eq!(now.len(), 3, "{now:?}");
                    assert!(turn == 1 || now == kept, "traces built again: {now:?}");
                    kept = now;
                }
                assert_eq!(again, said, "{} twice", model.name());
                match first.get(i) {
                    Some(first) => assert_eq!(said, *first, "{} after a switch", model.name()),
                    None => first.push(said),
                }
            }
        }
        s.end();
        assert_eq!(saved(&dir), kept, "a later start built its traces again");
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "probe (cards 0 and 1, model workload): cargo build --release -p tt-serve, then cargo xtask \
            silicon --release --device 0 --include-ignored --filter \
            step488_model_switch::two_models_of_one_card_answer_at_once_on_two_cards"]
fn two_models_of_one_card_answer_at_once_on_two_cards() {
    let models = [
        (Model::Smollm2_1_7bInstruct, "layout = \"0\""),
        (Model::Qwen3_5_4b, "layout = \"0\""),
    ];
    let dir = dir("beside");
    run(async {
        let s = Switch::new(&dir, &models, Duration::from_secs(3600));
        let [a, b] = models.map(|(m, _)| m);
        let long = "Tell me about the history of the city of Lisbon.";
        // Both load at once.
        let begun = Instant::now();
        tokio::join!(s.ask(a, QUESTION, 8), s.ask(b, QUESTION, 8));
        println!(
            "MEASURE switch: two models of one card there after {:.1} s",
            begun.elapsed().as_secs_f64()
        );
        let placed = s.placed().await;
        let mut cards: Vec<&Value> = placed.iter().map(|(_, c)| c).collect();
        cards.sort_by_key(|c| c[0].as_u64());
        assert_eq!(cards, [&json!([0]), &json!([1])], "{placed:?}");
        let alone = [s.ask(a, long, 256).await, s.ask(b, long, 256).await];
        for round in 0..3 {
            let (x, y) = tokio::join!(s.ask(a, long, 256), s.ask(b, long, 256));
            for (model, got, alone) in [(a, x, &alone[0]), (b, y, &alone[1])] {
                println!(
                    "MEASURE switch round {round}: {} {} tokens in {:.2} s beside the other, {:.2} s alone",
                    model.name(),
                    got.1,
                    got.2,
                    alone.2
                );
                assert_eq!(got.0, alone.0, "{} beside the other", model.name());
            }
        }
        assert_eq!(s.placed().await, placed);
        s.end();
    });
    std::fs::remove_dir_all(&dir).unwrap();
}
