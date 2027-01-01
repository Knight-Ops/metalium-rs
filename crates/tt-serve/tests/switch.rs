//! Several models behind one address, their servers `tt-serve-scripted`: no card.
#![cfg(feature = "weights")]

use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::Request;
use axum::Router;
use serde_json::{json, Value};
use tokio::time::{sleep, Instant};
use tokio_stream::StreamExt;
use tower::ServiceExt;
use tt_serve::stop::{Phase, Stop};
use tt_serve::switch::{switch, Config, KeeperError};

const QWEN: &str = "qwen4-35b-a3b";
const INKLING: &str = "inkling-2-mini";
const SMOLLM: &str = "smollm2-1.7b-instruct";
const BROKEN: &str = "muse-glimmer-1.5";

struct Setup {
    dir: PathBuf,
    inner: SocketAddr,
    cards: u16,
    app: Router,
    end: tokio::sync::watch::Sender<Phase>,
    keeper: std::thread::JoinHandle<Result<(), KeeperError>>,
}

/// Three models of the one card there is, so that one is there at a time.
fn setup(name: &str, hold: f64, load: f64) -> Setup {
    let all = [QWEN, INKLING, BROKEN].map(|m| (m, "0"));
    pool(name, hold, load, 1, &all)
}

/// `cards` cards, and models each in the layout beside it.
fn pool(name: &str, hold: f64, load: f64, cards: u16, models: &[(&str, &str)]) -> Setup {
    let dir = std::env::temp_dir().join(format!("tt-switch-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // `slow` is a reply of some seconds.
    let long = "word ".repeat(150);
    let script = json!([{"when": ["slow"], "content": long}, {"when": [], "content": "Here."}]);
    std::fs::write(dir.join("script.json"), script.to_string()).unwrap();
    for (model, layout) in models {
        let script = match *model {
            BROKEN => "none.json",
            _ => "script.json",
        };
        let script = dir.join(script);
        let options = format!(
            "model = {model:?}\nlayout = {layout:?}\nscript = {script:?}\nload = {load:?}\nwrite = 50\n"
        );
        std::fs::write(dir.join(format!("{model}.toml")), options).unwrap();
    }
    let inner = ports(cards);
    // Who is there as the cards are reset: nobody may be. The pattern is not in its own command line.
    let at = dir.display();
    let reset = format!("pgrep -f -- '--confi[g] {at}/' >> {at}/there; echo reset >> {at}/resets");
    let config = Config {
        models: Config::models(&dir).unwrap(),
        cards: (0..cards).collect(),
        server: env!("CARGO_BIN_EXE_tt-serve-scripted").into(),
        inner,
        hold: Duration::from_secs_f64(hold),
        silence: Duration::from_millis(300),
        reset: Some(reset),
    };
    let (end, stop) = Stop::channel();
    let (app, keeper) = switch(config, stop).unwrap();
    Setup {
        dir,
        inner,
        cards,
        app,
        end,
        keeper,
    }
}

/// The first of `n` ports in a row that nobody listens at.
fn ports(n: u16) -> SocketAddr {
    for _ in 0..100 {
        let first = TcpListener::bind("127.0.0.1:0").unwrap();
        let first = first.local_addr().unwrap();
        let rest = (1..n).map(|i| first.port().checked_add(i));
        if rest
            .into_iter()
            .all(|p| p.is_some_and(|p| TcpListener::bind((first.ip(), p)).is_ok()))
        {
            return first;
        }
    }
    panic!("no {n} ports in a row");
}

impl Setup {
    async fn ask(&self, path: &str, model: &str, say: &str, stream: bool) -> (u16, String) {
        let body = json!({"model": model, "stream": stream, "max_tokens": 500,
            "messages": [{"role": "user", "content": say}], "input": say});
        let r = Request::post(path).header("content-type", "application/json");
        let r = self
            .app
            .clone()
            .oneshot(r.body(Body::from(body.to_string())).unwrap());
        let r = r.await.unwrap();
        let status = r.status().as_u16();
        let body = to_bytes(r.into_body(), 1 << 20).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }

    async fn chat(&self, model: &str, say: &str) -> (u16, String) {
        self.ask("/v1/chat/completions", model, say, false).await
    }

    /// The models that are there, by name, and the cards each has.
    async fn placed(&self) -> Vec<(String, Vec<u64>)> {
        let r = Request::get("/v1/models").body(Body::empty()).unwrap();
        let r = self.app.clone().oneshot(r).await.unwrap();
        let v: Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 9999).await.unwrap()).unwrap();
        let there = v["data"].as_array().unwrap().iter();
        let there = there.filter(|m| m["loaded"] == true).map(|m| {
            let cards = m["cards"].as_array().unwrap().iter();
            let cards = cards.map(|c| c.as_u64().unwrap()).collect();
            (m["id"].as_str().unwrap().to_owned(), cards)
        });
        there.collect()
    }

    async fn loaded(&self) -> Vec<String> {
        self.placed().await.into_iter().map(|(m, _)| m).collect()
    }

    /// How often the cards were reset, never with a server there.
    fn resets(&self) -> usize {
        let lines = |name: &str| {
            let log = std::fs::read_to_string(self.dir.join(name));
            log.map_or(0, |l| l.lines().count())
        };
        assert_eq!(lines("there"), 0, "a server was there at a reset");
        lines("resets")
    }

    /// Kill `model`'s server.
    fn kill(&self, model: &str) {
        let file = self.dir.join(format!("{model}.toml"));
        let killed = std::process::Command::new("pkill")
            .args(["-KILL", "-f", file.to_str().unwrap()])
            .status();
        assert!(killed.unwrap().success());
    }

    /// Stop it: the servers' keeper ends, and nothing listens where its servers did.
    async fn end(self) {
        self.end.send_replace(Phase::Stopping);
        let begun = Instant::now();
        while !self.keeper.is_finished() {
            assert!(begun.elapsed().as_secs() < 30, "the keeper goes on");
            sleep(Duration::from_millis(20)).await;
        }
        self.keeper.join().unwrap().unwrap();
        for i in 0..self.cards {
            let at = (self.inner.ip(), self.inner.port() + i);
            TcpListener::bind(at).expect("the server is gone");
        }
        std::fs::remove_dir_all(&self.dir).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_brings_its_model_and_never_cuts_another_s_reply() {
    let s = setup("swap", 0.5, 0.0);
    assert!(s.loaded().await.is_empty());
    assert_eq!(s.chat("gpt-5", "Hi").await.0, 404);
    let (status, said) = s.chat(QWEN, "Hi").await;
    assert!(status == 200 && said.contains("Here."), "{status} {said}");
    assert_eq!(s.loaded().await, [QWEN]);
    // The other waits for the slow reply, about 3 s, however long past the hold; that one is whole.
    let begun = Instant::now();
    let slow = async {
        let r = s.chat(QWEN, "slow").await;
        (r, begun.elapsed())
    };
    let other = async {
        sleep(Duration::from_millis(300)).await;
        let r = s.chat(INKLING, "Hi").await;
        (r, begun.elapsed())
    };
    let (((status, said), first), (r, second)) = tokio::join!(slow, other);
    assert_eq!(status, 200);
    assert!(said.matches("word").count() == 150, "{said}");
    assert!(
        first.as_secs_f64() > 1.5 && second > first,
        "{first:?} {second:?}"
    );
    assert!(r.0 == 200 && r.1.contains(INKLING), "{r:?}");
    assert_eq!(s.loaded().await, [INKLING]);
    s.end().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_in_use_stays_for_the_hold_and_then_gives_way() {
    let s = setup("hold", 3.0, 0.0);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    let begun = Instant::now();
    let other = async {
        assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
        begun.elapsed().as_secs_f64()
    };
    // An agent that asks again and again, never idle for the hold.
    let agent = async {
        let mut before = 0;
        while begun.elapsed().as_secs_f64() < 2.5 {
            assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
            assert_eq!(s.loaded().await, [QWEN]);
            before += 1;
            sleep(Duration::from_millis(100)).await;
        }
        before
    };
    let (waited, answered) = tokio::join!(other, agent);
    assert!(waited > 2.9, "given way to after {waited} s");
    assert!(answered > 3, "{answered}");
    s.end().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_is_told_that_it_waits_and_how_it_failed() {
    let s = setup("stream", 0.1, 1.5);
    for (path, model, waits, ends) in [
        ("/v1/messages", QWEN, "event: ping\n", "message_stop"),
        (
            "/v1/responses",
            INKLING,
            "event: keepalive\n",
            "response.completed",
        ),
        ("/v1/chat/completions", QWEN, ": waiting", "[DONE]"),
    ] {
        let (status, said) = s.ask(path, model, "Hi", true).await;
        assert_eq!(status, 200);
        assert!(said.starts_with(waits), "{path}: {said}");
        assert!(said.matches(waits).count() >= 3, "{path}: {said}");
        assert!(
            said.contains("Here") && said.contains(ends),
            "{path}: {said}"
        );
    }
    // A server that does not start: said at once to who can still be told so, else in the stream.
    let (status, said) = s.chat(BROKEN, "Hi").await;
    assert!(
        status == 503 && said.contains("did not start"),
        "{status} {said}"
    );
    assert!(s.loaded().await.is_empty());
    // And the next is served.
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    s.end().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_loads_nothing_and_a_stop_ends_a_load() {
    let s = setup("leave", 600.0, 0.0);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    // It waits for the hold, streaming, and leaves.
    let body = json!({"model": INKLING, "stream": true, "messages": []}).to_string();
    let r = Request::post("/v1/messages")
        .body(Body::from(body))
        .unwrap();
    let r = s.app.clone().oneshot(r).await.unwrap();
    let mut pieces = r.into_body().into_data_stream();
    assert!(pieces
        .next()
        .await
        .unwrap()
        .unwrap()
        .starts_with(b"event: ping"));
    drop(pieces);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    assert_eq!(s.loaded().await, [QWEN]);
    s.end().await;

    let s = setup("load", 1.0, 600.0);
    let waits = s.chat(QWEN, "Hi");
    let stops = async {
        sleep(Duration::from_secs(1)).await;
        s.end.send_replace(Phase::Stopping);
    };
    let ((status, said), ()) = tokio::join!(waits, stops);
    assert!(
        status == 503 && said.contains("stopping"),
        "{status} {said}"
    );
    s.end().await;
}

/// A server that was killed or did not start may leave the cards unusable: they are reset before the
/// next one starts. One that was asked to stop closed them.
#[tokio::test(flavor = "multi_thread")]
async fn the_cards_are_reset_after_a_server_that_failed_and_no_other() {
    let s = setup("reset", 0.0, 0.0);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
    assert_eq!((s.loaded().await, s.resets()), (vec![INKLING.into()], 0));
    s.kill(INKLING);
    let begun = Instant::now();
    while s.resets() == 0 {
        assert!(begun.elapsed().as_secs() < 30, "no reset after a kill");
        sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    assert_eq!(s.resets(), 1);
    assert_eq!(s.chat(BROKEN, "Hi").await.0, 503);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    assert_eq!(s.resets(), 2);
    s.end().await;
}

fn on(model: &str, cards: &[u64]) -> (String, Vec<u64>) {
    (model.into(), cards.into())
}

/// Two models written for card 0 on two cards: both load and answer at once, and a stop waits for both.
#[tokio::test(flavor = "multi_thread")]
async fn two_models_of_one_card_share_two_cards() {
    let s = pool("two", 600.0, 0.5, 2, &[(QWEN, "0"), (INKLING, "0")]);
    let begun = Instant::now();
    let (a, b) = tokio::join!(s.chat(QWEN, "slow"), s.chat(INKLING, "slow"));
    assert_eq!((a.0, b.0), (200, 200));
    assert!(a.1.contains(QWEN) && b.1.contains(INKLING));
    // Each is some 3 s long; the hold is 600 s.
    assert!(begun.elapsed().as_secs() < 30, "one after the other");
    let placed = s.placed().await;
    let cards: Vec<&[u64]> = placed.iter().map(|(_, c)| &c[..]).collect();
    assert!(cards == [[0], [1]] || cards == [[1], [0]], "{placed:?}");
    let r = Request::get("/metrics").body(Body::empty()).unwrap();
    let r = s.app.clone().oneshot(r).await.unwrap();
    let said = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let said = String::from_utf8(said.to_vec()).unwrap();
    for model in [QWEN, INKLING] {
        let one = format!("tt_serve_requests_total{{model=\"{model}\",end=\"stop\"}} 1\n");
        assert!(said.contains(&one), "{said}");
    }
    assert_eq!(
        said.matches("# TYPE tt_serve_requests_total").count(),
        1,
        "{said}"
    );
    // Stopped within two replies, which are whole.
    let stops = async {
        sleep(Duration::from_millis(700)).await;
        s.end.send_replace(Phase::Stopping);
    };
    let (a, b, ()) = tokio::join!(s.chat(QWEN, "slow"), s.chat(INKLING, "slow"), stops);
    for (status, said) in [a, b] {
        assert_eq!(status, 200);
        assert_eq!(said.matches("word").count(), 150, "{said}");
    }
    assert_eq!(s.resets(), 0);
    s.end().await;
}

/// Four cards: two models of two cards side by side, and a third model that takes the cards of the one
/// that is idle, while the other goes on with its reply.
#[tokio::test(flavor = "multi_thread")]
async fn only_as_many_models_give_way_as_have_to() {
    let models = [(QWEN, "pipeline:0,1"), (INKLING, "tp:0,1"), (SMOLLM, "0")];
    let s = pool("four", 1.0, 0.0, 4, &models);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
    let both = [on(INKLING, &[2, 3]), on(QWEN, &[0, 1])];
    assert_eq!(s.placed().await, both);
    let begun = Instant::now();
    let busy = async {
        let r = s.chat(QWEN, "slow").await;
        (r, begun.elapsed())
    };
    let third = async {
        sleep(Duration::from_millis(200)).await;
        let r = s.chat(SMOLLM, "Hi").await;
        (r, begun.elapsed(), s.placed().await)
    };
    let (((status, said), replied), (r, came, placed)) = tokio::join!(busy, third);
    assert!(r.0 == 200 && came < replied, "{r:?} {came:?} {replied:?}");
    // The cards it was written for are those of the one that answers.
    assert_eq!(placed, [on(QWEN, &[0, 1]), on(SMOLLM, &[2])]);
    assert_eq!(status, 200);
    assert_eq!(said.matches("word").count(), 150, "{said}");
    // Two cards again: they are had from the one of one card, or from the other, never from both.
    assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
    let left = s.placed().await;
    assert_eq!(left.len(), 2, "{left:?}");
    s.end().await;
}

/// A reset is of every card: it waits for the model on the others, which goes on until it would have given
/// way to a request for its own cards.
#[tokio::test(flavor = "multi_thread")]
async fn a_reset_waits_for_the_models_on_other_cards() {
    let s = pool("apart", 2.0, 0.0, 2, &[(QWEN, "0"), (INKLING, "1")]);
    assert_eq!(s.chat(QWEN, "Hi").await.0, 200);
    assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
    s.kill(QWEN);
    // Long after the hold the other is still there, and answers.
    sleep(Duration::from_secs(3)).await;
    assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
    assert_eq!((s.placed().await, s.resets()), (vec![on(INKLING, &[1])], 0));
    // The one that failed is asked for while the other answers: after that reply, and the reset or not, it
    // is there.
    let (slow, back) = tokio::join!(s.chat(INKLING, "slow"), async {
        sleep(Duration::from_millis(300)).await;
        s.chat(QWEN, "Hi").await
    });
    assert_eq!((slow.0, back.0), (200, 200));
    assert_eq!(slow.1.matches("word").count(), 150, "{}", slow.1);
    assert_eq!(s.resets(), 1);
    assert_eq!(s.chat(INKLING, "Hi").await.0, 200);
    let both = [on(INKLING, &[1]), on(QWEN, &[0])];
    assert_eq!((s.placed().await, s.resets()), (both.into(), 1));
    s.end().await;
}
