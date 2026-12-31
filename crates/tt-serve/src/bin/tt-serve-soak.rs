//! `tt-serve-soak`: mixed traffic against a running `tt-serve` for as long as asked, checked reply by
//! reply (`docs/plans/serving.md`).
//!
//! More users than the server has slots each do one thing after another, drawn from a seed:
//! * **a repeated prompt**, greedy: its reply is, to the character, the one it got first, alone;
//! * **a conversation** that grows a turn at a time up to `--long` tokens, a fact in its first message
//!   asked for in every turn: the reply has the fact;
//! * **a client that leaves** after a few tokens;
//! * **a sampled reply**, twice with one seed: the same reply twice;
//! * **a prompt the context cannot hold**: refused with a 400, and nobody else notices.
//!
//! With `--same-to N` the two that repeat need only do so while no request of more than `N` tokens is
//! under way: a server that runs every slot at the length the furthest one needs sums longer rows in
//! another order, and a near tie may fall the other way (Muse Glimmer: 4800, its shortest length).
//! Those that differ beside a longer one are counted and printed.
//!
//! No reply may hold another conversation's password. A reply that is wrong, fails, or stops coming is a failure. So is `/health` not answering. Times are
//! printed by window, so that a server that slows down over hours shows it; the server's memory too,
//! where `--pid` names it. Exits with 1 if anything failed.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

const USAGE: &str = "\
usage: tt-serve-soak --model NAME [--at HOST:PORT] [--minutes N] [--users N] [--long TOKENS]
                     [--window MINUTES] [--seed N] [--pid PID] [--silence SECONDS]
                     [--same-to TOKENS]
  --at       the server                                                (127.0.0.1:8000)
  --minutes  how long new requests are started                         (10)
  --users    clients at once; more than the server's slots, so some wait (6)
  --long     about how long a conversation grows, in tokens            (6000)
  --window   minutes a line of times covers                            (10)
  --silence  seconds without a byte after which a reply has stopped    (900)
  --pid      the server's process: its memory is printed by window
  --same-to  a reply asked for twice may differ beside a request longer than this (never)
";

/// Short prompts whose greedy replies are compared with themselves.
const REPEATED: [&str; 4] = [
    "What is the capital of France? Answer in one sentence.",
    "What is 17 times 24? Answer with the number.",
    "Write a two-line poem about the sea.",
    "List three uses of a paper clip.",
];

#[derive(Clone)]
struct Args {
    at: String,
    model: String,
    minutes: f64,
    users: usize,
    long: usize,
    window: f64,
    seed: u64,
    silence: u64,
    pid: Option<u32>,
    same_to: usize,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        at: "127.0.0.1:8000".into(),
        model: String::new(),
        minutes: 10.0,
        users: 6,
        long: 6000,
        window: 10.0,
        seed: 1,
        silence: 900,
        pid: None,
        same_to: usize::MAX,
    };
    fn read<T: std::str::FromStr>(name: &str, v: &str) -> Result<T, String> {
        v.parse().map_err(|_| format!("{name} {v}: a number"))
    }
    while let Some(name) = args.next() {
        let v = args.next().ok_or_else(|| format!("{name} takes a value"))?;
        match name.as_str() {
            "--at" => a.at = v,
            "--model" => a.model = v,
            "--minutes" => a.minutes = read(&name, &v)?,
            "--users" => a.users = read(&name, &v)?,
            "--long" => a.long = read(&name, &v)?,
            "--window" => a.window = read(&name, &v)?,
            "--seed" => a.seed = read(&name, &v)?,
            "--silence" => a.silence = read(&name, &v)?,
            "--pid" => a.pid = Some(read(&name, &v)?),
            "--same-to" => a.same_to = read(&name, &v)?,
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    match a.model.is_empty() {
        true => Err("--model is required".into()),
        false => Ok(a),
    }
}

/// SplitMix64: a user's choices, the same for the same seed.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

/// What came back for one request.
#[derive(Clone, Debug, Default, PartialEq)]
struct Reply {
    content: String,
    reasoning: String,
    finish: String,
    prompt_tokens: u64,
    tokens: u64,
}

struct Timed {
    reply: Reply,
    first: Duration,
    /// Between one piece of the reply and the next.
    gaps: Vec<Duration>,
}

/// A request's end other than a reply.
enum Ended {
    Status(u16, String),
    Left,
    Broken(String),
}

impl std::fmt::Display for Ended {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Ended::Status(status, why) => write!(f, "status {status}: {}", why.trim()),
            Ended::Left => write!(f, "the client left"),
            Ended::Broken(why) => write!(f, "{why}"),
        }
    }
}

struct Client {
    at: String,
    silence: Duration,
}

impl Client {
    /// `method path` as HTTP/1.0, whose body ends with the connection: no chunk framing to undo.
    async fn open(
        &self,
        method: &str,
        path: &str,
        body: &str,
    ) -> Result<(u16, BufReader<TcpStream>), String> {
        let mut s = TcpStream::connect(&self.at)
            .await
            .map_err(|e| format!("connecting: {e}"))?;
        let head = format!(
            "{method} {path} HTTP/1.0\r\nhost: {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
            self.at,
            body.len()
        );
        s.write_all(head.as_bytes())
            .await
            .map_err(|e| format!("sending: {e}"))?;
        // A server may refuse a body before it has read all of it: its answer says why.
        let sent = s.write_all(body.as_bytes()).await;
        let mut r = BufReader::new(s);
        let mut line = String::new();
        let got = tokio::time::timeout(self.silence, r.read_line(&mut line)).await;
        got.map_err(|_| "no answer".to_string())?
            .map_err(|e| format!("reading: {e} (sent: {sent:?})"))?;
        let status = line.split(' ').nth(1).and_then(|s| s.parse().ok());
        let status = status.ok_or_else(|| format!("not HTTP: {line:?}"))?;
        loop {
            line.clear();
            let n = r
                .read_line(&mut line)
                .await
                .map_err(|e| format!("reading: {e}"))?;
            if n == 0 || line.trim().is_empty() {
                return Ok((status, r));
            }
        }
    }

    async fn healthy(&self) -> Result<(), String> {
        let (status, _) =
            tokio::time::timeout(Duration::from_secs(10), self.open("GET", "/health", ""))
                .await
                .map_err(|_| "no answer in 10 s".to_string())??;
        match status {
            200 => Ok(()),
            s => Err(format!("status {s}")),
        }
    }

    /// A streamed chat completion, left after `leave` pieces where given.
    async fn chat(&self, body: &Value, leave: Option<usize>) -> Result<Timed, Ended> {
        let t0 = Instant::now();
        let broken = |e: String| Ended::Broken(e);
        let (status, mut r) = self
            .open("POST", "/v1/chat/completions", &body.to_string())
            .await
            .map_err(broken)?;
        if status != 200 {
            let mut why = String::new();
            let _ = r.read_to_string(&mut why).await;
            return Err(Ended::Status(status, why));
        }
        let mut out = Reply::default();
        let (mut first, mut last, mut gaps) = (None, t0, Vec::new());
        let mut line = String::new();
        loop {
            line.clear();
            let n = tokio::time::timeout(self.silence, r.read_line(&mut line))
                .await
                .map_err(|_| broken(format!("silent for {} s", self.silence.as_secs())))?
                .map_err(|e| broken(format!("reading: {e}")))?;
            if n == 0 {
                return Err(broken("the stream ended without [DONE]".into()));
            }
            let Some(data) = line.trim().strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let v: Value =
                serde_json::from_str(data).map_err(|e| broken(format!("{e}: {data:?}")))?;
            if let Some(e) = v.get("error") {
                return Err(broken(format!("the server's error: {e}")));
            }
            if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                out.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
                out.tokens = u["completion_tokens"].as_u64().unwrap_or(0);
            }
            let Some(c) = v["choices"].get(0) else {
                continue;
            };
            if let Some(f) = c["finish_reason"].as_str() {
                out.finish = f.into();
            }
            let [content, reasoning] =
                ["content", "reasoning_content"].map(|k| c["delta"][k].as_str().unwrap_or(""));
            if content.is_empty() && reasoning.is_empty() {
                continue;
            }
            out.content.push_str(content);
            out.reasoning.push_str(reasoning);
            match first {
                None => first = Some(t0.elapsed()),
                Some(_) => gaps.push(last.elapsed()),
            }
            last = Instant::now();
            if leave.is_some_and(|n| gaps.len() + 1 >= n) {
                return Err(Ended::Left);
            }
        }
        if out.finish.is_empty() {
            return Err(broken("a reply without a finish reason".into()));
        }
        Ok(Timed {
            reply: out,
            first: first.unwrap_or_else(|| t0.elapsed()),
            gaps,
        })
    }
}

/// What is measured, by window and in all.
#[derive(Default)]
struct Tally {
    /// Times to a reply's first text, ms, by what was asked.
    first: BTreeMap<&'static str, Vec<f64>>,
    gaps: Vec<f64>,
    tokens: u64,
    done: BTreeMap<&'static str, u64>,
    longest_prompt: u64,
    /// Repeated replies that differed where they may.
    differed: u64,
}

impl Tally {
    fn take(&mut self, kind: &'static str, t: &Timed) {
        let ms = |d: &Duration| d.as_secs_f64() * 1e3;
        self.first.entry(kind).or_default().push(ms(&t.first));
        self.gaps.extend(t.gaps.iter().map(ms));
        self.tokens += t.reply.tokens;
        self.longest_prompt = self.longest_prompt.max(t.reply.prompt_tokens);
    }

    fn print(&mut self, what: &str, over: Duration) {
        let of = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
            match v.is_empty() {
                true => "none".to_string(),
                false => format!("{:.0} / {:.0} / {:.0}", at(0.5), at(0.95), at(1.0)),
            }
        };
        println!(
            "SOAK {what}: {} tokens, {:.1} a second; done {:?}; {} differed beside a longer request; \
             longest prompt {}; between tokens (median / p95 / most, ms) {}",
            self.tokens,
            self.tokens as f64 / over.as_secs_f64(),
            self.done,
            self.differed,
            self.longest_prompt,
            of(&mut self.gaps)
        );
        for (kind, v) in &mut self.first {
            println!(
                "SOAK {what}: first text of {kind}, ms: {} (n {})",
                of(v),
                v.len()
            );
        }
    }
}

#[derive(Default)]
struct Shared {
    window: Tally,
    all: Tally,
    failures: Vec<String>,
    /// Every conversation's password so far.
    codes: Vec<u64>,
    /// The requests under way that may pass [`Args::same_to`], and how many ever began.
    long: [u64; 2],
}

struct Soak {
    args: Args,
    client: Client,
    /// The context the server says it has.
    max_len: usize,
    alone: Vec<Reply>,
    shared: Mutex<Shared>,
}

impl Soak {
    fn body(&self, messages: Value, more: Value) -> Value {
        let mut body = json!({
            "model": self.args.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 400,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        // Models without the setting refuse it by name.
        if self.args.model.starts_with("muse-glimmer") || self.args.model.starts_with("qwen4") {
            body["reasoning_effort"] = json!("low");
        }
        for (k, v) in more
            .as_object()
            .expect("each caller adds an object's settings")
        {
            body[k] = v.clone();
        }
        body
    }

    fn ask(&self, content: &str, more: Value) -> Value {
        self.body(json!([{"role": "user", "content": content}]), more)
    }

    /// What the users write. One that panicked is a failure of the soak, not the end of the others.
    fn shared(&self) -> MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn fail(&self, what: String) {
        eprintln!("SOAK FAILURE: {what}");
        self.shared().failures.push(what);
    }

    fn done(&self, kind: &'static str, t: Option<&Timed>) {
        let mut s = self.shared();
        let s = &mut *s;
        for tally in [&mut s.window, &mut s.all] {
            *tally.done.entry(kind).or_default() += 1;
            if let Some(t) = t {
                tally.take(kind, t);
            }
        }
    }

    /// The reply to `body`, asked in a conversation whose password is `own`, or a failure recorded.
    async fn reply(&self, kind: &'static str, body: &Value, own: Option<u64>) -> Option<Reply> {
        // Two bytes a token are fewer than any prompt here has, and a reply has 400 tokens at most.
        let long = body["messages"].to_string().len() / 2 + 400 > self.args.same_to;
        if long {
            let mut s = self.shared();
            s.long = s.long.map(|n| n + 1);
        }
        let got = self.client.chat(body, None).await;
        if long {
            self.shared().long[0] -= 1;
        }
        match got {
            Ok(t) => {
                self.done(kind, Some(&t));
                let text = format!("{} {}", t.reply.reasoning, t.reply.content);
                let codes = self.shared().codes.clone();
                if let Some(code) = codes.iter().find(|&&c| Some(c) != own && names(&text, c)) {
                    self.fail(format!(
                        "{kind}: another conversation's {code} in {:?}",
                        t.reply
                    ));
                }
                Some(t.reply)
            }
            Err(e) => {
                self.fail(format!("{kind}: {e}"));
                None
            }
        }
    }

    /// How many long requests have begun, where none is under way.
    fn no_long(&self) -> Option<u64> {
        let [now, ever] = self.shared().long;
        (now == 0).then_some(ever)
    }

    /// Two replies that should be one, asked for since `before` ([`Self::no_long`]).
    fn differs(&self, before: Option<u64>, what: String) {
        if before.is_some() && self.no_long() == before {
            return self.fail(what);
        }
        let mut s = self.shared();
        s.window.differed += 1;
        s.all.differed += 1;
    }

    async fn repeated(&self, i: usize) {
        let body = self.ask(REPEATED[i], json!({}));
        let before = self.no_long();
        if let Some(r) = self.reply("a repeated prompt", &body, None).await {
            // How much of the prompt was read again is the server's business; the reply is not.
            if r != self.alone[i] {
                let alone = &self.alone[i];
                self.differs(
                    before,
                    format!("prompt {i} was answered {r:?}, alone {alone:?}"),
                );
            }
        }
    }

    async fn sampled(&self, seed: u64) {
        let more = json!({"temperature": 1.0, "top_p": 0.95, "seed": seed, "max_tokens": 60});
        let body = self.ask(REPEATED[2], more);
        let before = self.no_long();
        let a = self.reply("a sampled prompt", &body, None).await;
        let b = self.reply("a sampled prompt", &body, None).await;
        if let (Some(a), Some(b)) = (a, b) {
            if a != b {
                self.differs(before, format!("seed {seed} drew {a:?}, then {b:?}"));
            }
        }
    }

    async fn leaves(&self, i: usize, after: usize) {
        let body = self.ask(REPEATED[i], json!({}));
        match self.client.chat(&body, Some(after)).await {
            // A reply may end before its client would have left.
            Ok(_) | Err(Ended::Left) => self.done("a client that leaves", None),
            Err(e) => self.fail(format!("a client that leaves: {e}")),
        }
    }

    async fn too_long(&self) {
        // A word is a token at least.
        let body = self.ask(&"word ".repeat(self.max_len + 1), json!({}));
        match self.client.chat(&body, None).await {
            Err(Ended::Status(400, _)) => self.done("a prompt too long", None),
            Err(e) => self.fail(format!("a prompt too long: {e}, not a 400")),
            Ok(t) => self.fail(format!("a prompt too long was answered: {:?}", t.reply)),
        }
    }

    /// One conversation, its prompts `target` tokens long in the end, over `turns` turns.
    async fn conversation(&self, who: &str, code: u64, target: usize, turns: usize, end: Instant) {
        // An entry is about 25 tokens.
        let entries = (target / 25 / turns).max(1);
        let filler = |turn: usize| {
            (0..entries)
                .map(|i| {
                    let n = turn * entries + i;
                    let (day, count) = (n * 7 % 365, n * 13 % 97);
                    format!("Entry {n} of {who}: on day {day}, {count} crates were counted. ")
                })
                .collect::<String>()
        };
        let secret = format!("cobalt-{code}");
        self.shared().codes.push(code);
        let mut messages = vec![json!({"role": "user", "content": format!(
            "The password of the lighthouse is {secret}. {}\n\nWhat is the password of the lighthouse? \
             Answer in one short sentence.", filler(0)
        )})];
        for turn in 0..turns {
            let kind = match turn {
                0 => "a conversation's first turn",
                _ => "a conversation's next turn",
            };
            let body = self.body(json!(messages), json!({}));
            let Some(r) = self.reply(kind, &body, Some(code)).await else {
                return;
            };
            // A model that thought until its tokens ran out has answered nothing yet.
            let thinking = r.finish == "length" && r.content.is_empty();
            if thinking && names(&r.reasoning, code) {
                return;
            }
            if !names(&r.content, code) {
                return self.fail(format!(
                    "turn {turn} of {who}, {} tokens: no {code} in {r:?}",
                    r.prompt_tokens
                ));
            }
            if Instant::now() > end {
                return;
            }
            messages.push(json!({"role": "assistant", "content": r.content}));
            messages.push(json!({"role": "user", "content": format!(
                "{}\n\nSay the password of the lighthouse again, in one short sentence.", filler(turn + 1)
            )}));
        }
    }

    async fn user(self: Arc<Self>, u: usize, end: Instant) {
        let mut rng = Rng(self.args.seed.wrapping_mul(1 << 20) + u as u64);
        let mut n = 0;
        while Instant::now() < end {
            n += 1;
            let i = rng.below(REPEATED.len() as u64) as usize;
            match rng.below(20) {
                0..=6 => self.repeated(i).await,
                7..=13 => {
                    // Most are short; one in four grows to the whole length asked for.
                    let share = [16, 8, 4, 1][rng.below(4) as usize];
                    let (code, turns) = (10_000 + rng.below(90_000), 2 + rng.below(3) as usize);
                    let target = self.args.long / share;
                    let who = format!("user {u}.{n}");
                    self.conversation(&who, code, target, turns, end).await;
                }
                14..=16 => self.leaves(i, 1 + rng.below(20) as usize).await,
                17 | 18 => self.sampled(rng.below(1 << 30)).await,
                _ => self.too_long().await,
            }
        }
    }

    fn memory(&self) -> String {
        let Some(pid) = self.args.pid else {
            return String::new();
        };
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
        let rss = status.lines().find_map(|l| l.strip_prefix("VmRSS:"));
        format!(
            "; the server holds {}",
            rss.map_or_else(|| "nothing: gone".into(), |s| s.trim().to_string())
        )
    }
}

/// Whether `reply` gives the password `code`. The number is enough: a small model may leave the word
/// before it out (SmolLM2-1.7B, 16 of about 700 replies), which is no fault of the server. It has five
/// digits, more than any number a conversation is filled with.
fn names(reply: &str, code: u64) -> bool {
    let code = code.to_string();
    let numbers = reply.replace(',', "");
    let mut numbers = numbers.split(|c: char| !c.is_ascii_digit());
    numbers.any(|n| n == code)
}

/// Run `args`' traffic, and say how many things failed.
async fn soak(args: Args) -> Result<usize, String> {
    let client = Client {
        at: args.at.clone(),
        silence: Duration::from_secs(args.silence),
    };
    client
        .healthy()
        .await
        .map_err(|e| format!("/health: {e}"))?;
    let (_, mut r) = client.open("GET", "/v1/models", "").await?;
    let mut models = String::new();
    r.read_to_string(&mut models)
        .await
        .map_err(|e| e.to_string())?;
    let models: Value = serde_json::from_str(&models).map_err(|e| e.to_string())?;
    let max_len = models["data"][0]["max_model_len"].as_u64();
    let max_len = max_len.ok_or_else(|| format!("no context in {models}"))? as usize;
    if args.long + 1000 > max_len {
        return Err(format!(
            "--long {}: the server's context is {max_len}, a conversation's replies included",
            args.long
        ));
    }
    let mut s = Soak {
        args,
        client,
        max_len,
        alone: Vec::new(),
        shared: Mutex::default(),
    };
    for prompt in REPEATED {
        let t = s.client.chat(&s.ask(prompt, json!({})), None).await;
        s.alone
            .push(t.map_err(|e| format!("{prompt:?} alone: {e}"))?.reply);
    }
    let s = Arc::new(s);
    let start = Instant::now();
    let end = start + Duration::from_secs_f64(s.args.minutes * 60.0);
    let users: Vec<_> = (0..s.args.users)
        .map(|u| tokio::spawn(s.clone().user(u, end)))
        .collect();
    let window = Duration::from_secs_f64(s.args.window * 60.0);
    let (mut from, mut unwell) = (start, 0);
    let mut last = false;
    while !last {
        last = users.iter().all(tokio::task::JoinHandle::is_finished);
        if !last {
            tokio::time::sleep(Duration::from_secs(1).min(window)).await;
        }
        if let Err(e) = s.client.healthy().await {
            unwell += 1;
            s.fail(format!(
                "/health after {:.0} s: {e}",
                start.elapsed().as_secs_f64()
            ));
            // Gone, not busy: what the users are waiting for will not come.
            if unwell == 3 {
                users.iter().for_each(tokio::task::JoinHandle::abort);
                break;
            }
        } else {
            unwell = 0;
        }
        if last || from.elapsed() >= window {
            let mut tally = std::mem::take(&mut s.shared().window);
            let what = format!(
                "{:.0} min{}",
                start.elapsed().as_secs_f64() / 60.0,
                s.memory()
            );
            tally.print(&what, from.elapsed());
            from = Instant::now();
        }
    }
    for u in users {
        match u.await {
            Err(e) if e.is_panic() => s.fail(format!("the client itself: {e}")),
            _ => {}
        }
    }
    let mut shared = s.shared();
    shared.all.print("in all", start.elapsed());
    println!("SOAK {} failures", shared.failures.len());
    Ok(shared.failures.len())
}

fn main() {
    let args = parse(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprint!("error: {e}\n\n{USAGE}");
        std::process::exit(2);
    });
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build();
    let failures = rt
        .map_err(|e| format!("starting the runtime: {e}"))
        .and_then(|rt| rt.block_on(soak(args)));
    match failures {
        Ok(0) => {}
        Ok(_) => std::process::exit(1),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use axum::{Json, Router};

    /// What is wrong with the server the traffic meets.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        None,
        /// Every hundredth reply has another word in it.
        AnotherWord,
        /// The password asked for is not the one given.
        AnotherPassword,
        /// Some replies hold the last conversation's password besides their own.
        Leaks,
        /// Every fiftieth stream stops without its end.
        CutShort,
        /// A prompt past the context is a server error.
        LongIsAnError,
        /// `/health` stops answering 200.
        Unwell,
    }

    const CONTEXT: usize = 4000;

    /// A server that answers a prompt by a rule: the password in it, or its own length.
    async fn server(fault: Fault) -> String {
        let calls = Arc::new(AtomicU64::new(0));
        let last = Arc::new(Mutex::new(String::new()));
        let chat = move |Json(b): Json<Value>| {
            let n = calls.fetch_add(1, Ordering::Relaxed) + 1;
            let last = last.clone();
            async move {
                let all = b["messages"].to_string();
                if all.matches("word ").count() > CONTEXT {
                    let status = match fault {
                        Fault::LongIsAnError => StatusCode::INTERNAL_SERVER_ERROR,
                        _ => StatusCode::BAD_REQUEST,
                    };
                    return (status, "too long").into_response();
                }
                let mut words = match all.find("cobalt-") {
                    Some(_) if fault == Fault::AnotherPassword && n % 10 == 0 => {
                        "It is cobalt-1.".into()
                    }
                    Some(at) => format!("It is {}", &all[at..at + 12]),
                    None => format!("Of {} bytes, seed {}.", all.len(), b["seed"]),
                };
                if fault == Fault::AnotherWord && n % 100 == 0 {
                    words += " Oh";
                }
                if let Some(at) = all.find("cobalt-") {
                    let before =
                        std::mem::replace(&mut *last.lock().unwrap(), all[at..at + 12].into());
                    if fault == Fault::Leaks && n % 10 == 0 {
                        words += &format!(" and {before}");
                    }
                }
                let mut out = String::new();
                for w in words.split_inclusive(' ') {
                    let v = json!({"choices": [{"delta": {"content": w}}]});
                    out += &format!("data: {v}\n\n");
                }
                if fault == Fault::CutShort && n % 50 == 0 {
                    return out.into_response();
                }
                let v = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
                let u =
                    json!({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}});
                out += &format!("data: {v}\n\ndata: {u}\n\ndata: [DONE]\n\n");
                out.into_response()
            }
        };
        let asked = Arc::new(AtomicU64::new(0));
        let health = move || {
            let sick = fault == Fault::Unwell && asked.fetch_add(1, Ordering::Relaxed) > 5;
            async move {
                match sick {
                    true => StatusCode::SERVICE_UNAVAILABLE,
                    false => StatusCode::OK,
                }
            }
        };
        let models = || async { Json(json!({"data": [{"max_model_len": CONTEXT}]})) };
        let routes = Router::new()
            .route("/health", get(health))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        at
    }

    #[test]
    fn a_reply_names_the_password_by_its_number() {
        for right in ["It is cobalt-52021.", "The password is 52021.", "52,021"] {
            assert!(names(right, 52_021), "{right}");
        }
        for wrong in [
            "It is cobalt-5202.",
            "It is cobalt-520210.",
            "It is cobalt.",
            "",
        ] {
            assert!(!names(wrong, 52_021), "{wrong}");
        }
    }

    /// A good server passes; each kind of bad one is caught.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_good_server_passes_and_each_fault_is_seen() {
        for fault in [
            Fault::None,
            Fault::AnotherWord,
            Fault::AnotherPassword,
            Fault::Leaks,
            Fault::CutShort,
            Fault::LongIsAnError,
            Fault::Unwell,
        ] {
            let at = server(fault).await;
            let args = "--model m --minutes 0.02 --window 0.001 --long 500 --silence 5 --at";
            let args = args.split(' ').map(String::from).chain([at]);
            let failures = soak(parse(args).unwrap()).await.unwrap();
            assert_eq!(failures > 0, fault != Fault::None, "{fault:?}: {failures}");
        }
    }

    /// Another word is a failure where no longer request is under way, and only then.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_reply_may_differ_only_beside_a_longer_request() {
        let at = server(Fault::None).await;
        let args = "--model m --same-to 1000 --at".split(' ').map(String::from);
        let args = parse(args.chain([at.clone()])).unwrap();
        let client = Client {
            at,
            silence: Duration::from_secs(5),
        };
        let s = Soak {
            args,
            client,
            max_len: CONTEXT,
            alone: vec![Reply::default(); REPEATED.len()],
            shared: Mutex::default(),
        };
        let counts = |s: &Soak| {
            let s = s.shared();
            (s.failures.len() as u64, s.all.differed)
        };
        s.repeated(0).await;
        assert_eq!(counts(&s), (1, 0), "no long request");
        s.shared().long = [1, 1];
        s.repeated(0).await;
        assert_eq!(counts(&s), (1, 1), "beside one");
        // One that came and went while the reply was made.
        s.shared().long = [0, 1];
        let before = s.no_long();
        s.reply("a long one", &s.ask(&"x".repeat(3000), json!({})), None)
            .await;
        s.differs(before, String::new());
        assert_eq!(counts(&s), (1, 2), "one came and went");
        s.repeated(0).await;
        assert_eq!(counts(&s), (2, 2), "none any more");
    }
}
