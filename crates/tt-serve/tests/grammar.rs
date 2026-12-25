//! What the grammars let a reply say, against what the models' own templates write and what the server reads.
#![cfg(feature = "weights")]

use std::time::Instant;

use serde_json::{json, Map, Value};
use tt_serve::grammar::{Choice, Rules};
use tt_serve::models::Model;
use tt_serve::score::misfit;
use tt_serve::text::Text;
use tt_serve::tools::ToolCall;

const MODELS: [Model; 4] = [
    Model::Qwen4_35bA3b,
    Model::Qwen3_5_4b,
    Model::Inkling2Mini,
    Model::MuseGlimmer1_5,
];

fn tools() -> Vec<Value> {
    let tool = |name: &str, parameters: Value| {
        json!({"type": "function", "function": {
            "name": name, "description": "", "parameters": parameters}})
    };
    vec![
        tool(
            "edit",
            json!({"type": "object", "additionalProperties": false, "required": ["path", "text"],
            "$defs": {"Unit": {"enum": ["C", "F"]}},
            "properties": {
                "text": {"type": "string"},
                "path": {"type": "string"},
                "all": {"type": "boolean"},
                "ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
                "unit": {"$ref": "#/$defs/Unit"},
            }}),
        ),
        tool("now", json!({"type": "object", "properties": {}})),
        tool(
            "count",
            json!({"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}),
        ),
    ]
}

fn call(name: &str, arguments: Value) -> Value {
    json!({"id": "c1", "type": "function",
        "function": {"name": name, "arguments": arguments.to_string()}})
}

struct Setup {
    text: Text,
    prompt: Vec<u32>,
    user: Vec<Value>,
}

fn setup(m: Model) -> Setup {
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let user = vec![json!({"role": "user", "content": "Go on"})];
    let prompt = text.chat_ids_with(&user, &tools(), &Map::new()).unwrap();
    Setup { text, prompt, user }
}

impl Setup {
    fn rules(&self, choice: Choice, one: bool) -> Rules {
        let reasoning = self.text.reply(&self.prompt).in_reasoning();
        let made = self.text.grammars().unwrap().unwrap();
        made.rules(&tools(), &choice, one, reasoning, None).unwrap()
    }

    /// The ids of `reply`, an assistant's message, as the template writes it after the prompt.
    fn ids(&self, reply: Value) -> Vec<u32> {
        let ids = self
            .text
            .reply_ids(&self.user, &tools(), &Map::new(), &reply);
        ids.unwrap()
    }

    /// The first of `ids`, and the stop after them, that is not allowed; the mask says the same of each.
    fn refused(&self, mut rules: Rules, ids: &[u32]) -> Option<usize> {
        let stop = self.text.stops()[0];
        ids.iter().copied().chain([stop]).position(|t| {
            let masked = rules.mask().unwrap().allows(t);
            let taken = rules.take(t).unwrap();
            assert_eq!(masked, taken, "{:?}", self.text.decode(&[t]));
            !taken
        })
    }

    fn read(&self, ids: &[u32]) -> (String, Vec<ToolCall>) {
        let tools = tools();
        let mut r = self.text.reply_with(&self.prompt, &tools);
        let (mut said, mut calls) = (String::new(), Vec::new());
        for d in ids.iter().map(|&t| r.push(t).unwrap()).collect::<Vec<_>>() {
            said += &d.content;
            calls.extend(d.calls);
        }
        let d = r.finish().unwrap();
        calls.extend(d.calls);
        (said + &d.content, calls)
    }
}

#[test]
fn what_the_templates_write_is_allowed() {
    let text = "Twenty \"quoted\" lines\n\n  of <b>text</b> & é 漢字 </parameter\n";
    let edit = call(
        "edit",
        json!({"path": "a b.txt", "text": text, "all": true, "ids": [1, 22], "unit": "C"}),
    );
    for m in MODELS {
        let s = setup(m);
        let allowed = |what: &str, choice: Choice, one: bool, reply: Value| {
            let ids = s.ids(reply);
            let at = s.refused(s.rules(choice, one), &ids);
            let said = s.text.decode(&ids[..at.unwrap_or(0).min(ids.len())]);
            assert_eq!(at, None, "{m:?}, {what}: refused after {said:?} of {ids:?}");
        };
        let refused = |what: &str, choice: Choice, one: bool, reply: Value| {
            let at = s.refused(s.rules(choice, one), &s.ids(reply));
            assert!(at.is_some(), "{m:?}, {what}");
        };
        let says = |calls: &[&Value]| {
            json!({"role": "assistant", "content": "", "reasoning_content": "I have\n\nto edit.",
                "tool_calls": calls})
        };
        let now = call("now", json!({}));
        let named = |n: &str| Choice::Named(n.into());
        allowed("a call", Choice::Auto, false, says(&[&edit]));
        allowed("a call asked for", Choice::Required, false, says(&[&edit]));
        allowed("one", Choice::Required, true, says(&[&edit]));
        allowed("the one named", named("edit"), true, says(&[&edit]));
        allowed("no arguments", named("now"), true, says(&[&now]));
        allowed("two", Choice::Auto, false, says(&[&edit, &now]));
        allowed(
            "two asked for",
            Choice::Required,
            false,
            says(&[&edit, &now]),
        );
        refused("two for one", Choice::Required, true, says(&[&edit, &now]));
        refused("another than named", named("now"), false, says(&[&edit]));
        for (what, name, arguments) in [
            ("no such tool", "delete", json!({})),
            ("an argument missing", "edit", json!({"path": "a"})),
            ("a wrong type", "count", json!({"n": "many"})),
            (
                "not one of its values",
                "edit",
                json!({"path": "a", "text": "b", "unit": "K"}),
            ),
            (
                "too many",
                "edit",
                json!({"path": "a", "text": "b", "ids": [1, 2, 3, 4]}),
            ),
        ] {
            refused(what, Choice::Auto, false, says(&[&call(name, arguments)]));
        }
        // Text alone is a reply, but not where a call is asked for.
        let text =
            json!({"role": "assistant", "content": "It is\n\n1 < 2.", "reasoning_content": "Hm."});
        allowed("text", Choice::Auto, false, text.clone());
        refused("text for a call", Choice::Required, false, text);
    }
}

/// Some draws, the same every time.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((self.0 >> 33) as usize) % n
    }
}

#[test]
fn whatever_is_allowed_is_a_call_the_server_reads_and_its_schema_allows() {
    for m in MODELS {
        let s = setup(m);
        // What calls are made of, or a text without end would never come to its close.
        let whole = [
            json!({"path": "a", "text": "b\nc", "all": true, "ids": [1], "unit": "F"}),
            json!({"path": "7", "text": ""}),
        ];
        let mut usual: Vec<u32> = Vec::new();
        for a in &whole {
            usual.extend(
                s.ids(json!({"role": "assistant", "content": "", "reasoning_content": "So.", "tool_calls": [
                call("edit", a.clone()), call("now", json!({})), call("count", json!({"n": 3}))]})),
            );
        }
        usual.sort_unstable();
        usual.dedup();
        let mut dice = Dice(7);
        let (mut calls, mut longest) = (0, 0.0f64);
        // A mask takes fifty times as long unoptimised.
        let rounds = if cfg!(debug_assertions) { 6 } else { 60 };
        for round in 0..rounds {
            let mut rules = s.rules(Choice::Required, true);
            let mut ids = Vec::new();
            let ended = loop {
                let t0 = Instant::now();
                let mask = rules.mask().unwrap();
                longest = longest.max(t0.elapsed().as_secs_f64());
                if s.text.stops().iter().any(|&t| mask.allows(t)) {
                    break true;
                }
                if ids.len() > 3000 {
                    break false;
                }
                let likely: Vec<u32> = usual.iter().copied().filter(|&t| mask.allows(t)).collect();
                let t = match likely.is_empty() || dice.below(12) == 0 {
                    false => likely[dice.below(likely.len())],
                    true => {
                        let from = dice.below(200_000) as u32;
                        let all = (from..260_000).chain(0..from);
                        all.into_iter().find(|&t| mask.allows(t)).expect("a token")
                    }
                };
                assert!(rules.take(t).unwrap());
                ids.push(t);
            };
            if !ended {
                continue;
            }
            let (said, read) = s.read(&ids);
            let whole = s.text.decode(&ids).unwrap();
            assert_eq!(read.len(), 1, "{m:?}, {round}: {said:?} of {whole:?}");
            let c = &read[0];
            let of = tools()
                .into_iter()
                .find(|t| t["function"]["name"] == c.name);
            let schema = of.expect("a tool of ours")["function"]["parameters"].clone();
            let arguments: Value = serde_json::from_str(&c.arguments).unwrap();
            let wrong = misfit(&arguments, &schema, &c.name);
            assert_eq!(wrong, None, "{m:?}, {round}: {} of {whole:?}", c.arguments);
            calls += 1;
        }
        println!(
            "{m:?}: {calls} of {rounds} ended; the longest mask {:.1} ms",
            longest * 1e3
        );
        assert!(calls > rounds / 2, "{m:?}: {calls}");
    }
}

#[test]
fn a_long_reply_costs_little_a_token() {
    for m in MODELS {
        let s = setup(m);
        let line = s.text.raw_ids("    let x = f(a, b);\n").unwrap();
        let mut ids =
            s.ids(json!({"role": "assistant", "content": "", "reasoning_content": "So:"}));
        // Within the reasoning, the one place all four are in after their first tokens.
        ids.truncate(if s.text.reply(&s.prompt).in_reasoning() {
            1
        } else {
            3
        });
        let mut rules = s.rules(Choice::Auto, false);
        for &t in &ids {
            assert!(rules.take(t).unwrap(), "{m:?} {ids:?}");
        }
        let (n, t0) = (20_000, Instant::now());
        for i in 0..n {
            assert!(rules.take(line[i % line.len()]).unwrap(), "{m:?} at {i}");
        }
        let each = t0.elapsed().as_secs_f64() / n as f64 * 1e6;
        println!("{m:?}: {each:.1} us a token over {n}");
    }
}
