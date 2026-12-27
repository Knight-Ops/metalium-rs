//! What a reply may say next, where it has tools: any reasoning and any text, but a call only in the model's own
//! markup, of a tool that was declared, with the arguments its schema asks for ([`Rules`]); and, where the
//! request asks for a call, no end before one. Or, where it asks for JSON, a text that is that.
//!
//! One grammar holds for a whole reply, from its first token to its last. A decoder need not ask before it
//! chooses: a token that is [allowed](Rules::take) is the one that a choice among the allowed alone would
//! have been, for the most likely one of all is the most likely of any part it is in. Only for one that is
//! not is there a [mask](Rules::mask) to choose again by.

use std::fmt::Write;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::SimpleVob;
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Map, Value};
use toktrie_hf_tokenizers::ByteTokenizer;

use crate::text::{err, TextError};
use crate::tools::types;

/// Whether a reply has to call, and what.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    #[default]
    Auto,
    /// Some tool.
    Required,
    /// This one.
    Named(String),
}

/// How a family of models writes a reply, by the ids of its control tokens.
#[derive(Clone, Debug)]
pub(crate) enum Markup {
    /// `reasoning</think>text<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n
    /// </tool_call>`.
    Qwen {
        think_close: u32,
        open: u32,
        close: u32,
    },
    /// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{..}}<|end_message|>`; `<|content_thinking|>` or `<|content_text|>` where it is no call.
    Inkling {
        model: u32,
        thinking: u32,
        text: u32,
        invoke: u32,
        end: u32,
    },
    /// ` to=NAME<|message|><atem:function_calls>..<|eom|>`, each message after the first behind
    /// `<|start|>assistant`; to `self`, `commentary` or `user` where it is no call.
    Glimmer { start: u32, message: u32, end: u32 },
}

/// Makes a request's [`Rules`]; of one model's tokenizer, once.
pub struct Grammars {
    factory: ParserFactory,
    markup: Markup,
    stops: Vec<u32>,
}

fn failed(e: &dyn std::fmt::Display) -> TextError {
    err(format!("a reply's grammar: {e:#}"))
}

/// More required arguments than these are asked for in the schema's order: each order of fewer is allowed.
const ANY_ORDER: usize = 6;

/// `s` within a grammar's quotes.
fn quoted(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out + "\""
}

/// Glimmer's names within an attribute, as its template escapes them.
fn attribute(s: &str) -> String {
    let s = s.replace('&', "&amp;").replace('<', "&lt;");
    let s = s.replace('>', "&gt;").replace('"', "&quot;");
    s.replace('\'', "&#39;")
}

fn any_but(ids: impl IntoIterator<Item = u32>) -> String {
    let ids: Vec<String> = ids.into_iter().map(|i| i.to_string()).collect();
    format!("<[^{}]>", ids.join(","))
}

/// A tool's schema with the definitions it refers to brought to `inner`, a part of it.
fn with_definitions(inner: &Value, schema: &Value) -> Value {
    let mut out = inner.clone();
    if let Some(o) = out.as_object_mut() {
        for k in ["$defs", "definitions"] {
            if let Some(d) = schema.get(k) {
                o.entry(k).or_insert_with(|| d.clone());
            }
        }
    }
    out
}

/// How an argument is written in a family whose calls are not JSON, as [`crate::tools`] reads it.
enum Written {
    /// Any text, as it is.
    Text,
    /// One of these.
    OneOf(Vec<String>),
    /// JSON, or one of these words: Python's for some of it, as Qwen3.5's template writes them.
    Json(Vec<&'static str>),
}

fn written(schema: &Value, root: &Value) -> Written {
    let mut s = schema;
    for _ in 0..8 {
        let Some(to) = s["$ref"].as_str().and_then(|r| r.strip_prefix('#')) else {
            break;
        };
        s = root.pointer(to).unwrap_or(&Value::Null);
    }
    let listed = s["enum"].as_array().cloned();
    let listed = listed.or_else(|| s.get("const").map(|c| vec![c.clone()]));
    if let Some(all) = listed.filter(|a| !a.is_empty()) {
        // A text bare, anything else its JSON.
        let bare = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_owned);
        return Written::OneOf(all.iter().map(bare).collect());
    }
    let mut may = Vec::new();
    types(schema, root, 8, &mut may);
    match may.is_empty() || may.contains(&"string") {
        true => Written::Text,
        false => {
            let words = [("boolean", "True"), ("boolean", "False"), ("null", "None")];
            let words = words.iter().filter(|(t, _)| may.contains(t));
            Written::Json(words.map(|(_, w)| *w).collect())
        }
    }
}

/// The words around an argument in a family whose calls are not JSON.
struct Around {
    open: fn(&str) -> String,
    close: &'static str,
}

/// The rules named `{at}` for a call's arguments, each between `around`'s words: any order, each required
/// one once.
fn arguments(out: &mut String, at: &str, schema: &Value, around: &Around) {
    let none = Map::new();
    let all = schema["properties"].as_object().unwrap_or(&none);
    let required = schema["required"].as_array().into_iter().flatten();
    let required: Vec<&str> = required.filter_map(Value::as_str).collect();
    let mut free = Vec::new();
    let mut asked = Vec::new();
    for (i, (name, s)) in all.iter().enumerate() {
        let rule = format!("{at}_p{i}");
        let open = quoted(&(around.open)(name));
        let close = quoted(around.close);
        let _ = match written(s, schema) {
            Written::Text => {
                let _ = writeln!(out, "{rule}: {open} {rule}v");
                writeln!(out, "{rule}v[suffix={close}]: /(?s:.*)/")
            }
            Written::OneOf(all) => {
                let all: Vec<_> = all.iter().map(|v| quoted(v)).collect();
                writeln!(out, "{rule}: {open} ({}) {close}", all.join(" | "))
            }
            Written::Json(words) => {
                let words: String = words.iter().map(|w| format!(" | \"{w}\"")).collect();
                let _ = writeln!(out, "{rule}: {open} ({rule}v{words}) {close}");
                writeln!(out, "{rule}v: %json {}", with_definitions(s, schema))
            }
        };
        match required.contains(&name.as_str()) {
            true => asked.push(rule),
            false => free.push(rule),
        }
    }
    let any = format!("{at}_any");
    let _ = match free.is_empty() {
        true => writeln!(out, "{any}: \"\""),
        false => writeln!(out, "{any}: ({})*", free.join(" | ")),
    };
    if asked.len() > ANY_ORDER {
        let each: Vec<_> = asked.iter().map(|r| format!("{r} {any}")).collect();
        let _ = writeln!(out, "{at}: {any} {}", each.join(" "));
        return;
    }
    // A rule for each set of the required ones still to come.
    let last = (1usize << asked.len()) - 1;
    for left in 0..=last {
        let name = |left: usize| match left == last {
            true => at.to_owned(),
            false => format!("{at}_l{left}"),
        };
        let next = asked.iter().enumerate().filter(|(i, _)| left >> i & 1 == 1);
        let next: Vec<_> = next
            .map(|(i, r)| format!("{r} {}", name(left & !(1 << i))))
            .collect();
        let _ = match next.is_empty() {
            true => writeln!(out, "{}: {any}", name(left)),
            false => writeln!(out, "{}: {any} ({})", name(left), next.join(" | ")),
        };
    }
}

/// A schema for JSON as Inkling was taught to write it: no spaces, a call's arguments by name.
fn compact(schema: &Value) -> Value {
    let mut s = match schema.is_object() {
        true => schema.clone(),
        false => json!({"type": "object"}),
    };
    if let Some(p) = s.get_mut("properties").and_then(Value::as_object_mut) {
        let mut all: Vec<_> = std::mem::take(p).into_iter().collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        p.extend(all);
    }
    s["x-guidance"] =
        json!({"whitespace_flexible": false, "item_separator": ",", "key_separator": ":"});
    s
}

impl Grammars {
    pub(crate) fn new(
        tokenizer: &[u8],
        markup: Markup,
        stops: Vec<u32>,
    ) -> Result<Grammars, TextError> {
        let env = ByteTokenizer::from_json_bytes(tokenizer).map_err(|e| failed(&e))?;
        let env = env.into_tok_env(None).map_err(|e| failed(&e))?;
        let mut factory = ParserFactory::new_simple(&env).map_err(|e| failed(&e))?;
        factory.quiet();
        Ok(Grammars {
            factory,
            markup,
            stops,
        })
    }

    /// The body of a call of `name`, as rule `{at}`.
    fn call(&self, out: &mut String, at: &str, name: &str, schema: &Value) {
        let q = quoted;
        match &self.markup {
            Markup::Qwen { open, close, .. } => {
                let around = Around {
                    open: |k| format!("<parameter={k}>\n"),
                    close: "\n</parameter>\n",
                };
                arguments(out, &format!("{at}_a"), schema, &around);
                let head = q(&format!("\n<function={name}>\n"));
                let _ = writeln!(
                    out,
                    "{at}: <[{open}]> {head} {at}_a \"</function>\\n\" <[{close}]>"
                );
            }
            Markup::Inkling { invoke, end, .. } => {
                let head = format!("{{\"name\":{},\"args\":", Value::from(name));
                let _ = writeln!(
                    out,
                    "{at}: {} <[{invoke}]> {} {at}_a \"}}\" <[{end}]>\n{at}_a: %json {}",
                    q(name),
                    q(&head),
                    compact(schema)
                );
            }
            Markup::Glimmer { message, .. } => {
                let around = Around {
                    open: |k| format!("<atem:parameter name=\"{}\">", attribute(k)),
                    close: "</atem:parameter>\n",
                };
                arguments(out, &format!("{at}_a"), schema, &around);
                let to = q(&format!(" to={name}"));
                let head = format!(
                    "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                    attribute(name)
                );
                let _ = writeln!(
                    out,
                    "{at}: {to} <[{message}]> {} {at}_a \"</atem:invoke>\\n</atem:function_calls>\"",
                    q(&head)
                );
            }
        }
    }

    /// The whole reply where its text is JSON, by a rule `answer`, and `call` is a rule if there are `calls`.
    fn formatted(&self, calls: bool, one: bool, reasoning: bool) -> String {
        let stops = || self.stops.iter().copied();
        let or = |call: &str, again: &str| match (calls, one) {
            (false, _) => String::new(),
            (true, true) => format!(" | {call}"),
            (true, false) => format!(" | {call} ({again} {call})*"),
        };
        match self.markup {
            Markup::Qwen { think_close, .. } => {
                let think = match reasoning {
                    true => format!(
                        "({})* <[{think_close}]> ",
                        any_but(stops().chain([think_close]))
                    ),
                    false => String::new(),
                };
                format!(
                    "start: {think}gap (answer{})\ngap: /\\n*/\n",
                    or("call", "gap")
                )
            }
            Markup::Inkling {
                model,
                thinking,
                text,
                end,
                ..
            } => {
                let said = any_but(stops().chain([end, model]));
                format!(
                    "start: (<[{model}]> <[{thinking}]> ({said})* <[{end}]>)* <[{model}]> \
                     (<[{text}]> answer <[{end}]>{})\n",
                    or("call", &format!("<[{model}]>"))
                )
            }
            Markup::Glimmer {
                start,
                message,
                end,
            } => {
                let said = any_but(stops().chain([end, start]));
                let next = format!("<[{end}]> <[{start}]> \"assistant\"");
                format!(
                    "start: (\" to=self\" <[{message}]> ({said})* {next})* \
                     (\" to=user\" <[{message}]> answer{})\n",
                    or("call", &next)
                )
            }
        }
    }

    /// The whole reply, with a rule `call` for any one call; `reasoning` where the prompt has begun it.
    fn reply(&self, must: bool, one: bool, reasoning: bool) -> String {
        let stops = || self.stops.iter().copied();
        // After its call, or its calls.
        let more = |again: &str| match one {
            true => String::new(),
            false => format!(" ({again})*"),
        };
        match self.markup {
            Markup::Qwen {
                think_close, open, ..
            } => {
                let think = match reasoning {
                    true => format!(
                        "({})* <[{think_close}]> ",
                        any_but(stops().chain([think_close]))
                    ),
                    false => String::new(),
                };
                let text = any_but(stops().chain([open]));
                match must {
                    true => format!("start: {think}gap call{}\ngap: /\\n*/\n", more("gap call")),
                    false => format!("start: {think}text (call text)*\ntext: ({text})*\n"),
                }
            }
            Markup::Inkling {
                model,
                thinking,
                text,
                end,
                ..
            } => {
                let said = any_but(stops().chain([end, model]));
                let part = |kind: u32| format!("<[{kind}]> ({said})* <[{end}]>");
                let think = format!("think: {}\n", part(thinking));
                match must {
                    true => format!(
                        "start: (<[{model}]> think)* <[{model}]> call{}\n{think}",
                        more(&format!("<[{model}]> call"))
                    ),
                    false => format!(
                        "start: (<[{model}]> message)+\nmessage: think | said | call\n\
                         {think}said: {}\n",
                        part(text)
                    ),
                }
            }
            Markup::Glimmer {
                start,
                message,
                end,
            } => {
                let said = any_but(stops().chain([end, start]));
                let to = |who: &str| format!("\" to={who}\" <[{message}]> ({said})*");
                let next = format!("<[{end}]> <[{start}]> \"assistant\"");
                let think = format!("think: {}\n", to("self"));
                match must {
                    true => format!(
                        "start: (think {next})* call{}\n{think}",
                        more(&format!("{next} call"))
                    ),
                    false => format!(
                        "start: message ({next} message)*\nmessage: think | said | call\n\
                         {think}said: {} | {}\n",
                        to("user"),
                        to("commentary")
                    ),
                }
            }
        }
    }

    /// The rules for a reply with `tools` (Chat Completions' form): `choice` of them, at most `one` call,
    /// `reasoning` where the prompt ends within the model's reasoning. With a `format`, a JSON schema, the
    /// reply's text is JSON of it, where it makes no call.
    pub fn rules(
        &self,
        tools: &[Value],
        choice: &Choice,
        one: bool,
        reasoning: bool,
        format: Option<&Value>,
    ) -> Result<Rules, TextError> {
        let mut out = String::new();
        let mut calls = Vec::new();
        for (i, t) in tools.iter().enumerate() {
            let f = &t["function"];
            let name = f["name"].as_str().unwrap_or_default();
            if matches!(choice, Choice::Named(n) if n != name) {
                continue;
            }
            let at = format!("t{i}");
            let mut rule = String::new();
            self.call(&mut rule, &at, name, &f["parameters"]);
            // A schema that is not understood asks for nothing but an object, unless it was to be kept to.
            let alone = format!("start: {at}\n{rule}");
            if let Err(e) = self
                .factory
                .create_parser(TopLevelGrammar::from_lark(alone))
            {
                if f["strict"] == true {
                    let why = format!("{e:#}");
                    let why = why.lines().next().unwrap_or_default();
                    return Err(err(format!(
                        "tool {name:?}: its schema cannot be kept to: {why}"
                    )));
                }
                rule.clear();
                self.call(&mut rule, &at, name, &loose(&f["parameters"]));
            }
            out += &rule;
            calls.push(at);
        }
        let must = *choice != Choice::Auto;
        if calls.is_empty() && (must || format.is_none()) {
            return Err(match choice {
                Choice::Named(n) => err(format!("no tool is named {n:?}")),
                _ => err("a call is asked for and no tool is declared"),
            });
        }
        let mut grammar = match format.filter(|_| !must) {
            Some(schema) => {
                // Its properties in the schema's order: a reply may reason in the first.
                self.formatted(!calls.is_empty(), one, reasoning)
                    + &format!("answer: %json {schema}\n")
            }
            None => self.reply(must, one, reasoning),
        };
        if !calls.is_empty() {
            let _ = writeln!(grammar, "call: {}\n{out}", calls.join(" | "));
        }
        let parser = self
            .factory
            .create_parser(TopLevelGrammar::from_lark(grammar));
        let parser = parser.map_err(|e| err(format!("the reply as a grammar: {e:#}")))?;
        Ok(Rules {
            matcher: Matcher::new(Ok(parser)),
            known: self.factory.tok_env().tok_trie().vocab_size(),
            stops: self.stops.clone(),
        })
    }
}

/// `schema`'s arguments by name, each any JSON or text.
fn loose(schema: &Value) -> Value {
    let all = schema["properties"].as_object().into_iter().flatten();
    let all: Map<String, Value> = all
        .map(|(k, s)| {
            // Read as text or JSON all the same (`crate::tools`), and here only what it may be.
            let mut may = Vec::new();
            types(s, schema, 8, &mut may);
            may.dedup();
            match may.is_empty() {
                true => (k.clone(), json!({})),
                false => (k.clone(), json!({"type": may})),
            }
        })
        .collect();
    json!({"type": "object", "properties": all})
}

/// Where a reply is in its grammar.
pub struct Rules {
    matcher: Matcher,
    stops: Vec<u32>,
    /// The tokenizer's ids are below this; a model's logits may go on past them.
    known: usize,
}

impl Rules {
    /// Those of a grammar over the tokens of `env`.
    #[cfg(test)]
    pub(crate) fn of(grammar: &str, env: &llguidance::toktrie::TokEnv, stops: Vec<u32>) -> Rules {
        let factory = ParserFactory::new_simple(env).unwrap();
        let parser = factory.create_parser(TopLevelGrammar::from_lark(grammar.into()));
        Rules {
            matcher: Matcher::new(parser),
            stops,
            known: env.tok_trie().vocab_size(),
        }
    }

    /// Whether nothing can follow but the reply's end.
    fn over(&self) -> bool {
        self.matcher.is_stopped() && !self.matcher.is_error()
    }

    /// Go on with `token` if it is allowed; a stop is where the reply may end.
    pub fn take(&mut self, token: u32) -> Result<bool, TextError> {
        if self.over() {
            return Ok(self.stops.contains(&token));
        }
        if self.stops.contains(&token) {
            return self.matcher.is_accepting().map_err(|e| failed(&e));
        }
        if token as usize >= self.known {
            return Ok(false);
        }
        Ok(self
            .matcher
            .try_consume_tokens(&[token])
            .map_err(|e| failed(&e))?
            == 1)
    }

    /// The tokens allowed next, the stops among them where the reply may end.
    pub fn mask(&mut self) -> Result<Mask, TextError> {
        if self.over() {
            return Ok(Mask::Only(self.stops.clone()));
        }
        let mut mask = self.matcher.compute_mask().map_err(|e| failed(&e))?;
        let ends = self.matcher.is_accepting().map_err(|e| failed(&e))?;
        let tokens = mask.len();
        for &s in self.stops.iter().filter(|&&s| (s as usize) < tokens) {
            match ends {
                true => mask.allow_token(s),
                false => mask.disallow_token(s),
            }
        }
        Ok(Mask::Of(mask))
    }
}

/// The tokens allowed at a place of a reply.
pub enum Mask {
    Of(SimpleVob),
    /// The reply is over: a stop.
    Only(Vec<u32>),
}

impl Mask {
    pub fn allows(&self, token: u32) -> bool {
        match self {
            Mask::Of(m) => (token as usize) < m.len() && m.is_allowed(token),
            Mask::Only(stops) => stops.contains(&token),
        }
    }
}
