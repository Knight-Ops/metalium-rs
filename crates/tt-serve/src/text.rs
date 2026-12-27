//! A model's text: its chat template (Jinja, as `transformers` renders it), its tokenizer
//! (`tokenizer.json`), the ids that end a reply, and how a reply's ids become OpenAI's `content`
//! and `reasoning_content` as they stream.
//!
//! Everything here is read from the checkpoint's pinned files (`PINS.toml`), never restated: the
//! template and the special tokens are the model's own.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Environment, ErrorKind};
use serde_json::{Map, Value as Json};
use tokenizers::Tokenizer;

use crate::grammar::{Grammars, Markup};
use crate::tools::{self, qwen, Format, ToolCall};

/// Why a model's text could not be read, or a request's text rendered.
#[derive(Clone, Debug)]
pub struct TextError(pub String);

impl std::fmt::Display for TextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TextError {}

pub(crate) fn err(s: impl Into<String>) -> TextError {
    TextError(s.into())
}

/// How a model marks the parts of its reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// All of it is the reply (SmolLM2).
    Plain,
    /// Reasoning between `<think>` and `</think>`, the reply after (Qwen3.5); the template may open
    /// the reasoning in the prompt.
    Think,
    /// As [`Family::Think`], and a message's text is never a control token, however it reads
    /// (Qwen4: its own encoder tokenises data apart from the protocol's markup, and says that a
    /// template's flat string does not give the ids it was trained on).
    ThinkLiteral,
    /// Messages of the model's own (`<|message_model|>`), each a part opened by a content token:
    /// `<|content_thinking|>` reasoning, `<|content_text|>` the reply, a tool call otherwise
    /// (Inkling 2).
    Channels,
    /// Messages each with a recipient in its header, `<|start|>assistant to=self<|message|>`: `self`
    /// is reasoning, any other recipient or none the reply. `<|eom|>` ends a message and another
    /// may follow; `<|eot|>` ends the turn (Muse Glimmer 1.5). Its template breaks up every `<|` in a
    /// message's text itself, so that the text holds no control token, and its flat string gives the
    /// ids the model was trained on.
    Recipients,
}

/// Which field of OpenAI's reply a token's text goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Content,
    Reasoning,
    /// A tool call, read once it ends ([`Format`]).
    Call,
    /// Markup: a message's header, a tool call where none was declared, between parts.
    Hidden,
}

/// The ids that switch a reply's channel (every family's but `Family::Plain`).
#[derive(Clone, Debug, Default)]
struct Controls {
    think_open: Option<u32>,
    think_close: Option<u32>,
    content: Vec<u32>,
    reasoning: Vec<u32>,
    hidden: Vec<u32>,
    /// `Family::Recipients`' `<|start|>`, `<|message|>` and `<|eom|>`.
    header: Option<[u32; 3]>,
    /// What opens a tool call, where a token does.
    call_open: Option<u32>,
    /// What closes one, where that is not what opens or closes anything else: the reply goes on.
    call_close: Option<u32>,
}

/// A model's chat template, tokenizer and stop ids.
pub struct Text {
    tokenizer: Tokenizer,
    /// `tokenizer` with no control tokens, for the text of messages; `None` where the template sees to
    /// it (`Family::Recipients`).
    literal: Option<Tokenizer>,
    /// The control tokens and their ids, the longest first.
    added: Vec<(String, u32)>,
    /// `generation_config.json`'s.
    suggested: Suggested,
    env: Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    stops: Vec<u32>,
    family: Family,
    controls: Controls,
    /// `tokenizer.json`, and the grammars made of it at the first use.
    file: PathBuf,
    grammars: OnceLock<Result<Grammars, TextError>>,
}

/// A special token in `tokenizer_config.json`: a string, or `{"content": ...}`.
fn token_string(v: Option<&Json>) -> Option<String> {
    match v? {
        Json::String(s) => Some(s.clone()),
        Json::Object(o) => o.get("content")?.as_str().map(str::to_owned),
        _ => None,
    }
}

fn read_json(path: &Path) -> Result<Json, TextError> {
    let s = std::fs::read_to_string(path)
        .map_err(|e| err(format!("reading {}: {e}", path.display())))?;
    serde_json::from_str(&s).map_err(|e| err(format!("parsing {}: {e}", path.display())))
}

/// `transformers`' template tags that render nothing at inference (`{% generation %}` marks the
/// assistant's tokens for training masks), removed so a standard Jinja engine parses the rest.
fn strip_generation_tags(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else {
            break;
        };
        let tag = &rest[start + 2..start + len];
        let name = tag.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..start]);
        if name != "generation" && name != "endgeneration" {
            out.push_str(&rest[start..start + len + 2]);
        }
        rest = &rest[start + len + 2..];
    }
    out.push_str(rest);
    out
}

/// Python's `json.dumps(value, ensure_ascii=False, sort_keys=.., separators=.., indent=..)`, which
/// `transformers` registers as Jinja's `tojson`: maps in their own order unless sorted, Python's
/// separators (`", "` and `": "`, or `","` and `": "` with an indent).
fn py_json(
    v: &Value,
    sort_keys: bool,
    item: &str,
    key: &str,
    indent: Option<usize>,
    depth: usize,
    out: &mut String,
) -> Result<(), minijinja::Error> {
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * depth));
        }
    };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            let j = serde_json::to_value(v).map_err(|e| {
                minijinja::Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}"))
            })?;
            match j.as_f64() {
                // Python writes a float's integral value with its `.0`.
                Some(f) if j.is_f64() && f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 => {
                    out.push_str(&format!("{f:.1}"))
                }
                _ => out.push_str(&j.to_string()),
            }
        }
        ValueKind::String => {
            out.push_str(&Json::String(v.as_str().unwrap_or("").into()).to_string())
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                newline(out, depth + 1);
                py_json(x, sort_keys, item, key, indent, depth + 1, out)?;
            }
            if !items.is_empty() {
                newline(out, depth);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            if sort_keys {
                keys.sort_by_key(|k| k.to_string());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                newline(out, depth + 1);
                out.push_str(&Json::String(k.to_string()).to_string());
                out.push_str(key);
                py_json(
                    &v.get_item(k)?,
                    sort_keys,
                    item,
                    key,
                    indent,
                    depth + 1,
                    out,
                )?;
            }
            if !keys.is_empty() {
                newline(out, depth);
            }
            out.push('}');
        }
        _ => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson: a {} has no JSON form", v.kind()),
            ))
        }
    }
    Ok(())
}

/// Python's `json.dumps(v, ensure_ascii=False)`.
pub(crate) fn python_json(v: &Json) -> Result<String, TextError> {
    let mut out = String::new();
    py_json(
        &Value::from_serialize(v),
        false,
        ", ",
        ": ",
        None,
        0,
        &mut out,
    )
    .map_err(|e| err(format!("{e:#}")))?;
    Ok(out)
}

fn tojson(v: Value, kwargs: Kwargs) -> Result<Value, minijinja::Error> {
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    let (item, key) = match separators.as_deref() {
        Some([i, k]) => (i.clone(), k.clone()),
        Some(_) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "tojson: separators is a pair",
            ))
        }
        None if indent.is_some() => (",".into(), ": ".into()),
        None => (", ".into(), ": ".into()),
    };
    let mut out = String::new();
    py_json(
        &v,
        sort_keys.unwrap_or(false),
        &item,
        &key,
        indent,
        0,
        &mut out,
    )?;
    // Inserted as written: the template's output is a prompt, not HTML.
    Ok(Value::from_safe_string(out))
}

/// The tokenizer in `path` with none of its added tokens: what it makes of text that must not become
/// one.
fn without_added_tokens(path: &Path) -> Result<Tokenizer, TextError> {
    let mut json = read_json(path)?;
    json["added_tokens"] = Json::Array(Vec::new());
    Tokenizer::from_bytes(json.to_string())
        .map_err(|e| err(format!("{} without added tokens: {e}", path.display())))
}

/// What Python's `str.strip` removes, which Qwen4's encoder calls: Unicode's whitespace, and the four
/// ASCII separators Rust does not count.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Each message's text between two marks, for a template to carry through to [`Text::chat_ids`]:
/// its `content`, and an assistant's reasoning. An assistant's are stripped first, as the template
/// would have stripped them. A tool's result is a text of its own even where it is empty.
fn marked(messages: &[Json], [open, close]: [char; 2]) -> Result<Vec<Json>, TextError> {
    let mark = |s: &str, role: &str| {
        let s = if role == "assistant" { py_strip(s) } else { s };
        match s {
            "" if role != "tool" => String::new(),
            _ => format!("{open}{s}{close}"),
        }
    };
    let mut out = messages.to_vec();
    for m in &mut out {
        let Some(m) = m.as_object_mut() else {
            return Err(err("a message is an object"));
        };
        let role = m
            .get("role")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();
        for key in ["content", "reasoning_content", "reasoning"] {
            match m.get_mut(key) {
                None | Some(Json::Null) => {}
                Some(Json::String(s)) => *s = mark(s, &role),
                Some(_) => return Err(err(format!("a message's {key} is a string"))),
            }
        }
    }
    Ok(out)
}

/// The variables of a request that a [`Family::Recipients`] template is given.
const RECIPIENTS_VARS: [&str; 3] = ["reasoning_effort", "current_date", "cutoff_date"];

/// What a [`Family::Recipients`] template would take wrongly, refused by name: it drops a message
/// of a role it does not know, writes its variables as they come (a date could hold a control token),
/// and breaks up control tokens within a content part but not across two.
fn check_recipients(messages: &[Json], vars: &Map<String, Json>) -> Result<(), TextError> {
    for m in messages {
        let Some(m) = m.as_object() else {
            return Err(err("a message is an object"));
        };
        match m.get("role").and_then(Json::as_str) {
            Some("system" | "developer" | "user" | "assistant" | "tool") => {}
            role => {
                return Err(err(format!(
                    "a message's role is system, developer, user, assistant or tool, not {}",
                    role.unwrap_or("(none)")
                )))
            }
        }
        for key in ["content", "reasoning_content", "reasoning"] {
            if !matches!(m.get(key), None | Some(Json::Null | Json::String(_))) {
                return Err(err(format!("a message's {key} is a string")));
            }
        }
    }
    for (name, v) in vars {
        if !RECIPIENTS_VARS.contains(&name.as_str()) {
            return Err(err(format!(
                "the template variable {name}: this model takes {}",
                RECIPIENTS_VARS.join(", ")
            )));
        }
        if !v.is_null() && v.as_str().is_none_or(|v| v.contains("<|")) {
            return Err(err(format!("{name} is a string with no `<|` in it")));
        }
    }
    Ok(())
}

/// `transformers`' `strftime_now(format)` for templates, of the directives a date takes (others are
/// refused). UTC, where `transformers` writes the host's local date.
fn strftime_now(format: String) -> Result<String, minijinja::Error> {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let (y, m, d) = civil(now.map_or(0, |d| d.as_secs() / 86_400));
    let out = format
        .replace("%Y", &format!("{y:04}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"));
    if out.contains('%') {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("strftime_now({format:?}): only %Y, %m and %d"),
        ));
    }
    Ok(out)
}

/// The Gregorian year, month and day that many days after 1970-01-01.
fn civil(days: u64) -> (u64, u64, u64) {
    // In years that begin on 1 March, counted in 400-year eras from 0000-03-01.
    let z = days + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = era * 400 + yoe + u64::from(month <= 2);
    (year, month, doy - (153 * mp + 2) / 5 + 1)
}

fn raise_exception(msg: String) -> Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

/// How a model's makers say to sample it, as far as they do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Suggested {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
}

/// Every one of `tokens` in the strings of `v`, but in its keys, with `mark` for its first character.
fn hide(v: &mut Json, tokens: &[&str], mark: char) {
    match v {
        Json::String(s) => {
            for t in tokens.iter().filter(|t| t.starts_with('<')) {
                if s.contains(t) {
                    *s = s.replace(t, &format!("{mark}{}", &t[1..]));
                }
            }
        }
        Json::Array(a) => a.iter_mut().for_each(|v| hide(v, tokens, mark)),
        Json::Object(o) => o.values_mut().for_each(|v| hide(v, tokens, mark)),
        _ => {}
    }
}

impl Text {
    /// The text files of the checkpoint in `dir` (`vendor/weights/<model>/`), or in its
    /// `tokenizer-compat/` where it has one (Qwen4, whose own tokenizer is code): `tokenizer.json`,
    /// `tokenizer_config.json` (its special tokens, and its `chat_template` unless the directory
    /// has a `chat_template.jinja`, which `transformers` prefers), and `generation_config.json`
    /// where there is one (its `eos_token_id`, with the tokenizer's `eos_token`, ends a reply).
    pub fn open(dir: &Path, family: Family) -> Result<Text, TextError> {
        let compat = dir.join("tokenizer-compat");
        let files = if compat.is_dir() { &compat } else { dir };
        let path = files.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path)
            .map_err(|e| err(format!("reading {}: {e}", path.display())))?;
        let literal = match family {
            Family::Recipients => None,
            _ => Some(without_added_tokens(&path)?),
        };
        let mut added: Vec<(String, u32)> = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .map(|(id, t)| (t.content, id))
            .filter(|(t, _)| !t.is_empty())
            .collect();
        // Where one begins another the longer is the one read, as the tokenizer does.
        added.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let config = read_json(&files.join("tokenizer_config.json"))?;
        let template = match std::fs::read_to_string(files.join("chat_template.jinja")) {
            Ok(t) => t,
            Err(_) => match config.get("chat_template") {
                Some(Json::String(t)) => t.clone(),
                Some(Json::Array(named)) => named
                    .iter()
                    .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
                    .and_then(|t| t.get("template")?.as_str())
                    .ok_or_else(|| err("tokenizer_config.json: no template named `default`"))?
                    .to_owned(),
                _ => {
                    return Err(err(format!(
                        "{}: no chat template (chat_template.jinja or tokenizer_config.json's \
                         chat_template)",
                        dir.display()
                    )))
                }
            },
        };
        let bos_token = token_string(config.get("bos_token"));
        let eos_token = token_string(config.get("eos_token"));

        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_template_owned("chat", strip_generation_tags(&template))
            .map_err(|e| err(format!("{}: the chat template: {e:#}", dir.display())))?;

        let id = |t: &str| tokenizer.token_to_id(t);
        let mut stops = Vec::new();
        if let Some(t) = eos_token.as_deref().and_then(id) {
            stops.push(t);
        }
        if let Ok(g) = read_json(&dir.join("generation_config.json")) {
            match g.get("eos_token_id") {
                Some(Json::Number(n)) => stops.extend(n.as_u64().map(|n| n as u32)),
                Some(Json::Array(a)) => {
                    stops.extend(a.iter().filter_map(Json::as_u64).map(|n| n as u32))
                }
                _ => {}
            }
        }
        let suggested = read_json(&dir.join("generation_config.json")).unwrap_or_default();
        let suggested = |key: &str| suggested[key].as_f64();
        let suggested = Suggested {
            temperature: suggested("temperature").map(|t| t as f32),
            top_p: suggested("top_p").map(|p| p as f32),
            top_k: suggested("top_k").map(|k| k as usize),
        };
        stops.sort_unstable();
        stops.dedup();
        if stops.is_empty() {
            return Err(err(format!(
                "{}: no end-of-sequence id (tokenizer_config.json's eos_token, \
                 generation_config.json's eos_token_id)",
                dir.display()
            )));
        }

        let need = |t: &str| {
            id(t).ok_or_else(|| err(format!("{}: the tokenizer has no `{t}`", dir.display())))
        };
        let controls = match family {
            Family::Plain => Controls::default(),
            Family::Think | Family::ThinkLiteral => Controls {
                think_open: Some(need("<think>")?),
                think_close: Some(need("</think>")?),
                call_open: Some(need("<tool_call>")?),
                call_close: Some(need("</tool_call>")?),
                ..Controls::default()
            },
            Family::Channels => Controls {
                content: vec![need("<|content_text|>")?, need("<|content_tool_error|>")?],
                reasoning: vec![need("<|content_thinking|>")?],
                call_open: Some(need("<|content_invoke_tool_json|>")?),
                hidden: [
                    "<|message_model|>",
                    "<|message_user|>",
                    "<|message_system|>",
                    "<|message_tool|>",
                    "<|end_message|>",
                    "<|content_invoke_tool_json|>",
                    "<|content_invoke_tool_text|>",
                    "<|content_xml|>",
                    "<|content_image|>",
                ]
                .iter()
                .map(|t| need(t))
                .collect::<Result<_, _>>()?,
                ..Controls::default()
            },
            Family::Recipients => Controls {
                header: Some([need("<|start|>")?, need("<|message|>")?, need("<|eom|>")?]),
                ..Controls::default()
            },
        };
        Ok(Text {
            tokenizer,
            literal,
            added,
            suggested,
            env,
            bos_token,
            eos_token,
            stops,
            family,
            controls,
            file: path,
            grammars: OnceLock::new(),
        })
    }

    /// The grammars of this model's replies; making them takes a second or two, once. `None` where its calls
    /// are not served.
    pub fn grammars(&self) -> Option<Result<&Grammars, TextError>> {
        let c = &self.controls;
        let id = |t: &str| self.tokenizer.token_to_id(t).unwrap_or(u32::MAX);
        let markup = match self.family {
            Family::Plain => return None,
            Family::Think | Family::ThinkLiteral => Markup::Qwen {
                think_close: c.think_close?,
                open: c.call_open?,
                close: c.call_close?,
            },
            Family::Channels => Markup::Inkling {
                model: id("<|message_model|>"),
                thinking: *c.reasoning.first()?,
                text: *c.content.first()?,
                invoke: c.call_open?,
                end: id("<|end_message|>"),
            },
            Family::Recipients => {
                let [start, message, end] = c.header?;
                Markup::Glimmer {
                    start,
                    message,
                    end,
                }
            }
        };
        let made = self.grammars.get_or_init(|| {
            let json = std::fs::read(&self.file);
            let json = json.map_err(|e| err(format!("reading {}: {e}", self.file.display())))?;
            Grammars::new(&json, markup, self.stops.clone())
        });
        Some(made.as_ref().map_err(Clone::clone))
    }

    /// The ids that end a reply.
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }

    /// The prompt the chat template makes of `messages` (OpenAI's, as JSON), with the assistant's
    /// turn opened, `tools` declared where given, and `vars` (a request's `chat_template_kwargs`,
    /// its `reasoning_effort`) passed to the template as `transformers` passes them.
    pub fn chat_prompt(
        &self,
        messages: &[Json],
        tools: Option<&Json>,
        vars: &Map<String, Json>,
    ) -> Result<String, TextError> {
        let mut ctx = vars.clone();
        ctx.insert("messages".into(), Json::Array(messages.to_vec()));
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        ctx.insert("add_generation_prompt".into(), Json::Bool(true));
        if let Some(b) = &self.bos_token {
            ctx.insert("bos_token".into(), Json::String(b.clone()));
        }
        if let Some(e) = &self.eos_token {
            ctx.insert("eos_token".into(), Json::String(e.clone()));
        }
        let t = self
            .env
            .get_template("chat")
            .map_err(|e| err(format!("{e:#}")))?;
        t.render(Value::from_serialize(&ctx))
            .map_err(|e| err(format!("the chat template refused the request: {e:#}")))
    }

    /// The ids of the prompt the chat template makes of `messages` ([`Self::chat_prompt`]). For a
    /// [`Family::ThinkLiteral`] model a message's text is tokenised on its own and never as a control
    /// token, as the model's encoder does it; its `content` is then a string or null.
    pub fn chat_ids(
        &self,
        messages: &[Json],
        vars: &Map<String, Json>,
    ) -> Result<Vec<u32>, TextError> {
        self.chat_ids_with(messages, &[], vars)
    }

    /// How the model's makers say to sample the reply to `prompt`.
    pub fn suggested(&self, prompt: &[u32]) -> Suggested {
        match self.family {
            // Its model card's, for want of a file that has them. The `presence_penalty` it adds to the
            // latter is not served.
            Family::ThinkLiteral => {
                let thinks = self.reply(prompt).in_reasoning();
                let (temperature, top_p) = if thinks { (1.0, 0.95) } else { (0.7, 0.8) };
                Suggested {
                    temperature: Some(temperature),
                    top_p: Some(top_p),
                    top_k: Some(20),
                }
            }
            _ => self.suggested,
        }
    }

    /// Ask for the reasoning effort `effort` in `vars`, as the nearest the model has: clients that know
    /// nothing of the model send OpenAI's and Anthropic's names, `none` to `max`. A name that is none
    /// of theirs is passed as it is, for the template to refuse.
    pub fn set_effort(&self, effort: &Json, vars: &mut Map<String, Json>) {
        const NAMES: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        let known = NAMES.iter().position(|&n| effort == n);
        let nearest = |of: [&str; 7]| known.map_or_else(|| effort.clone(), |i| of[i].into());
        let (name, value) = match self.family {
            // It has no reasoning.
            Family::Plain => return,
            // It reasons or does not.
            Family::Think => ("enable_thinking", Json::Bool(effort != "none")),
            // `high` is its template's own default.
            Family::ThinkLiteral => (
                "reasoning_effort",
                nearest(["off", "low", "low", "high", "high", "xhigh", "xhigh"]),
            ),
            Family::Channels => ("reasoning_effort", effort.clone()),
            // It cannot be asked not to reason.
            Family::Recipients => (
                "reasoning_effort",
                nearest(["low", "low", "low", "medium", "high", "xhigh", "xhigh"]),
            ),
        };
        vars.insert(name.into(), value);
    }

    /// Whether tools can be declared to the model, and its calls of them read.
    pub fn serves_tools(&self) -> bool {
        tools::format(self.family).is_some()
    }

    /// [`Self::chat_ids`] with `tools` (OpenAI's) declared.
    pub fn chat_ids_with(
        &self,
        messages: &[Json],
        tools: &[Json],
        vars: &Map<String, Json>,
    ) -> Result<Vec<u32>, TextError> {
        let calls = messages
            .iter()
            .filter_map(Json::as_object)
            .any(tools::has_calls);
        if !self.serves_tools() && (calls || !tools.is_empty()) {
            return Err(err("tool calls are not served for this model"));
        }
        if self.family == Family::Recipients {
            check_recipients(messages, vars)?;
        }
        let Some(literal) = self
            .literal
            .as_ref()
            .filter(|_| self.family == Family::ThinkLiteral)
        else {
            let (messages, tools, hidden) = self.hide_controls(messages, tools)?;
            let declared = tools::normalized(&tools)?;
            let declared = (!declared.is_empty()).then(|| Json::from(declared));
            let messages = tools::with_objects(&messages)?;
            let prompt = self.chat_prompt(&messages, declared.as_ref(), vars)?;
            return match hidden {
                Some(mark) => self.encode_hidden(&prompt, mark),
                None => self.encode(&prompt),
            };
        };
        // Three of Unicode's noncharacters that the request does not hold.
        let held = [messages.into(), tools.into(), Json::from(vars.clone())];
        let held = held.map(|j: Json| j.to_string()).concat();
        let mut free = ('\u{fdd0}'..='\u{fdef}').filter(|&c| !held.contains(c));
        let (Some(open), Some(close), Some(slot)) = (free.next(), free.next(), free.next()) else {
            return Err(err("a request that holds every one of U+FDD0 to U+FDEF"));
        };
        let mut messages = marked(messages, [open, close])?;
        let mut slots = qwen::Slots::new(slot);
        let declared = slots.declare(tools)?;
        slots.calls(&mut messages)?;
        let prompt = self.chat_prompt(&messages, declared.as_ref(), vars)?;
        let prompt = slots.fill(prompt, [open, close])?;
        let mut ids = Vec::new();
        for (i, part) in prompt.split([open, close]).enumerate() {
            // The marks come in pairs: every other part is a message's text.
            let tokenizer = if i % 2 == 1 { literal } else { &self.tokenizer };
            let part = tokenizer.encode(part, false);
            ids.extend_from_slice(part.map_err(|e| err(format!("tokenizing: {e}")))?.get_ids());
        }
        Ok(ids)
    }

    /// `messages` and `tools` with each control token written in their text hidden from the tokenizer:
    /// its `<` a character the request does not hold, which is given back, for
    /// [`Self::encode_hidden`]. `None` where they write none, or the template sees to it itself.
    ///
    /// The `<think>` tags of an assistant's content are left: its template finds the reasoning by them in the reply of a
    /// client that keeps the two together.
    #[allow(clippy::type_complexity)]
    fn hide_controls(
        &self,
        messages: &[Json],
        tools: &[Json],
    ) -> Result<(Vec<Json>, Vec<Json>, Option<char>), TextError> {
        let (mut messages, mut tools) = (messages.to_vec(), tools.to_vec());
        if self.family == Family::Recipients {
            return Ok((messages, tools, None));
        }
        let held = [&messages, &tools].map(|j| Json::from(j.clone()).to_string());
        let written = |t: &str| held.iter().any(|h| h.contains(t));
        let of: Vec<&str> = self.added.iter().map(|(t, _)| &t[..]).collect();
        let of: Vec<&str> = of.into_iter().filter(|t| written(t)).collect();
        if of.is_empty() {
            return Ok((messages, tools, None));
        }
        let mark = ('\u{fdd0}'..='\u{fdef}').find(|&c| !written(&c.to_string()));
        let mark = mark.ok_or_else(|| err("a request that holds every one of U+FDD0 to U+FDEF"))?;
        for m in &mut messages {
            let own = m["role"] == "assistant" && self.family == Family::Think;
            for (key, v) in m.as_object_mut().into_iter().flatten() {
                let think = |t: &&str| matches!(*t, "<think>" | "</think>");
                let left = |t: &&str| own && key == "content" && think(t);
                let hidden: Vec<&str> = of.iter().copied().filter(|t| !left(t)).collect();
                hide(v, &hidden, mark);
            }
        }
        tools.iter_mut().for_each(|t| hide(t, &of, mark));
        Ok((messages, tools, Some(mark)))
    }

    /// The ids of a prompt whose text has [`Self::hide_controls`]' `mark`: its control tokens, and the
    /// text between them with every mark a `<` again and no control token in it.
    fn encode_hidden(&self, prompt: &str, mark: char) -> Result<Vec<u32>, TextError> {
        let Some(literal) = &self.literal else {
            return Err(err("no tokenizer of text alone"));
        };
        let mut ids = Vec::new();
        let text = |s: &str, ids: &mut Vec<u32>| {
            if !s.is_empty() {
                let e = literal.encode(s.replace(mark, "<"), false);
                ids.extend_from_slice(e.map_err(|e| err(format!("tokenizing: {e}")))?.get_ids());
            }
            Ok::<_, TextError>(())
        };
        let (mut from, mut at) = (0, 0);
        while let Some(i) = prompt[at..].find('<').map(|i| at + i) {
            let token = self
                .added
                .iter()
                .find(|(t, _)| prompt[i..].starts_with(&t[..]));
            at = i + token.map_or(1, |(t, _)| t.len());
            if let Some(&(_, id)) = token {
                text(&prompt[from..i], &mut ids)?;
                ids.push(id);
                from = at;
            }
        }
        text(&prompt[from..], &mut ids)?;
        Ok(ids)
    }

    /// The ids a model would write to say `message`, an assistant's, after `messages`: what the
    /// template puts between that prompt and the token that ends the turn, which is left out. For a
    /// reply that no model makes (a test's).
    pub fn reply_ids(
        &self,
        messages: &[Json],
        tools: &[Json],
        vars: &Map<String, Json>,
        message: &Json,
    ) -> Result<Vec<u32>, TextError> {
        let prompt = self.chat_ids_with(messages, tools, vars)?;
        let said = [messages, std::slice::from_ref(message)].concat();
        let said = self.chat_ids_with(&said, tools, vars)?;
        let reply = said.strip_prefix(&prompt[..]).ok_or_else(|| {
            err("the template writes an earlier reply otherwise than its prompt begins one")
        })?;
        let end = reply.iter().position(|t| self.stops.contains(t));
        Ok(reply[..end.unwrap_or(reply.len())].to_vec())
    }

    /// `text`'s ids, special tokens written in it recognised, none added (the chat template writes
    /// them: `apply_chat_template`'s `add_special_tokens=False`).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TextError> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| err(format!("tokenizing: {e}")))
    }

    /// The ids of a raw prompt (`/v1/completions`): `text`'s, after what the model's tokenizer puts
    /// before any text (Muse Glimmer's beginning-of-text token; nothing for the others).
    pub fn raw_ids(&self, text: &str) -> Result<Vec<u32>, TextError> {
        self.tokenizer
            .encode(text, true)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| err(format!("tokenizing: {e}")))
    }

    /// `ids`' text, special tokens left out.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TextError> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| err(format!("detokenizing: {e}")))
    }

    /// A parser of the reply that follows `prompt`: where a template opened the reasoning in the
    /// prompt (Qwen3.5's `<think>\n`), the reply starts in it.
    pub fn reply(&self, prompt: &[u32]) -> Reply<'_> {
        self.reply_with(prompt, &[])
    }

    /// [`Self::reply`] of a request that declared `tools`: its calls are read, their arguments by the
    /// tools' schemas. With none declared a call is what the model's own markup makes of it.
    pub fn reply_with(&self, prompt: &[u32], tools: &[Json]) -> Reply<'_> {
        let channel = match self.family {
            Family::Plain => Channel::Content,
            Family::Think | Family::ThinkLiteral => {
                let (open, close) = (self.controls.think_open, self.controls.think_close);
                match prompt
                    .iter()
                    .rev()
                    .find(|&&t| Some(t) == open || Some(t) == close)
                {
                    Some(&t) if Some(t) == open => Channel::Reasoning,
                    _ => Channel::Content,
                }
            }
            Family::Channels | Family::Recipients => Channel::Hidden,
        };
        Reply {
            text: self,
            channel,
            // The prompt ends inside a message's header: `<|start|>assistant`.
            header: (self.family == Family::Recipients).then(|| Header {
                ids: Vec::new(),
                role_given: true,
            }),
            written: [false; 2],
            joint: false,
            stream: Incremental::default(),
            after_reasoning: false,
            raw: false,
            format: tools::format(self.family).filter(|_| !tools.is_empty()),
            tools: tools::normalized(tools).unwrap_or_default(),
            call: String::new(),
            calls: 0,
        }
    }

    /// A parser of a raw continuation (`/v1/completions`): every token's text is content, the
    /// reasoning markers included, special tokens left out.
    pub fn reply_raw(&self) -> Reply<'_> {
        Reply {
            text: self,
            channel: Channel::Content,
            header: None,
            written: [false; 2],
            joint: false,
            stream: Incremental::default(),
            after_reasoning: false,
            raw: true,
            format: None,
            tools: Vec::new(),
            call: String::new(),
            calls: 0,
        }
    }
}

/// Text that has come of a reply's latest tokens, by field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Delta {
    pub content: String,
    pub reasoning: String,
    /// Tool calls, each given out whole.
    pub calls: Vec<ToolCall>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning.is_empty() && self.calls.is_empty()
    }
}

/// Text decoded as ids arrive, held back while the last ids end inside a character (a byte-level
/// tokenizer splits a multi-byte character over several ids): `transformers`' and TGI's window,
/// so each step decodes a few ids rather than the whole reply.
#[derive(Default)]
struct Incremental {
    ids: Vec<u32>,
    /// The first id of the window decoded again for context.
    prefix: usize,
    /// The ids whose text has been given out.
    read: usize,
}

impl Incremental {
    fn push(&mut self, text: &Text, id: u32) -> Result<String, TextError> {
        self.ids.push(id);
        let before = text.decode(&self.ids[self.prefix..self.read])?;
        let now = text.decode(&self.ids[self.prefix..])?;
        if now.len() > before.len()
            && !now.ends_with('\u{FFFD}')
            && now.is_char_boundary(before.len())
        {
            let out = now[before.len()..].to_owned();
            self.prefix = self.read;
            self.read = self.ids.len();
            Ok(out)
        } else {
            Ok(String::new())
        }
    }

    /// What is held back, given out at the reply's end (a character the reply never finished
    /// decodes as U+FFFD, as `transformers` decodes it).
    fn flush(&mut self, text: &Text) -> Result<String, TextError> {
        let before = text.decode(&self.ids[self.prefix..self.read])?;
        let now = text.decode(&self.ids[self.prefix..])?;
        self.ids.clear();
        (self.prefix, self.read) = (0, 0);
        Ok(match now.get(before.len()..) {
            Some(rest) if now.starts_with(&before) => rest.to_owned(),
            _ => String::new(),
        })
    }
}

/// A message's header being read (`Family::Recipients`): the ids after `<|start|>`.
struct Header {
    ids: Vec<u32>,
    /// The prompt wrote its role: the assistant.
    role_given: bool,
}

impl Header {
    /// Where the message goes: `assistant to=self` is reasoning, another recipient or none the
    /// reply, but a tool's a call where `calls` are read, and a role that is not the assistant's
    /// nothing the model has to say.
    fn channel(&self, text: &Text, calls: bool) -> Result<Channel, TextError> {
        let header = text.decode(&self.ids)?;
        let mut words = header.split_whitespace();
        if !self.role_given && words.next() != Some("assistant") {
            return Ok(Channel::Hidden);
        }
        Ok(match words.find_map(|w| w.strip_prefix("to=")) {
            Some("self") => Channel::Reasoning,
            Some(to) if calls && !matches!(to, "user" | "commentary") => Channel::Call,
            _ => Channel::Content,
        })
    }
}

/// A reply being parsed, a token at a time.
pub struct Reply<'t> {
    text: &'t Text,
    channel: Channel,
    /// The header the reply is in, if it is in one (`Family::Recipients`).
    header: Option<Header>,
    /// Whether the content and the reasoning have had text (`Family::Recipients`).
    written: [bool; 2],
    /// A message has begun and written nothing yet: where its field has text of an earlier message,
    /// a blank line goes between them (`Family::Recipients`).
    joint: bool,
    stream: Incremental,
    /// The reply moved from reasoning, or a tool call, to content: its first newlines are the
    /// template's separator, not the reply's (Qwen3.5's `</think>\n\n`).
    after_reasoning: bool,
    /// No channels: [`Text::reply_raw`].
    raw: bool,
    /// How the calls are written, where they are read: tools were declared.
    format: Option<&'static dyn Format>,
    tools: Vec<Json>,
    /// The text of the call being read.
    call: String,
    /// The calls read.
    calls: usize,
}

impl Reply<'_> {
    /// Whether the next token goes on with, or ends, the model's reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.channel == Channel::Reasoning
    }

    fn emit(&mut self, mut s: String, d: &mut Delta) {
        if self.joint
            && !s.is_empty()
            && matches!(self.channel, Channel::Content | Channel::Reasoning)
        {
            self.joint = false;
            let field = usize::from(self.channel == Channel::Reasoning);
            if std::mem::replace(&mut self.written[field], true) {
                s.insert_str(0, "\n\n");
            }
        }
        match self.channel {
            Channel::Content => {
                let s = if self.after_reasoning {
                    let t = s.trim_start_matches('\n');
                    if !t.is_empty() {
                        self.after_reasoning = false;
                    }
                    t.to_owned()
                } else {
                    s
                };
                d.content.push_str(&s)
            }
            Channel::Reasoning => d.reasoning.push_str(&s),
            Channel::Call => self.call.push_str(&s),
            Channel::Hidden => {}
        }
    }

    /// The call that has ended, or what it says where it is none; `closed` where the model closed it.
    fn end_call(&mut self, d: &mut Delta, closed: bool) {
        let text = std::mem::take(&mut self.call);
        let Some(format) = self.format.filter(|_| self.channel == Channel::Call) else {
            return;
        };
        let calls = format.calls(&text, &self.tools);
        if calls.is_empty() {
            d.content.push_str(&format.content(&text, closed));
        }
        for (name, arguments) in calls {
            let index = self.calls;
            self.calls += 1;
            d.calls.push(ToolCall {
                index,
                name,
                arguments,
            });
        }
    }

    fn switch(&mut self, to: Channel, d: &mut Delta) -> Result<(), TextError> {
        let s = self.stream.flush(self.text)?;
        self.emit(s, d);
        self.end_call(d, true);
        if matches!(self.channel, Channel::Reasoning | Channel::Call) && to == Channel::Content {
            self.after_reasoning = true;
        }
        self.channel = to;
        Ok(())
    }

    /// [`Self::push`] for messages with recipients.
    fn push_message(
        &mut self,
        id: u32,
        [start, message, end]: [u32; 3],
    ) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        if id == start || id == end {
            self.switch(Channel::Hidden, &mut d)?;
            self.header = (id == start).then(|| Header {
                ids: Vec::new(),
                role_given: false,
            });
        } else if let Some(mut h) = self.header.take() {
            if id == message {
                let to = h.channel(self.text, self.format.is_some())?;
                self.switch(to, &mut d)?;
                self.joint = true;
            } else {
                h.ids.push(id);
                self.header = Some(h);
            }
        } else {
            let s = self.stream.push(self.text, id)?;
            self.emit(s, &mut d);
        }
        Ok(d)
    }

    /// The text `id` adds, by field.
    pub fn push(&mut self, id: u32) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        let c = &self.text.controls;
        if let Some(tokens) = c.header.filter(|_| !self.raw) {
            return self.push_message(id, tokens);
        }
        // Within the reasoning a call's markup is text.
        let calls = self.format.is_some() && self.channel != Channel::Reasoning;
        let to = if self.raw {
            None
        } else if calls && Some(id) == c.call_open {
            Some(Channel::Call)
        } else if self.channel == Channel::Call && Some(id) == c.call_close {
            Some(Channel::Content)
        } else if Some(id) == c.think_open {
            Some(Channel::Reasoning)
        } else if Some(id) == c.think_close || c.content.contains(&id) {
            Some(Channel::Content)
        } else if c.reasoning.contains(&id) {
            Some(Channel::Reasoning)
        } else if c.hidden.contains(&id) {
            Some(Channel::Hidden)
        } else {
            None
        };
        match to {
            Some(to) => self.switch(to, &mut d)?,
            None => {
                let s = self.stream.push(self.text, id)?;
                self.emit(s, &mut d);
            }
        }
        Ok(d)
    }

    /// What the reply held back, at its end.
    pub fn finish(&mut self) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        let s = self.stream.flush(self.text)?;
        self.emit(s, &mut d);
        self.end_call(&mut d, false);
        Ok(d)
    }
}

/// OpenAI's `stop` strings over a reply's content as it streams: text is given out once no stop
/// string can begin in it, and the reply ends where the first one is found (the string left out).
#[derive(Default)]
pub struct StopStrings {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopStrings {
    pub fn new(stops: Vec<String>) -> Self {
        StopStrings {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            hit: None,
        }
    }

    /// The stop string that ended the reply, if one has.
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// The text that can be given out after `s`, and whether a stop string ended the reply.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        self.held.push_str(s);
        let found = self
            .stops
            .iter()
            .filter_map(|t| Some((self.held.find(t)?, t)));
        if let Some((at, t)) = found.min_by_key(|&(at, _)| at) {
            self.hit = Some(t.clone());
            let out = self.held[..at].to_owned();
            self.held.clear();
            return (out, true);
        }
        // Hold back the longest tail that begins some stop string.
        let keep = self
            .stops
            .iter()
            .flat_map(|t| {
                (1..t.len())
                    .filter(|&n| t.is_char_boundary(n))
                    .filter(|&n| self.held.ends_with(&t[..n]))
                    .max()
            })
            .max()
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_owned();
        self.held.drain(..cut);
        (out, false)
    }

    /// What is held back, at the reply's end.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_tags_are_removed_and_nothing_else() {
        let t = "{%- if x -%}{%- generation -%}{{- r -}}{%- endgeneration -%}{%- endif -%}{% generation %}a{% endgeneration %}";
        assert_eq!(
            strip_generation_tags(t),
            "{%- if x -%}{{- r -}}{%- endif -%}a"
        );
        assert_eq!(strip_generation_tags("{{ a }} {% b"), "{{ a }} {% b");
    }

    #[test]
    fn days_are_dates() {
        // `date -u -d @$((days * 86400)) +%F`.
        for (days, date) in [
            (0, (1970, 1, 1)),
            (59, (1970, 3, 1)),
            (11_016, (2000, 2, 29)),
            (11_017, (2000, 3, 1)),
            (20_806, (2026, 12, 19)),
            (20_819, (2027, 1, 1)),
            (47_541, (2100, 3, 1)),
        ] {
            assert_eq!(civil(days), date, "{days}");
        }
        let now = strftime_now("%Y-%m-%d".into()).unwrap();
        assert!(now.len() == 10 && now.as_str() > "2026-12-22", "{now}");
        assert!(strftime_now("%d %b %Y".into()).is_err());
    }

    #[test]
    fn a_message_s_text_is_marked_and_nothing_else() {
        let m = |v: Json| marked(&[v], ['<', '>']).map(|m| m[0].clone());
        assert_eq!(
            m(serde_json::json!({"role": "user", "content": " a\n"})).unwrap(),
            serde_json::json!({"role": "user", "content": "< a\n>"})
        );
        assert_eq!(
            m(
                serde_json::json!({"role": "assistant", "content": "\u{1f} a\n",
                "reasoning_content": " \n", "tool_calls": []})
            )
            .unwrap(),
            serde_json::json!({"role": "assistant", "content": "<a>", "reasoning_content": "",
                "tool_calls": []})
        );
        assert!(m(serde_json::json!({"role": "user", "content": ["a"]})).is_err());
    }

    fn render(template: &str, ctx: Json) -> String {
        let mut env = Environment::new();
        env.add_filter("tojson", tojson);
        env.add_template_owned("t", template.to_owned()).unwrap();
        env.get_template("t")
            .unwrap()
            .render(Value::from_serialize(&ctx))
            .unwrap()
    }

    #[test]
    fn tojson_writes_what_python_writes() {
        let ctx = serde_json::json!({"x": {"b": 1, "a": [1.0, "é\n", null, true]}});
        // json.dumps(x, ensure_ascii=False)
        assert_eq!(
            render("{{ x | tojson }}", ctx.clone()),
            r#"{"b": 1, "a": [1.0, "é\n", null, true]}"#
        );
        // json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        assert_eq!(
            render(
                r#"{{ x | tojson(sort_keys=true, separators=(",", ":")) }}"#,
                ctx.clone()
            ),
            r#"{"a":[1.0,"é\n",null,true],"b":1}"#
        );
        // json.dumps(x, ensure_ascii=False, indent=2)
        assert_eq!(
            render("{{ x | tojson(indent=2) }}", ctx),
            "{\n  \"b\": 1,\n  \"a\": [\n    1.0,\n    \"é\\n\",\n    null,\n    true\n  ]\n}"
        );
    }

    #[test]
    fn stop_strings_hold_back_what_may_begin_one() {
        let mut s = StopStrings::new(vec!["\nUser:".into(), "END".into()]);
        assert_eq!(s.push("Hello"), ("Hello".into(), false));
        assert_eq!(s.push(" there\n"), (" there".into(), false));
        assert_eq!(s.push("Us"), ("".into(), false));
        assert_eq!(s.push("ually"), ("\nUsually".into(), false));
        assert_eq!(s.push(" E"), (" ".into(), false));
        assert_eq!(s.push("NDING"), ("".into(), true));
        let mut s = StopStrings::new(vec!["\n\n".into()]);
        assert_eq!(s.push("a\n"), ("a".into(), false));
        assert_eq!(s.finish(), "\n");
    }
}
