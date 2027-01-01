//! A model's text: its chat template (Jinja, as `transformers` renders it), its tokenizer
//! (`tokenizer.json`), the ids that end a reply, and how a reply's ids become OpenAI's `content`
//! and `reasoning_content` as they stream.
//!
//! Everything here is read from the checkpoint's pinned files (`PINS.toml`), never restated: the
//! template and the special tokens are the model's own.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use minijinja::value::Value;
use minijinja::Environment;
use serde_json::{Map, Value as Json};
use tokenizers::Tokenizer;

use crate::grammar::{Grammars, Markup};
use crate::tools::{self, qwen};

mod messages;
mod reply;
mod stop_strings;
mod template;

pub use reply::{Delta, Reply, Said, Spelled};
pub use stop_strings::StopStrings;
pub(crate) use template::python_json;

use messages::{check_recipients, hide, marked};
use template::{raise_exception, strftime_now, strip_generation_tags, tojson};

/// Why a model's text could not be read, or a request's text rendered.
#[derive(Clone, Debug, thiserror::Error)]
#[error("{0}")]
pub struct TextError(pub String);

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

/// The token ids `v` names, one or an array of them. A number that no id can be names none.
fn token_ids(v: &Json) -> Vec<u32> {
    let id = |v: &Json| u32::try_from(v.as_u64()?).ok();
    match v {
        Json::Array(ids) => ids.iter().filter_map(id).collect(),
        one => id(one).into_iter().collect(),
    }
}

fn read_json(path: &Path) -> Result<Json, TextError> {
    let s = std::fs::read_to_string(path)
        .map_err(|e| err(format!("reading {}: {e}", path.display())))?;
    serde_json::from_str(&s).map_err(|e| err(format!("parsing {}: {e}", path.display())))
}

/// The byte that `c` stands for in a byte-level tokenizer's vocabulary (GPT-2's, whose every byte is a
/// character that can be seen): itself where it is one, and the others in their order from U+0100 on.
fn byte_written(c: char) -> Option<u8> {
    let seen = |b: &u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    match u32::from(c).checked_sub(0x100) {
        None => u8::try_from(c).ok().filter(seen),
        Some(n) => (0..=u8::MAX).filter(|b| !seen(b)).nth(n as usize),
    }
}

/// The tokenizer in `path` with none of its added tokens: what it makes of text that must not become
/// one.
fn without_added_tokens(path: &Path) -> Result<Tokenizer, TextError> {
    let mut json = read_json(path)?;
    json["added_tokens"] = Json::Array(Vec::new());
    Tokenizer::from_bytes(json.to_string())
        .map_err(|e| err(format!("{} without added tokens: {e}", path.display())))
}

/// How a model's makers say to sample it, as far as they do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Suggested {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
}

impl Controls {
    /// `family`'s, whose ids `need` looks up.
    fn of(
        family: Family,
        need: impl Fn(&str) -> Result<u32, TextError>,
    ) -> Result<Self, TextError> {
        Ok(match family {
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
        })
    }
}

/// The chat template of the text files in `files`, those of the checkpoint `dir`: `chat_template.jinja`, which
/// `transformers` prefers, else `tokenizer_config.json`'s (`config`), of several the one named `default`.
fn chat_template(files: &Path, dir: &Path, config: &Json) -> Result<String, TextError> {
    match std::fs::read_to_string(files.join("chat_template.jinja")) {
        Ok(t) => Ok(t),
        Err(_) => match config.get("chat_template") {
            Some(Json::String(t)) => Ok(t.clone()),
            Some(Json::Array(named)) => named
                .iter()
                .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
                .and_then(|t| t.get("template")?.as_str())
                .map(str::to_owned)
                .ok_or_else(|| err("tokenizer_config.json: no template named `default`")),
            _ => Err(err(format!(
                "{}: no chat template (chat_template.jinja or tokenizer_config.json's \
                     chat_template)",
                dir.display()
            ))),
        },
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
        let template = chat_template(files, dir, &config)?;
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
            stops.extend(g.get("eos_token_id").map(token_ids).unwrap_or_default());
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

        let controls = Controls::of(family, |t| {
            id(t).ok_or_else(|| err(format!("{}: the tokenizer has no `{t}`", dir.display())))
        })?;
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
            // latter is served where a request asks for it: it reads every token's logits back.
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
            let (mut messages, mut tools) = (messages.to_vec(), tools.to_vec());
            let hidden = self.hide_controls(&mut messages, &mut tools)?;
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

    /// Hide each control token written in the text of `messages` and `tools` from the tokenizer: its `<`
    /// becomes a character the request does not hold, which is given back, for [`Self::encode_hidden`]. `None` where they write none, or the template sees to it itself.
    ///
    /// The `<think>` tags of an assistant's content are left: its template finds the reasoning by them in the reply of a
    /// client that keeps the two together.
    fn hide_controls(
        &self,
        messages: &mut [Json],
        tools: &mut [Json],
    ) -> Result<Option<char>, TextError> {
        if self.family == Family::Recipients {
            return Ok(None);
        }
        let held = [&*messages, &*tools].map(|j| Json::from(j).to_string());
        let written = |t: &str| held.iter().any(|h| h.contains(t));
        let of: Vec<&str> = self.added.iter().map(|(t, _)| &t[..]).collect();
        let of: Vec<&str> = of.into_iter().filter(|t| written(t)).collect();
        if of.is_empty() {
            return Ok(None);
        }
        let mark = ('\u{fdd0}'..='\u{fdef}').find(|&c| !written(&c.to_string()));
        let mark = mark.ok_or_else(|| err("a request that holds every one of U+FDD0 to U+FDEF"))?;
        for m in messages {
            let own = m["role"] == "assistant" && self.family == Family::Think;
            for (key, v) in m.as_object_mut().into_iter().flatten() {
                let think = |t: &&str| matches!(*t, "<think>" | "</think>");
                let left = |t: &&str| own && key == "content" && think(t);
                let hidden: Vec<&str> = of.iter().copied().filter(|t| !left(t)).collect();
                hide(v, &hidden, mark);
            }
        }
        tools.iter_mut().for_each(|t| hide(t, &of, mark));
        Ok(Some(mark))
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

    /// The tokens of the vocabulary.
    pub fn tokens(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// The token `id` by itself: its text, and its bytes, which are no text where it holds part of a
    /// character. Empty for an id that is no token.
    pub fn token(&self, id: u32) -> Result<(String, Vec<u8>), TextError> {
        let text = self.tokenizer.decode(&[id], false);
        let text = text.map_err(|e| err(format!("detokenizing: {e}")))?;
        let written = match text.contains('\u{FFFD}') {
            true => self.tokenizer.id_to_token(id),
            false => None,
        };
        let bytes = written.and_then(|w| w.chars().map(byte_written).collect());
        let bytes = bytes.unwrap_or_else(|| text.clone().into_bytes());
        Ok((text, bytes))
    }

    /// `ids`' text, special tokens left out.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TextError> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| err(format!("detokenizing: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_is_written_as_one_character() {
        let all: Vec<u8> = (0..0x200)
            .filter_map(char::from_u32)
            .filter_map(byte_written)
            .collect();
        assert_eq!(all.len(), 256);
        assert!((0..=u8::MAX).all(|b| all.contains(&b)));
        // As GPT-2's vocabulary has them: a space, a new line, and the three bytes of U+20AC.
        let of = |s: &str| s.chars().map(byte_written).collect::<Option<Vec<u8>>>();
        assert_eq!(of("\u{120}a\u{10a}"), Some(b" a\n".to_vec()));
        assert_eq!(of("\u{e2}\u{124}\u{ac}"), Some("\u{20ac}".into()));
        assert_eq!(of("\u{4e00}"), None);
    }

    #[test]
    fn an_end_of_sequence_id_past_32_bits_is_no_other_token() {
        assert_eq!(token_ids(&serde_json::json!(7)), [7]);
        let ids = serde_json::json!([7, (1u64 << 32) + 5, -1, "9", 11]);
        assert_eq!(token_ids(&ids), [7, 11]);
        assert!(token_ids(&serde_json::json!((1u64 << 32) + 5)).is_empty());
    }
}
