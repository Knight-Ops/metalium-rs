//! A model's text: its chat template (Jinja, as `transformers` renders it), its tokenizer
//! (`tokenizer.json`), the ids that end a reply, and how a reply's ids become OpenAI's `content`
//! and `reasoning_content` as they stream.
//!
//! Everything here is read from the checkpoint's pinned files (`PINS.toml`), never restated: the
//! template and the special tokens are the model's own.

use std::path::Path;

use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Environment, ErrorKind};
use serde_json::{Map, Value as Json};
use tokenizers::Tokenizer;

/// Why a model's text could not be read, or a request's text rendered.
#[derive(Debug)]
pub struct TextError(pub String);

impl std::fmt::Display for TextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TextError {}

fn err(s: impl Into<String>) -> TextError {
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
    /// Messages of the model's own (`<|message_model|>`), each a part opened by a content token:
    /// `<|content_thinking|>` reasoning, `<|content_text|>` the reply, a tool call otherwise
    /// (Inkling 2).
    Channels,
}

/// Which field of OpenAI's reply a token's text goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Content,
    Reasoning,
    /// Markup: a message's header, a tool call (not served yet), between parts.
    Hidden,
}

/// The ids that switch a reply's channel (`Family::Think` and `Family::Channels`).
#[derive(Clone, Debug, Default)]
struct Controls {
    think_open: Option<u32>,
    think_close: Option<u32>,
    content: Vec<u32>,
    reasoning: Vec<u32>,
    hidden: Vec<u32>,
}

/// A model's chat template, tokenizer and stop ids.
pub struct Text {
    tokenizer: Tokenizer,
    env: Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    stops: Vec<u32>,
    family: Family,
    controls: Controls,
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

fn raise_exception(msg: String) -> Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

impl Text {
    /// The text files of the checkpoint in `dir` (`vendor/weights/<model>/`): `tokenizer.json`,
    /// `tokenizer_config.json` (its special tokens, and its `chat_template` unless the directory
    /// has a `chat_template.jinja`, which `transformers` prefers), and `generation_config.json`
    /// where there is one (its `eos_token_id`, with the tokenizer's `eos_token`, ends a reply).
    pub fn open(dir: &Path, family: Family) -> Result<Text, TextError> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| {
            err(format!(
                "reading {}: {e}",
                dir.join("tokenizer.json").display()
            ))
        })?;
        let config = read_json(&dir.join("tokenizer_config.json"))?;
        let template = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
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
            Family::Think => Controls {
                think_open: Some(need("<think>")?),
                think_close: Some(need("</think>")?),
                ..Controls::default()
            },
            Family::Channels => Controls {
                content: vec![need("<|content_text|>")?, need("<|content_tool_error|>")?],
                reasoning: vec![need("<|content_thinking|>")?],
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
        };
        Ok(Text {
            tokenizer,
            env,
            bos_token,
            eos_token,
            stops,
            family,
            controls,
        })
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

    /// `text`'s ids, special tokens written in it recognised, none added (the chat template writes
    /// them: `apply_chat_template`'s `add_special_tokens=False`).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TextError> {
        self.tokenizer
            .encode(text, false)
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
        let channel = match self.family {
            Family::Plain => Channel::Content,
            Family::Think => {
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
            Family::Channels => Channel::Hidden,
        };
        Reply {
            text: self,
            channel,
            stream: Incremental::default(),
            after_reasoning: false,
            raw: false,
        }
    }

    /// A parser of a raw continuation (`/v1/completions`): every token's text is content, the
    /// reasoning markers included, special tokens left out.
    pub fn reply_raw(&self) -> Reply<'_> {
        Reply {
            text: self,
            channel: Channel::Content,
            stream: Incremental::default(),
            after_reasoning: false,
            raw: true,
        }
    }
}

/// Text that has come of a reply's latest tokens, by field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Delta {
    pub content: String,
    pub reasoning: String,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning.is_empty()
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

/// A reply being parsed, a token at a time.
pub struct Reply<'t> {
    text: &'t Text,
    channel: Channel,
    stream: Incremental,
    /// The reply moved from reasoning to content: its first newlines are the template's
    /// separator, not the reply's (Qwen3.5's `</think>\n\n`).
    after_reasoning: bool,
    /// No channels: [`Text::reply_raw`].
    raw: bool,
}

impl Reply<'_> {
    fn emit(&mut self, s: String, d: &mut Delta) {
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
            Channel::Hidden => {}
        }
    }

    fn switch(&mut self, to: Channel, d: &mut Delta) -> Result<(), TextError> {
        let s = self.stream.flush(self.text)?;
        self.emit(s, d);
        if self.channel == Channel::Reasoning && to == Channel::Content {
            self.after_reasoning = true;
        }
        self.channel = to;
        Ok(())
    }

    /// The text `id` adds, by field.
    pub fn push(&mut self, id: u32) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        let c = &self.text.controls;
        let to = if self.raw {
            None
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
        Ok(d)
    }
}

/// OpenAI's `stop` strings over a reply's content as it streams: text is given out once no stop
/// string can begin in it, and the reply ends where the first one is found (the string left out).
#[derive(Default)]
pub struct StopStrings {
    stops: Vec<String>,
    held: String,
}

impl StopStrings {
    pub fn new(stops: Vec<String>) -> Self {
        StopStrings {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    /// The text that can be given out after `s`, and whether a stop string ended the reply.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        self.held.push_str(s);
        if let Some(at) = self.stops.iter().filter_map(|t| self.held.find(t)).min() {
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
