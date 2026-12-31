//! Tool calls, for models that each write them their own way.
//!
//! What OpenAI's API says of a tool and a call is the same for every model and is here: `tools` made
//! uniform ([`normalized`]), a message's call taken apart ([`named_arguments`]), and an argument's text
//! made JSON by its schema ([`argument`]). A model's own markup is a [`Format`], one module each:
//!
//! - [`qwen`]: `<tool_call>` round `<function=NAME>` and `<parameter=KEY>` (Qwen3.5, Qwen4);
//! - [`inkling`]: a message of JSON, `{"name": .., "args": {..}}` (Inkling 2);
//! - [`glimmer`]: a message to the tool, `<atem:invoke name="..">` in it (Muse Glimmer 1.5).
//!
//! A reply's parser ([`crate::text::Reply`]) gives a [`Format`] the text between what opens and what
//! closes a call, and never what opens it: those are control tokens (`text::Controls`), or a message's
//! recipient. To serve another model's calls: its [`Format`], its line in [`format()`], and what opens a
//! call in `Text::open`.

pub(crate) mod glimmer;
pub(crate) mod inkling;
pub(crate) mod qwen;

use serde_json::{Map, Value as Json};

use crate::text::{err, Family, TextError};

/// A call of a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// Which of the reply's calls it is, from 0.
    pub index: usize,
    pub name: String,
    /// A JSON object, as OpenAI gives it.
    pub arguments: String,
}

/// How a model writes its calls.
pub(crate) trait Format: Sync {
    /// The calls `text` holds, each its tool's name and its arguments (a JSON object's text), by the
    /// schemas of `tools`. Empty where it is not well formed: what it holds is then content.
    fn calls(&self, text: &str, tools: &[Json]) -> Vec<(String, String)>;

    /// The content that a `text` with no call in it is; `closed` where the model closed it, and the
    /// reply did not end within it.
    fn content(&self, text: &str, _closed: bool) -> String {
        text.to_owned()
    }
}

/// How the models of `family` write their calls, where they are served.
pub(crate) fn format(family: Family) -> Option<&'static dyn Format> {
    match family {
        Family::Plain => None,
        Family::Think | Family::ThinkLiteral => Some(&qwen::Qwen),
        Family::Channels => Some(&inkling::Inkling),
        Family::Recipients => Some(&glimmer::Glimmer),
    }
}

/// OpenAI's `tools` as every model here is given them: `{"type": "function", "function": {..}}` each, the
/// wrapping added to a bare schema.
pub(crate) fn normalized(tools: &[Json]) -> Result<Vec<Json>, TextError> {
    let wrapped = |f: &Json| serde_json::json!({"type": "function", "function": f});
    tools
        .iter()
        .map(|t| {
            let o = t
                .as_object()
                .ok_or_else(|| err("a tool is an object, {\"type\": \"function\", ..}"))?;
            if let Some(kind) = o.get("type").filter(|_| o.contains_key("function")) {
                if kind != "function" {
                    return Err(err(format!(
                        "a tool of type {kind}: only functions are served"
                    )));
                }
            }
            let whole = match o.get("function") {
                Some(_) if o.contains_key("type") => t.clone(),
                Some(f) => wrapped(f),
                None => wrapped(t),
            };
            match whole["function"]["name"].as_str() {
                Some(n) if !n.is_empty() => Ok(whole),
                _ => Err(err("a tool's function has a name")),
            }
        })
        .collect()
}

pub(crate) fn has_calls(message: &Map<String, Json>) -> bool {
    message
        .get("tool_calls")
        .is_some_and(|c| !c.is_null() && c.as_array().is_none_or(|c| !c.is_empty()))
}

/// The name and the arguments of a message's call (OpenAI's, whose arguments are JSON in a string; an
/// object is taken too).
pub(crate) fn named_arguments(call: &Json) -> Result<(&str, Map<String, Json>), TextError> {
    let f = &call["function"];
    let name = f["name"]
        .as_str()
        .ok_or_else(|| err("a message's tool call has a function with a name"))?;
    let arguments = match &f["arguments"] {
        Json::Null => Map::new(),
        Json::Object(o) => o.clone(),
        Json::String(s) if s.trim().is_empty() => Map::new(),
        Json::String(s) => serde_json::from_str(s).map_err(|e| {
            err(format!(
                "the arguments of the call of {name} are not a JSON object: {e}"
            ))
        })?,
        _ => {
            return Err(err(format!(
                "the arguments of the call of {name}: a JSON object"
            )))
        }
    };
    Ok((name, arguments))
}

/// Every call of `messages` with its arguments an object, as chat templates read them.
pub(crate) fn with_objects(messages: &[Json]) -> Result<Vec<Json>, TextError> {
    let mut messages = messages.to_vec();
    each_call(&mut messages, |c| {
        let (_, arguments) = named_arguments(c)?;
        c["function"]["arguments"] = arguments.into();
        Ok(())
    })?;
    Ok(messages)
}

/// `f` on every call of `messages`, in order.
fn each_call(
    messages: &mut [Json],
    mut f: impl FnMut(&mut Json) -> Result<(), TextError>,
) -> Result<(), TextError> {
    for m in messages.iter_mut().filter_map(Json::as_object_mut) {
        if !has_calls(m) {
            continue;
        }
        let calls = m.get_mut("tool_calls").and_then(Json::as_array_mut);
        for c in calls.ok_or_else(|| err("a message's tool_calls is a list"))? {
            f(c)?;
        }
    }
    Ok(())
}

/// The JSON types a schema lets a value be, as far as it says.
pub(crate) fn types<'s>(schema: &'s Json, root: &'s Json, depth: usize, out: &mut Vec<&'s str>) {
    if depth == 0 {
        return;
    }
    match &schema["type"] {
        Json::String(t) => out.push(t),
        Json::Array(ts) => out.extend(ts.iter().filter_map(Json::as_str)),
        _ => {
            let values = schema["enum"].as_array().into_iter().flatten();
            for v in values.chain(schema.get("const")) {
                out.push(type_of(v));
            }
        }
    }
    let to = schema["$ref"].as_str().and_then(|r| r.strip_prefix('#'));
    if let Some(s) = to.and_then(|r| root.pointer(r)) {
        types(s, root, depth - 1, out);
    }
    for any in ["anyOf", "oneOf", "allOf"] {
        for s in schema[any].as_array().into_iter().flatten() {
            types(s, root, depth - 1, out);
        }
    }
}

fn type_of(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Number(_) => "number",
        Json::String(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    }
}

/// The JSON of a parameter's `text`: a string where the schema says string and nothing else it lets
/// the text be, its own JSON where it is some, a string otherwise. JSON is kept as written: no digit
/// of a long number is lost.
fn argument(text: &str, schema: &Json, root: &Json) -> String {
    let mut may = Vec::new();
    types(schema, root, 8, &mut may);
    let json = serde_json::from_str::<Json>(text).ok().filter(|v| {
        let is = type_of(v);
        let named = may
            .iter()
            .any(|&t| t == is || (t == "integer" && is == "number"));
        !may.contains(&"string") || (is != "string" && named)
    });
    // Qwen3.5's template writes these as Python does, and so may the model.
    let python = [("True", "true"), ("False", "false"), ("None", "null")];
    let python = python.iter().find(|(p, _)| *p == text);
    match (json, python) {
        (Some(_), _) => text.trim().to_owned(),
        (None, Some((_, json))) if !may.is_empty() && !may.contains(&"string") => {
            (*json).to_owned()
        }
        _ => Json::from(text).to_string(),
    }
}

/// A JSON object's text of `arguments`, each the text a call gives for a parameter, by the schema of the
/// one of `tools` that is `name`. The last of a parameter given twice counts.
fn object(name: &str, arguments: &[(String, &str)], tools: &[Json]) -> String {
    let tool = tools.iter().find(|t| t["function"]["name"] == name);
    let schema = tool.map_or(&Json::Null, |t| &t["function"]["parameters"]);
    let last = |i: usize, key: &str| arguments[i + 1..].iter().all(|(k, _)| k != key);
    let fields: Vec<String> = arguments
        .iter()
        .enumerate()
        .filter(|(i, (key, _))| last(*i, key))
        .map(|(_, (key, text))| {
            let json = argument(text, &schema["properties"][key], schema);
            format!("{}: {json}", Json::from(key.as_str()))
        })
        .collect();
    format!("{{{}}}", fields.join(", "))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn tool() -> Vec<Json> {
        let parameters = json!({
            "type": "object",
            "$defs": {"Unit": {"enum": ["C", "F"]}},
            "properties": {
                "path": {"type": "string"},
                "lines": {"type": "integer"},
                "ids": {"type": "array", "items": {"type": "integer"}},
                "note": {"type": ["string", "null"]},
                "limit": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                "unit": {"$ref": "#/$defs/Unit"},
            },
        });
        normalized(&[json!({"name": "read", "parameters": parameters})]).unwrap()
    }

    #[test]
    fn an_argument_is_what_its_schema_says() {
        for (key, text, want) in [
            // A string stays one, whatever it looks like.
            ("path", "123", json!("123")),
            ("path", "true", json!("true")),
            ("path", "{\"a\": 1}", json!("{\"a\": 1}")),
            ("path", "\"quoted\"", json!("\"quoted\"")),
            ("path", "  two\n\nlines \n", json!("  two\n\nlines \n")),
            ("path", "", json!("")),
            ("unit", "C", json!("C")),
            ("lines", "12", json!(12)),
            ("lines", "twelve", json!("twelve")),
            ("lines", "None", json!(null)),
            ("path", "None", json!("None")),
            ("other", "True", json!("True")),
            ("ids", "[1, 2]", json!([1, 2])),
            ("note", "null", json!(null)),
            ("note", "7", json!("7")),
            ("limit", "7", json!(7)),
            ("limit", "all", json!("all")),
            // Of no schema: its own JSON where it is some.
            ("other", "7", json!(7)),
            ("other", "seven", json!("seven")),
        ] {
            let got = object("read", &[(key.into(), text)], &tool());
            let got: Json = serde_json::from_str(&got).unwrap();
            assert_eq!(got, json!({key: want}), "{key}: {text:?}");
        }
        // A long number keeps its digits, and the last of a parameter given twice counts.
        let long = "123456789012345678901234567890";
        assert_eq!(
            object(
                "read",
                &[("lines".into(), "1"), ("lines".into(), long)],
                &tool()
            ),
            format!("{{\"lines\": {long}}}")
        );
    }

    #[test]
    fn tools_are_functions_with_names() {
        let f = json!({"name": "f"});
        let whole = json!({"type": "function", "function": f});
        for given in [f.clone(), json!({"function": f}), whole.clone()] {
            assert_eq!(normalized(&[given]).unwrap(), std::slice::from_ref(&whole));
        }
        for bad in [
            json!("f"),
            json!({"function": {}}),
            json!({"type": "custom", "function": f}),
        ] {
            assert!(normalized(&[bad]).is_err());
        }
    }

    #[test]
    fn a_message_s_arguments_become_an_object() {
        let with = |a: Json| {
            let call = json!({"id": "1", "function": {"name": "f", "arguments": a}});
            with_objects(&[json!({"role": "assistant", "tool_calls": [call]})])
        };
        for (given, want) in [
            (json!("{\"b\": 1, \"a\": [2]}"), json!({"b": 1, "a": [2]})),
            (json!({"b": 1}), json!({"b": 1})),
            (json!(" "), json!({})),
            (json!(null), json!({})),
        ] {
            let got = with(given).unwrap();
            assert_eq!(got[0]["tool_calls"][0]["function"]["arguments"], want);
        }
        for bad in [json!("[1]"), json!("{\"a\":"), json!(3)] {
            assert!(with(bad).is_err());
        }
        assert!(with_objects(&[json!({"tool_calls": [{}]})]).is_err());
        assert!(with_objects(&[json!({"tool_calls": "f"})]).is_err());
    }
}
