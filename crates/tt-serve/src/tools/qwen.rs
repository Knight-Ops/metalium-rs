//! Qwen's calls (Qwen3.5, Qwen4), between `<tool_call>` and `</tool_call>`:
//!
//! ```text
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! ```
//!
//! A value is text as it is, anything else its JSON.

use serde_json::{json, Value as Json};

use super::{each_call, named_arguments, normalized, object, Format};
use crate::text::{err, python_json, TextError};

pub(crate) struct Qwen;

impl Format for Qwen {
    fn calls(&self, text: &str, tools: &[Json]) -> Vec<(String, String)> {
        read(text, tools).into_iter().collect()
    }

    fn content(&self, text: &str, closed: bool) -> String {
        let close = if closed { "</tool_call>" } else { "" };
        format!("<tool_call>{text}{close}")
    }
}

fn read(text: &str, tools: &[Json]) -> Option<(String, String)> {
    let (name, rest) = text.trim().strip_prefix("<function=")?.split_once('>')?;
    let mut rest = rest.strip_suffix("</function>")?;
    let mut arguments = Vec::new();
    while !rest.trim().is_empty() {
        let parameter = rest.trim_start().strip_prefix("<parameter=")?;
        let (key, after) = parameter.split_once('>')?;
        // One newline each side is the markup's, the rest the value's.
        let (value, next) = after.strip_prefix('\n')?.split_once("\n</parameter>")?;
        arguments.push((key.to_owned(), value));
        rest = next;
    }
    Some((name.to_owned(), object(name, &arguments, tools)))
}

/// What Qwen4's encoder writes after `<tool_call>` and its newline for a message's call.
fn body(call: &Json) -> Result<String, TextError> {
    let (name, arguments) = named_arguments(call)?;
    let mut out = format!("<function={name}>\n");
    for (key, value) in &arguments {
        let value = match value {
            Json::String(s) => s.clone(),
            v => python_json(v)?,
        };
        out.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    out.push_str("</function>\n");
    Ok(out)
}

/// The texts of a prompt that Qwen4's encoder (`encoding_qwen4.py`) tokenises whole, as data, where its
/// template writes them in pieces: a tool's JSON, and a call's markup with the names in it. The template
/// is given a slot's name for each, and what it writes round that name is then the text.
pub(crate) struct Slots {
    /// A character the request does not hold.
    mark: char,
    /// What the template writes for each, and the text it stands for.
    slots: Vec<(String, String)>,
}

impl Slots {
    pub(crate) fn new(mark: char) -> Self {
        Slots {
            mark,
            slots: Vec::new(),
        }
    }

    fn name(&self) -> String {
        format!("{0}{1}{0}", self.mark, self.slots.len())
    }

    /// `tools` for the template to declare.
    pub(crate) fn declare(&mut self, tools: &[Json]) -> Result<Option<Json>, TextError> {
        let mut out = Vec::new();
        for t in normalized(tools)? {
            let slot = json!({"type": "function", "function": self.name()});
            self.slots.push((python_json(&slot)?, python_json(&t)?));
            out.push(slot);
        }
        Ok((!out.is_empty()).then(|| out.into()))
    }

    /// Every call of `messages` for the template to write.
    pub(crate) fn calls(&mut self, messages: &mut [Json]) -> Result<(), TextError> {
        each_call(messages, |c| {
            let name = self.name();
            let written = format!("<function={name}>\n</function>\n");
            self.slots.push((written, body(c)?));
            *c = json!({"id": c["id"], "function": {"name": name}});
            Ok(())
        })
    }

    /// The template's `prompt` with each text in its place, between the marks of data.
    pub(crate) fn fill(
        self,
        mut prompt: String,
        [open, close]: [char; 2],
    ) -> Result<String, TextError> {
        for (written, text) in &self.slots {
            if prompt.matches(written).count() != 1 {
                return Err(err("the chat template does not write a tool as it did"));
            }
            prompt = prompt.replacen(written, &format!("{open}{text}{close}"), 1);
        }
        Ok(prompt)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::tool;
    use super::*;

    #[test]
    fn a_call_is_read_whole_or_not_at_all() {
        let read = |s: &str| Qwen.calls(s, &tool());
        assert_eq!(
            read("\n<function=read>\n</function>\n"),
            [("read".into(), "{}".into())]
        );
        // A value holds what looks like markup, and blank lines.
        let text = "\n<function=read>\n<parameter=path>\n\na>b</function>\n\n</parameter>\n<parameter=lines>\n2\n</parameter>\n</function>\n";
        let want = json!({"path": "\na>b</function>\n", "lines": 2});
        let got = read(text);
        assert_eq!(serde_json::from_str::<Json>(&got[0].1).unwrap(), want);
        // One of a tool that was not declared is still a call.
        assert_eq!(read("<function=write>\n</function>")[0].0, "write");
        for bad in [
            "",
            "\n{\"name\": \"read\"}\n",
            "\n<function=read>\n<parameter=path>\na\n",
            "\n<function=read>\n<parameter=path>\na\n</function>\n",
            "\n<function=read>\nstray</function>\n",
        ] {
            assert!(read(bad).is_empty(), "{bad:?}");
        }
    }

    #[test]
    fn a_call_written_is_the_call_read() {
        let arguments = json!({"path": "é\n<b>", "lines": 3, "ids": [1, 2], "note": null});
        let call = json!({"function": {"name": "read", "arguments": arguments.to_string()}});
        let made = body(&call).unwrap();
        assert!(
            made.contains("<parameter=ids>\n[1, 2]\n</parameter>\n"),
            "{made}"
        );
        let got = Qwen.calls(&format!("\n{made}"), &tool());
        assert_eq!(serde_json::from_str::<Json>(&got[0].1).unwrap(), arguments);
    }
}
