//! Muse Glimmer 1.5's calls: a message whose recipient is the tool, and in it
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="NAME">
//! <atem:parameter name="KEY">VALUE</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! A string or a scalar is text as it is, spaces kept; a list or an object is JSON. Names are escaped as
//! HTML's attributes are, values are not.

use serde_json::Value as Json;

use super::{object, Format};

pub(crate) struct Glimmer;

impl Format for Glimmer {
    fn calls(&self, text: &str, tools: &[Json]) -> Vec<(String, String)> {
        read(text, tools).unwrap_or_default()
    }
}

/// `text` after `<TAG name="NAME">`, and the name.
fn opened<'t>(text: &'t str, tag: &str) -> Option<(String, &'t str)> {
    let rest = text.trim_start().strip_prefix(tag)?;
    let (name, rest) = rest.strip_prefix(" name=\"")?.split_once("\">")?;
    let name = [
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&amp;", "&"),
    ]
    .iter()
    .fold(name.to_owned(), |n, (from, to)| n.replace(from, to));
    Some((name, rest))
}

fn read(text: &str, tools: &[Json]) -> Option<Vec<(String, String)>> {
    let text = text.trim().strip_prefix("<atem:function_calls>")?;
    let mut rest = text.strip_suffix("</atem:function_calls>")?;
    let mut calls = Vec::new();
    while !rest.trim().is_empty() {
        let (name, mut body) = opened(rest, "<atem:invoke")?;
        let mut arguments = Vec::new();
        rest = loop {
            if let Some(next) = body.trim_start().strip_prefix("</atem:invoke>") {
                break next;
            }
            let (key, after) = opened(body, "<atem:parameter")?;
            let (value, next) = after.split_once("</atem:parameter>")?;
            arguments.push((key, value));
            body = next;
        };
        let arguments = object(&name, &arguments, tools);
        calls.push((name, arguments));
    }
    Some(calls)
}

#[cfg(test)]
mod tests {
    use super::super::tests::tool;
    use super::*;
    use serde_json::json;

    #[test]
    fn a_call_is_read_whole_or_not_at_all() {
        let read = |s: &str| Glimmer.calls(s, &tool());
        let text = "<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\"> a \"b\"\n</atem:parameter>\n<atem:parameter name=\"ids\">[1, 2]</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let got = read(text);
        assert_eq!((got.len(), got[0].0.as_str()), (1, "read"));
        assert_eq!(
            serde_json::from_str::<Json>(&got[0].1).unwrap(),
            json!({"path": " a \"b\"\n", "ids": [1, 2]})
        );
        let two = text.replace(
            "</atem:function_calls>",
            "<atem:invoke name=\"a&lt;b\">\n</atem:invoke>\n</atem:function_calls>",
        );
        assert_eq!(read(&two)[1], ("a<b".into(), "{}".into()));
        for cut in [10, 40, 80, text.len() - 1] {
            assert!(read(&text[..cut]).is_empty(), "{cut}");
        }
        assert!(read("Not a call.").is_empty());
    }
}
