//! Inkling 2's calls: a message opened by `<|content_invoke_tool_json|>`, `{"name": "NAME", "args": {..}}`.

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::Value as Json;

use super::Format;

pub(crate) struct Inkling;

/// The arguments as written: no digit of a long number is lost.
#[derive(Deserialize)]
struct Call<'t> {
    name: String,
    #[serde(borrow)]
    args: &'t RawValue,
}

impl Format for Inkling {
    fn calls(&self, text: &str, _: &[Json]) -> Vec<(String, String)> {
        match serde_json::from_str::<Call<'_>>(text) {
            Ok(c) if c.args.get().starts_with('{') => vec![(c.name, c.args.get().to_owned())],
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_is_its_json() {
        let long = "{\"n\":123456789012345678901234567890,\"s\":\"7\"}";
        let text = format!("{{\"name\":\"read\",\"args\":{long}}}");
        assert_eq!(Inkling.calls(&text, &[]), [("read".into(), long.into())]);
        for bad in [
            "",
            "{\"name\":\"read\"}",
            "{\"name\":\"read\",\"args\":[]}",
            "{\"name\":\"read\",\"args\":{",
        ] {
            assert!(Inkling.calls(bad, &[]).is_empty(), "{bad:?}");
        }
    }
}
