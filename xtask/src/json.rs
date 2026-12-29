//! JSON as the tasks read it: a plan as a tree ([`Reading`]), a benchmark's record as text by field ([`Fields`]).

use std::collections::BTreeMap;

pub use serde_json::Value as Json;

/// Parse `text` as one JSON value.
pub fn parse(text: &str) -> Result<Json, String> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}

/// Reading a plan written by any version: what it does not record is nothing, not an error. A missing key is already
/// `Null` (`plan["key"]`); `Null` is 0, "" and no elements.
pub trait Reading {
    /// A number, or a flag as 0 or 1.
    fn num(&self) -> f64;
    fn str(&self) -> &str;
    fn arr(&self) -> &[Json];
}

impl Reading for Json {
    fn num(&self) -> f64 {
        match self {
            Json::Bool(b) => f64::from(u8::from(*b)),
            v => v.as_f64().unwrap_or(0.0),
        }
    }

    fn str(&self) -> &str {
        self.as_str().unwrap_or("")
    }

    fn arr(&self) -> &[Json] {
        self.as_array().map_or(&[], Vec::as_slice)
    }
}

/// One object's fields, each still the text it was written as: a table repeats a benchmark's figures digit for digit.
pub struct Fields<'a>(BTreeMap<String, &'a serde_json::value::RawValue>);

impl<'a> Fields<'a> {
    pub fn parse(text: &'a str) -> Result<Self, String> {
        serde_json::from_str(text)
            .map(Fields)
            .map_err(|e| e.to_string())
    }

    /// The field's value as it was written, or what a string says.
    pub fn text(&self, key: &str) -> Option<String> {
        let raw = self.0.get(key)?.get();
        Some(serde_json::from_str(raw).unwrap_or_else(|_| raw.to_string()))
    }

    /// The field as JSON.
    pub fn raw(&self, key: &str) -> Option<&'a str> {
        self.0.get(key).map(|v| v.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_plan_does_not_record_is_nothing() {
        let v = parse(
            r#"{"trace":"Step(64)","ops":[{"index":0,"est_us":1.5e0,"barrier":true}],"digest":null}"#,
        )
        .unwrap();
        assert_eq!(v["trace"].str(), "Step(64)");
        assert_eq!(v["ops"].arr()[0]["est_us"].num(), 1.5);
        assert_eq!(v["ops"].arr()[0]["barrier"].num(), 1.0);
        assert_eq!(v["digest"].str(), "");
        assert_eq!(v["no"]["such"]["key"].num(), 0.0);
        assert_eq!(v["trace"]["key"].arr(), &[] as &[Json]);
        assert!(parse("{\"a\":}").is_err());
    }

    #[test]
    fn a_field_is_the_text_it_was_written_as() {
        let line = r#"{"key":"a \"b\", é","gbps":487.1200,"block":{"n":[1, 2]},"none":null}"#;
        let f = Fields::parse(line).unwrap();
        assert_eq!(f.text("key").unwrap(), "a \"b\", é");
        assert_eq!(f.text("gbps").unwrap(), "487.1200");
        assert_eq!(f.text("none").unwrap(), "null");
        assert_eq!(f.raw("block").unwrap(), r#"{"n":[1, 2]}"#);
        assert_eq!(f.text("n"), None, "a field of another object");
        assert!(Fields::parse(r#"{"key":"cut sho"#).is_err());
    }
}
