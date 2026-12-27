//! An agent that goes round in a circle: the same calls again and again, and the same results. A request holds
//! its whole conversation, so its last turns say it, whoever runs the tools ([`circle`]).
//!
//! The results count too: an agent that waits for something asks the same until the answer changes.

use serde_json::Value;

/// The calls a conversation ends in, and how often it made them in a row with the same results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Circle {
    /// The tools' names.
    pub calls: String,
    pub times: usize,
}

impl Circle {
    /// Whether to say so now: at 4 times, 8, 16 and so on, and not at every turn.
    pub fn told(&self) -> bool {
        self.times >= 4 && self.times.is_power_of_two()
    }
}

/// A turn's calls and what came of them; ids left out, for they are new every time.
#[derive(Default, PartialEq)]
struct Turn<'m> {
    calls: Vec<(&'m str, &'m str)>,
    results: Vec<Vec<&'m str>>,
}

/// `result`'s lines but for those that Codex begins every one with and that are never the same twice.
fn lines(result: &str) -> Vec<&str> {
    let new = |l: &&str| l.starts_with("Chunk ID: ") || l.starts_with("Wall time: ");
    result.lines().filter(|l| !new(l)).collect()
}

/// Whether a user's message is a person's, or the client's own note between a tool's result and the next turn.
fn a_person_s(content: &str) -> bool {
    !content.trim_start().starts_with("<system-reminder>")
}

/// The circle that `messages`, as Chat Completions has them, end in: calls answered, nobody having said
/// anything since. `None` where they do not end in a call's result.
pub fn circle(messages: &[Value]) -> Option<Circle> {
    let mut last: Option<Turn<'_>> = None;
    let mut times = 0;
    let mut turn = Turn::default();
    for m in messages.iter().rev() {
        let content = m["content"].as_str().unwrap_or_default();
        match m["role"].as_str() {
            Some("tool") => turn.results.push(lines(content)),
            Some("assistant") => {
                let calls = m["tool_calls"].as_array().into_iter().flatten();
                turn.calls = calls
                    .map(|c| {
                        let f = &c["function"];
                        let of = |k: &str| f[k].as_str().unwrap_or_default();
                        (of("name"), of("arguments"))
                    })
                    .collect();
                let whole = std::mem::take(&mut turn);
                if whole.calls.is_empty() || last.as_ref().is_some_and(|l| *l != whole) {
                    break;
                }
                times += 1;
                last = Some(whole);
            }
            Some("user") if a_person_s(content) => break,
            _ => {}
        }
    }
    let names: Vec<&str> = last?.calls.iter().map(|(n, _)| *n).collect();
    Some(Circle {
        calls: names.join(", "),
        times,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(id: usize, path: &str) -> Value {
        json!({"role": "assistant", "content": format!("Try {id}."), "tool_calls": [{"id": id.to_string(),
            "type": "function", "function": {"name": "read", "arguments": format!("{{\"p\":\"{path}\"}}")}}]})
    }

    fn result(id: usize, said: &str) -> Value {
        json!({"role": "tool", "tool_call_id": id.to_string(), "content": said})
    }

    fn times(messages: &[Value]) -> usize {
        circle(messages).map_or(0, |c| c.times)
    }

    #[test]
    fn the_same_calls_with_the_same_results_are_counted() {
        let user = json!({"role": "user", "content": "Look"});
        let mut m = vec![user.clone()];
        assert_eq!(circle(&m), None);
        for i in 0..5 {
            // As Codex gives a result.
            let said = format!("Chunk ID: {i}f\nWall time: 0.{i} seconds\nOutput:\nhello");
            m.extend([call(i, "a"), result(i, &said)]);
            assert_eq!(times(&m), i + 1);
        }
        // A client's note between two turns is not a person's word.
        let mut noted = m.clone();
        noted.insert(
            9,
            json!({"role": "user", "content": "<system-reminder>\nTools changed."}),
        );
        assert_eq!(times(&noted), 5);
        let mut asked = m.clone();
        asked.insert(9, json!({"role": "user", "content": "Again, please"}));
        assert_eq!(times(&asked), 1);
        // Another result, as of something waited for; another call.
        for (path, said) in [("a", "Output:\ndone"), ("b", "Output:\nhello")] {
            let mut other = m.clone();
            other.extend([call(9, path), result(9, said)]);
            assert_eq!(times(&other), 1, "{path} {said}");
        }
        m.push(user);
        assert_eq!(circle(&m), None);
    }

    #[test]
    fn it_is_told_now_and_then() {
        let told = |&times: &usize| {
            let calls = String::new();
            Circle { calls, times }.told()
        };
        let all: Vec<usize> = (0..40).filter(told).collect();
        assert_eq!(all, [4, 8, 16, 32]);
    }
}
