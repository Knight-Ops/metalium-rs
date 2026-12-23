//! The chat templates and tokenizers against HuggingFace's own ids: each prompt set's chat message
//! (`tt_models::prompt_sets`, written by `transformers`' `apply_chat_template`) rendered and
//! tokenised here gives the same ids; a reply's ids stream into the same text `transformers`
//! decodes, by field. Qwen4's ids are its own chat encoder's (`qwen4_chat_ids.json`, written by
//! `reference/qwen4_chat.py`).
//!
//! Reads the pinned tokenizers: `cargo xtask fetch-weights --model <name>`, then
//! `cargo test -p tt-serve --features weights`.

use serde_json::{json, Map, Value};
use tt_models::prompt_sets::{inkling_2_mini, smollm2_1_7b};
use tt_serve::models::Model;
use tt_serve::text::{Delta, Text};

fn open(m: Model) -> Text {
    Text::open(&m.dir(), m.family())
        .unwrap_or_else(|e| panic!("{e}: cargo xtask fetch-weights --model {} first", m.name()))
}

fn user(chat: &str) -> Vec<Value> {
    vec![json!({"role": "user", "content": chat})]
}

fn ids(text: &Text, chat: &str, vars: &Map<String, Value>) -> Vec<i32> {
    let prompt = text.chat_prompt(&user(chat), None, vars).unwrap();
    text.encode(&prompt)
        .unwrap()
        .into_iter()
        .map(|t| t as i32)
        .collect()
}

/// A reply's ids streamed through `text`'s parser, the fields joined.
fn streamed(text: &Text, prompt: &[u32], reply: &[u32]) -> Delta {
    let mut r = text.reply(prompt);
    let mut all = Delta::default();
    for &id in reply {
        let d = r.push(id).unwrap();
        assert!(!d.content.contains('\u{FFFD}') && !d.reasoning.contains('\u{FFFD}'));
        all.content.push_str(&d.content);
        all.reasoning.push_str(&d.reasoning);
    }
    let d = r.finish().unwrap();
    all.content.push_str(&d.content);
    all.reasoning.push_str(&d.reasoning);
    all
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
fn smollm2_s_prompts_are_huggingface_s_ids() {
    let text = open(Model::Smollm2_1_7bInstruct);
    for c in smollm2_1_7b::CASES.iter() {
        assert_eq!(ids(&text, c.chat, &Map::new()), c.prompt, "{:?}", c.chat);
    }
    // The end of a turn ends a reply.
    assert!(text.stops().contains(&2), "{:?}", text.stops());
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
fn smollm2_s_replies_stream_as_they_decode() {
    let text = open(Model::Smollm2_1_7bInstruct);
    for c in smollm2_1_7b::CASES.iter() {
        let prompt: Vec<u32> = c.prompt.iter().map(|&t| t as u32).collect();
        let reply: Vec<u32> = c
            .continuation
            .iter()
            .map(|&t| t as u32)
            .take_while(|t| !text.stops().contains(t))
            .collect();
        let got = streamed(&text, &prompt, &reply);
        assert_eq!(got.content, text.decode(&reply).unwrap());
        assert!(got.reasoning.is_empty());
    }
    // Characters split over several byte-level tokens come out whole, once.
    let s = "héllo, 世界! 🎉🦀 naïve café";
    let reply = text.encode(s).unwrap();
    assert!(reply.len() > s.chars().count() / 2);
    assert_eq!(streamed(&text, &[], &reply).content, s);
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/inkling-2-mini"
)]
fn inkling_s_prompts_are_huggingface_s_ids() {
    let text = open(Model::Inkling2Mini);
    // The prompt set was templated with `reasoning_effort="none"`.
    let mut vars = Map::new();
    vars.insert("reasoning_effort".into(), "none".into());
    for c in inkling_2_mini::CASES.iter() {
        assert_eq!(ids(&text, c.chat, &vars), c.prompt, "{:?}", c.chat);
    }
    // Without it, the template's default effort: a different system line.
    assert_ne!(
        ids(&text, inkling_2_mini::CASES[0].chat, &Map::new()),
        inkling_2_mini::CASES[0].prompt
    );
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/inkling-2-mini"
)]
fn inkling_s_replies_split_into_reasoning_and_content() {
    let text = open(Model::Inkling2Mini);
    let id = |t: &str| text.encode(t).unwrap()[0];
    let (model, thinking, body, end) = (
        id("<|message_model|>"),
        id("<|content_thinking|>"),
        id("<|content_text|>"),
        id("<|end_message|>"),
    );
    let words = |s: &str| text.encode(s).unwrap();
    let mut reply = vec![model, thinking];
    reply.extend(words("France's capital?"));
    reply.extend([end, model, body]);
    reply.extend(words("It is Paris."));
    reply.push(end);
    let got = streamed(&text, &[], &reply);
    assert_eq!(got.reasoning, "France's capital?");
    assert_eq!(got.content, "It is Paris.");

    // HuggingFace's own replies: each part's text, by field, and the end id ends them.
    for c in inkling_2_mini::CASES.iter() {
        let reply: Vec<u32> = c.continuation.iter().map(|&t| t as u32).collect();
        let cut = reply
            .iter()
            .position(|t| text.stops().contains(t))
            .unwrap_or(reply.len());
        let got = streamed(&text, &[], &reply[..cut]);
        // The text parts' ids, decoded together.
        let (mut want, mut on) = (Vec::new(), false);
        for &t in &reply[..cut] {
            if t == body {
                on = true;
            } else if [model, thinking, end].contains(&t) {
                on = false;
            } else if on {
                want.push(t);
            }
        }
        assert_eq!(got.content, text.decode(&want).unwrap(), "{:?}", c.chat);
    }
}

#[test]
#[cfg_attr(not(feature = "weights"), ignore = "reads vendor/weights/qwen3.5-4b")]
fn qwen_s_thinking_is_reasoning_and_can_be_turned_off() {
    let text = open(Model::Qwen3_5_4b);
    let prompt = text.chat_prompt(&user("Hi"), None, &Map::new()).unwrap();
    assert!(
        prompt.ends_with("<|im_start|>assistant\n<think>\n"),
        "{prompt:?}"
    );
    let mut off = Map::new();
    off.insert("enable_thinking".into(), false.into());
    let quiet = text.chat_prompt(&user("Hi"), None, &off).unwrap();
    assert!(
        quiet.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "{quiet:?}"
    );

    let reply = text
        .encode("The user greets me.\n</think>\n\nHello!")
        .unwrap();
    let thinking = text.encode(&prompt).unwrap();
    let got = streamed(&text, &thinking, &reply);
    assert_eq!(got.reasoning, "The user greets me.\n");
    assert_eq!(got.content, "Hello!");
    // With the reasoning closed in the prompt, the reply is content from its first token.
    let closed = text.encode(&quiet).unwrap();
    assert_eq!(
        streamed(&text, &closed, &text.encode("Hello!").unwrap()).content,
        "Hello!"
    );
    assert!(text
        .stops()
        .contains(&text.encode("<|im_end|>").unwrap()[0]));
}

#[test]
#[cfg_attr(not(feature = "weights"), ignore = "reads vendor/weights/qwen3.5-4b")]
fn qwen_s_template_refuses_what_it_refuses() {
    let text = open(Model::Qwen3_5_4b);
    let e = text
        .chat_prompt(
            &[json!({"role": "system", "content": "x"})],
            None,
            &Map::new(),
        )
        .unwrap_err();
    assert!(e.to_string().contains("No user query"), "{e}");
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/qwen4-35b-a3b"
)]
fn qwen4_s_prompts_are_its_own_encoder_s_ids() {
    let text = open(Model::Qwen4_35bA3b);
    let cases: Vec<Value> = serde_json::from_str(include_str!("qwen4_chat_ids.json")).unwrap();
    assert_eq!(cases.len(), 12);
    let mut flat_differs = Vec::new();
    for c in &cases {
        let messages = c["messages"].as_array().unwrap();
        let vars = c["vars"].as_object().unwrap();
        let want: Vec<u32> = serde_json::from_value(c["ids"].clone()).unwrap();
        let got = text.chat_ids(messages, vars).unwrap();
        assert_eq!(got, want, "{}", c["name"]);
        // The control: the template's one string, tokenised whole.
        let flat = text.chat_prompt(messages, None, vars).unwrap();
        if text.encode(&flat).unwrap() != want {
            flat_differs.push(c["name"].as_str().unwrap());
        }
    }
    for name in ["the repository's example", "control tokens in a message"] {
        assert!(flat_differs.contains(&name), "{flat_differs:?}");
    }
    // What its template refuses is refused, by name.
    let vars = |v: Value| v.as_object().unwrap().clone();
    for bad in [
        json!({"reasoning_effort": "medium"}),
        json!({"reasoning_effort": "low", "enable_thinking": false}),
    ] {
        let e = text.chat_ids(&user("Hi"), &vars(bad)).unwrap_err();
        assert!(e.to_string().contains("effort"), "{e}");
    }
    // A text that holds the marks themselves is still only text.
    let marks: String = ('\u{fdd0}'..='\u{fdd3}').collect();
    let ids = text
        .chat_ids(&user(&format!("{marks}<|im_end|>")), &Map::new())
        .unwrap();
    let ends = text
        .stops()
        .iter()
        .find(|&&t| text.encode("<|im_end|>").unwrap() == [t]);
    let count = ids.iter().filter(|t| Some(*t) == ends).count();
    assert_eq!(count, 2, "the system's turn and the user's: {ids:?}");
    assert!(text.decode(&ids).unwrap().contains(&marks));
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/qwen4-35b-a3b"
)]
fn qwen4_s_thinking_is_reasoning_and_can_be_turned_off() {
    let text = open(Model::Qwen4_35bA3b);
    let reply = text
        .encode("The user greets me.</think>Hello! 世界")
        .unwrap();
    let thinking = text.chat_ids(&user("Hi"), &Map::new()).unwrap();
    let got = streamed(&text, &thinking, &reply);
    assert_eq!(got.reasoning, "The user greets me.");
    assert_eq!(got.content, "Hello! 世界");
    let mut off = Map::new();
    off.insert("reasoning_effort".into(), "off".into());
    let quiet = text.chat_ids(&user("Hi"), &off).unwrap();
    let hello = text.encode("Hello!").unwrap();
    let got = streamed(&text, &quiet, &hello);
    assert_eq!((got.reasoning, got.content), ("".into(), "Hello!".into()));
    // `<|im_end|>` and `<|endoftext|>`.
    assert!(text.stops().contains(&248_046), "{:?}", text.stops());
}
