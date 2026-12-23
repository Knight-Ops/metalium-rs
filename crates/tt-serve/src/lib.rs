//! An OpenAI-compatible HTTP server for the language models `tt-models` runs on Blackhole cards
//! (`docs/plans/serving.md`): one request at a time, each prefilled and decoded by the model's
//! traced generator on the card, its tokens streamed as they are chosen.
//!
//! - [`text`]: the chat template, tokenizer and stop ids, and a reply's ids as OpenAI's fields;
//! - [`engine`]: the generation loop on the thread that owns the card;
//! - [`slots`]: the same for a decoder of several slots, serving several requests at once
//!   (continuous batching);
//! - [`models`]: the models served, how each is loaded and traced;
//! - [`api`]: the HTTP routes.

pub mod api;
pub mod engine;
pub mod models;
pub mod slots;
pub mod text;
