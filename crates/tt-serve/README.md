# tt-serve

An OpenAI-compatible HTTP server for the language models `tt-models` runs on Blackhole cards.
Development-only (`DEV_ONLY` in `xtask/src/ship.rs`: it depends on `tt-models`). The plan, the
current contract and every measurement: [`docs/plans/serving.md`](../../docs/plans/serving.md).

```bash
cargo xtask fetch-weights --model smollm2-1.7b-instruct   # weights, tokenizer, chat template
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct            # card 0
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct --topology tp:0,1
cargo run -p tt-serve --release -- --model inkling-2-mini --topology tp:0,1  # BFP8 experts
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"smollm2-1.7b-instruct","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

`--help` lists the options (`--max-len`, `--chunks`, `--experts`, `--bind`). The server builds its
traces before it listens: about 2 minutes for SmolLM2-1.7B, about 15 for Inkling 2 Mini on two cards.

## What it serves

| Model | Cards | Default context |
|---|---|---|
| `smollm2-1.7b-instruct` | one, or two (`tp:0,1`, 32-token prompt chunks) | 4,096 |
| `qwen3.5-4b` | one | 4,096 |
| `inkling-2-mini` | two (`tp:0,1`, BFP8 experts, 8-token chunks); one only with `--experts bfp4` | 2,048 |

- **Routes:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`;
  `stream: true` sends server-sent events ending in `data: [DONE]`; `usage` and `finish_reason`
  (`stop`, `length`) as OpenAI's.
- **One request at a time**, queued, each prefilled from position 0. A client that leaves a stream
  cancels its request at the next token.
- **Sampling:** `temperature`, `top_p`, `top_k` (an extension), `seed`; `temperature: 0` is greedy.
  The choice runs on the card and is captured as a trace after each step trace's first sampled
  pick: a sampled token costs ~1-5 ms more than a greedy one.
- **Reasoning** goes to `reasoning_content` (Qwen3.5's `<think>`, Inkling's thinking parts);
  `chat_template_kwargs` and `reasoning_effort` reach the template.
- **Refused by name** (400, OpenAI's error shape): `n` > 1, `logprobs`, `tools`, a `response_format`
  other than text, image or audio parts, `echo`, `suffix`, `best_of`, several prompts, a prompt longer
  than the context, a sampler that chooses nothing. An unknown `model` is 404.

## Modules

| Module | What it is |
|---|---|
| `text` | The checkpoint's tokenizer (`tokenizers`) and chat template (`minijinja`, rendered as `transformers` renders it), end ids and stop strings, a reply routed into content and reasoning by token id, an incremental detokenizer that never splits a character. |
| `engine` | `Decoder` (what the loop needs of a generator; `TracedGenerator` implements it), `Job` / `Event`, and the loop: prefill, decode a token a step, stop on an end id, a stop string, `max_tokens`, the cache's end or a closed receiver. |
| `models` | `Model`, `EngineConfig` (checked before loading) and `with_decoder`: each model loaded as its benches load it, under the performance contract; `start` runs it on an engine thread that owns the device. |
| `api` | The axum router, OpenAI's request and response types, server-sent events. |

## Tests

- `tests/text_against_huggingface.rs`: prompt-set messages rendered and tokenised to HuggingFace's ids,
  replies routed by field, Qwen's thinking switch (needs `--features weights` and the fetched files).
- `tests/http_api.rs`: the API and the engine loop over a canned decoder (no card).
- Silicon, in `tt-tests` (`tests/silicon_serve.rs`): SmolLM2-1.7B on card 0 (`SMOKE`), the 1.7B on two
  cards (sampled choices bit for bit the one-card oracle's), Inkling 2 Mini on two cards; each also checks
  the captured sampled choices against the same choices run eagerly.

```bash
cargo test -p tt-serve --features weights
cargo xtask silicon --release --device 0 --filter silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card
# the two-card gates open cards 0 and 1 whatever --device says; run them alone on the host
cargo xtask silicon --release --device 0 --filter silicon_serve::smollm2_serves_on_two_cards
cargo xtask silicon --release --device 0 --timeout-secs 9000 --filter silicon_serve::inkling_serves_on_two_cards
```
