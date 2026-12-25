# tt-serve

An OpenAI-compatible HTTP server for the language models `tt-models` runs on Blackhole cards.
Development-only (`DEV_ONLY` in `xtask/src/ship.rs`: it depends on `tt-models`). The plan, the
current contract and every measurement: [`docs/plans/serving.md`](../../docs/plans/serving.md).

```bash
cargo xtask fetch-weights --model smollm2-1.7b-instruct   # weights, tokenizer, chat template
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct            # card 0
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct --topology tp:0,1
cargo run -p tt-serve --release -- --model inkling-2-mini --topology tp:0,1  # BFP8 experts
cargo run -p tt-serve --release -- --model qwen4-35b-a3b                     # cards 0 and 1
cargo run -p tt-serve --release -- --model muse-glimmer-1.5                 # cards 0 and 1, four users, 256k
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"smollm2-1.7b-instruct","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

**The context** is set at start: `--context 32k` (also `--max-len`; `k` is 1,024, `m` 1,048,576), shared by a
prompt and its reply. It is rounded up to whole prompt chunks, and refused past what the model was
trained for (8,192 tokens for SmolLM2, 262,144 for Qwen3.5-4B, 1,048,576 for Qwen4, Inkling 2 Mini and Muse Glimmer 1.5).
The cards hold less than that: the server says so when its traces do not fit. On most models every
token pays for the whole context, used or not, so set what you need. Qwen4 reads only the keys it chooses: on two cards, 61
to 65 ms a token at 131,072 and at 262,144, the longest it has been run at. The first text takes 53 s after 100,048 tokens and 151 s
after 240,048 ([measurements](../../docs/plans/serving.md)).

`--help` lists the options (`--context`, `--chunks`, `--slots`, `--experts`, `--bind`). The server builds its
traces before it listens: about 2 minutes for SmolLM2-1.7B, about 15 for Inkling 2 Mini on two cards,
about 9 to 12 for Qwen4-35B-A3B, about 25 for Muse Glimmer 1.5 at its default 256k (it is much
less at a shorter `--context`).

## Agents

An agent's first message is long: 8,800 to 10,000 tokens of instructions and tools from Codex, 16,000 to 20,000 from
Claude Code and opencode (measured 2026-12-25 with each model's tokenizer). Give the server `--context 128k`, and tell the
client the same number. Inkling 2 Mini's 2,048 positions hold none of them. A second turn reads only what is new.

**Codex** (`~/.codex/config.toml`), over `/v1/responses`:

```toml
model = "qwen4-35b-a3b"
model_provider = "tt"
model_context_window = 131072
[model_providers.tt]
name = "tt"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
```

**Claude Code**, over `/v1/messages` (Anthropic does not support it with other models than Claude):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=none ANTHROPIC_MODEL=qwen4-35b-a3b \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
```

**opencode** (`opencode.json`), over `/v1/chat/completions`:

```json
{"model": "tt/qwen4-35b-a3b", "provider": {"tt": {"npm": "@ai-sdk/openai-compatible", "name": "tt",
  "options": {"baseURL": "http://127.0.0.1:8000/v1", "apiKey": "none"},
  "models": {"qwen4-35b-a3b": {"name": "Qwen4", "limit": {"context": 131072, "output": 16384}}}}}}
```

## As a service

```bash
cargo build --release -p tt-serve && install -Dm755 target/release/tt-serve ~/.local/bin/tt-serve
install -Dm644 crates/tt-serve/tt-serve.service ~/.config/systemd/user/tt-serve.service
mkdir -p ~/.config/tt-serve && (umask 077; openssl rand -hex 24 > ~/.config/tt-serve/key)
$EDITOR ~/.config/tt-serve/config.toml
systemctl --user daemon-reload && systemctl --user enable --now tt-serve
journalctl --user -fu tt-serve
```

```toml
# Any option of `tt-serve --help`, without its dashes.
model = "qwen4-35b-a3b"
context = "128k"
api-key-file = "/home/me/.config/tt-serve/key"
# weights = "/srv/models"     # a directory for each, as `cargo xtask fetch-weights` makes them
```

- `tt-serve --config <file> --check` says what is missing to start, and opens no card.
- The key goes where the client's settings have `apiKey`, `env_key` or `ANTHROPIC_AUTH_TOKEN`. Every route but `/health` asks for it.
  Listen on another address than this machine's own (`bind`) only with one: there is no TLS, so keep that to a network you trust.
- The unit gives a stop 15 minutes. Without `--weights` the server reads the repository it was built in, which then has to stay.
- It takes the cards for as long as it runs, and knows nothing of other programs' locks on them.

## Several models behind one address

```bash
ls ~/.config/tt-serve/models          # inkling-2-mini.toml  muse-glimmer-1.5.toml  qwen4-35b-a3b.toml
tt-serve-switch --models ~/.config/tt-serve/models
```

- One model is on the cards at a time. A request for another waits while the first is stopped and the other loaded, which takes minutes
  (`docs/plans/startup-cache.md`). `GET /v1/models` lists all, the one that is there with `"loaded": true`.
- Each file has the options of that model's `tt-serve`; try it with `tt-serve --config <file> --check`. The address and the key are the switch's
  own options.
- A model gives way once it has been idle for `--hold` seconds (default 300), or once another has waited that long; never within a reply.
  Agents on two models at once therefore take turns, each losing a load's time at every change: give agents that work together one model.
- A client that streams gets an event every 15 s while it waits.
- The switch only ever asks a server to stop, and waits until its cards are closed.
- As a service: the unit above with `tt-serve-switch --config <file>` in `ExecStart`, no `ExecStartPre`, and `KillMode=control-group`, so that
  if the switch itself dies, the model's server is asked to stop and not killed with its cards open.

## How well a model does as an agent

```bash
tt-serve --record ~/tt-record ...                                    # work with your agents as usual
tt-serve-replay --record ~/tt-record                                 # score what was recorded
tt-serve-replay --record ~/tt-record --at 127.0.0.1:8000 --greedy    # ask it all again, and score that
```

- Off unless asked for. A record holds everything the clients sent, your files' contents included, in files only you can read. Keys are
  not in it. Nothing deletes it but you.
- A reply is good if it ended by itself, is not empty, has none of the model's markup in its text, calls only tools that were declared, with
  arguments their schemas allow, and does not make the calls just made again. Whether it was *right* is not judged.
- Each request is replayed with the conversation as it was recorded, so one bad reply does not spoil those after it. No tool is run.
- To compare two models or two builds, replay one record against each, with `--greedy`.

## With no card

`tt-serve-scripted` is this server with written replies in place of a model, to try a client or a
protocol: `cargo run -p tt-serve --bin tt-serve-scripted -- --model qwen4-35b-a3b --script replies.json` (`--help` has the format).

## What it serves

| Model | Cards | Default context |
|---|---|---|
| `smollm2-1.7b-instruct` | one, or two (`tp:0,1`, 32-token prompt chunks) | 4,096 |
| `qwen3.5-4b` | one | 4,096 |
| `inkling-2-mini` | two (`tp:0,1`, BFP8 experts, 8-token chunks); one only with `--experts bfp4` | 2,048 |
| `qwen4-35b-a3b` | two, half the layers on each (`pipeline:0,1`, its default and only topology; prompt chunks of 64, 256 and 1,024 tokens, past a context of 24,576 of 1,024 alone) | 9,216 |
| `muse-glimmer-1.5` | two (`tp:0,1`, BFP8, four slots, prompt chunks of 128 and 960 tokens) | 262,144 |

**Qwen4's thinking** is on by default at its template's `high` effort. `"reasoning_effort"` takes
`xhigh`, `high`, `low` or `off`. Its model card
recommends `temperature` 1.0, `top_p` 0.95, `top_k` 20 when thinking, and 0.7, 0.8, 20 when not, which the server
applies; not the `presence_penalty` of 1.5 the card adds to the latter.

**Muse Glimmer's thinking**: `"reasoning_effort"` takes `low`, `medium`, `high` or `xhigh` (its template's default).
`temperature` 1.0, `top_p` 0.95 and `top_k` 64 are its makers'.

**Every model:** an effort named `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` is taken as the nearest the model has
(`medium` is `high` on Qwen4, `none` is `low` on Muse Glimmer, Qwen3.5 only turns thinking on or off); any other
name is a 400. What a request does not say of its sampler is what the model's makers suggest
(`generation_config.json`, or Qwen4's model card), on every route but `/v1/completions`; `"top_p": 1` keeps every token.
Control tokens written in a message, a tool's result or a tool are text: a file that holds `<|im_end|>` does not end a turn.

- **Routes:** `GET /health`, `GET /metrics`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, and for agents
  `POST /v1/responses` (OpenAI's Responses), `POST /v1/messages` and `/v1/messages/count_tokens` (Anthropic's);
  `stream: true` sends server-sent events, ending in `data: [DONE]` for the first two; `usage` and `finish_reason`
  (`stop`, `length`) as OpenAI's.
- **Responses and Messages:** nothing is stored, so `previous_response_id` is refused. Reasoning is `reasoning` items
  or `thinking` blocks, and comes back in the opaque field those clients return (base64, not encrypted). An image or a file in a message becomes a line that says
  it was not shown. Web search that OpenAI would run is not declared to the model; other tools the provider runs are refused.
- **Muse Glimmer 1.5 answers four requests at once** (`--slots`), each with the whole context; more wait their turn.
  A prompt is read a chunk at a time between the others' tokens (half the time each, by default), so a long one slows
  the replies beside it and does not stop them.
- **Qwen4 answers two requests at once with `--slots 2`** (one by default): one runs on the first card while the other
  runs on the second. At a context of 65,536 each got a token every 62-73 ms, where one alone gets one in 38-51. More
  than two take turns. Each slot holds a whole context and its own traces, so the second card's memory bounds the
  context: two slots of 131,072 positions run (59-71 ms a token each). A server whose slots do not fit says so as it starts.
- **Every other model takes one request at a time**, queued.
  A client that leaves a stream cancels its request at the next token.
- **To stop it:** Ctrl-C or `SIGTERM` (`kill`, `systemctl stop`). It takes no new request, gives the replies under way 30 s
  to finish (`--grace <seconds>`), then ends them with an error; a second signal ends them at once. It then closes the cards
  and exits, which waits for the card call under way: a long prompt on a one-request model is one call, up to minutes. **Do not
  `kill -9` it**, and give a supervisor a stop timeout that covers this: a process killed with its cards open can leave them needing a
  reset. Stopped while a model loads, it exits after the step under way (a trace, a
  tensor); Muse Glimmer's weights are read to their end first.
- **If a card is lost the server exits** with an error (status 1), after failing every request it holds: an error of the
  device stays until a new process attaches it. Run it under something that starts it again; it listens once its traces
  are built.
- **A conversation's next turn reads only what is new:** a prompt that begins with the last one read is read from the last
  whole chunk they share (1,024 tokens for Qwen4), so it pays for the rest of that chunk, the last reply and the new
  message. Muse Glimmer 1.5 keeps one conversation a slot; every other model keeps as many as the card memory
  left over holds, the least recently used dropped first (`--keep`; only the last one where two cards compute as one). What the
  cards drop is still in the host's memory, a quarter of what is available there by default (`--keep-host`), and comes back
  without being read again. Send the earlier messages unchanged.
- **Sampling:** `temperature`, `top_p`, `top_k` (an extension), `seed`; `temperature: 0` is greedy.
  The choice runs on the card and is captured as a trace after each step trace's first sampled
  pick: a sampled token costs ~1-5 ms more than a greedy one. Muse Glimmer's slots are sampled by the host instead,
  from every slot's logits read back once any of them samples.
- **An agent that goes round in a circle** (the same calls in a row, with the same results) is named in the log at 4 times, 8, 16 and so on, and
  counted (`tt_serve_repeated_calls_total`). With `--same-calls <n>` its request is refused (400) from the n-th on, which ends the agent's run.
- **Limits:** a reply without `max_tokens` ends at 32,768 tokens (`--reply`), on every route but `/v1/completions` (16). 32 requests may wait for their first
  token (`--queue`); one more is a 429 with `retry-after`. A reply that repeats the same up to 256 tokens exactly, 8 times over and for at
  least 2,048 tokens, is ended there as one of full length (`length`).
- **What it is doing:** a line on standard error as each request ends (how, tokens in and out, seconds to the first, milliseconds
  a token; never its text), and `GET /metrics` in Prometheus' format. `tt_serve_silent_seconds` grows while the
  engine sends nothing with requests to serve: a long prompt, or a hang.
- **Reasoning** goes to `reasoning_content` (Qwen3.5's and Qwen4's `<think>`, Inkling's thinking parts);
  `chat_template_kwargs` and `reasoning_effort` reach the template.
- **Tool calls:** `tools` declares functions as OpenAI's API does, and a reply's calls come back as `tool_calls`, with
  `finish_reason: "tool_calls"`; streamed, each call is one whole delta once the model has written it. Served for every
  model but SmolLM2 (it was not trained on a format), each in its own markup (`src/tools/`, one small module a format).
  An argument is given the type its schema names: `123` for a `string` parameter stays `"123"`.
  `parallel_tool_calls: false` ends the reply at its first call.
- **A reply is held to its tools** (every model with tools but Muse Glimmer): it can say what it likes, but a call only of a
  declared tool, whole, with the arguments its schema asks for (`src/grammar.rs`). A schema that cannot be kept to asks for its
  arguments' types only, and is refused where the tool is `strict`. So a call can be asked for: `tool_choice` `required` or a function by
  name (one call of it), Anthropic's `any` and `tool`. The model may reason first.
- **JSON:** `response_format` (Responses: `text.format`; Messages: `output_config.format`) of `json_object` or `json_schema`
  holds the reply's text to it. The schema is not told to the model: say in the prompt what is wanted.
- **Refused by name** (400, OpenAI's error shape): `n` > 1, `logprobs`, `presence_penalty`,
  `frequency_penalty`, `repetition_penalty` and `min_p` other than their neutral values, a
  `tool_choice` that forces a call or a `response_format` other than text for Muse Glimmer and SmolLM2, `tools` for SmolLM2, image or audio parts, `echo`, `suffix`, `best_of`, several prompts, a prompt longer
  than the context, a sampler that chooses nothing. An unknown `model` is 404.

## Modules

| Module | What it is |
|---|---|
| `text` | The checkpoint's tokenizer (`tokenizers`) and chat template (`minijinja`, rendered as `transformers` renders it), end ids and stop strings, a reply routed into content and reasoning by token id, an incremental detokenizer that never splits a character. |
| `tools` | Tool calls: what OpenAI's API says of them (tools, schemas, a call), shared, and each model's markup as a `Format` (`qwen`, `inkling`, `glimmer`). To add a model's: its `Format`, and what opens a call in `Text::open`. |
| `slots` | `SlotDecoder` and the loop: prompts through a staging cache a chunk at a time, one step for every slot, the policy between them; a reply ends on an end id, a stop string, `max_tokens`, the cache's end or a closed receiver. |
| `engine` | `Job` / `Event`, `Decoder` (a generator of one sequence: `TracedGenerator` and the two-card `TracedPipeline` implement it) and `OneSlot`, which gives it to the loop as a decoder of one slot. |
| `models` | `Model`, `EngineConfig` (checked before loading) and `with_decoder`: each model loaded as its benches load it, under the performance contract; `start` runs it on an engine thread that owns the device. |
| `scripted` | Written replies in place of a model, in its own markup, with no card. |
| `stuck` | An agent that makes the same calls again and again. |
| `watch` | A log line and counts of each request, the queue's limit, and a reply that repeats itself ended. |
| `record`, `score` | Requests and replies kept as files where asked, and how good a reply is. |
| `service` | Options from a file, the API key, and what is missing to start. |
| `switch` | Several models behind one address, one of them on the cards at a time. |
| `stop` | How the server ends: its process's signals, and what a request's handler sees of them. |
| `api` | The axum router, OpenAI's request and response types, server-sent events. Under it `reply` (a reply as parts opened and closed in turn, for any `Protocol`), `responses` and `messages`. |

## Tests

- `tests/text_against_huggingface.rs`: prompt-set messages rendered and tokenised to HuggingFace's ids,
  replies routed by field, Qwen's thinking switch (needs `--features weights` and the fetched files).
  Qwen4's ids are its own chat encoder's, in `tests/qwen4_chat_ids.json`, written by
  `uv run crates/tt-serve/reference/qwen4_chat.py`.
- `tests/http_api.rs`: the API and the loop over a canned decoder (no card).
- `tests/clients.rs`: the Codex, Claude Code and opencode installed here, each reading a file through a tool call,
  on three models' markup (no card; `cargo test -p tt-serve --test clients -- --ignored --nocapture`).
- `slots`' and `engine`'s own tests: the loop over scripted decoders and a clock (no card).
- Silicon, in `tt-tests` (`tests/silicon_serve.rs`): SmolLM2-1.7B on card 0 (`SMOKE`), the 1.7B on two
  cards (sampled choices bit for bit the one-card oracle's), Inkling 2 Mini on two cards, Qwen4-35B-A3B as a
  pipeline over two; each also checks the captured sampled choices against the same choices run eagerly.

```bash
cargo test -p tt-serve --features weights
cargo xtask silicon --release --device 0 --filter silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card
# the two-card gates open cards 0 and 1 whatever --device says; run them alone on the host
cargo xtask silicon --release --device 0 --filter silicon_serve::smollm2_serves_on_two_cards
cargo xtask silicon --release --device 0 --timeout-secs 9000 --filter silicon_serve::inkling_serves_on_two_cards
cargo xtask silicon --release --device 0 --filter silicon_serve::qwen4_serves_on_two_cards
cargo xtask silicon --release --device 0 --timeout-secs 7200 --filter silicon_serve::glimmer_serves_four_users_on_two_cards
```
