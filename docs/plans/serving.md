# Serving: an OpenAI-compatible server

`crates/tt-serve`: the language models `tt-models` runs, behind OpenAI's HTTP API
(`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, streamed as server-sent events), and
Anthropic's Messages (`/v1/messages`).
Roadmap: "Serving: tokenizer, chat template, scheduler, continuous batching, API".

```bash
cargo xtask fetch-weights --model smollm2-1.7b-instruct   # weights, tokenizer, chat template
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct            # card 0
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct --topology tp:0,1
cargo run -p tt-serve --release -- --model inkling-2-mini --topology tp:0,1  # BFP8 experts
cargo run -p tt-serve --release -- --model qwen4-35b-a3b                     # a pipeline over cards 0 and 1
cargo run -p tt-serve --release -- --model muse-glimmer-1.5                  # four users, 256k each, cards 0 and 1
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"smollm2-1.7b-instruct","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

## Current contract

- **One loop for every model** (`slots::run`, `crates/tt-serve/src/slots.rs`): a prompt is read, then decoded a token a
  step until an end id, `max_tokens`, the cache's last position, a `stop` string, or the client leaving. A model
  that computes one sequence (`engine::Decoder`: `TracedGenerator`, `TracedPipeline`) is a decoder of one slot
  (`engine::OneSlot`), and requests queue behind it: every model but Muse Glimmer 1.5.
- **A prompt goes on from the last one read** (`resumes`): it starts at the last boundary of the largest chunk the two
  share, not at 0, so a conversation's next turn reads the rest of that chunk, the last reply and the new message.
  The reply is the whole prompt's, bit for bit: every chunk before the boundary was the same tokens at the same positions.
  - Keys and values stay where they are. A state every token moves (a recurrence, a convolution's last inputs:
    `FixedShapeCache::running`) is copied on the card at a prompt's last two boundaries and put back
    (`generate::Kept`, `SharedStateTraces::save_state`). Two, because a next turn often parts from the last prompt a few
    tokens before its end.
  - A model of one slot keeps the last conversation in its cache, and earlier ones beside it where there is room
    (`SlotDecoder::recalls`, below); without, another's prompt in between starts it over.
  - Muse Glimmer 1.5 goes on from its staging cache, or from a slot (below); with one slot, whose cache the staging
    cache is, it does not.
- **Several requests at once:** Muse Glimmer 1.5, four slots by default; Qwen4 with `--slots`, one by default, two of them
  overlapped on its pipeline, one in each stage ([layer-pipeline.md](layer-pipeline.md#several-conversations-at-once)).
  `slots::run` serves any `SlotDecoder`: prompts go a chunk at a time through a staging cache, are committed
  into a slot, and one step feeds every slot its own token at its own position, each sampled from its own
  request's draws. The policy (`slots::Policy`, stated in the module's documentation):
  - while anyone decodes, at least one step runs between two prefill turns (a chunk; with a prompt's last, its commit
    too), so the longest gap between two of a reply's tokens is one turn and one step;
  - decoding gets a share of the time, half by default: a turn of `t` is followed by steps for `t * share / (1 - share)`,
    and then the next turn runs, so a prompt takes about `1 / (1 - share)` of its time alone;
  - first come, first served. A request is passed only by one that fits a free staging cache where it does not. A second
    staging cache, which may be short, is optional: with one, a short prompt waits for the whole of a long one.
  - A prompt goes on from whichever holds most of it: a free staging cache's last prompt, or a slot's sequence, prompt
    and reply, kept past the reply's end (`SlotDecoder::keeps_slots`, `reload`). Only the tokens after the last whole
    chunk they share are read. A free slot that is gone on from is used again, any other prompt takes the free slot
    unused longest, so up to as many conversations as slots can take turns without one reading its past again.
  - A decoder may read each slot's prompts in the slot's own cache (`SlotDecoder::in_place`; Qwen4's): no staging cache, no
    copy into a slot or out of one, and prompts in several slots take turns. A slot then goes on from its last prompt's
    chunk boundaries, not from its reply's.
  - A failed chunk or commit fails its request; a failed step fails every live reply (none got a token, and nothing says
    which caches it wrote), not the waiting ones.
  - A card that is lost ends the server (`slots::run`'s `is_lost`): after a failed call the engine asks each device for its
    first lasting failure (`Backend::sync`; a refused request or capture leaves none). If there is one, every request fails,
    those waiting too, and the process exits with an error, for a supervisor to start again. An engine that panics ends it
    the same way. Before, the server went on listening, refused every request, and answered `/health` with "ok".
    A card call that never returns is not seen by this: the device layer's own time limits must end it.
- **Stopping** (`tt_serve::stop`): `SIGINT` and `SIGTERM` alike, taken from the process's start. The first ends the taking of
  requests (503) and leaves the replies under way `--grace` seconds (30); a second, or their end, cuts them with an error. A client
  that does not read holds the server 5 s more at most. The cards are always closed first, by the engine's thread. Before
  (2026-12-25), `SIGTERM` killed the process with its cards open, Ctrl-C waited for replies without a limit, a second Ctrl-C did
  nothing, and either one during a load killed it. Gates: `stop`'s, `tests/signals.rs`, `api`'s, `tests/http_api.rs` (no card).
  - A stop during a load ends it after the step under way (2026-12-25): `models::start` watches for it and calls
    `burn_tt::stop_builds`, after which every capture, warm-up and tensor of a checkpoint is refused by name, and the engine's thread
    detaches the cards as after any failed build. Gates: `burn-tt`'s `tests/stop_builds.rs` (no card),
    `silicon_serve::a_stop_ends_a_build_and_the_card_is_well_after` (one card).
  - Open: Muse Glimmer's weights, whose loader cannot fail midway, are read to their end; a card call cannot be interrupted
    (`turn_rows` of a one-sequence decoder is a whole prompt).
- **One address for several models** (2026-12-25; `tt_serve::switch`, `tt-serve-switch`): a `tt-serve` process for each, one at a time, swapped by
  the request's `model` with a `--hold` against swapping at every turn (README). Tested with scripted servers; no swap of real models has been timed.
- **Record, score, replay** (2026-12-25; `tt_serve::record`, `tt_serve::score`, `tt-serve-replay`): `--record <dir>` keeps every request and reply;
  the replay asks them again of a running server and scores both by what needs no judge (README). Tested on scripted replies to Codex, Claude Code
  and opencode; no model has been scored yet. All three clients send a model's reasoning back after a tool call (`tests/clients.rs`).
- **As a service** (2026-12-25; `tt_serve::service`, `crates/tt-serve/tt-serve.service`): `--config` (a TOML file of the options), `--api-key-file`,
  `--weights`, `--check`. A user's systemd unit: started again after a failure, 15 minutes to stop. No TLS.
- **An agent that goes round in a circle** (2026-12-25; `tt_serve::stuck`): the same calls in a row with the same results, read off the
  conversation a request holds: logged and counted, refused with `--same-calls <n>`. Codex, Claude Code and opencode, looped by written replies, each end
  at the limit with its message.
- **Limits and counts** (2026-12-25; `tt_serve::watch`), on the way from the engine to a request's handler: a queue of 32, a reply of
  32,768 tokens where none is given, a reply that only repeats itself ended (`Echo`: a guess at the threshold, high on purpose; no
  model's loop has been measured), a log line a request, `/metrics`. No text is logged. Gates: `watch`'s, `http_api`'s
  `a_full_queue_refuses_and_the_requests_are_counted`. Open: how much of a prompt was kept from an earlier one, which the scheduler
  knows; `/health` while a model loads (the port opens after).
- **Agents' protocols** (2026-12-25): `/v1/responses` (Codex) and `/v1/messages` with `count_tokens` (Claude Code). Each
  request becomes the conversation Chat Completions would be sent, so all three give one prompt; a reply is a list of
  parts (`api::reply::Parts`) that each `Protocol` writes as its events or whole.
  - A next turn must repeat the prompt it goes on from, or it is read from the start. Codex hands reasoning back only in
    `encrypted_content`, Claude Code only in `signature` where it hid it, so the reasoning is in those. Claude Code's
    billing line, which may change with its version, is left out of the prompt. A tool loaded late (`defer_loading`) is
    declared where it is referred to, not among the first tools.
  - A silent stream gets an event every 15 s (`ping`; `keepalive`, for Codex counts events and not comments). Tried with
    prompts read for two minutes: Claude Code at its default limit, Codex at 40 s.
  - An over-long prompt is refused in the words, or with the code, by which each client knows to shorten its conversation.
    Seen in Codex's source and Anthropic's wording, not yet in a session.
  - Gates (no card): `http_api`'s `agents_apis_ask_and_answer_as_chat_completions_does` (four models: one prompt, calls,
    streamed as whole, the next turn), `tests/clients.rs` (the installed clients against `tt-serve-scripted`; opt-in).
  - First messages, in tokens on Qwen4 / Inkling / Glimmer: Codex 8,799 / 10,006 / 8,929; Claude Code 17,638 / 20,240 /
    17,461; opencode 16,532 / 17,825 / 16,240. The second turn read 106 to 221 tokens, in whole chunks of 64.
    **Inkling's 2,048 positions are too few for any of them**, Qwen4's default 9,216 for two of the three.
- **The performance contract** (ADR 0006), the inference default: each model loaded as its
  benches load it (`tt_serve::models::with_decoder`, which the gates call too).
- **Sampling per request** (`temperature`, `top_p`, and `top_k` as an extension, any `k`;
  `temperature: 0` greedy): `TracedGenerator::prefill_token_with` / `decode_token_with`. Every
  trace outputs its logits and its greedy token; greedy steps read the token alone. A sampled pick
  folds the logits into dense rows (`burn_tt::fold_row`) and draws Gumbel-max over what top-k and
  top-p keep (`generate::choose_with`): no sort, no gather; the cut-offs found by halving to ~3e-5
  of a logit, a token that close to an edge kept as a tie. That choice is captured as a small trace
  of its own after each step trace, at its first sampled pick (~0.6 s on Inkling over two cards),
  and replayed after with the noise, `1 / temperature`, `k` and `p` as inputs: a sampled token
  costs ~1-5 ms more than a greedy one. A `seed` gives the same reply; without one the server seeds
  from the clock. Muse Glimmer's slots draw on the host (`generate::choose_on_host`), each from its own draws; its
  logits can differ in their last bits with the furthest position of the slots beside it (the global attention's sums
  are grouped by the length a step attends to), so a seeded reply is the same beside the same lengths.
- **Text from the checkpoint's own files**, pinned in `PINS.toml`: `tokenizer.json`, the chat
  template (`chat_template.jinja`, else `tokenizer_config.json`'s), and the end ids
  (`eos_token`, `generation_config.json`). The template is rendered as `transformers` renders it
  (`trim_blocks`, `lstrip_blocks`, Python's string methods, its `tojson` and
  `raise_exception`; `{% generation %}` tags dropped). Gate: a prompt set's chat message renders
  and tokenises to HuggingFace's ids (`crates/tt-serve/tests/text_against_huggingface.rs`).
- **Qwen4-35B-A3B is served as a layer pipeline** ([layer-pipeline.md](layer-pipeline.md); `--topology
  pipeline:0,1`, its default): 20 layers a card, `TracedPipeline` behind the same `Decoder` trait and the same
  sampler, whose choice runs on the last stage's card. It is refused on one card and as tensor parallelism;
  every other model is refused on a pipeline. 9,216 positions, prompt chunks of 64, 256 and 1,024; past 24,576
  positions of 1,024 alone, the one choice of the three tried at 131,072 that fits (results below).
- **Qwen4 guesses tokens** ([qwen4-mtp.md](qwen4-mtp.md); `--guess on|off`, on by default for Qwen4, refused for a model
  without a guessing layer): two guesses a round, each token still the model's own choice. With it on, sampled tokens
  are chosen on the host (`generate::choose_on_host`), so a `seed` repeats a reply but gives another one than with
  `--guess off`.
- **Qwen4's prompt is tokenised as its own encoder does it** (`Text::chat_ids`, `Family::ThinkLiteral`): the
  template's markup with control tokens, each message's text apart and without them, so a user cannot write a
  turn boundary. The template's one flat string does not give those ids. Gate: 12 conversations against the ids of
  the checkpoint's `encoding_qwen4.py` (`reference/qwen4_chat.py`), and the flat string as the negative control.
- **Control tokens in a request are text on every model** (2026-12-25; `Text::hide_controls`): each one written in a
  message, a call's arguments or a tool is hidden from the template and the tokenizer, so a file an agent reads cannot end a turn or
  open another. Before, Qwen3.5, Inkling and SmolLM2 read them. Left: the `<think>` tags of Qwen3.5's earlier replies, by which its
  template finds the reasoning, and `chat_template_kwargs`, which are the operator's. Gate: `control_tokens_in_a_request_are_text`.
- **Sampling and efforts a request leaves to the model** (2026-12-25; `Text::suggested`, `Text::set_effort`): the makers' settings where a request
  gives none, and the nearest of the model's efforts for one it does not have. opencode 1.15.4 sends `top_p: 1` itself, which stands.
  Gate: `http_api`'s `a_request_is_sampled_as_the_model_s_makers_suggest`.
- **Reasoning as `reasoning_content`:** Qwen3.5's `<think>` .. `</think>` (on by default;
  `chat_template_kwargs: {"enable_thinking": false}` turns it off), Inkling 2's
  `<|content_thinking|>` parts (`reasoning_effort` passed to its template). A reply's ids are
  routed by id, then detokenised incrementally, a character never split.
- **Muse Glimmer 1.5's text** (`Family::Recipients`): each message of a reply has a
  recipient in its header (`<|start|>assistant to=self<|message|>`). `self` is `reasoning_content`, any other or none is
  `content`, with a blank line between two messages of one field. `<|eom|>` ends a message, `<|eot|>` the turn. The prompt is
  the template's flat string, tokenised whole: `transformers`' ids (11 conversations, `reference/glimmer_chat.py`). The template
  breaks up every `<|` a message holds; what it would let through (template variables, a control token over two content
  parts) is refused, as are roles it would drop. `reasoning_effort` is `low`, `medium`, `high` or `xhigh` (its default).
- **A raw prompt starts as the model's tokenizer starts it** (`Text::raw_ids`, `/v1/completions`): Muse Glimmer's
  beginning-of-text token, nothing for the other models.
- **A streaming client that leaves before its first token** (queued, or in a long prefill) is noticed at once.
- **A prompt whose client has left is read no further** (2026-12-25): the scheduler sees it between two chunks, also where a whole prompt
  is one call (Qwen4 over two cards: `TracedPipeline::prefill_while`). The chunks begun go through both cards, so both end at the
  same boundary and what was read is kept: the same prompt asked again goes on from there. Gates: `step388_layer_pipeline`'s
  `a_pipeline_s_prompt_that_is_left_is_gone_on_from_where_it_was_left` (simulator, bit for bit), `slots::tests`,
  and `silicon_serve`'s second turns on the cards (Qwen4: a prompt left at 1,024 gone on from there, run 1798190465).
- **Refused by name** (HTTP 400, OpenAI's error shape): `n` > 1, `logprobs`, `presence_penalty`,
  `frequency_penalty`, `repetition_penalty` and `min_p` other than their neutral values, `tools` for SmolLM2, a `tool_choice` that
  forces a call or a `response_format` other than text for it and Muse Glimmer, image or audio parts, `echo`, `suffix`, `best_of`, several
  prompts; a prompt longer than the context (`context_length_exceeded`); a sampler that chooses
  nothing. A `model` not served is 404 `model_not_found`.
- **Two cards take small prompt chunks** (`Model::default_chunks`): 32 tokens for the 1.7B (a row-parallel weight is
  read by at most 32 rows of `A`; `TT_ROW_PARALLEL=halves`, the one-card oracle, refuses 64 by name: `1796360476`),
  8 for Inkling (its measured limit, results below), 2,048 positions for Inkling.
- **Inkling 2 Mini with BFP8 experts on one card is refused** (it does not fit beside its traces):
  two cards (`--topology tp:0,1`), or `--experts bfp4` on one.

## Checklist (Tier 1: one user)

- [x] **Inkling's context on two cards measured** (`silicon_tp_inkling::probe_context_capacity_on_two_cards`):
  2,048 positions with 8-token chunks build (4,096 refused; chunks of 16, 32 or 64 outgrow a mesh trace's exchange
  list, as do 16); decode 90.7-113.9 ms, prefill ~16 tokens/s. Results below.
- [ ] Inkling's prefill on two cards: ~16 tokens/s makes a long prompt's first token a minute away. Larger chunks
  need a mesh trace's exchanges split over several lists (roadmap), and room in the program cache.
- [x] Tokenizer, chat template, end ids pinned and fetched (`PINS.toml`, `xtask/src/pin.rs`):
  SmolLM2-1.7B-Instruct, Qwen3.5-4B, Inkling 2 Mini.
- [x] Templates and tokenizers against HuggingFace's ids (SmolLM2's 8 and Inkling's 4 prompt-set
  messages); replies streamed by field; Qwen's thinking switch (`text_against_huggingface`).
- [x] A sampler per call on `TracedGenerator`, checked by name (`check_sampler`).
- [x] The engine loop (positions, end ids, `max_tokens`, the cache's end, a receiver that leaves; one loop with
  Tier 2's scheduler since 2026-12-23)
  and the HTTP API over a canned decoder (`crates/tt-serve/tests/http_api.rs`, no card).
- [x] Silicon, card 0: `silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card` (`SMOKE`):
  passed 2026-12-04 (`1796347636`, below).
- [x] Silicon, cards 0 and 1: `silicon_serve::smollm2_serves_on_two_cards_its_sampled_choices_the_one_card_oracles`
  (sampled choices bit for bit the one-card halves oracle's): passed 2026-12-04 (`1796360647`).
- [x] Silicon, cards 0 and 1: `silicon_serve::inkling_serves_on_two_cards`: passed 2026-12-04 (`1796361202`).
- [x] Sampling profiled and rebuilt (2026-12-04): `gather` linear (`gather_flat`, gate `step303`), the sampler
  without sorts (gate `step212`: 234 draws the f64 oracle's on the card and burn-flex). Results below.
- [x] The `[1, vocab]` row folded on the card (`burn_tt::fold_row`, gate `step304`, `SMOKE`): Inkling's sampled
  step 336.7 -> 136.3 ms on two cards.
- [x] The sampled choice captured after each step trace (`step212`, `silicon_serve`'s captured-against-eager
  checks): Inkling's sampled step 95.7 ms on two cards against 91.1 greedy.
- [x] Qwen4-35B-A3B on two cards: the sampler on `TracedPipeline` (gate `step388`, against burn-flex), its own
  encoder's prompt ids, `silicon_serve::qwen4_serves_on_two_cards`. Results below.
- [x] The Responses and Messages APIs, and a server with written replies (2026-12-25, above).
- [ ] Inkling's context raised to hold an agent's first message (10,000 to 20,000 tokens).
- [ ] Qwen4's `presence_penalty` (its model card recommends 1.5 without thinking): not served.
- [x] Tool calls (2026-12-24), for Qwen3.5, Qwen4, Inkling 2 and Muse Glimmer 1.5: one `Format` a markup
  (`tt_serve::tools`), prompts id for id as `transformers` or Qwen4's own encoder writes them, replies as `transformers`
  reads them where the checkpoint says how (`tests/tool_chat_ids.json`).
- [x] Replies held to their tools (2026-12-25): required and named calls, `strict` schemas and JSON formats in the three APIs.
  One grammar a reply (`tt_serve::grammar`, `llguidance`), from its tools' schemas in the model's own markup. The card chooses as it
  did and the host checks the token (1.1 to 1.3 us): one that is allowed is the one a choice among the allowed alone would have been.
  Only for one that is not are the logits, which its pass left on the card, read back and chosen from under a mask
  (`SlotDecoder::choose_again`); what a round of guesses chose after it is dropped. A draw for a dropped guess is spent, so a
  seed repeats a reply but does not give the one a decoder without guesses would.
  On the cards (greedy choices made again over what the card chose are the same tokens): SmolLM2-1.7B on one, 0.67 ms a choice
  (`1798177884`); Qwen4 on two in two slots, 3.40 ms, and through `/v1/chat/completions` a call from a prompt that asks for one word,
  a named one from a prompt that forbids tools, and JSON by a schema (`1798182197`, `qwen4_makes_the_calls_it_is_asked_for`).
- [ ] The same for Muse Glimmer 1.5, whose logits are halves on two cards: a call that is asked for is refused by name.
- [ ] Qwen3.5-4B served on card 0 (a manual run: no Qwen prompt set to gate against yet).

## Later tiers

- **Tier 2, several users:**
  - [x] The scheduler and its policy (`slots.rs`, host tests over a scripted decoder: `crates/tt-serve/src/slots/tests.rs`).
  - [x] A model behind `SlotDecoder`: Muse Glimmer 1.5's traced decoder (2026-12-23), four users of 262,144 tokens each on two
    cards, driven over HTTP ([results](muse-glimmer.md#phase-2-results-2026-12-23-cards-0-and-1)); its silicon gate is
    `silicon_serve`'s Glimmer test. It passes (`1798039220`, 8,640 positions a slot): greedy replies are
    the same beside a long prompt, a repeated prompt goes on from its last chunk (13.57 s, then 10.82), a seed repeats.
  - [x] A prompt goes on from the one its staging cache read last (`SlotDecoder::resumes`): only the tokens after the last
    whole chunk they share are read. Every model that serves one request at a time does so too (2026-12-23; gates
    `step388_layer_pipeline`'s `.._goes_on_from_the_last_one_bit_for_bit`, `silicon_serve`'s second turns).
    On the cards, at 9,216 positions or fewer: Qwen4's second turn of 1,398 tokens has its first token after 0.84 s, read
    from position 1,024, against 2.48 s from 0 (`1798075476`); SmolLM2-1.7B's of 202 tokens, 0.08 s from 64 against 0.11.
    Served live at 131,072 positions (chunks of 1,024, performance contract, greedy; one run, 2026-12-24), the first text of
    three turns and of the third read again from 0 after another conversation, whose reply was the same:

    | Tokens sent | Turn 1 | Turn 2 | Turn 3 | Turn 3 from 0 |
    |---|--:|--:|--:|--:|
    | 8,039 / 8,068 / 8,087 | 6.57 s | 2.08 s | 1.06 s | 5.68 s |
    | 100,039 / 100,068 / 100,086 | 49.55 s | 1.23 s | 1.23 s | 49.51 s |

    The server's first two prompts were each about a second slower than the same work later; why was not looked into.
  - [x] The same from a slot, so that conversations taking turns do not each start over. An idle slot's dummy token is
    written at the position after what it holds, which neither a global layer's rows nor a ring's window miss. A reply's
    steps write round the sliding layers' rings, and the chat template drops a past turn's reasoning, so the next turn may
    share only the prompt: each slot's rings are kept as its prompt left them as well (`Traced::rings`, 61 MB a slot a
    card). Limits: at most one conversation a slot; one that shares less than its last prompt, by more than about a chunk
    (960 tokens), starts over (`Plan::resumes`).
  - [x] **Several conversations kept, the least recently used dropped first** (owner, 2026-12-24: at least as many as the
    users served). For every generator of one sequence on a card or a layer pipeline (2026-12-24; gates: `prefix_store`'s, `slots`',
    `step388_layer_pipeline`'s `.._taking_turns_go_on_from_their_own` on ttsim; on the cards `silicon_serve`'s of SmolLM2-1.7B
    `1798092056` and Qwen4 `1798092257`).
    - After a prompt is read, its chunks not yet kept are copied out of the cache on the card, a page each, and the running
      state at its last two boundaries (`tt_models::saved`). A prompt is given back what it shares with any of them, and goes
      on there: the same bits as reading it whole. Prompts that begin alike share those pages.
    - `tt_models::prefix_store` says which go: the chunk unused longest that no other follows, so a long conversation
      goes from its end and what several share goes last.
    - [x] **What the cards drop comes back from the host's memory** (2026-12-25). Every prompt's new chunks are also copied
      there as it is read, both cards' at once: the tiles as they lie, by the card's DMA (`Session::slots_to_host`,
      `slots_from_host`; `burn_tt::rows_to_host`), under a second `prefix_store`. A prompt goes on from whichever place reaches
      further, and is on the cards again once read. Room is `--keep-host` GB, by default a quarter of what is available,
      taken as prompts come. Gates: `step470_host_slots` (both formats, views, byte for byte against the BAR),
      `step388_layer_pipeline`'s `.._go_on_from_the_host_s_memory` and `.._comes_back_from_the_host_s_memory`, and on the cards
      `silicon_serve`'s second turns.
      Measured on release silicon, bytes checked: 1.11 GB on card 0 goes to the host at 5.7-5.9 GB/s and comes back at 5.4-5.5
      (the first trip to the host, into fresh memory, 1.6; run 1798180428). Qwen4 over both cards (performance contract, one run,
      1798190465): 1,024 positions back in 0.02 s, and the first token of a 1,398-token prompt 0.76 s later, against 2.32 s read
      from its start. Longer conversations are not timed yet.
    - Room is `--keep` GB a card, by default what is free once the traces are built, less 2 GB; less than one whole context
      keeps none. By the shapes, Qwen4 takes 14 KB a position a card and 31 MB a boundary's state.
    - Qwen4 served live at 131,072 positions with two conversations taking turns (chunks of 1,024, performance contract,
      greedy; one run), the first text of each turn; every reply the one the conversation got alone. There was room for 286,720
      positions, two whole contexts:

      | tokens sent | turn 1 | turn 2 | turn 3 |
      |---|--:|--:|--:|
      | 100,039 / 100,068 / 100,086 | 53.72 s | 2.75 s | 2.72 s |
      | 8,039 / 8,068 / 8,087 | 6.41 s | 1.16 s | 1.15 s |

    - Keeping 97 pages takes about 1 s a card, once, and putting them back the same, one card after the other
      (`copy_state_rows` waits for each head's rows). The first form uploaded every page's zeros and called the server ready
      with them queued: the first prompt took 95 s. The card makes them now, and the start waits for them.
    - Open: the two cards' copies at once; two cards computing as one; Glimmer's four slots, which keep a conversation each; a refusal to start
      where there is less than a whole context a user, once a model here serves several; host memory behind it.
  - [ ] The other models: per-sequence positions and slots ([batched-decode.md](batched-decode.md) P2, P4); trace
    persistence or a longer start (a batch-32 build is 27-44 min).
- **Tier 3:** log probabilities (`TracedGenerator::decode`'s logits),
  JSON modes, `strict` tools and a forced tool call (a logit mask a step).

## Results

### SmolLM2-1.7B-Instruct on card 0 (2026-12-04)

`silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card`, performance contract, a 256-position
cache with 64-token chunks, release build (run `1796347636`), after both cards were reset (see the operating notes:
a killed traced build had wedged card 0's uploads). Passed:
- loaded in 86.0 s, traces built in 57.5 s;
- four prompt-set messages, each a streamed greedy `/v1/chat/completions` request: every reply the
  generator's own (`generate_tokens`) by text, finish reason and token count; 32 tokens in
  0.25-0.26 s a request, prefill included (~7.8 ms a token, against the decode row's 7.54-7.58 ms);
- the generator's greedy tokens against HuggingFace's continuation: 8 of 8, 32 of 32, 32 of 32 and
  24 of 32 (the French Revolution summary parts at token 25);
- a seeded sampled request (`temperature` 0.8, `top_p` 0.95) the same reply twice.


### Qwen4-35B-A3B on two cards as a layer pipeline (2026-12-23)

Performance contract, 9,216 positions, prompt chunks of 64, 256 and 1,024, every step and chunk attending to the
whole cache.
- **The bench** (`qwen4_pipeline_generation_on_cards`, `1797998787`, three prefills a length, medians): prefill of
  24 tokens 274 ms, 200 tokens 564 ms, 1,000 tokens 1,861 ms (817-1,902), 8,192 tokens 3,643 ms; a decode step
  58.16 ms. Loaded in 110.6 s, traces built in 584.8 s; 1.29 / 1.34 GB free on the fullest GDDR channel, 10.35 /
  10.77 on all eight. The two smaller chunk sizes cost 0.36 GB of traces a card and ~230 s of build against 1,024 alone.
- **`silicon_serve::qwen4_serves_on_two_cards`** (`1798000023`, 829 s, `reasoning_effort: "off"`): passed. Every
  streamed greedy reply the generator's own, one from a prompt of over 1,024 tokens; a seeded sampled reply the same
  twice; captured choices the eager ones; top-k of one the greedy tokens; another seed other tokens. 32 tokens in
  2.14-2.20 s a request. Loaded in 124.2 s, traces built in 607.0 s, beside host tests.
- Over the prompt set's own ids (Qwen3.5's template), 46 of 128 free-running greedy tokens are HuggingFace's before
  the replies part. This is not a gate: agreement is held teacher-forced ([qwen4-35b-a3b.md](qwen4-35b-a3b.md)).

### What a longer context costs Qwen4 (2026-12-23)

Four layers on card 0 (one of them attention; the whole model has ten), performance contract, 1,024-token chunks,
every step and chunk attending to the whole cache (`qwen4_traced_generation`, one run a length; the prefill is the
median of two past the first):

| Context | Decode step | 8,192-token prefill | Build | Run |
|---|---|---|---|---|
| 9,216 | 8.78 ms | 763 ms | 161 s | `1798000904` |
| 24,576 | 9.09 ms | 958 ms | 182 s | `1798001088` |
| 32,768 | 13.40 ms | 1,219 ms | 213 s | `1798001294` |
| 131,072 | 34.80 ms | 2,945 ms | 305 s | `1798001532` |

**The step's column is superseded** (same day, [ADR 0009](../adr/0009-sparse-attention-gathers-its-chosen-keys.md)): a step now
reads its chosen keys alone, and four layers take 8.42 ms at 9,216 positions, 8.46 at 24,576 and 8.55 at 131,072 (card 1;
[log](../learnings/performance-log.md)). **So is the prefill's** from 16,384 positions on: a chunk reads its rows' chosen blocks, and the
8,192 tokens take 1,026 ms at 131,072 (`Tt`, no profile).

The cost is the configured context's, not the conversation's: these prompts were 8,192 tokens or fewer. The step's
jump past 24,576 was where `burn_tt::leave_out` stops taking the row (`sfpu::choose::MAX_TILES`, 6 tiles of 1,024
groups of 4 positions) and the sparse attention's choice fell back to a tournament of sorts, as a chunk's did;
that this is the cause is read from the code, not profiled.

### The real server on Qwen4 (2026-12-23)

`tt-serve --model qwen4-35b-a3b --context 24k` on cards 0 and 1, requests by HTTP, performance contract, one request a
row, times seen by the client. Loaded in 108.8 s, traces built in 419.6 s.

| Prompt | First text | Then, a token |
|---|---|---|
| 1,041 tokens | 2.22 s | 65.6 ms |
| 10,041 | 6.73 s | 65.1 ms |
| 20,441 | 10.84 s | 65.1 ms |

Each answered its question about the prompt correctly. Also checked: a thinking reply split into `reasoning_content`
and `content`, the same seed the same reply, `<|im_end|>` in a message left as text, a raw completion, and 400s for
an unknown effort, a `presence_penalty` and a prompt past the context.

**At 131,072 positions it runs, with prompt chunks of 1,024 alone** (`--context 128k --chunks 1024`, since the default
there; same conditions). A step and a chunk read their chosen keys alone; loaded in 122.4 s, traces built in 410.6 s:

| Prompt | First text | Then, a token | First text while a chunk masked the cache |
|---|---|---|---|
| 1,048 tokens | **3.43 s** | 65.3 ms | 5.82 s |
| 20,448 | **12.84 s** | 61.8 ms | 37.30 s |
| 100,048 | **53.49 s** | 63.4 ms | 174.52 s |

Each reply found the word placed in its prompt. A token took 61.0 to 61.3 ms in the last column's run, whose step is the same; one
request a row, so 1 to 4 ms are not told from the host's load. That run built its traces in 1,597.2 s. Before the step read its chosen keys, a token
took 320 ms at every length: each of the ten attention layers sorted and masked the whole cache. The 24,576-position table above was
measured before both changes.

**At 262,144 positions too** (`--context 256k`, 1,024-token chunks; same conditions): loaded in 154.1 s, traces built in 515.5 s.

| Prompt | First text | Then, a token |
|---|---|---|
| 20,448 tokens | 14.46 s | 62.8 ms |
| 240,048 | 151.29 s | 63.1 ms |

Both found the word placed in the prompt. That is one short check a length: how well the model answers from a context this long was not
measured.

At 131,072, two other choices of chunks were refused while the traces were built, the server exiting with the error:
- 64, 256 and 1,024: the chunk of 256 found no room on card 0 (`581919104 bytes free, the largest run 252204544`).
  A chunk under 512 rows composes its attention and holds a score for every row and position, ~2 GB at 256 rows
  (computed, not measured); from 512 rows `attention_online` holds none.
- 64 and 1,024: the chunk of 1,024 found no 39 MB run beside the traces of the step and of 64; ~3 MB were free on
  each channel.

No length past 262,144 was run on the whole model, nor any between 24,576 and 131,072.

**Stopping the server** (`SIGINT`): it ends the replies under way, then waits for the engine's thread to close the cards
(`tt_serve::api::serve`). Until 2026-12-23 it exited without waiting. The first job on card 0 after one such exit, and the
six after it, timed out reading host memory until both cards were reset; that the exit caused it is not proven.

### Inkling 2 Mini's context on two cards (2026-12-04)

`silicon_tp_inkling::probe_context_capacity_on_two_cards`, BFP8 experts over cards 0 and 1, performance
contract, chunks attending to the whole cache (`TT_INKLING_PREFIXES=none`, as served):
- loaded in 290 s, 17.23 GiB of GDDR free on card 0 after the load (runs `1796346037`, `1796347903`);
- **4,096 positions: refused** (`1796347903`, 6,586 s): an eager warm-up of the build (`Shapes::for_cache(4096)`:
  chunks 64-1,024, steps attending 64-4,096) failed at
  `native repack on tt:0: descriptor refused before submission (code 2)`. It panicked then; since, the build returns
  a warm-up's refusal as `GenerateError::Refused`, naming the step or chunk. After a refusal the device's later ops
  fail too, so each length is probed in its own process.
- the first run, with the cache's prefix buckets (13 captures at 512 positions), was stopped after 21 minutes
  building at 512, and that kill wedged card 0's uploads until a reset (operating notes).
- **2,048 positions, chunks of 64 and 256: refused at capture** (`1796354611`, 2,472 s): every eager warm-up
  passed; then a capture's cross-card exchanges outgrew the Ethernet mover's loaded list (`routed matmul (Rows)`:
  `card 0's sender would hold 615 entries and 1845 pieces, past what its descriptors hold (49152 bytes ...)`,
  49,200 bytes against 49,152). The refusal reached
  burn-fusion's thread as a cascade of panics (`scatter_nd ... an earlier device op failed`, 421 of them), not as
  an error the build returns: a burn-tt sharp edge, recorded in the roadmap.
- **2,048 positions, chunks of 32: refused the same way** (`1796357128`, 1,192 s), the same 615 entries and 1,845
  pieces: the overflowing trace's exchanges do not grow with a chunk's rows, so the guess that the 64-token chunk
  was the one (and that 32 would fit) was wrong. Which trace overflows is not yet known: the gates capture a
  64-position step and an 8-token chunk.

- **2,048 positions, chunks of 8: built** (`1796358341`, 962 s): traces built in 589 s; the program cache 241,008 of
  245,760 bytes a unit (nearly full: no room for chunks attending to shorter prefixes); the traces' GDDR 3.42 GiB,
  10.40 GiB free on card 0. A decode step after 32 tokens **90.73 ms** (median of 32; the scoreboard's BFP8 two-card
  row is 90.75), 94.52 ms after 256 tokens, 113.94 ms after 1,024. **Prefill is the cost: ~16 tokens/s**, the first
  token 16.4 s after a 256-token prompt and 65.2 s after 1,024 (an 8-token chunk attending to the whole cache is
  ~510 ms, ~5.6 decode steps). Served as Inkling's default (`Model::default_max_len`, `default_chunks`).
- **2,048 positions, chunks of 16: refused the same way** (`1796359322`, 1,124 s; 615 entries, 1,845 pieces): 8 is the
  largest chunk that builds on two cards.

### Two cards (2026-12-04)

- `silicon_serve::smollm2_serves_on_two_cards_its_sampled_choices_the_one_card_oracles` (`1796360647`, 553 s), a
  256-position cache with 32-token chunks: 128 sampled tokens (four prompts, `temperature` 0.8, top-k 40, top-p 0.95)
  on two cards **bit for bit** the one-card halves oracle's; then served: every streamed greedy reply the
  generator's own, HuggingFace's continuation agreeing as on one card (8/8, 32/32, 32/32, 24/32); 32 tokens in
  0.26 s a request. Loaded in 143.6 s, traces built in 28.5 s.
- `silicon_serve::inkling_serves_on_two_cards` (`1796361202`, 5,171 s), BFP8 experts, 2,048 positions, 8-token
  chunks, `reasoning_effort: "none"` (the prompt set's): every streamed greedy reply the generator's own; against
  HuggingFace's continuation 32/32, 23/32, 32/32, 32/32; 32 tokens in 4.36-4.87 s a request. Loaded in 290.9 s,
  traces built in 597.6 s. Load, build and the greedy requests account for ~910 s of the 5,171: the rest is the two
  seeded sampled requests (64 sampled steps): measured below.
- **A sampled step on Inkling over two cards is 66.5 s** (`1796366420`, the probe: `temperature` 1, `top_p` 0.95,
  four steps 66.47-66.55 s) against a greedy step's 90.90 ms: 64 such steps are the gate's missing ~4,250 s. The
  greedy pick is one op in the trace; a sampled one is `choose` run eagerly after the trace over its logits, whose
  `largest` sorts Inkling's ~200k-token vocabulary in 196 rows of 1,024 a step (SmolLM2's 49k: 48 rows, and its
  two-card sampled gate ran 128 sampled tokens inside 553 s). Not yet profiled; until it is, `tt-serve` says so when
  it starts Inkling, and a client wanting speed sends `temperature: 0`.


### Where Inkling's served time goes (2026-12-04, profiled)

Profiles: the context probe on two cards under `--profile` (`1796391826`, 2,048 positions, 8-token chunks) and
`step212_device_sampling::probe_a_sampled_choice_at_a_wide_vocabulary` on card 0, every tile (`1796394163`, profiled;
unprofiled timings from the run before it).

**1. Sampling: 66.5 s a token on two cards, 27.3 s on one; the host staging gathers.** One sampled choice, eager, on
every tile of card 0: vocabulary 49,152 6.4 s without `top_k` (512 kept) and 98 ms with `top_k` 50; 200,058 27.3 s and
331 ms. Profiled at 200,058: `int_gather` is 95% of it, almost all host: 48 gathers became 1,632 jobs at **68 ms of
host time each** (110.9 s), 2.8 s on the card; the sorts 3.0 s host, 1.0 s card. Cause: `generate::largest` gathers up
to 512 indices a row from rows of up to ~100k candidates, past `pick_columns_native`'s 16 (`PICK_MANY_MAX`), so
burn-tt's `gather_native` takes its general path, which stages the indexed axis's whole row for every 32 outputs: host
work O(outputs x row). And `largest` itself takes ~9 rounds of sort, reshape, pad and gather to reach 512 of 200k.
Fixes, by size: route `gather` like `gather_nd` (flat element ids on the card, then `select_rows`: O(n), any model);
a sampler with no sort or gather (a top-k threshold and a top-p mass threshold by bisection over `[1, vocab]`, then
the draw by a cumulative sum in vocabulary order, or a Gumbel-max draw through the one-op `argmax`), small enough to
capture beside the step.

**2. Prefill: ~16 tokens/s.** An 8-token chunk's trace is **10,903 ops**, ~3x a decode step's 3,738, at 542 ms on the
card (~50 us an op). Of its stamped ops, `broadcast/expand` with `float_mask_fill`/`int_equal_elem` groups (~42 us each)
dominate: the chunk's experts in a masked form, where a decode step routes each token's products
(`matmul_routed`). Chunks stop at 8 tokens on two cards (a mesh trace's exchange list), and chunks attending to
shorter prefixes do not fit beside the traces (241,008 of 245,760 program-cache bytes a unit).

**3. Decode: 90.9 ms against a bandwidth floor of ~6 ms.** A step reads, at BFP8, ~3.1 GB of routed experts
(48 layer visits, the 12 looped layers three times, x 8 experts x 3 matrices of 2,304 x 1,152) and ~0.8 GB of
attention projections, split over two cards, plus the BF16 head (0.93 GB) on each: ~3 GB a card, ~6 ms at ~500 GB/s.
The step is 3,738 ops at ~24 us each: bound by op count and per-op fixed costs, as one card's (4,199 ops, 78.9 ms;
[inkling-speed.md](inkling-speed.md)); two cards cost +12 ms rather than halving it. 36 profiled replays stamped 514
of the 3,738 ops, too few for a breakdown: a few hundred are needed.

**4. Start: ~15 minutes** (load 290 s, traces 600 s). The build's eager warm-ups pay the same host-staged gathers
(`int_gather` 320 s of host time across the profiled build) and ~17 ms of host time a `float_matmul` job.

### Sampling and `gather` rebuilt (2026-12-04)

- **`gather` linear** (`burn_tt::ops::gather_flat`): where the staged gather would build more host addresses than
  the table and the indices hold, each output's flat element id is computed on the card (cached offsets plus
  `index * stride`) and read by `select_rows` from the table as one element a row, the indices checked first by
  their own lookup in a `0..extent` column (the mover's `DOMAIN`; refusals now name their code,
  `tt_isa::dm::error::name`). Gate `step303_flat_gather` (many a row, leading and middle axes, `I32`, the
  out-of-range negative control; watched failing with the offsets dropped); `step237`'s wide case moved to it.
- **The sampler without sorts** (`generate::choose`): temperature as a product, the top-k and nucleus cut-offs by
  20 halvings of the 32 logits below the largest, in a dense `[rows, <=1024]` layout (a `[1, vocab]` row's tiles
  hold one row of 32: 6,252 tiles at 200,058, 224 dense), the draw Gumbel-max (`Draws::gumbel`, host f64, the
  same noise for every backend) through one argmax. `top_k` unset is now the whole vocabulary. Gates:
  `tt_models::generate::tests::a_sampled_choice_is_the_contract_s_on_burn_flex` (watched failing without the
  noise) and `step212_device_sampling::sampled_tokens_are_burn_flex_s` on card 0: **234 draws, every one the f64
  oracle's on the card and on burn-flex**, at vocabularies 100 to 200,058.
- **A sampled choice, eager, card 0, every tile** (`step212::probe_a_sampled_choice_at_a_wide_vocabulary`,
  temperature 0.8, the logits uploaded each call): at 49,152 9.2 ms (temperature alone), 22.5 (top-k 8),
  23.5 (top-p 0.95), 27.4 (both), against 6.4 s and 98 ms before; at 200,058 33.3, 103.2, 100.2 and 107.7 ms,
  against 27.3 s and 331 ms.
- **Served Inkling on two cards** (`1796409355`): a sampled step (temperature 1, top-p 0.95) **336.7 ms**,
  against 66.5 s; a greedy step 90.7 ms. Every SmolLM2 serving gate passes with it, two cards' sampled choices
  still bit for bit the one-card oracle's.

## Next steps

Profiled gaps not yet worked (results above; roadmap):
1. **Inkling's prefill (~16 tokens/s).** An 8-token chunk is 10,903 ops (542 ms on the card), its experts in a
   masked form a chunk where a decode step routes each token's products (`matmul_routed`): route the chunk's
   tokens as decode does. Then lift the chunk size: split a mesh trace's exchanges over several loaded lists
   (chunks of 16 and up overflow one on two cards), and free program cache for chunks attending to shorter
   prefixes (241,008 of 245,760 bytes a unit in use).
2. **Inkling's decode (90.9 ms against a ~6 ms bandwidth floor).** 3,738 ops at ~24 us each: op count and per-op
   fixed costs, as on one card ([inkling-speed.md](inkling-speed.md)); two cards add ~12 ms instead of halving it.
   A full profile needs a few hundred profiled replays (36 stamped 514 of the ops).
3. **Sampling** is ~1-5 ms a token above greedy since its choice is captured after each step trace (results
   below). Left: the first sampled pick after each step trace pays its capture (~0.6 s on Inkling over two
   cards).
4. **Startup (~15 minutes for Inkling):** load 290 s, traces 590 s; the build's eager warm-ups' host work.

### The `[1, vocab]` row folded (2026-12-04)

- **A native fold** (`burn_tt::fold_row`, `Session::fold_row`, `tt_kernels::tensor::fold_row`): a `[1, n]` 32-bit
  row laid out `[ceil(n / cols), cols]`, the tail a fill's bits, one op built from the geometry (a batch an output
  tile: its 32 rows' first face rows read, two copies a row, a `FILL` first where the tile holds the tail), its
  jobs spread over as many units as it has. Gate `step304_fold_row` (bit for bit the host's layout at 33 to
  200,058 positions, a NaN fill, `TtBackend` and `Tt`'s fusion stream, refusals; watched failing with a face row's
  copy misplaced), on ttsim and card 0 (`1796418651`); `SMOKE`.
- **The sampler on the dense layout throughout** (`generate::choose`): the logits folded first, then times
  `1 / temperature` (a scalar product over the 200,058-token row cost ~46 ms of host work, over the dense tiles
  well under one); the draw two row argmaxes (the rows' maxima, then the best row selected), each one native op
  where an argmax along a matrix's rows split into ~14 jobs of ~4 ms of host work; the noise drawn over the host's
  cores (`Draws::gumbel`: 3.1 -> 0.7 ms at 200,058, the same values); the halving carrying only its lower bound.
- **A sampled choice, the logits on the card already** (`step212::probe_a_sampled_choice_*`, temperature 0.8,
  `1796416869`): one card, 49,152: **2.6 / 6.9 / 7.4 / 11.4 ms** (temperature alone / top-k 8 / top-p 0.95 /
  both); 200,058: **7.5 / 13.7 / 14.1 / 20.5 ms** (was 33 / 103 / 100 / 108 with the logits uploaded each call);
  two cards ~1.8x (200,058: 14.3 / 24.8 / 25.4 / 36.0 ms).
- **Served** (`1796418992`, `1796418658`, `1796415911`): the 1.7B's seeded sampled request (temperature 0.8,
  top-p 0.95) 7 tokens in 0.14 s on one card and 0.23 s on two, against 0.08 s greedy; Inkling on two cards a
  sampled step **136.3 ms** (was 336.7 ms, and 66.5 s before the rebuild) against 90.8 ms greedy. Every gate
  holds: `step212` 234 draws the f64 oracle's, two cards' sampled choices bit for bit the one-card oracle's.

### The sampled choice captured after each trace (2026-12-04)

- **Per core, as it is:** each unit has its own program cache and holds only the programs of the ops it runs; a
  program is shared by every trace that runs its words; and a trace needs only its own programs resident at once
  (another trace's are evicted and put back before it replays, ~0.7 ms a 98 KB). So the sampler needed no split of
  its own: its programs are a few small element-wise ones, most already held by the step traces.
- **The capture** (`TracedGenerator`'s sampler traces): `choose_with` takes `1 / temperature`, `k` and `p` as `[1, 1]`
  tensors, so one capture serves every request of one shape of cut-offs (`cut_offs`: none, top-k, top-p, both);
  captured after a trace at its first sampled pick (that pick's run), replayed after with the noise and the
  parameters as inputs, the token its one output. A refused capture leaves that trace's picks eager. The step
  traces are untouched: greedy steps pay nothing.
- **Two cards:** the first captures replayed other tokens than the same ops run eagerly (`1796421571`). The cause
  (found 2026-12-05): a capture's start joined every split result eagerly, so the capture held no join of the
  head's split logits, and each replay read the other card's columns of an earlier step. Fixed in the engine
  (`TpEngine::begin_trace`): another trace's split results stay split into a capture, which records their join
  where an op reads them, so each replay joins this step's columns (gate `step292`, which failed before the fix).
  Served on two cards after the fix: captured bit for bit eager, the 1.7B's sampled request 0.11 s (`1796489483`); Inkling 64 sampled tokens captured as eager, a 32-token sampled request 4.48 s (`1796489819`).
- **Gates:** `step212::a_traced_sampled_generation_is_the_same_choices_eagerly` (the choices captured, none refused,
  draw for draw the eager ones); `silicon_serve`'s captured-against-eager check on one card (halves), two cards and
  Inkling over two (64 sampled tokens); two cards' sampled choices bit for bit the one-card oracle's (128 tokens).
- **Served:** the 1.7B's seeded sampled request 7 tokens in **0.09 s** on one card (0.14 eager) and **0.11 s** on two
  (0.23), against 0.08 s greedy (`1796423459` one card, `1796422099` two); Inkling over two cards a sampled step **95.7 ms**
  against 91.1 greedy (`1796420597`; 136.3 eager), a 32-token sampled request 4.48 s against 4.36 s greedy
  (`1796422460`); the first sampled step after a trace 655 ms (its capture).
