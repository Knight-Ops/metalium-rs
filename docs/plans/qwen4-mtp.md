# Qwen4: guessed tokens (multi-token prediction)

Status (2026-12-24): built, on the host correct; **the card's gates and timings are open** (checklist below).

Qwen4-35B-A3B's checkpoint has a layer that guesses the token after the next one (`mtp.*`, about 1% of the
model). A **round** makes two guesses, runs the last chosen token and both guesses through the model in one
pass, and keeps the tokens up to the first wrong guess. Every token is still the model's own choice; the
guesses only decide how many come out of a pass.

## Is it worth it

How often the guesses are right, over eight real chats of 256 tokens on the host (F32, `transformers`' model,
2026-12-23; a guess counts only if every guess before it was right):

| | Tokens a round with 2 guesses |
|---|---|
| Greedy | 2.26 |
| Sampled (temperature 1, top-k 20, top-p 0.95) | 2.12 |

The first guess is right 53% (a story) to 96% (JSON, arithmetic) of the time. The control, the layer fed another
position's streams, is right far less often on every chat. A third guess costs more than it adds.

A round pays for itself where `round + guesses < tokens a round x one step` (53.1 ms a step, two cards,
performance contract).

## How it works

| Part | Where |
|---|---|
| The layer: two norms and two projections of the model's streams at a token and the next token's embedding, summed, then one attention layer of the model's own kind with its own mixer, and the model's head | `tt_models::qwen4::mtp::Mtp`; held to `reference/qwen4_mtp_reference.py` |
| The second guess: the layer again, on its own streams and first guess | `Qwen4::guesses_after` |
| Its keys: a row a position. Prompt chunks write them (the keys alone, no attention and no experts); every pass of guesses writes its rows' again with the tokens really chosen | `Qwen4::fixed`, `layers_pass(keys_only)` |
| Taking back a refused token | below |
| Rounds over two cards | `TracedPipeline::decode_token_with`; `StagedDecoder::{guesses, chunk_before, round_from, guess}` for another model |

**Taking a token back.** Keys, values and group keys need nothing: what a refused token wrote lies past the
sequence's end and is written again. A DeltaNet's state and the convolutions' inputs cannot be rewound, so a
round leaves them as they were and returns its tokens' *updates*; the next pass first applies the kept ones
(`Qwen4::settle_held`), the refused masked as a chunk's padding is. On the card a trace may write a state in
place, so the rule that makes the updates has a form that never does (`burn_tt::delta_wy_raw_from`).

**Three traces a round:** the guesses (second card), then the round's two stages. The choices come back to the
host between rounds, so sampling works as it does for a step: a draw a token, in order, from the row's logits.
The caller still asks for one token at a time; a round's other tokens answer its next calls.

**What the model says does not depend on the guesses**, but a pass of three rows rounds otherwise than a pass of
one, as a prompt's chunk does. Under the performance contract a choice between two near-equal tokens can
therefore differ from a step's (ADR 0008).

## Checklist

- [x] Hit rates on the host.
- [x] Small passes made cheap enough (residency groups; the injection weights a row at a time).
- [x] The layer reproduces the reference (`qwen4_host::the_mtp_layer_guesses_as_the_reference_does`, F32).
- [x] Refused tokens leave no trace, on the host (`a_pass_of_guesses_leaves_what_its_kept_tokens_do`).
- [x] Guesses kept up by chunks and rounds are those from the whole sequence
      (`a_guesser_kept_up_by_passes_guesses_as_from_the_whole_sequence`).
- [ ] Refused tokens leave no trace on the card (`step305_qwen4::what_a_round_refuses_leaves_no_trace`).
- [ ] Rounds choose as steps on two cards (`silicon_pipeline_qwen4::four_layers_rounds_choose_as_their_steps`, then
      all forty layers).
- [ ] Time a token, greedy and sampled, over the prompt set (`qwen4_pipeline_generation_on_cards`,
      `TT_GEN_GUESS=1`); memory at a 128k context.
- [ ] `tt-serve`.
