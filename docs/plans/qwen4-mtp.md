# Qwen4: guessed tokens (multi-token prediction)

Status (2026-12-24): the whole model passes its gates over two cards, and a greedy token takes **38.1 ms** against 53.0, a
sampled one 40.1 against 63.2 ([log](../learnings/performance-log.md#qwen4-35b-a3b-two-tokens-guessed-a-round-on-by-default-2026-12-24-cards-0-and-1)).
At a 128k context a greedy token takes **48.6 ms** against 55.1. The server starts 1.5 to 5 minutes slower with it.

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

**A sampled token is chosen on the host** wherever the model guesses (`generate::choose_on_host`, from the logits read
back), a round's, a step's and a prompt's last token alike. Chosen on the card a pick is a pass of its own over 248,320
logits, ~10 ms, and a round makes up to three. So a `seed` gives another reply than it does without guessing.

**What the model says does not depend on the guesses**, but a pass of three rows rounds otherwise than a pass of
one, as a prompt's chunk does. Under the performance contract a choice between two near-equal tokens can
therefore differ from a step's (ADR 0008).

Between such choices the logits can part too, by 0.01 for a few tokens and then by 0.3 to 3 at once. The rounds are not
the cause: **plain steps part from plain steps in the same way** when the prompt's last 1 to 20 tokens are read by steps
instead of a chunk. The jumps fall on the same tokens and are the same size (after one prompt, 0.50 at token 10 by rounds
and by steps alike; after another, 0.57 at token 2 and 0.82 at token 6), and some settle back to 0.02. So the model has
choices of its own, inside a pass, that rounding of 0.01 can tip; which ones was not looked into. (Whole model, two prompts,
31 and 40 tokens fed the same to all: `1798154609`, `1798159123`; the same steps twice are the same bits.)

## Checklist

- [x] Hit rates on the host.
- [x] Small passes made cheap enough (residency groups; the injection weights a row at a time).
- [x] The layer reproduces the reference (`qwen4_host::the_mtp_layer_guesses_as_the_reference_does`, F32).
- [x] Refused tokens leave no trace, on the host (`a_pass_of_guesses_leaves_what_its_kept_tokens_do`).
- [x] Guesses kept up by chunks and rounds are those from the whole sequence
      (`a_guesser_kept_up_by_passes_guesses_as_from_the_whole_sequence`).
- [x] Refused tokens leave no trace on the card (`step305_qwen4::what_a_round_refuses_leaves_no_trace`, four layers on
      card 1, `1798104007`): kept tokens' logits are the same bits whatever was refused, and at most 3.9e-3
      from a step's, on logits up to 6.0. The op under it, on the simulator:
      `step428_delta_wy_raw::a_chunk_read_from_a_captured_state_leaves_it_as_it_was`.
- [x] Rounds choose as steps on two cards, four layers (`1798104105`, before the gate below replaced the comparison):
      48 of 48 tokens. Four layers' guesses are never right, so every round kept one token.
- [x] A round's choices do not depend on what it guessed, forty layers on two cards
      (`silicon_pipeline_qwen4::the_whole_models_rounds_choose_as_when_given`, `1798113205`, `1798118968`, `1798131249`, `1798159741`): the same rounds
      with other tokens in the refused places choose the same tokens, exactly, greedy and sampled, after prompts of 19 to
      2,600 tokens. 316 of 320 are a step's choice too; the other four part where the two logits are 0.016 to 0.86 apart.
- [x] Rounds held to the base model as steps are (`silicon_tp_qwen4::the_whole_models_rounds_agree_with_transformers`,
      `1798129833`): top-1 95.31% with every row kept, 94.53% with one to three; top-5 100%.
- [x] Time a token, greedy and sampled, over the prompt set (`qwen4_pipeline_generation_on_cards`,
      `TT_GEN_GUESS=1`, `1798130655`): 38.1 and 40.1 ms.
- [x] Faster than steps at a 128k context, and it fits: 48.6 ms a greedy token against 55.1, with 7.9 and 5.6 GB free on
      the cards (`1798153271`; [log](../learnings/performance-log.md#at-a-128k-context)).
- [x] The same over caches laid by block, as from 16,384 positions, four layers
      (`silicon_pipeline_qwen4::four_layers_rounds_over_blocks_choose_as_when_given`, `1798152536`).
- [x] And the whole model (`the_whole_models_rounds_over_blocks_choose_as_when_given`, `1798153752`), after prompts of 2,600
      and 2,219 tokens: exact, and 124 of 128 a step's choice too, the other four 0.004 to 0.14 apart.
- [x] `tt-serve --guess on|off` (on by default for Qwen4).
- [x] `silicon_serve::qwen4_serves_on_two_cards` with it on (`1798132986`).
