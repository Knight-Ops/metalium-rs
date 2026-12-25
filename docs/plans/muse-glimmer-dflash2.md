# Muse Glimmer 1.5: DFlash-2 speculative decoding

Status: **the host side is done (2026-12-23): the draft, its reference, and the tool that measures its acceptance.
The card side is open**, and waits for the acceptance over long transcripts. Roadmap W3, H12. The target:
[muse-glimmer.md](muse-glimmer.md). The other draft in the repository: [inkling-dspark.md](inkling-dspark.md).

## What it is

`meta-models/Muse-Glimmer-1.5-30B-assistant` (Apache 2.0), pinned at `f8417c127ef82fd30337acd210ea2a89c9f9f65c`
(2026-12-18): one file, 5,544,328,424 bytes, 81 BF16 tensors, 2,772,159,744 parameters. It proposes a block of up to 15
tokens in **one** pass, from hidden states of the target; the target checks them in one pass of up to 16 rows.

| Part | What it does |
|---|---|
| Target features | The residual stream **leaving** layers 1, 13, 25, 37 and 49 (counted from 0; the input of the next layer), not normed, one row a committed token. `fc` (5 x 6,656 -> 6,656) and an RMSNorm make them one row of context. |
| Context keys and values | Each of the 5 layers projects that row with its own `k_proj` and `v_proj`, the ones its block uses; keys are head-normed and rotated at the token's position (theta 500,000). Only committed tokens enter. A query sees positions less than 2,048 before it. |
| Block | The anchor (the last token chosen) and 15 mask tokens (201,818) at the next 16 positions, as the target's table gives them, **without** the norm the target applies to its embeddings. Pre-norm layers of the target's width: 32 query and 8 key/value heads of 128, a SiLU MLP of 19,968. Attention is **bidirectional** in the block. |
| Convolution | Around the attention and around the MLP, a two-tap causal filter over the block's rows: a fixed coefficient a channel plus one a group of 16 channels, projected from the sublayer's normed input. One filter on the sublayer's input, one on its output. |
| Selector | The target's head on rows 1..15 gives 16 candidates a row. Token `b` after token `a` scores `logit(b) + sum_r before[a]_r (project(h))_r after[b]_r`, rank 256. The draft is the greedy walk from the anchor; under sampling each step is drawn from the softmax of its 16 scores. |
| Shared | The target's token table and head. The file holds neither. |

**Sources.** The authors' `z-lab/dflash`, `dflash/model.py` at `07ebd93db9f472af339b644bb70221ad8428328a`, which Meta
carries as its own port's reference (`pytorch/executorch` at `02175539d5904e87c6958f599fbc4730eb5cf273`,
`examples/models/muse-glimmer/tests/dflash_reference.py`). Read against vLLM (`5e2296e447b9d076b231f87bc788b67ca693d271`),
SGLang (`d784795da8563605edc35fe720a6e970e5622593`) and llama.cpp (`d5a02350c7ed3bfba5195bab6359b3e9c118ba0f`).

**It is 1.5's draft.** Its repository names Muse-Glimmer-1.5-30B as the base model, and 1.0 has drafts of its own
(`meta-models/Muse-Glimmer-30B-assistant`, an earlier architecture; `incoai/Muse-Glimmer-30B-DFlash2`, the same shapes and
another digest).

**Two details that would lower acceptance without failing**, and how they were settled:

- *Which stream.* "Layer 1" could be the stream entering or leaving it. All five implementations above take
  `hidden_states[layer + 1]`, the one leaving, for this architecture; earlier Muse drafts differ. The choice rests on
  them: the control (`--taps 0,12,24,36,48`, the streams entering) is worse on every pooled figure but one, and only a
  little (block 16: 4.31 tokens a pass to the ends against 4.48, 4.69 a whole round against 5.08; block 8: 4.00 both,
  4.17 against 4.33), which 112 tokens cannot tell from chance. Repeat it on long transcripts.
- *Which logits.* The target scales its logits by 0.196 and caps them at 20. 1.0's DFlash-2 states the same two
  constants in its configuration, 1.5's states neither, so every implementation gives 1.5's selector the head's raw
  product. That is what the configuration says and what is built. The control agrees: scaled and capped, block 16
  falls from 4.48 to 3.29 tokens a pass over the prompt set.

## The host side

- [x] **Pinned** in `PINS.toml` and `xtask/src/pin.rs` (`on_request`):
      `cargo xtask fetch-weights --model muse-glimmer-1.5-assistant`.
- [x] **`tt_models::glimmer::dflash`**: `DFlash` (strict load), `DFlashDrafter`, `GlimmerVerifier`; `Glimmer::hidden_with_taps`
      and `streamed_with_taps`. Written to be traced: fixed shapes for a block length, the context in a ring of the window,
      the walk reduced on the device to the best successor of each candidate, so the host follows 15 indices.
- [x] **Reference**: `crates/tt-models/reference/glimmer_dflash_reference.py`, the authors' code in plain torch over
      `transformers`' target. The authors' own `DFlash2DraftModel`, run once on the same features (2026-12-23), gave
      the same drafts for all ten blocks tried (16 and 8 rows after five prompts, one of 2,200 tokens), its final
      hidden states within 5.7e-6 of the transcription's.
- [x] **Toy gates** (`cargo test -p tt-models --lib -- glimmer::dflash acceptance`), each with a control: a tap is the stream
      leaving its layer, not entering it; the filter is its definition and causal; the block attends both ways; context in
      pieces is context at once; the ring is an endless cache's window (a window one longer is not); the walk is the
      selector's definition; speculation writes the greedy tokens, and its replay has the same rounds; a right draft is
      taken whole and a wrong one rolled back; the rejection rule writes the target's distribution.
- [x] **Pretrained gate** (`crates/tt-models/tests/glimmer_dflash_host.rs`, `--features weights`): the draft loads
      with every tensor; after two chat prompts and after 2,200 tokens (the features of the four transcripts end to
      end, past the window) its drafts for blocks of 16 and 8 are the reference's, and so are all 240 candidates of
      each block of 16, with their logits and scores within 1.4e-4 (the guard is 1e-3); its rounds over the prompt set
      are the reference's, every one.
- [x] **The measurement**: `glimmer-acceptance`, below.

## Acceptance

`cargo run --release -p tt-models --bin glimmer-acceptance -- --transcripts FILE.json --keep DIR`. The file is
`[{"name", "prompt": [ids], "continuation": [ids], "sampled": false}]`. One F32 pass of the target over each whole
transcript gives the draft's features and the target's choices; the draft then runs at each round's start, and the next
round starts after the accepted tokens and the target's own next one. For a greedy transcript that is exactly what a run
does. **Tokens a round** is accepted drafts plus one, over the rounds whose whole block lies inside the transcript: a block
cut off by its end could only count what is there.

**So far only the prompt set** (`tt_models::prompt_sets::muse_glimmer_1_5`: four chat prompts at `reasoning_effort="low"`,
greedy continuations of 20, 32, 32 and 32 tokens; F32, burn-flex, 2026-12-23). The target's own greedy choice equals the
continuation at all 116 tokens.

| block (drafts + 1) | tokens a round, whole blocks only | rounds | tokens a pass to the transcripts' ends (112 tokens) | sampled at the served defaults, estimate |
|--:|--:|--:|--:|--:|
| 4 | 3.34 | 32 | 3.20 (35 passes) | 3.19 |
| 8 | 4.33 | 24 | 4.00 (28) | 4.47 |
| 12 | 4.28 | 18 | 4.48 (25) | 4.52 |
| 16 | **5.08** | 12 | **4.48** (25) | 5.67 |

| tokens a pass to the end, block | 4 | 8 | 12 | 16 |
|---|--:|--:|--:|--:|
| What is the capital of France? | 3.17 | 3.80 | 3.80 | 3.17 |
| Write a Python function that returns the n-th Fibonacci number. | 3.10 | 3.44 | 4.43 | 4.43 |
| What is 17 multiplied by 24? Show your steps. | 3.44 | 5.17 | 6.20 | 7.75 |
| Explain what a hash table is to a beginner. | 3.10 | 3.88 | 3.88 | 3.88 |

Accepted drafts in the 12 whole rounds of block 16: 0, 1, 1, 2, 2, 2, 4, 4, 4, 4, 10, 15.

**This is too little to decide on.** Twelve rounds with a standard error of 1.2 tokens; one round of 15 makes 1.0 of
the 5.08. The two columns of rates are over different rounds, so blocks are compared by the one to the ends, which the
ends lower. The texts are the first tokens of short answers, which restate the question and open with a fixed header,
and none is long, reasoned at length, or code past its first lines. The estimate under sampling follows a greedy text
(`acceptance::expected` says what it assumes), and a sampled text may be harder to foresee; transcripts sampled by the
cards give the exact figure (`"sampled": true`).

For scale, not for 1.5: the makers of 1.0's DFlash-2 publish 5.70 with that model's default sampling and block 16, the
mean of five benchmarks from 4.42 (MT-Bench) to 6.57 (GSM8K) (`inco.ai/blog/dflash2`, table 5).

**A repetitive text is ill-conditioned.** Over "The quick brown fox jumps over the lazy dog. " 200 times the F32 host
target and `transformers` agree to 1.5e-5 (relative, a row) at layers 1 and 13, at every position and past the window,
but only to 0.4% at 25, 2% at 37 and 10% at 49 in the worst rows (median 2e-4), with every greedy choice equal. It is
the text: `transformers` alone, its embeddings changed by one unit in the last place, moves by 3% at layer 49 in the
worst row, and by 1.2e-6 at 13. The prompt set's four transcripts agree to 7e-5 at every tap. Do not judge a card's
features by such a text; the pretrained gate does not use one.

## What the card side needs

**What a round reads** (BFP8, 1,088 bytes a tile; both cards, half each):

| | values | GB | GB a card |
|---|--:|--:|--:|
| the draft's 5 layers | 2,445.1M | 2.598 | 1.299 |
| `fc`, for the tokens just committed | 221.5M | 0.235 | 0.118 |
| the head again, for the draft's rows | 1,344.8M | 1.429 | 0.714 |
| the selector's projection | 1.7M | 0.002 | 0.001 |
| **the draft** | 4,013.2M | **4.264** | **2.132** |
| the target's pass ([muse-glimmer.md](muse-glimmer.md)) | | 28.17 | 14.08 |

At 487 GB/s a card the draft's floor is 4.4 ms beside the target's 28.9 ms: a round reads 1.15 times a plain step. By bytes
alone, `n` tokens a round make decoding **0.87 n** times as fast, and break even at 1.15. That assumes a verify pass
of 16 rows costs what a step of one row a user does. It reads the same weights, but the rest of a step is not reads:
the measured step is 63.3 ms (four slots, one row each) against that 28.9 ms floor. **The cost of a
16-row step decides the gain as much as the acceptance does** ([measured](#on-the-cards-2026-12-24)). So does the draft's: its small ops (two filters, two norms
and an attention a layer) are the kind that make up nearly half of a target step.

**Memory.** 1.52 GB a card: the layers, `fc` and the projection in BFP8 split over the cards, the two codebooks (rows
looked up, 0.21 GB) in BF16 split too. At 262,144 positions and four slots 0.47 GB a card is left, so it does not fit; a
slot's keys and values take 1.81 GB a card there, so three slots and the draft do.

**The draft's context.** A layer and slot keep keys and values of 8 heads of 128: 21 MB a card a slot for the five layers in
BF16. On the host the ring is the window's 2,048 rows, because only committed rows are written. A traced commit writes a fixed
16 rows, the accepted ones and then rows that mean nothing, which would overwrite the oldest rows still visible, so
**the card's ring needs 2,047 + 16 rows, 2,080 in whole tiles**, and the mask by held position that the target's ring already has.

**The taps.** Both cards hold the whole residual stream in F32, so a tap is a copy of 16 rows after five layers. Prompt
chunks need them too, but only of the last 2,047 tokens before the first round.

**Verify.** A step of up to 16 rows a slot at each slot's own position that returns the greedy choice, or for sampling the 64
likeliest, of **every** row (today's step returns one row a slot).

**Rollback is free.** Nothing is undone: a slot's length is set to the committed count, and the next pass writes over
the rejected rows. In the global layers' caches the rows past the length are never seen. In a sliding layer's ring
(3,072 rows with chunks of 960, 2,047 of them needed) the at most 15 rejected rows have overwritten positions 3,072 earlier, out
of every window. The draft's block never enters its context.

**Sampling.** The checkpoint's defaults are temperature 1.0, top-p 0.95, top-k 64, so greedy acceptance is not what a
default request gets. The accept test needs `p` and `q` of each drafted token, and the refused place a draw from
`max(p - q, 0)`: `tt_models::acceptance` states the rule and `tests::the_rejection_rule_writes_the_target` checks it.

**Where the loop runs.** A round has two decisions made of a few integers: the walk (15 indices) and the accepted length.
With both on the host a round costs two round trips, and the draft and the verify are two traces. With the walk on the card
the drafts can feed the verify pass without leaving it, and one trace covers a round with one read at its end. Neither has
been timed.

## On the cards (2026-12-24)

**One trace is a round** (`Key::Round { rows, len }`, `tt_models::glimmer::sharded::draft`): it drafts a block from each slot's
last token, checks it as a pass of `rows` tokens a slot, and commits the target's features to the draft's rings. Both cards hold
half of the draft (tensor parallel, as the target). The walk is on the card; the accept test and the draws are on the host, from the
checked rows' logits.

**Acceptance on the cards' own replies** (`glimmer-acceptance` over 256-token transcripts written by the served model, F32 host draft
and target, greedy; tokens a round, the free one included):

| transcript | block 8 | block 16 | | transcript | block 8 |
|---|--:|--:|---|---|--:|
| tides (prose) | 2.39 | 2.59 | | count | 6.38 |
| story (prose) | 2.31 | 2.36 | | trains (word problem) | 5.58 |
| lru (code) | 2.74 | 3.10 | | extract (JSON) | 5.12 |
| bug (code repair) | 6.38 | | | translate | 3.36 |

Eight prompts, half of them easy to predict: read the prose rows for ordinary chat. Drawn as served (temperature 1, top-p 0.95,
top-k 64), four of them at block 8: tides 2.55, story 2.19, lru 2.80, bug 4.42. The rest of block 16 was not run on the host.

**The whole model on two cards** (greedy, four slots of 4,800 positions, performance contract; a plain step is 54.14 ms,
`1798073538`). A round of 8 takes **83.6 ms** (`1798098992`, again `1798101776`), of 16 126.3 (`1798099839`):

| transcript | tokens a round of 8 | against steps | tokens a round of 16 | against steps |
|---|--:|--:|--:|--:|
| tides (prose) | 2.32 | 1.50x | 2.46 | 1.05x |
| story (prose) | 2.30 | 1.49x | 2.36 | 1.01x |
| lru (code) | 2.60 | 1.68x | 3.00 | 1.29x |
| translate | 3.36 | 2.18x | 3.87 | 1.66x |
| trains (word problem) | 5.63 | 3.65x | 6.87 | 2.95x |
| bug (code repair) | 5.93 | 3.84x | 8.23 | 3.53x |
| count | 6.38 | 4.13x | 8.19 | 3.51x |
| extract (JSON) | 6.38 | 4.13x | 9.07 | 3.89x |
| all, tokens over rounds | 3.62 | **2.35x** | 4.18 | 1.79x |

A block of 8 wins on every one. Replies drawn as served, and long contexts, are not timed on two cards yet.

**The replies are not token for token those of plain steps.** The same build wrote all eight both ways (`1798100999`,
`1798101776`): six are the same for their 256 tokens; tides parts at its token 54 and story at 29, where the step's two likeliest
tokens lie 0.079 and 0.007 apart in logits. Up to there 1,613 tokens can be compared, 14 of them with a runner-up within 0.079,
and 1,611 agree. A pass of eight rows and one of one row round differently (other splits of the products), which ADR 0008 allows;
a pass of eight is as near the base model: over the prompt set's 116 positions top-1 and top-5 100%, PCC 0.999822 mean and 0.998894
least, a token a step 100%, 100%, 0.999819, 0.998817 (`step398_glimmer::four_sequences_on_two_cards_agree_with_transformers`,
`1798110088`).

**Cost** (card 0, one card's half, 4 layers, four slots, 8,192 positions, performance contract):

| | first (`1798081532`) | now (`1798090147`) |
|---|--:|--:|
| a round of 8 | 33.83 ms | **25.13 ms** |
| of 8, every slot sampled | 38.03 | 29.80 |
| a round of 16 | 81.53 | **35.08** |
| of 16, every slot sampled | 87.94 | 42.16 |
| a chunk of 960 that also feeds the draft | 45.67 | 46.38 |

Beside them a plain step is 6.49 ms, a check of 8 rows alone 8.54, of 16 43.96 with a composed argmax since replaced (`1798082603`),
and a chunk without the draft 34.11. What changed: the draft's attention is `burn_tt::attention_bounded` (its scores' scale moved into
the query norm's gains); the likeliest tokens come with their values (`burn_tt::top_k_pairs`), not gathered from a restacked table;
a ring's rows are written a batch an op; the native argmax takes any number of rows; the tables are uploaded as a round reads them, so
both captures keep their L1 plan (refused before: `xtask plan --filter glimmer_half_layers` with `TT_GEN_ROUNDS` shows it with no card).

Where a round of 8 goes at 4 layers (profile `1798090705`, 24.1 ms): masks and indices 1.3 ms, the draft's five layers 10.8, its head,
pick and walk 3.2, the check 5.1, the commit to the rings 1.8, the head and argmax 2.0.

- [x] Acceptance over transcripts from the cards, greedy; sampled for four of eight.
- [x] The cost of a pass of 8 and 16 rows a slot against a step's one.
- [x] The draft on the card: placement, its ring, the filters, the selector.
- [x] The round: check, commit, and `tt-serve`'s slots keeping different counts (`--draft <n>`, off by default).
- [x] The whole model on two cards: tokens a round, ms a round, and the replies against the ones written a token a step
  (`silicon_glimmer_transcripts::glimmer_drafts_its_transcripts`). Blocks of 8.
- [x] At 262,144 positions, three slots, rounds of 8 (`1798157350`, performance contract, one run): builds with 2.07 GB a card
  free (0.234 GB on the fullest channel) once traces share their scratch and a chunk's weights stream; a prompt of 262,633
  tokens is read in 186.1 s, copied to a slot in 1.95 s, and the three facts asked for are recalled. Before: refused for
  GDDR with four slots (`1798106066`) and three (`1798110901`), then built with 0.116 GB and refused the copy (`1798125163`).
- [ ] **A round over full caches is dear**: 157.1 ms with three slots, against 73.7 ms for a plain step with four (83.6 against
  54.1 at 8,192 positions). The reply, which quotes the prompt, took 3.84 tokens a round (119 in 31): 40.9 ms a token.
  Break-even is 2.13 tokens a round and prose gets 2.3, so by these numbers prose gains about 8% there. A plain step with
  three slots, and prose itself, were not timed at this length. Where the 73 ms over the short round goes, by a profile of
  half the model (four layers, one of them global, three slots, card 0, performance contract, run `1798163807`):
  - **The attention**, 5.32 ms a global layer, ~69 ms over 13. 1,096 MB in 518,456 reads of one tile, 469 MB of it
    different: a slot's 128 query rows and their keys are five tile rows, each a chain of its own over the same keys, so
    the five units that want a piece of the keys read it twice between them (they share in fours) and its bias five times.
    One chain a slot would read each key once.
  - **The bias of a global layer**, ~8.2 ms once a round: a row a key and 32 columns a slot of positions, repeated,
    compared and cast. The repeat alone was 1,060,352 reads of 64 B. A plain step makes the same with a column a slot.
    Now one table of row numbers (a column a sequence, and a tile's columns a sequence for a model that drafts: 0.1 GB a
    card at this length) less the positions, clamped and scaled: the round 37.15 -> 31.50 ms and a plain step
    10.13 -> 8.13 ms, on the same half model (`1798168788`, `1798168820` against `1798163064`, `1798163436`). A first try
    that made a sequence's columns apart and joined them made the round slower (39.09 ms, `1798166815`). By the profile
    `1798168901` the bias still takes ~2.5 ms. A row that is the left operand is expanded first (0.3 ms of those), so
    the table is on the left since; that was not timed.
