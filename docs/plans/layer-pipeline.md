# A layer pipeline over the two cards

Status: **built for Qwen4, off by default; the whole model's 8k prefill 27.56 -> 16.21 s (-41%), decode +0.2%** (2026-12-20). Today's path, every layer on both cards with the routed experts dealt
by id (`Topology::TensorParallel`), stays the default and is unchanged.

Each card holds half the layers, whole. A prompt's chunks overlap: while card 1 runs a chunk's later layers, card 0 runs the next chunk's earlier ones. A decode
step is the two stages in turn.

## The design

- **Stages** (`tt_models::pipeline::StagedDecoder`). A stage is a run of layers with the cache of those layers alone. Qwen4: layers 0-19 with the embedding and the
  n-gram rows on card 0, 20-39 with the last read and the head on card 1 (`Qwen4::stage_for_inference`). No weight is held twice.
- **Choosing it.** At load: a model loaded as stages runs in a `TracedPipeline`, a model loaded whole in a `TracedGenerator`. In `tt-serve` it is Qwen4's
  topology ([serving.md](serving.md)).
- **Sampling**: `prefill_token_with` / `decode_token_with` choose on the last stage's card from the logits its trace left, as `TracedGenerator` does.
- **The schedule** (`Schedule`) knows nothing of the model: a list of stages and their cards gives time slots, one stage a card a slot. 16 chunks take Qwen4 17 slots. It allows
  looped models; Inkling's eight stages take 69 slots for 16 chunks. `Schedule::check` refuses a visit before its input or before the previous chunk's visit of
  the same stage, and one whose input was overwritten.
- **A slot** (`burn_tt::mesh_pair::run_slot`) is one job on the pair's serving thread; each card writes its inputs, replays its own trace and waits on its own host
  thread (`Mesh::each_card`). It ends when both cards have finished.
- **The hop** (`mesh_pair::send_into`) is an eager one-way exchange between slots, both cards idle, into the next stage's captured input buffer: four streams of 2,048 in
  F32, 8 MiB for 256 rows. It is in no trace.
- **The host's rows of a chunk** (Qwen4's n-gram rows, 7.5 ms a 256-row chunk) are made on a second thread while the slot before it runs; made between slots, both cards waited for them.
- **What a slot loses** is the stages' difference plus the hop. `TracedPipeline::slot_times` gives both, and the replays' overlap.
- **Experts** are whole on their layer's card with one zero block past the last (`Zeros::Last`), which the route table's unused pages name, so that a grouped product skips them
  (`operand-reuse.md` R1).

## Evidence

| Claim | Gate |
|---|---|
| The hop is a copy, either way; swapped buffers are caught | `step388` (ttsim) |
| Overlapped stages are the stages in turn bit for bit; a hop left out or two chunks' slots exchanged are caught | `step388` (ttsim) |
| Every one-slot move of Qwen4's schedule is refused | `tt_models::pipeline` |
| Two stages cut at any layer compute the whole toy model bit for bit; stale streams are caught | `qwen4::model` (burn-flex) |
| One zero block past the experts changes no bit; a skipped expert is caught | `step352` (ttsim) |
| The real first four layers build as two stages within the program cache and go through the schedule's slots | `step388`, ignored (dummy cards) |
| The four layers' logits are one card's bit for bit | `silicon_pipeline_qwen4` (cards, `1797748403`) |
| The whole model is within the tensor-parallel gate's floors | `silicon_tp_qwen4::the_whole_model_as_two_stages_agrees_with_transformers` (cards, `1797763148`) |

## Measured: the whole model

8,192 tokens in 256-row chunks, cache 8,448, performance contract, host-timed, one lock, one build (`bdb269d8`: main `5bade089` with this branch, #116, #134 and #136), two prefills and 93
decode steps an arm. Two pairs, the second in the other order: today `1797754379`, `1797764599`; pipeline `1797755719`, `1797763694`.

| | Today, two cards | Pipeline | |
|---|--:|--:|--:|
| 8k prefill | 27.56, 27.69 s | **16.21, 16.25 s** | -41.2%, -41.3% |
| Decode step | 84.13, 84.16 ms | 84.31, 84.35 ms | +0.22%, +0.22% |
| Load, build (first pair) | 114 s, 1,094 s | 111 s, 626 s | |

The first pair ran under one lock. The second's two arms ran under two, about 10 minutes apart, both cards reset before each: a fault in the card script stopped it between them.

- **The two cards are even:** a full slot is card 0's 484 ms beside card 1's 473. Over the prefill the stages' difference costs 0.34 s, the hops 43 ms, the host between slots 12 ms.
- **Room:** 1.37 and 1.41 GB of GDDR free on the fullest channels, chunk traces of 1.60 and 1.55 GB, 63,837 and 58,788 program restores a chunk, one capture refused and repeated a card.
- **Four layers times ten is not forty.** 33 of the 125 ms four layers take a chunk come once (the n-gram rows, masks, embedding, head, and a replay's start): a layer is 23.1 ms. Scaling all of it
  predicted 20.8 s.
- The greedy tokens are today's up to the 25th and then differ: the two sum the experts' halves in another order.
- **Hidden behind the card today, not at 3 s:** after a replay's `CALL` the host still records every program the stream copies back, ~165 ms a chunk a card (an estimate from four layers' 27.8 ms,
  `1797753313`). The card runs meanwhile, so it costs nothing at 484 ms a slot; it would at M2's.

**512-row chunks, measured once, not a default** (cache 8,704, the shortest they can have for this prompt; `1797766069`): 8k prefill 14.09 s, -13% against 256 rows; a full slot is 818 ms beside
795; decode 84.54 ms; the same 32 tokens as at 256 rows. 0.98 and 1.05 GB of GDDR stay free on the fullest channels, the chunk traces take 3.34 and 3.24 GB, with 156,299 and 150,858 program restores a chunk.

Part of that comes back off through the cache's length. On four layers, 256-row chunks over 8,704 positions instead of 8,448 take 2,778 ms against 2,499 (+11%): card 1, which has the attention layer,
goes from 74 to 82 ms a chunk and from 5,806 to 10,627 program restores, card 0 stays at 50. 512 rows over 8,704 take 2,336 ms (`1797767377`, `1797767522`, `1797767667`, one run each). The cause is open.

**Agreement** (`1797763148`; 128 teacher-forced positions, 32-row chunks, cache 64, against HuggingFace's tokens and burn-flex's emulated model):

| | Pipeline | Today, two cards (`1797734515`) | Floor |
|---|--:|--:|--:|
| Top-1 | 94.53% | 95.31% | 94.09% |
| Top-5 | 100% | | |
| Mean PCC | 0.992206 | 0.992758 | 0.987340 |
| Least PCC | 0.929236 | | |

- **Top-1 is less than one position above its floor:** one position is 0.78 points, and the pipeline gets one fewer right than today's path.
- **It says nothing of overlapped chunks:** each prompt is one 32-row chunk. The overlap check below covers those.

**The two checks over a real text** (`silicon_pipeline_qwen4`, 8,448 tokens of this repository's prose), both passed on `c89e9b25`:

- **The overlap:** all forty layers, 2,048 and 8,192 tokens in 256-row chunks, overlapped against one chunk at a time: the last logits and those of 32 forced steps after, bit for bit. Two chunks'
  second stages exchanged must change them. **0 of 8,194,560 logits differ at either length**; the exchange changes all 248,320 after the prompt and 7,946,237 of 7,946,240 of the steps'
  (`1797773680`).
- **The quality:** 2,048 positions after 2,048 tokens, teacher-forced, on the pipeline and on today's path. They are decode steps, so they judge the prefill only by the state it leaves. With `d` the
  pipeline's mean negative log-likelihood of the text's next token less today's, and SE from 32 blocks of 64 positions: `d + 2 SE <= 0.01` nats passes, `d - 2 SE > 0.01` fails, anything else is
  open and asks for more positions. Top-1 may be at most 32 positions behind. **Passed** (`1797774744`): 1.94794 nats against 1.94881, `d` = -0.00087, SE 0.00381 (0.00390 were every position its own);
  top-1 at 1,168 positions against 1,164, lost at 18 and won at 22.

## Measured: Qwen4's first four layers

8,192 tokens in 256-row chunks, cache 8,448, performance contract, host-timed, one run an arm (two prefills, 93 decode steps). Main with #114, #116 and #134 (`1797750088`, `1797750306`,
`1797750474`). The 32 greedy tokens are the same in all three.

| | Today, two cards | One card | Pipeline |
|---|--:|--:|--:|
| 8k prefill | 4,165 ms | 4,429 ms | **2,529 ms** (-39%) |
| Decode step | 11.66 ms | 11.11 ms | **13.00 ms** (+11%) |

- **The replays overlap fully.** A full slot is card 0's 50.3 ms inside card 1's 75.1; the hop after it takes 1.2 ms. Here card 1 has the one attention layer, so card 0 waits 25 ms a slot;
  twenty layers a card are 15 DeltaNet and 5 attention layers each.
- **Today's arm still makes its host rows between chunks** (~0.24 s of its prefill); without that the gain would be nearer 35%.
- **The pipeline costs a decode step 1.9 ms over one card**, whatever the number of layers. The work is the same (756 ops in two traces, 752 in one). The hop is 0.40 ms, a second replay's start and
  sync ~0.22, the two slots' time outside write, replay and read at most ~0.45. ~0.8 ms is unexplained.
- **Room,** counted on dummy cards with twenty layers a card (before #116): at 256 rows 1.36 and 1.42 GB of GDDR are free on the fullest channel, at 512 rows 1.01 and 1.09. The program cache is the tight
  one: 1.7 to 3.1 KB free on the fullest unit, and ~60,000 program restores a 256-row chunk, ~155,000 a 512-row one.

## Several conversations at once

One conversation leaves each card idle while the other runs its half. With `TracedPipeline::with_slots` two are in the pipeline
at once, one in each half, and further ones take turns (2026-12-25; `--slots` in `tt-serve`).

- **Lanes.** Each stage has a cache a slot, with traces of its own over it: a step, a round, a guess, a settling, and the chunks'. The
  weights and the programs are shared. Each step is captured for every slot in turn, so that they share its programs' places, and all before any slot's chunks.
- **A call** (`step_slots`) ends the pass that is between the stages, on the second card, and begins the next slot's, on the first:
  its guesses are made first, on the second card. So a slot's tokens come every second call at the soonest, and a scheduler is told
  "none yet" in between (`SlotDecoder::step`).
- **A prompt** is read in its slot's own cache (`prefill_slot`), a few chunks between the others' steps, and the slot's next prompt goes
  on from the last chunk boundary the two share: each user's own last conversation is kept by its slot, whatever room there is for others.
  Prompts were first read into a cache beside the slots' and copied in. That cache is a whole context more a card, and two users of
  131,072 positions did not fit (2026-12-25: the second card had 1.5 MB a channel left, no run over 46 KB, when a chunk's capture asked for 10 MB).
- **Two slots of 65,536 positions run** (2026-12-25, [log](../learnings/performance-log.md)); **two of 131,072 still do not fit** without that cache (2026-12-25, `tt-serve --context 131072 --slots 2`, ended after
  789 s): the second card ran out in the capture of a slot's chunk, 1.1 to 1.5 MB a channel left. The server says so and names fewer slots
  or a shorter context. What is held twice, besides each slot's own K/V: every trace's scratch. A capture reuses its own
  ([long-context.md](long-context.md) 1.G), but keeps it from the other traces, of which one runs on a card at a time. Next: scratch shared
  between a card's traces, their outputs and whatever else outlives a capture kept out of it.
- **A request that leaves** between the stages is dropped at the next call, or when its slot reads another prompt.
- Not done: several conversations' rows in one pass, which would help from the third user on.

Gates: `step388_layer_pipeline::a_pipeline_s_slots_decode_as_each_alone` (ttsim; a slot left with another's prompt fails it),
`silicon_pipeline_qwen4::{four_layers,the_whole_model}_in_two_slots_..`, `silicon_serve::qwen4_serves_two_users_on_two_cards`.
Measured: [log](../learnings/performance-log.md#qwen4-35b-a3b-two-conversations-at-once-on-the-pipeline-2026-12-25-cards-0-and-1).

## Why, and what would kill it

- Four layers timed on one card holding all their experts took 1.04 times as long as on both cards as today (`1797730011`, `1797730364`; one-run prefixes, good to ~7%). With each card
  on its own chunk, that projects an 8k prefill about 45% shorter. It does not reach M2 (3 s) alone.
- **It caps one request's decode at one card's bandwidth:** one card waits at any moment. At 95% of bandwidth the best Qwen4 step is 8.0 ms, against 6.9 with the experts by id. Today's step is
  6 to 10 times over either.
- A prompt of one chunk gains nothing.
- **Kill it if,** on the whole model: the 8k prefill gains under 20%; or a decode step is over 1% slower; or agreement with the reference model is under its recorded floors.

## Steps

- [x] The hop, the slot and the schedule, with their controls
- [x] Qwen4's stages and their traced generator
- [x] Four layers on the cards: logits, then each slot's overlap, difference and hop, then time against today (each two-card process starts from both cards reset in one call, with the link's four ends read)
- [x] The whole model against the kill lines
  - [x] The 8k prefill gains 20% or more: 41.2%
  - [x] A decode step at most 1% slower: +0.22% in both pairs, one in each order
  - [x] Agreement within the tensor-parallel gate's floors: top-1 94.53% (floor 94.09%), mean PCC 0.992206 (floor 0.987340)
  - [x] All forty layers with chunks overlapped against the same chunks one at a time, bit for bit, at 2,048 and 8,192 tokens
  - [x] The likelihood of a real text's next token, 2,048 positions, at most 0.01 nats above today's path's: -0.00087, SE 0.00381
- [ ] Inkling (its experts by id or by layer is undecided: by layer raises its decode floor 38%, 8.7 to 12.0 ms)
