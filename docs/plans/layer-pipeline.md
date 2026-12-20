# A layer pipeline over the two cards (prefill)

Status: **spec, 2026-12-20. Nothing is built, and nothing here was measured as a pipeline.** The owner decides before anything is. Sources: this
session's Inkling study and the Qwen4 session's, both on paper; measured inputs carry a run ID.

Today both cards run every layer together. Only the routed experts are split between them; attention, the router, the norms and the rest run
twice, on the same bits. This spec gives each card half the layers instead, and passes chunks of the prompt from one to the other.

## 1. What it is worth

| 8k prefill, 512-row chunks | Today's design | Pipeline | |
|---|--:|--:|--:|
| Inkling, as main is now | 26.6 s | 15.1-17.3 s | -35 to -43% |
| Inkling, with #113 (operand reuse) and the split scatter too | 23.6 s | ~13.8 s | -42% |
| Qwen4, with its ranked fixes | 25.5 s | ~16.5 s | -35% |

- **All are modelled.** Inkling's base is six layers timed on the cards and projected to the model (the chunk ladder, 2026-12-19); Qwen4's comes from
  a model calibrated at 128 rows.
- **It does not reach M2 (3 s) alone.** Inkling's traffic floor, with every planned byte cut, is ~3.9 s for its 40 sliding visits today and ~2.9 s
  with the pipeline; the 8 full layers and all other time come on top.
- **Why it wins.** In an Inkling sliding layer at 512 rows, 16.3 of 23.3 modelled ms run on both cards. In Qwen4, 66% of a DeltaNet layer and 87% of a
  full one do. A pipeline also halves the fixed cost of ops, which no split inside a layer can: ~4.3 ms of those 23.3 for Inkling, 5.7 of 20.1 for a
  Qwen4 DeltaNet layer at 256 rows.
- **The alternative,** splitting attention, the DeltaNet and the dense products inside each layer, is worth ~7.8 s for Qwen4 against ~11.7 for the pipeline
  (256 rows), with ~8 more exchanges a layer. For Inkling, attention by head saves ~3.3 ms of a 29.3 ms layer.

## 2. Decision needed: where the experts live

Nothing may be held twice, so prefill and decode must agree on which card holds which expert.

| | **By layer** | **By id** (today's) |
|---|---|---|
| A card holds | every expert of its own layers | half the experts of every layer |
| Dense weights and caches | its own layers' only; frees ~2.1 GB a card for Qwen4 | both cards, as today |
| Prefill | cards independent, one hop between stages | each card also runs its expert half for the other's layer, two exchanges a layer pair, in lockstep |
| Inkling 8k, pipeline alone | 15.1 s | 17.3 s |
| Decode | one card at a time for each token | untouched; caches copied across once after the prefill |
| Batched decode | two half-batches, one on each card: nothing lost | untouched |

**What "by layer" costs a single request's decode.** One card sits idle at any moment, so the best possible step is longer. Floors at 487 GB/s, with each
card reading only the experts it needs:

| ms a step | By id | By id, if the dense weights were split as well | By layer | Measured today |
|---|--:|--:|--:|--:|
| Qwen4 | 6.5 | 3.8 | 7.6 | 62.7 short context, 85.5 at 8k |
| Inkling (1k context) | 8.7 | 6.0 | 12.0 | 55.7 |

**By layer caps a single request at one card's bandwidth.** The owner's target is decode at 90-95% of GDDR bandwidth at batch 1. By layer, each card can meet that only
while the other waits, so the pair never passes half of its combined bandwidth, however good the kernels become. At 95% the best steps are 8.0 ms for Qwen4 and 12.7 for
Inkling, against 6.9 and 9.2 by id.

Both models are 6 to 10 times over any of these floors, so "by layer" is expected to be neutral **today**: 40-48 exchanges fewer a step, against routed ops
that do all the picks. The cost appears only as decode nears its target of 90-95% of bandwidth.

**Recommendation**
- **Qwen4: by layer.** It is simpler, faster and frees memory; its floor rises 17%. Kill it if decode gets slower on the card.
- **Inkling: by id,** unless the owner accepts a floor 38% higher (8.7 -> 12.0 ms). It costs ~2 s of the 8k gain, and is harder to build (section 4).

## 3. The design, for both models

**A model is a list of stages.** A stage is a run of layers on one card. One scheduler, which knows nothing of the model, takes the stages and their cards and
fills time slots, one stage a card a slot.

| | Stages of a chunk | Hops a chunk |
|---|---|--:|
| Qwen4 | A: layers 0-19, B: 20-39 | 1 |
| Inkling | A: 0-5, A: 6-11, B: 12-17, A: 6-11, B: 12-17, A: 6-11, B: 12-17, B: 18-23 | 5 |

Inkling runs layers 6-17 three times. Each stage has five sliding layers and one full one (5, 11, 17, 23), so the cards are balanced. So are Qwen4's: five full
and 15 DeltaNet layers each.

**The schedule.** Chunk `c` starts Inkling's eight stages in slots `4c + (0, 1, 2, 3, 5, 6, 7, 8)`:

| Slot (chunk 2 entering) | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|
| Card A | c2: 0-5 | c2: 6-11, pass 1 | c1: 6-11, pass 3 | c2: 6-11, pass 2 | c3: 0-5 |
| Card B | c0: 18-23 | c1: 12-17, pass 2 | c2: 12-17, pass 1 | c1: 12-17, pass 3 | c1: 18-23 |

- **Order.** A visit needs the previous chunk's keys, values and convolution states of **that visit** only. Chunk `c + 1` runs each stage exactly four slots after
  chunk `c`, so they are always there. Each pass of the loop has its own.
- **Length.** 16 chunks take 69 slots, where 64 is perfect. Qwen4 takes 17 stages of half a model for 16 chunks.

**Engines.** `burn-tt` already has what this needs: `mesh_pair` serves two joined cards as two Burn devices on one thread, for data-parallel training. Each stage is
captured on its own device as an ordinary trace, so `TpEngine`, whose one op stream runs on both cards, is not touched, and no other model changes.

- **New in `tt-models`:** stages on the decoder trait, the scheduler in `generate.rs`, loading each layer to its card. Under "by id", also the pair traces of section 4.
- **New in `burn-tt`:** a hop. `exchange_many` already takes a different list of tensors each way and skips an empty one in code; no gate runs it one way.
- **Memory.** A card's chunk traces cover half the visits, so about half today's bytes. L1 sees one stage at a time.
- **The program cache is tight and is a risk.** A six-layer, 512-row Inkling capture, which is one stage, holds 231 of a unit's 246 KB, beside the decode steps' traces (run
  `1797720631`).
  - **Refusals.** The first attempt is refused and retaken from an empty cache, which then fits. That happens at one layer too (223 KB), so fewer layers a stage do not avoid it. A
    chunk capture took 66-92 s there with its refused attempt; the log does not split the two.
  - **Inkling needs four stage traces a card.** They have the same shapes, so they should share most programs, but only if each gets the same L1 addresses and blocks.
    If not, each replay restores its programs from GDDR. Phase 2 must show none restored. Qwen4 needs one trace a card, so this cannot arise between stages.

**Hops.**

| | Tensors a chunk | Bytes a chunk, 512 rows, F32 | Time a chunk |
|---|--:|--:|--:|
| Qwen4 | 4 streams of 2,048 | 16 MiB | 0.8-1.9 ms |
| Inkling | 11 of 2,304 (A to B: 3, 2, 2; B to A: 2, 2) | 52 MB | 2.4-5.8 ms |

- **Rates:** 9-11 GB/s measured for megabyte tensors through GDDR (107 us for 1.18 MB, profile `1797668322`), 22 GB/s for 64-256 KiB. BF16 would halve the bytes.
- **Under 1% of a chunk either way,** so a hop can simply run between slots with both cards waiting. Nothing faster needs building.
- **The exchange-list limit no longer applies.** The Qwen4 study counts it (two-card chunks to ~256 rows) as a reason for the pipeline. Lists that do not fit have been
  streamed since 2026-12-18 (`Mesh::replay`, gated on silicon); the cost of that at a whole model's 512 rows is still unmeasured.

## 4. What "by id" adds

Both cards run a pair trace: card A's layer and card B's layer together, with each card's expert half for both. The layers must be of the same kind, which both models'
stages allow.

- **Four pair traces** cover Inkling's steady state, one for each slot of the four.
- **Filling and draining are unsolved.** Then only one card has a chunk, yet the other must still run its expert half. Either more traces (up to eight, each holding GDDR), or a dummy
  chunk, whose writes would spoil the convolution states decode starts from.
- **Its page packing is worse:** picks are spread over two half-tables of pages a visit, as today.

## 5. Short prompts

Inkling, 512-row chunks, modelled:

| Prompt | Today's design | By layer | By id |
|--:|--:|--:|--:|
| 512 | 1.67 s | 1.76 s | 2.00 s |
| 1,024 | 3.33 | 2.41 | 2.75 |
| 2,048 | 6.66 | 4.17 | 4.75 |
| 8,192 | 26.6 | 15.1 | 17.3 |

A single chunk is 6-20% slower; two or more win. Cutting a 512-token prompt into 128-row chunks does not help: the smaller chunks cost more than the overlap saves.

## 6. The test that could kill it

`T1` is a few layers on one card holding all their experts; `T2` the same layers on two cards as today. The 8k time changes by `T1/T2` times 0.54 for Inkling (69 slots for 128), 0.53 for Qwen4.

| `T1/T2` | Inkling | Decision |
|--:|--:|---|
| up to 1.3 | -30% or better | build |
| 1.3-1.5 | -19 to -30% | weigh against the splits inside a layer |
| over 1.5 | under -19% | kill |

- **Predicted:** 1.05 for Inkling by layer (1.20 if the expert work simply doubles), 1.2-1.3 for Qwen4.
- **It runs on Qwen4,** four layers at 256 rows (`TT_GEN_LAYERS=4`, #123); that session has it queued. The same run answers decode: "by layer" needs `T1 <= T2` a step.
- **Inkling needs no run for this decision.** Later, the same tool can time six of its layers on one card: ~6.8 GB of BFP8 experts.

## 7. Phases

1. **The kill test** (Qwen4 session).
2. **Hop and scheduler.** On ttsim: a one-way `exchange_many`, eager and in a trace, and one with each card's buffers swapped as the control. On the host: the scheduler on both models' stage lists, every
   visit after the previous chunk's, no card used twice in a slot; a schedule with one slot moved must fail. On the dummy: one card's stage traces captured together, then replayed
   in turn with no program restored.
3. **Qwen4, by layer,** four layers and then the model. Tokens and logits held to the base model (ADR 0008), since the experts are then summed in one card's order, not two halves'. Kill if
   the 8k prefill gains under 20%, or a decode step is over 1% slower.
4. **Inkling,** once its hold is lifted, in the form the owner picks in section 2.

Not covered: more than two cards, and batched decode's own schedule.
