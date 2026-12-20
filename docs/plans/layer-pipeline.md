# A layer pipeline over the two cards

Status: **built for Qwen4, off by default; not yet run on the cards** (2026-12-20). Today's path, every layer on both cards with the routed experts dealt
by id (`Topology::TensorParallel`), stays the default and is unchanged.

Each card holds half the layers, whole. A prompt's chunks overlap: while card 1 runs a chunk's later layers, card 0 runs the next chunk's earlier ones. A decode
step is the two stages in turn.

## The design

- **Stages** (`tt_models::pipeline::StagedDecoder`). A stage is a run of layers with the cache of those layers alone. Qwen4: layers 0-19 with the embedding and the
  n-gram rows on card 0, 20-39 with the last read and the head on card 1 (`Qwen4::stage_for_inference`). No weight is held twice.
- **Choosing it.** At load: a model loaded as stages runs in a `TracedPipeline`, a model loaded whole in a `TracedGenerator`. Nothing selects it by default.
- **The schedule** (`Schedule`) knows nothing of the model: a list of stages and their cards gives time slots, one stage a card a slot. 16 chunks take Qwen4 17 slots. It allows
  looped models; Inkling's eight stages take 69 slots for 16 chunks. `Schedule::check` refuses a visit before its input or before the previous chunk's visit of
  the same stage, and one whose input was overwritten.
- **A slot** (`burn_tt::mesh_pair::run_slot`) is one job on the pair's serving thread; each card writes its inputs, replays its own trace and waits on its own host
  thread (`Mesh::each_card`). It ends when both cards have finished.
- **The hop** (`mesh_pair::send_into`) is an eager one-way exchange between slots, both cards idle, into the next stage's captured input buffer: four streams of 2,048 in
  F32, 8 MiB for 256 rows. It is in no trace.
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
| The four layers' logits are one card's bit for bit | `silicon_pipeline_qwen4` (**not run**) |

**Not shown yet:** that two real replays overlap. On dummy cards, which replay nothing, a slot of both cards costs the host 0.1-0.2 ms more than one card's, and an 8 MiB hop 0.2 ms.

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
- [ ] Four layers on the cards: logits, then each slot's overlap, difference and hop, then time against today (each two-card process starts from both cards reset in one call, with the link's four ends read)
- [ ] The whole model against the kill lines
- [ ] Inkling (its experts by id or by layer is undecided: by layer raises its decode floor 38%, 8.7 to 12.0 ms)
