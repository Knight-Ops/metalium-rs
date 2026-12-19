# Streaming prefill: intermediates in L1, sync on real dependencies

**Status: closed (2026-12-19): measured, sync killed; the remaining piece folded into [compute-bound-prefill.md](../plans/compute-bound-prefill.md).** This was factor 5 of that plan. Probe 2 (§1.8) put sparse sync at 1.3-1.6% of a chunk on Qwen4 and 1.5-1.6% on Inkling 2 Mini, because the per-unit skew is dependent work, not waiting ([failed-approaches.md](../learnings/failed-approaches.md)). L1-resident intermediates remain as a normal Q-item there, sized by probe 1 (the host edge census). Data movement, which the same probe found to be the larger lever, is under its Q12. No design was written. §1's measurements are the record; the durable facts are in [streaming-dataflow-architecture.md](../learnings/streaming-dataflow-architecture.md).

## 1. Measured: what a chunk spends on sync, idle units and intermediates

Every number is from a profile or dummy plan that already exists, and no new run was made for it. Where none
answers a question, the smallest probe that would is named.

### 1.1 What "a barrier after every op" means today

The premise needs one correction first. Today's capture does not end every op in a full barrier:

- **Pruning.** It drops barriers no unit needs, and the ops between two kept barriers run as one "run"
  (`barriers.rs`; on by default since 2026-10-26).
- **Split barriers.** A kept barrier is split: B arrives at once, and waits only before its first entry that is not
  its own control (`dm::SPLIT_BARRIERS`, on since 2026-12-09).
- **Joined ops.** These run several parts with no barrier between them (`graph.rs`).
- **Credits inside an op.** Within an op, batches are linked by credits, not barriers.

What remains is a **kept barrier at the end of each run**. Every kept barrier still runs as a full barrier: all the
run's units arrive, and all wait for the last. A sparse-wait form, where a unit waits only for the units it depends
on, does not exist.

The "9,839 ops and 9,839 barriers" of Inkling's 128-row plan are 9,839 such runs. `TT_PROBE_BARRIERS` classes each
kept barrier by what the next run actually needs (`barriers.rs`). The q11 dummy plans (2026-12-18/19, main
`0e057299`, `target/session-2026-12-18/q11-*/barriers/`) show:

| Chunk trace (a card) | Ops | Unneeded (pruned) | Kept: sparse | Kept: full | Sparse share of kept |
|---|--:|--:|--:|--:|--:|
| Qwen4 40 layers, two cards, 128 rows (planned) | 15,160 | 7,865 | 6,218 | 1,076 | 85% |
| Inkling one card BFP4, 512 rows (planned) | 19,834 | 8,647 | 10,510 | 676 | 94% |

The classes, as `barriers.rs` defines them:
- **Sparse:** each unit of the next run depends on only some units of the runs since the last kept barrier.
- **Full:** some unit depends on all of them.

**85-94% of the kept barriers wait for more than the data requires.** The plan's JSON counts runs, so its 11,187
"barriers" for Inkling at 512 rows are the 10,510 + 676 kept, plus one.

The barrier's mechanics are cheap: 2.66 us polled on two units, against 1.81 us for a credited handoff (`1793200301`,
dataflow-compiler.md). 9,839 of them are ~26 ms a chunk. The cost of a kept barrier is not that. It is the units
held idle until the slowest unit of the run arrives, and a next run that cannot start early on the units that are
already done.

### 1.2 Unit time: work, narrow ops, waiting at the barrier

These figures come from the profile's per-unit table (`skew.tsv`: each op's work on each unit; the op's span is its
busiest unit's). Unit-time is the sum of op spans times 120 units:
- **Work:** what the units did.
- **Absent:** units the op did not use.
- **Skew:** units the op used, waiting for its slowest one.

| Profile | Chunk on the card | Work | Absent | Skew | Not in any stamped op |
|---|--:|--:|--:|--:|--:|
| Qwen4, 4 layers, 512 rows, one card, D1 tree `5858a801` (`1797628779`, 834 of 836 ops covered) | 182.2 ms | 68.1% | 12.8% | 19.1% | 4.6 ms |
| Qwen4, same shape, main `6f5d147e` (`1797630001`) | 190.6 ms | 141 of 177 ms busiest-unit work: 79% | | mean unit wait 37.8 ms | 12.0 ms |
| Inkling, 128 rows, two cards BFP8, main `e566690e` (`1797609245`, chip 0) | 1,253.6 ms | 47.1% | 34.5% | 18.4% | 181.6 ms (3,188 unstamped ops) |

Notes on the Inkling profile:
- **It predates the router as one op** (#72, -22.5%) and D1 (#76, -7.1%). Of its 6,818 ops on <= 8 units (310 ms
  of span), 5,248 were the old router's `tt_sum_products` (226.5 ms), all gone with #72. So its 34.5% absent is
  mostly history.
- **The current plan of the same shape** (`0e057299`, Inkling session's `bcast-a-ink128` plan) has 1,596 runs on
  <= 8 units and 1,243 on 9-63 units, against 5,316 on all 120. The plan estimates them at 9.1 and 12.9 of 369 ms.
- **The plan underestimates small runs.** The profile measured ops under 20 us at 13 us each (7,116 ops, 93.6 ms),
  and the current plan has 7,252 runs estimated under 10 us.
- **No covering profile exists after #72.** Item 2 of the probes below is that profile.

**What the sync change can recover at most.** The skew term is 18-19% of unit time on both models. It is the upper
bound on what waiting only for real dependencies recovers within a run's units. It is reachable only to the extent
that a unit freed early has a next run whose inputs are ready, and the dependency graph decides that. The absent
term (Qwen4 12.8%) is recoverable only by running independent ops side by side on the idle units.

**Upper bound: 1.2-1.5x a chunk.** Each 1/work figure assumes perfect overlap:

| Model | Skew alone | Skew + absent |
|---|--:|--:|
| Qwen4 | 1.24x | 1.47x |
| Inkling, current shape | ~1.23x | not measurable until the covering profile exists |

### 1.3 Intermediates in GDDR

| Chunk | GDDR read | GDDR written | Weights needed (factor 1) |
|---|--:|--:|--:|
| Qwen4 4 layers, 512 rows (`1797628779`) | 25.8 GB | 6.15 GB | ~4 GB |
| Inkling 128 rows, current plan (a card) | 143.9 GB | 15.4 GB | 27.6 GB |

- **What a write is.** Nearly every write in a chunk is an intermediate. The exceptions are the KV / state appends
  and the chunk's output, which are small beside the rest.
- **What it costs.** An intermediate kept in L1 saves its write and every read of it: at least 2x the written bytes.
  At ~450 GB/s (factor 2's rate):

  | Model | Bytes saved (at least) | Time | Share of the chunk |
  |---|--:|--:|--:|
  | Qwen4 | 12.3 GB | ~27 ms | ~15% |
  | Inkling, a card | 30.8 GB | ~68 ms | the plan's 369 ms estimate is low; at the measured ~820 ms a chunk (#72's 6,552 ms for 1,016 tokens / 8), ~8% |

  These are upper bounds, since not every edge can stay (1.4).
- **Inkling's large byte term is not intermediates.** It is the grouped experts' `A` re-read: ~56 GB of the 128-row
  chunk's 131 GB read, ~19x a page (Inkling session, profile `1797609245`). That is Q6's lever, not this one. Per
  visit, the Inkling session's plan reading gives:

  | Op | Writes a visit | Kind |
  |---|--:|---|
  | Router -> dispatch | ~2 MB | a latency and barrier cost (route_pages ~0.7 ms a visit, all barrier), not bytes |
  | Expert first product (`matmul_grouped + float_select`) | 28 MB | |
  | Gate/up -> down (`matmul_grouped + tt_chain`) | 28 MB | |
  | Down | 14 MB | |
  | Attention partials -> flash combine | 9.4 MB | read back by element-wise ops |

### 1.4 Could the edges stay in L1? Size says yes; placement is not measured

- **Size.** A unit has the data arena `0x20000..0x100000` (896 KiB) for operands, staging and circular buffers. A
  capture adds `0x100000..0x136000` (216 KiB: capture-only arena plus the idle program slots). The program cache
  (`0x144000..0x180000`, 245,760 B) is separate, so resident intermediates do not take program room. At 128-512 rows
  a row-split intermediate is small a unit:
  - a 512 x 2,048 BF16 activation is 2 MiB, 17 KiB a unit over 120;
  - Inkling's largest per-visit expert intermediate, 28 MB, is ~233 KiB a unit;
  - planned residency's region is at most 96 KiB today (`RESIDENCY_REGION`), capped by the neediest op;
  - the current Inkling plan's largest `l1_bytes_busiest` is 532,480 B.
- **Placement.** What decides an edge is placement, not size. Does the consumer read on each unit the tiles the
  producer wrote on that unit? Is the tensor read first or read and written (`ReadFirst` / `ReadAndWritten`, which
  keep prefill's K-blocked `down` in GDDR)? Does it outlive the op period? Planned residency's analysis already
  answers this per tensor (`residency.rs`'s GDDR reasons). Its counts are not reported for a prefill chunk.
- **The one prefill trial lost.** A residency-planned Inkling prefill chunk was killed at +1.8%
  (failed-approaches, slice 7): at 8-row chunks, rows fanned out to 8 holders cost more than the GDDR traffic saved.
  Its retry condition is the large chunks this queue is building.

### 1.5 Probes that would close the gaps

In cost order; the first needs no card.

1. **Edge census from the dummy plan (host only).** Run planned residency's analysis on a 128-row chunk of each
   model and report, a chunk:
   - edges by GDDR reason (resident, `ReadFirst`, `ReadAndWritten`, `NoPath`, `Room`, ...) with their bytes;
   - for each non-resident edge, whether producer and consumer split it the same way across units (local), or how
     many units each consumer unit reads from.

   This bounds 1.3's saving by what placement allows.
2. **One covering profile with the barrier dump, a model, 128 rows, one card run each.** `TT_PROFILE` and
   `TT_PROBE_BARRIERS` on the same build, then `perfloop.py whatif <barriers.tsv> <skew.tsv>`. It replays the run
   with each unit's measured work and three sync rules: today's barriers, sparse barriers as waits, every kept
   barrier as waits. The same run carries a dummy plan of the same build, so its report gives each op, by index, its
   units used, FLOPs and FLOP rate beside its GB/s (§1.7's open question: compute-bound on its units, or read-bound). Its "sparse as waits" saving is the sync change's ceiling on today's graph, without building
   it. The tool exists. No profile and dump of the same 128-row build do.
3. **`TT_PROBE_FREE_OPS` / `TT_PROBE_STREAM=skip` ablations.** Only if 2 leaves the overlap term in doubt.

### 1.6 The ceiling this sets

On today's graph, factor 5 as specified (sparse waits plus L1 intermediates) is bounded by about **1.2-1.5x** a chunk
from these measurements:
- **Sync:** at most the skew term, 18-19%.
- **Bytes:** at most ~15% (Qwen4) and ~8% (Inkling) of a chunk in intermediate traffic.
- **Overlap:** for Qwen4, up to the 12.8% absent term.

This is well under the 3-5x the factor table pencils in. The rest of a 3-5x would have to come from what this
design changes besides sync and intermediate bytes:
- **Fewer runs.** ~13 us each measured for the small ones; Q12's entries and op count.
- **Overlap that lifts factor 2's achieved bandwidth.** A unit streams the next op's weights while another op
  finishes: factor 2's 3-3.9x "moving slowly". Profiles cannot bound that, and probe 2 bounds only its sync share.

So the 3-5x is not supported by today's measurements. If probe 2 shows sparse waits recovering most of the skew term,
the design should be sized for ~1.3x, with the rest credited to factors 1, 2 and Q12.

### 1.7 Factor 2 decomposed: is "moving slowly" between ops or inside them?

Factor 2 (3-3.9x "moving slowly") is the largest unexplained multiple on both models. Whether streaming is its
lever decides what this spec is.

**Method.** Every op of the chunk trace (`ops.tsv`) is bucketed by its span, and its achieved rate is (GDDR bytes
read + written) / span. Peak is 487 GB/s. "Large at >= 400 GB/s" counts the large runs' time spent above 400 GB/s.

| Profile | Bucket | Ops | Span | Share | Bytes | Achieved | Barrier / control / data / kernels |
|---|---|--:|--:|--:|--:|--:|---|
| Qwen4 4 layers, 512 rows (`1797628779`, D1 tree) | (a) < 20 us | 117 | 1.3 ms | 0.7% | 0.06 GB | 46 GB/s | 26 / 9 / 39 / 6% |
| | (b) 20-500 us | 646 | 74.5 ms | 42.0% | 12.6 GB | 169 GB/s | 10 / 11 / 66 / 8% |
| | (c) >= 500 us | 71 | 101.8 ms | 57.3% | 19.3 GB | 190 GB/s; time-weighted p10 / p50 / p90 0 / 130 / 428 | 3 / 14 / 79 / 1% |
| Inkling 128 rows (`1797609245`, chip 0, before #72 and D1) | (a) < 20 us | 7,116 | 93.6 ms | 8.7% | 2.7 GB | 29 GB/s | 93 / 1 / 3 / 0% |
| | (b) 20-500 us | 11,709 | 636.9 ms | 59.4% | 43.3 GB | 68 GB/s | 27 / 6 / 47 / 15% |
| | (c) >= 500 us | 291 | 341.5 ms | 31.9% | 100.1 GB | 293 GB/s; p10 / p50 / p90 7 / 400 / 439 | 12 / 3 / 78 / 5% |

Large runs at >= 400 GB/s: Qwen4 26.1% of their time, Inkling 50.0%.

**FLOPs.** No run is compute-bound at the chip's rate. Qwen4's whole 4-layer, 512-row chunk is ~451 GFLOP (the
`q11-qwen4-c256` plan's 1.1 TFLOP a card, scaled by rows and layers): 1.4 ms at 332 TFLOPS against 182 ms. Per-run
FLOP rates cannot be taken from these profiles. They carry no FLOP column, and the plans that do are of other builds,
whose op labels do not line up (a label match put Qwen4's `float_matmul + float_matmul`, 26 ms, at 4 GFLOP: wrong).
Probe 2 records them: a dummy plan of the same build beside the profile gives each op's FLOPs by index.

**Top 5 by time x (1 - achieved / peak):**

| Model | Op (label) | Ops | Time | Achieved | Lost |
|---|---|--:|--:|--:|--:|
| Qwen4 | `float_matmul + float_matmul` (dense products) | 39 | 26.0 ms | 31 GB/s | 24.4 ms |
| | `route_pages + route_pages` (85% control) | 12 | 12.4 ms | 1 GB/s | 12.4 ms |
| | `float_select + float_reshape` | 4 | 9.9 ms | 81 GB/s | 8.3 ms |
| | `float_cat` | 46 | 8.8 ms | 96 GB/s | 7.0 ms |
| | `row_products` | 8 | 6.8 ms | 127 GB/s | 5.0 ms |
| Inkling (stale) | `tt_sum_products` (the old router, gone with #72) | 10,496 | 298.7 ms | 49 GB/s | 268.7 ms |
| | `broadcast/expand` | 1,986 | 90.1 ms | 14 GB/s | 87.5 ms |
| | `float_scatter_nd` | 82 | 45.9 ms | 7 GB/s | 45.2 ms |
| | `float_select` | 370 | 35.5 ms | 40 GB/s | 32.6 ms |
| | `float_select + float_reshape` | 41 | 33.5 ms | 69 GB/s | 28.8 ms |

**What it says, by the three-way split.**
- **Qwen4: factor 2 is inside the runs, not between them.**
  - Fixed cost x count is negligible: runs under 20 us are 0.7% of the chunk.
  - The large runs, 57% of the time, sit at a 130 GB/s median, and only a quarter of their time is near peak.
  - The chunk as a whole needs under 1% of the FLOP rate.
  - The losses are in the products' own efficiency: the dense products at 31 GB/s with few FLOPs to show for it,
    pending probe 2's per-op FLOPs. `route_pages` is latency-bound control.
  - So for Qwen4 factor 2 is a separate item (read sizes, in-flight depth, products' pipelines). This spec stays at
    ~1.3x.
- **Inkling (stale profile): between ops more than inside them, and not decidable today.**
  - The large runs (the grouped experts) already run near bandwidth: median 400 GB/s, half their time >= 400. Their
    problem is the bytes (factor 1's ~19x `A` re-reads, Q6), not the rate.
  - The time is in mid-size runs: 59% at 68 GB/s, 27% of it barrier.
  - The tiny runs are 93% barrier.
  - That is the profile in which overlap between ops (this spec) and fewer runs (Q12, fusion) would be the levers.
  - But the largest contributor, the old router, is gone. The covering profile of probe 2 on today's main decides
    whether the mid-size runs still dominate after #72 and D1.
- **The caveat for both: GDDR bytes only.** Achieved rates count each op's GDDR bytes. An op moving L1 to L1 or
  multicasting shows low GB/s while busy. Probe 2's profile is read with `dataflow_stats` beside it for the copies'
  own rates.

### 1.8 Probe 2, Qwen4 (2026-12-19): sync is not the lever; data movement is

**What was run.** Main `88a53ca0`, Qwen4 4 layers, one card (card 0), performance contract (the inference default),
128-row chunk:
- `TT_PROFILE` profile, bench `1797650470`;
- the `TT_PROBE_BARRIERS` dump of the same run (`barriers-429.tsv`, 799 runs; its runs match the profile's 797
  stamped ops);
- a dummy plan of the same build (`target/plan/probe2-q128`).

Beside it, the 512-row profile of the same build: bench `1797649586`, 4 layers, one card, a 177.5 ms chunk.

**The what-if** (`perfloop.py whatif`, each unit's measured work, kept barriers 709 sparse and 89 full). The modelled
chunk is 83.8 ms; the profile's span sum is 83.4 ms.

| Sync rule | 1.81 us wait | 2.66 us wait |
|---|--:|--:|
| Barriers as today | 83.83 ms | 84.51 ms |
| Sparse barriers as waits | -1.05 ms (1.3%) | -1.14 ms (1.4%) |
| Every barrier as a wait | -1.24 ms (1.5%) | -1.36 ms (1.6%) |

The 19% skew of §1.2 is in work that depends on other units' work, not in waiting that sparse sync could recover.
**Factor 5's sync half is worth ~1.5% on Qwen4: over the 1% keep line, but small for a change on the scale of
firmware sync.**
§1.6's ~1.3x sizing does not hold for Qwen4. Only the intermediates' bytes (≤ ~15%, §1.3, bounded by probe 1) remain.

**Where FLOPs are (128 rows).**
- Ops the plan gives FLOPs: 84 ops, 8.8 ms of 83.4, 54.2 GFLOP, 6.1 TFLOPS overall.
- The dense weight products (`float_matmul`, 43-48 units) run at ~400 GB/s and 25-32 TFLOPS: read-bound at ~82%
  of 487 GB/s. At 128 rows, they are not the problem.
- The plan counts no FLOPs for `matmul_grouped` (15.3 ms, the experts) or `row_products` (2.5 ms): a gap in the
  plan's FLOP count, to fix before quoting a chunk's TFLOPS.

**§1.7's "dense pair at 31 GB/s" is not a product.** The `float_matmul + float_matmul` ops it named are
`row gather list + row gather list`, with 0 FLOPs:
- At 512 rows each moves 52 MB in 2.2 ms (24 GB/s). Six of them are 13 ms, 7.4% of the chunk.
- At 128 rows they take 545 us against the plan's 34 us estimate (16x).

They are data movement labelled by the Burn op that asked for it.

**The 512-row chunk by op (177.5 ms):**

| First label | ms | Ops | GB/s |
|---|--:|--:|--:|
| `float_matmul` (incl. the row gathers above) | 36.9 | 122 | 111 |
| `matmul_grouped` | 32.5 | 12 | 411 |
| `float_mul` | 18.5 | 189 | 282 |
| `float_select` | 15.9 | 52 | 66 |
| `route_pages` | 13.9 | 60 | 6.8 |
| `float_cat` | 11.7 | 62 | 90 |
| `broadcast/expand` | 7.7 | 82 | 35 |
| `float_reshape` | 7.7 | 24 | 135 |
| `row_products` | 6.8 | 8 | 127 |

Pure data movement is ~72 ms, 41% of the chunk: select, `route_pages`, cat, broadcast, reshape, repeat and the row
gathers. Those ops do no arithmetic, and most of them run far under bandwidth. That is the largest bucket and the
clearest lever. It belongs to factor 2 and Q12 (fewer and faster movement ops: views instead of copies, gathers as
reads of the consumer), not to streaming sync.

**What this changes in the spec.** The design is re-scoped before it is written:
1. Drop sparse sync for Qwen4.
2. Keep L1 intermediates only to the extent probe 1 shows placement allows.
3. Hand the movement bucket to the factor table as its own item.

Inkling's covering profile (the Inkling session's two-card run) decides whether the same holds there.

**Inkling 2 Mini, the same probe** (the Inkling session's run, bench `1797651069`, two cards, BFP8, 128-row chunk,
main `88a53ca0`, card 0's chunk trace; barrier dump `barriers-6.tsv`):
- **Sync.** 9,796 runs (9,783 stamped), 8,816 sparse and 979 full kept barriers; modelled 857.7 ms against a measured
  852.4 ms. Sparse barriers as waits -12.7 ms (1.5%) at 1.81 us, -14.0 ms at 2.66 us; every barrier as a wait
  -13.0 to -14.4 ms. The same 1.5% as Qwen4: sparse sync is killed for both models.
- **Movement.** Ops whose every kernel only moves data are 244.6 ms (28.7%) at 43 GB/s, against 245 GB/s for the
  rest. Row gathers are 106.0 ms (12.4%), 3.76 GB at 35.5 GB/s, mostly `broadcast/expand` (71.8 ms over 1,549 ops),
  then reshape (14.7 ms) and cat (11.4 ms).

So for both models the spec reduces to L1 intermediates, as far as probe 1 shows placement allows. Data movement
belongs to Q12, as its own item: the row gather's 64-byte-a-mover-entry path (~30-35 GB/s across 120 units) for
both models; Inkling's op count as well.
