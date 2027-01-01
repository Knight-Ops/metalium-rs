# Plan: faster prefill

**Goal.** An 8,192-token prompt in 3 s or less on Qwen4-35B-A3B and Inkling 2 Mini, two cards, performance contract.
That is the minimum; the direction is thousands of tokens a second for any model. Decode must not get slower and each
model stays within its agreement thresholds ([ADR
0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

How products run: [matmul.md](../guide/matmul.md). Experts: [mixture-of-experts.md](../guide/mixture-of-experts.md).
What was tried and lost: [failed-approaches.md](../learnings/failed-approaches.md). What others do:
[prefill-prior-art.md](../learnings/prefill-prior-art.md).

## Where it stands

| Model | 8,192 tokens | Conditions |
|---|--:|---|
| Qwen4-35B-A3B | 2,738.8 ms (`1798792185`) | 40 layers, `LayerPipeline`, `Tt`, 2,048-row chunks, without the guessing layer |
| the same | 2,775.3 ms (`1798791379`) | 1,024-row chunks |
| the same, as served | 2,810.3 ms (`1798791534`) | 1,024-row chunks, with the guessing layer |
| Inkling 2 Mini | 42.34 s | tensor parallel, 128-row chunks; **its card work is on hold** |

Qwen4 is under its 3 s. Two cards take turns, so `n` equal chunks cost `n + 1` slots of a card's 20 layers: **a ms a layer
is worth 100 ms of a prefill in 2,048-row chunks (5 slots), 180 in 1,024-row ones (9).** Other orders or mixes of chunk
sizes do not help
([failed-approaches](../learnings/failed-approaches.md#model-scale-ideas-rejected-on-arithmetic)).

With the guessing layer of multi-token prediction a prefill takes about 1% longer. The first prefill of a process takes
5.1-6.8 s, because it also puts programs and pages in place.

## How to work on it

- Screen on four layers, card 0, with `TT_BLOCK_CHOICES` pinned; then one whole-model run on two cards.
- Before building, bound the gain: leave the op out, or feed it from L1. An op's modelled time is not a bound.
- Look for a structure that removes traffic or waiting. Several of the items below are worth about 1% each.
- Report ms, GB moved, idle units and the distance to 3 s.

## Qwen4: completed

The 3 s goal is met within the agreement floors: 2,738.8 ms, top-1 94.53%, top-5 100%, PCC 0.99062
([log](../learnings/performance-log.md#qwen4-35b-a3b-a-prefill-under-3-s-2027-01-01-cards-0-and-1)).

- [x] **The route table over more units, in fewer ops** (`crates/tt-kernels/src/route.rs`): 2,999.5 -> 2,917.3 ms.
- [x] **The attention's mask in one op** (`crates/tt-kernels/src/choice_mask.rs`): 2,917.3 -> 2,738.8 ms.
- [x] **The fused experts' wait for room in L1**: two blocks held at a time gain nothing, dropped
  ([failed-approaches](../learnings/failed-approaches.md)).
- [x] **An expert's weights read once for up to eight of its pages** (`crates/tt-kernels/src/moe_fused/share.rs`): four layers
  559.7 -> 549.4 ms.
- [x] **The ops measured again** with both changes in: the table below.

## Qwen4: what could make it faster still

None of this is needed for the goal. Times are from a 1,024-row chunk of four layers (68.98 ms, 257 ops), card clock,
performance contract, card 1 (`1798786296`; it timed 221 ops, 59.24 ms of it). One layer in four is an attention layer.
"Floor" is the least time the op's bytes and reads allow. The time above it bounds the gain; it is not a forecast.

| Op | Time | Floor | What stands out |
|---|--:|--:|---|
| Online attention, its attention layer | 10.03 ms | 5.58 | 2.83 GB read, of 75 MB |
| Fused experts (`moe_grouped_fused`), a layer, before pages shared weights | 4.49 ms | 2.8 | 1.27-1.36 GB read: the profile's 1.85 counts unused pages, which read nothing |
| Hyper-connection read and the inject product, each | 0.77 ms | 0.28 | units 0-31 run a job of both ops |
| DeltaNet's gate and its output product, a layer | 0.81 ms | 0.55 | 18% of unit time idle |
| DeltaNet's convolution and gate inputs, a layer | 0.52 ms | 0.15 | 11 kernels in a row, through GDDR |
| `combine_dense` and two products, a layer | 0.49 ms | 0.32 | 48% of unit time idle |
| The opening `float_select`, once a chunk | 0.48 ms | 0.19 | 131,424 reads, each row read 11 times |
| The dispatch's `float_select`, a layer | 0.22 ms | 0.05 | 34,834 reads, most of one row of a tile |

- [ ] **The inject product inside the hyper-connection read** (`crates/tt-kernels/src/hyper_fused/read_mix.rs`). `xn @ W_inj` runs on units
  0-31 beside the read, which gives every unit as much: those units take 805 us, the middle one 573. The read's jobs hold `xn`
  already. Two reads a layer.
- [ ] **The fused experts' blocks held two at a time, tried again** (`crates/tt-kernels/src/moe_fused.rs`). It gained nothing while the op's
  bytes bound it. Pages of one expert now share its weights, and a unit still waits 0.42 ms an op for room in L1, 0.47 on its
  neighbours and 0.22 for reads to land, of 4.08 (means, `1798834247`).
- [ ] **Online attention's keys and values read in large requests** (`crates/tt-kernels/src/attention/online.rs`). Its 2.83 GB for 75 MB
  cost the mover ~1.9 ms, at ~150 ns of its own work a tile, not GDDR's. Copies between units save little: ~0.5 ms, by
  arithmetic. A cache laid by column takes ~32 requests a block, not 128 (~1 ms, by arithmetic), but its rows would have
  to be written so.
- [ ] **DeltaNet's gate inputs as one op** (`softplus(a + bias) * -exp(A_log)` and `sigmoid(b)`), or inside the delta
  rule's first stage (`crates/tt-kernels/src/delta_blocks.rs`). The convolution already ends in its `silu`.
- [ ] **`combine_dense`'s deal** (`crates/tt-kernels/src/tensor/combine_dense.rs`). The slowest unit takes 485 us, the
  median 192.
- [ ] **The dispatch without its select** of `x` by expert (`crates/tt-models/src/qwen4/experts.rs`): the fused experts
  would gather rows by index and tilize them on the unit.
- [ ] **Unused expert pages skipped earlier.** They read no weights, but still cost entries and launches. Probes bound
  the gain at 1.2-2.6%. `SKIP_IF` cannot do it as it is: it refuses a list with `PAIR_CALL`, and a `TILIZE` cannot be
  skipped. If that bound does not justify extending flat-list `SKIP_IF`,
  [compiled-programs.md](compiled-programs.md) covers conditional skipping across `PAIR_CALL` and `TILIZE` inside a
  verified control-flow target.
- [ ] **The wait before a chunk's replay.** A trace of several program segments that follows itself waits for the host
  to queue its first segment again: 4.1 ms (median) in profile mode. Not measured without the profiler, or on two cards.
  Measure that first.

Not worth starting: computing masks and position grids once a chunk (0.35% on Qwen4), and runtime arguments for
programs (0.3%). Both have a row in failed-approaches.

## Inkling: open items, on hold

Do not use the cards for these until the hold is lifted.

- [ ] A whole-model run at 512-row chunks. Six layers project 26.9 s at 512 and at 1,024 rows, against 38.4 s at 128
  rows: past 512 rows the cost a row binds, not the cost a chunk.
- [ ] **The dense products' weights read once a chunk.** At 128 rows they run on 24-48 units and read a weight about
  four times.
- [ ] **The position bias inside the attention kernel**, with keys and values kept in L1 across a block's queries.
- [ ] **The experts' activation inside the fused page**, as Qwen4's `moe_grouped_fused` has it.
- [ ] The six-layer chunk at 512 rows, timed with tensors put back in L1 where room allows
  ([l1-residency.md](../guide/l1-residency.md)).
- [ ] A layer pipeline, or attention by head ([inkling-attention-tp.md](../proposals/inkling-attention-tp.md)): today both cards
  run attention and every small op whole.

## Any model

- [ ] **Dense `A` multicast from spare units.** Below. Its bound is cleared; not built.
- [ ] **The weight stream for dense products of 2,048 rows** at LoFi with a BFP8 `B` and at HiFi2 with a BF16 one:
  149 and 105 TFLOPS on `[2048,8192] @ [8192,2048]` as it is, against 68 and 56. `weight_stream::choose` takes neither. With
  its `K` step replayed (`StepForm::Replayed`) LoFi gives 156-167.
  Also let the measured choice time it at those formats.
- [ ] **Products of short chunks.** At 128-256 rows a layer's products use 32-74 of 120 units and read `A` again 23-59
  times. Spreading them over the grid lost. Skipping the repeated reads bounds the gain at 5.8-6.0 ms a chunk on
  SmolLM2-1.7B.
- [ ] **Blocks chosen for their place.** The measured choice minimises a product's own time in a row of copies. Behind
  a barrier, the time to the slowest unit's end counts.
- [ ] **Activations kept sharded in L1 between ops**, so that a chunk's products do not write and read them through
  GDDR.
- [ ] **Programs the host puts back between traces** (about 1.25 ms a MB). Fewer distinct programs, or a cheaper way
  back. Programs a replay copies itself, from GDDR, cost only ~5 us a MB.
- [ ] **`[2048,8192] @ [8192,2048]` through Burn** is 1.7x slower than the same product from a session.
- [ ] **A GEMM gate:** a floor in TFLOPS for a few shapes, so that a slower kernel fails a test.
- [ ] **Batched products' blocks measured**, as single ones are. They run Auto's block.

### Dense `A` multicast from spare units

[compiled-programs.md](compiled-programs.md) (Phase 1.3, Practical Test A) targets `[2048,8192] @ [8192,2048]` and
`[2048,2048] @ [2048,16384]` with the same senders. It is not built. With its `K` step replayed the kernel clears
that test's lines, so the feed binds at 2,048 rows as well, and the two share this design.

**The problem.** A dense product of a chunk with fewer rows than units want has many column blocks and few row blocks.
Every unit of a row reads the same strip of `A` from GDDR.

**The design.** Units that compute nothing read the strips of `A` and multicast them to the units that compute. The
existing multicast (`TT_OPERAND_REUSE=mcast`) loses because its senders also gather `B` and multiply, so their reads
are the critical path. A sender here does nothing else.

- The number of senders is the rate the product consumes `A` at, over what one unit can read and send (take 6.5 GB/s
  until measured), rounded up.
- Receivers are a full rectangle, as `op::WRITE_L1_MCAST` needs. A sender lies outside it.
- Credits go both ways, and all linked programs are placed before any list is queued (`Session::place_linked` in
  `crates/tt-kernels/src/session/unit_queue.rs`), as for pull.
- Bits do not change.

At one tile row (a decoding step) this was built and lost: a free hand-out of `A` is worth 3% there
([failed-approaches.md](../learnings/failed-approaches.md), "A one-row product's `A` read once by idle units"). A chunk
of 128-256 rows has not been tried.

**The bound is cleared.** With `A` handed out free, `[m, 2048] @ [2048, 12352]` with a BFP8 `B` at HiFi4 is 1.47x faster at 128 rows
and 1.30x at 256 with a BF16 `A`, 2.0x and 1.9x with an FP32 one; the line was 25%. The senders' own cost is derived, not measured: one is
enough at 128 rows, two at 256 ([log](../learnings/performance-log.md#large-products-the-kernel-binds-below-the-lofi-line-whatever-feeds-it-2027-01-01-card-1)).
Next, a ttsim gate against the unshared
product, with one strip swapped as the negative control; then silicon; then a candidate in the measured choice, not a
default of its own.

## Done when

- [x] Qwen4 prefills 8,192 tokens in 3,000 ms or less, whole model, two cards, medians of a release run: 2,738.8 ms.
- [ ] Inkling does too, once its hold is lifted.
- [x] The scoreboard has Qwen4's row, and what was tried and lost on it has its rows in failed-approaches.
- [ ] The same for Inkling.

Then this file goes, and what it taught moves to the guides.
