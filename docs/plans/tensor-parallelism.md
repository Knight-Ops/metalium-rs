# Tensor parallelism across two cards

## Status (2026-11-30)

**What tensor parallelism is now** (branch `tp-mesh`, `burn_tt::tp::TpEngine` over `tt_kernels::mesh::Mesh`,
`Topology::TensorParallel`, `TT_TOPOLOGY=tp:0,1`): one Burn device computing on two cabled p150a cards.
- **The Megatron layout** (T4 item 14, the only layout): column-parallel `q|k|v` (by heads) and `gate|up`, one
  product a projection a card (13a); row-parallel `o` and `down`, each card its `K` half over every column.
  Attention by head (each card its heads' KV cache, half the GDDR), `silu * up` on each card's columns: neither is
  gathered. Two cross-card exchanges a layer (the partials of `o` and `down`) and the greedy pick's: 49 a step on
  the 1.7B, against v1's 97 gathers.
- **Dense partials** (item 15): a decode row's F32 partial crosses as its rows (8 KiB in 2 slots), not 256 KiB of
  whole tiles, packed by the units that wrote it so a trace merges the pack into the product (item 16 (a)); 17-32
  rows (prompt chunks) cross as whole tiles.
- **The fused sum** (item 16 (b)): the halves' sum is held and the residual's add takes both partials in one SFPU
  pass (`kind_sfpu::ADD_ADD`, bit for bit the sum then the add).
- **The contract:** a split step is bit for bit its one-card oracle (`TT_ROW_PARALLEL=halves`: the row-parallel
  products as two `K` halves added in F32, card 0's first, rounded once), under either numeric contract; one card's
  default (one `K` chain) is unchanged (the halves on one card cost +13%). On the 1.7B the oracle's logits differ
  from one card's default in every row (largest 0.395) but its tokens are one card's over the gated steps, and
  burn-flex's top-1 agrees 17 of 17 for both.
- **Generic over Llama-family models** (`Llama::place_split` names the projections and their `K` splits; GQA, odd
  key/value head counts, ragged segments and hidden sizes gated on ttsim); refusals by name for what it cannot
  split.

**Measured** (SmolLM2-1.7B, batch 1, performance contract, traced decode step, cards 0 and 1, every split digest
bit for bit its oracle; [performance log](../learnings/performance-log.md)):

| step | split ms | one card ms |
|---|--:|--:|
| v1, every product gathered at once (`ff4af98`) | 11.43 | 7.56 |
| v2, results held split, attention by head, the pick on halves (`ff4af98`) | 9.21-9.46 | 7.55 |
| 13a, one product per projection a card (`c1e76a4`) | 8.36-8.39 | 7.55-7.59 |
| 14, the Megatron layout (`598b418`) | 8.09-8.19 | 7.55-7.59 |
| 15, dense partial rows (`9197ea5`) | 7.54-7.56 | 7.56 |
| 16 (a), the pack dealt as its product (`38d98d5`) | 7.49-7.52 | 7.55 |
| 16 (b), the sum fused into the residual add (`9fe72ad`, `b61c101`'s U arm) | 7.18-7.25 | 7.55-7.56 |

**Now: two cards ~7.19 ms against one card's 7.55 (-4.8%).** Killed on the way (failed-approaches rows): v1, the
columns layout, whole-tile partials, the pack on its own deal, the sum apart, the halves as one card's default,
the residual's add reading the dense half directly (`b61c101`: -0.03 ms against a 0.08 kill line), deeper read
queues, multi-tile entries (13e: already 16 KiB).

**Merged with main (2026-11-30, `0356146`).** Main's element-wise chains (G2.1/G2.2: a burn-fusion graph fuser
sending one interned `sfpu::chain` kind through `Engine::eltwise_op`) run on split tensors: operands split alike, up
to three, stay split on each card's columns (`TpEngine::split_eltwise`, now also from `eltwise_op`); a chain with a
row sum gathers its operands; one over attention by head's rows is refused by name (`step292`,
`element_wise_chains_on_alike_splits_stay_split`). `TpEngine::capture_failed` reports either card's failed capture.
On the 1.7B under the performance contract no graph fuses (its activations are not plain F32), and
`silicon_tp_decode` now asserts each decode step's exchanges: 49 (48 partials, the pick), as before. ABBA on the
merged tree: **two cards 7.27-7.33 ms against one card's 7.61-7.63 (-4.2%)**, digests unchanged
(`c708b02bac699b60` = the halves oracle's); the pre-merge tree in the same window 7.280 against 7.642, so the
~0.1 ms above the table's last row is drift between windows, not the merge ([log](../learnings/performance-log.md)).

**What remains.** The step is now bound by what one card pays too: the replicated small ops (RMSNorm ~20 us, the
RoPE group ~40, attention ~27 a layer) and every op's fixed costs and barriers (the profile's barriers ~1.2 ms a
step), shared with one card, so fusion and the barrier work (G2, F3) move both.

**What a model past one card still needs** (the capacity use; everything above is batch-1 decode of a model that
also fits one card):
- [x] **Inkling 2 Mini's own layers (T5), first form (2026-12-01, `tp-inkling`):** the MoE's experts dealt by id over
  the cards (`[E0..63, Z]` on card 0, `[E64..127, Z]` on card 1), each card's routed `down` one `K` half (the other
  card's experts read as its zero block), the halves summed card 0's first; everything else replicated, the KV cache
  whole on each card. **Silicon:** with BFP4 experts, 128 teacher-forced logit rows bit for bit the one-card oracle
  (`TtBackend`, `1796082469`); with **BFP8 experts, which do not fit one card with their traces**, top-1 99.22% /
  top-5 100% against HuggingFace (BFP4 on one card: 92.19%), PCC 0.99937 against burn-flex's emulated BFP8 model,
  and the decode step **90.75 ms** on `Tt` (`1796083701`) against one card's BFP4 79.70 the same day (`1796084511`):
  +13.9%, inside the prediction (80-95), under the kill line (110). Not yet: where the +11 ms goes (the profile), the
  index window in the mover, attention and message products split by `N`. On `Tt` the bit-for-bit oracle does not
  hold (below, "T5 design v2").
- [ ] **Prompt chunks over 32 rows:** a split product refuses more than 32 rows of `A`, so prefill runs in chunks of
  32 (`TT_GEN_CHUNKS=32`). Longer chunks need their partials as whole tiles (17-32 rows already are) and their
  attention by head.
- [ ] **The other readers of a cache split by heads:** long-context attention's composition (its context a
  `repack`) and batched generation's `write_state_block` are refused by name; batch 32 does not run split.
- [ ] **The exchange list in GDDR:** a trace's exchanges must fit one list in E1's L1 (1,024 pieces, 512 entries).
  The 1.7B uses 39%, an 8B 67-76%, the 14B class 98%, the 32B class 153% (refused). Design in T3's list-capacity
  notes below. Not needed until a target model passes ~14B.
- [x] **A silicon run of a model that does not fit one card (2026-12-01):** Inkling 2 Mini with BFP8 experts (27 GB)
  on cards 0 and 1, traced: each card ~13.7 GB of experts beside its replicated weights and 8.6 GB of traces, loaded
  in ~280 s (each matrix dealt as F32, then each card's half stored), quality and step above; bit for bit its
  one-card oracle with BFP4 experts, which fit one card (`silicon_tp_inkling`).
- [ ] **Other architectures:** each model family names its projections and `K` splits once (`Llama::place_split` for
  the Llama family: Llama, Qwen3, SmolLM2); a family with layers the engine cannot split (Qwen3.5's hybrid
  attention, Gemma 4's) also needs those layers' split forms.

**What landing needs:** merge `main` into `tp-mesh`; Burn conformance (`cargo xtask conformance --release`: the
one-card routing changed only by the `TT_ROW_PARALLEL` knob, off by default, and the F32 split element-wise form
on two cards); `cargo fmt --all --check`, clippy with and without `--features tt-tests/silicon`, the ship checks;
the silicon gates on the merged tree (`silicon_tp_decode`, `silicon_tp_gather`, `step299_column_views` on card 0,
`step12_mnist` on card 0 for the arithmetic rule), then a squash PR.

Earlier status (2026-11-29): **T0-T3 built** (E1 queue mode and vectored transfers, `tt_kernels::mesh`), gated on
ttsim and measured on silicon. Lane: branch `tp-mesh`. Roadmap W10. Tests of this lane are numbered `step290`-`step292`
and `step297`-`step299` (the data-parallel lane holds `step293`-`step296`) (other lanes are below 290), and
`silicon_tp_*`.

## The goal (owner, 2026-11-29, reframed)

**Tensor parallelism is a fundamental feature of this stack, not an experiment:** models past one card run split
across cards, well tuned and performant. Two cabled p150a cards today.
- **Judged on transfer efficiency:** a transfer's time against what the link can do (the wire's ~49 GB/s a link per
  direction, two links, full duplex) and against tt-metal's fabric and CCL numbers on the same cards (all-gather ~5 us
  at 4-16 KiB).
- **Uses, in order:**
  1. **Models past one card, Inkling 2 Mini first** (its 27 GB of BFP8 experts cannot run traced on one card): the
     capacity use. Stands whatever a small model gains.
  2. **A general feature:** any model's products split along `N`, attention by head, bit for bit with one card.
  3. **The 1.7B at batch 1 as a latency lever:** one use among them. A small model gaining nothing at batch 1 is
     acceptable (GDDR may simply be faster than the link path); kill criterion 1 below kills this use only, never TP.

Qwen3.8-27B is out of scope for now.

## The contract

- **Bit for bit with one card, under whichever contract the step runs** (performance or reference, ADR 0006). A split
  step makes the same tokens and the same logits, bit for bit, as the single-card step of the same contract.
- How (decided in [sram-residency-and-multi-card-decode.md](../proposals/sram-residency-and-multi-card-decode.md),
  "Candidate: exact tensor parallelism", and `git show 3e4cefd:docs/plans/roadmap.md` "Track 3"):
  - **Products split along `N`, never `K`.** Each output element is accumulated whole on one card, in its single-card
    `K` order.
  - **Joins are all-gathers: copies, no adds.** An all-reduce of `K`-split partials would reorder the sums.
  - **Attention is split by head.** Card `c` holds its heads' `q`, `k`, `v` columns and their KV cache.
  - **Small ops are replicated** (RMSNorm, the residual adds, RoPE, the embedding lookup) on the gathered row.
  - **The head** is split by vocabulary rows: each card scores its half and takes its half's greedy pick; the two
    candidates are gathered and compared in the single-card pick's order (the lower id wins a tie, as the one-card pick
    does). Sampling (top-k/top-p) gathers the logits first.
- The gate is the single-card step itself (bit for bit), and burn-flex at model scale where AGENTS.md asks for it.

## The prediction (big-bet rule)

From the latest measurement of the step, D0 ([log](../learnings/performance-log.md#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0),
run `1795706103`, card 0): the 1.7B's Step(64) under the performance contract (BFP8 weights, BF16 activations into the
products, a BF16 KV cache) is **7.66 ms on the card**:

| part | ops | us | MB |
|---|--:|--:|--:|
| products | 121 | 5,086 | 2,044 |
| everything else (152 small ops, their barriers) | 152 | 2,729 | 26 |

The weights a step, BFP8 (1,088 B a 1,024-value tile), by class, and what one card holds of each after the split:

| class | `K` x `N` | MB a step | share | columns, one card -> per card |
|---|---|--:|--:|---|
| `qkv` | 2048 x 6144 | 321 | 16.8% | 192 -> 96 |
| `o` | 2048 x 2048 | 107 | 5.6% | 64 -> 32 |
| `gate\|up` | 2048 x 16384 | 856 | 44.7% | 512 -> 256 |
| `down` | 8192 x 2048 | 428 | 22.4% | 64 -> 32 |
| head (the BF16 tied table) | 2048 x 49152 | 201 | 10.5% | 1536 -> 768 |

**The products.** A product deals whole columns to units (each column's sum on one unit), so a product with fewer
columns than units does not get faster when its columns halve unless the unit's read rate, not the column count, binds.
Two bounds:
- **A, every product halves:** 5,086 / 2 = **2.54 ms** a card.
- **B, `o` and `down` gain nothing** (32 columns a card, one a unit either way; 28% of the bytes): 5,086 x (0.28 +
  0.72 / 2) = **3.26 ms** a card.

**The small ops** stay **2.73 ms**: they are replicated, and the by-head ones (the fused attention, RoPE, the cache's
scatters) already run a head a unit in parallel, so half the heads is not half the time. Their bytes are 26 MB.

**The gathers.** Four a layer (attention's context `[1, 1024]` a card, `o`'s columns `[1, 1024]`, `silu(gate) * up`'s
`[1, 4096]`, `down`'s `[1, 1024]`), 96 a step, plus the head's candidates: **97 a step**, each on the critical path of
both cards. Each card sends 2-8 KiB of BF16 row (64-256 KiB as whole 32-row tiles: see T3's row form). Today's
measured device costs ([log](../learnings/performance-log.md#ethernet-and-800g)): a Tensix -> Tensix transfer through
the E1 movers is 1.37 us fixed plus 23 GB/s a byte, i.e. ~1.5 us at 4 KiB and ~2.1 us at 16 KiB; host posting makes it
6.47 us in a stream, which is why the transfer must be device-driven. With a doorbell poll, the signal to the consumer,
and the extra barrier (one unit's wait), a gather is predicted **g = 5-8 us** on the critical path.

**The step a card** = products + small ops + 97 g:

| case | products | small ops | gathers | step | vs 7.66 ms |
|---|--:|--:|--:|--:|--:|
| A, g = 5 us | 2.54 | 2.73 | 0.49 | **5.76 ms** | 1.33x |
| central (A/B midpoint, g = 6.5 us) | 2.90 | 2.73 | 0.63 | **6.26 ms** | 1.22x |
| B, g = 8 us | 3.26 | 2.73 | 0.78 | **6.77 ms** | 1.13x |

**Predicted: ~6.3 ms a step (~160 tokens/s), between 5.8 and 6.8,** under the performance contract, bit for bit with
the single-card step. Break-even g is 17 us under bound B and 24.5 us under A. The proposal's older figure (16.8 ->
10-12 ms) assumed the F32 step; at BFP8 the stream is a smaller share and the small ops a larger one, so the gain is
smaller. The small ops (2.73 ms, replicated) cap tensor parallelism at batch 1 near 1.4x on two cards; fusion (G2)
shrinks them on both cards alike.

**Kill criteria, the 1.7B batch-1 latency lever only** (tensor parallelism itself is not killed by either):
1. **F2:** a device-driven exchange of a decode row's half, as a split step pays it (its op, its barrier, the
   transfer), median over warm runs, **above 15 us** (bound B's step at 15 us is 7.45 ms, under the 3% rule) stops
   the lever before model work. Status: the E1s' exchange is 2.5-3.0 us at 4-16 KiB; the mesh's traced exchange is
   38.7 us at 64 KiB of whole tiles with an allocation op in it. **Not decided** until that is taken apart
   ("Transfer speed" below): the floor with the overhead removed is estimated at 7-10 us.
2. **T4:** the 1.7B's split step on silicon not at least 3% faster than the single-card step it is bit for bit with
   (7.66 -> 7.43 ms or better, the same day, the same build) stops the lever there.

**For every use:** an exchange's cost is tracked against the link (bytes / 49 GB/s a link per direction plus a fixed
cost near tt-metal's) in the scoreboard, and a regression there is a bug, whatever the model.

## The card-to-card primitive (the API the data-parallel lane consumes)

`tt_kernels::link` keeps the host-posted `Mover::send`. The new path is **queue mode** in the E1 image
(`tt-firmware/src/bin/eth_e1.rs`, layout `tt_isa::eth::mover::queue`):

- **A transfer list in E1's L1**, loaded by the host once (for a trace, at capture): entry `n` is source
  `(x, y, addr)` on the sending card (a Tensix tile's L1 or a GDDR endpoint), destination `(x, y, addr)` on the other
  card, `len`, and a **signal** `(x, y, addr)` on the receiving card.
- **A doorbell:** a word E1 reads, either its own mailbox word or a word in a Tensix tile's L1 (a credit word,
  `tt_isa::dm::CREDITS`) that the producing card's movers bump with an ordinary `dm::op::CREDIT` entry. E1 starts
  transfer `n` (1-based, entry `(n - 1) % len`) once the doorbell has reached `n` (compared modulo 2^32).
- **On arrival** the receiving E1 writes the data, waits for the NoC's acknowledgement, and adds one to the signal word
  by a NoC atomic increment. The consumer waits on it with `dm::op::WAIT_CREDIT`, or another E1 uses it as its
  doorbell.
- **No host in the loop**, no new Tensix mover op: the producer's `CREDIT` and the consumer's `WAIT_CREDIT` already
  exist and can be recorded in a trace.

What the data-parallel lane gets, two layers (both built, ttsim-gated; silicon unrun):

- **`tt_kernels::mesh::Mesh`** (the one to use): `Mesh::new([session0, session1], [link0, link1], ETH_E1)` over two
  per-card sessions with GDDR enabled; `Mesh::card(i)` is card `i`'s `Session`. `Mesh::exchange([&t0, &t1])` copies
  each card's `DramTensor` into a new tensor of its shape on the other card and returns `[on card 0, on card 1]`,
  asynchronously, ordered on each card after the ops before it and before the ops after it, with no host round trip
  per transfer; bit for bit (a copy). A one-way transfer is an exchange with one side's list empty (not yet exposed:
  say if you need it). `Mesh::settle` before freeing a sent tensor; `Mesh::begin_trace` / `end_trace` / `replay` /
  `release` for traces of ops and exchanges. An all-reduce in the data-parallel lane's fixed order is an exchange
  followed by each card's own add of the two halves in that order (both cards then hold the same sum, the same bits).
- **`tt_kernels::link`'s queue mode**, underneath: `Mover::load_queue(dev, window, dir, Doorbell, &[Transfer], limit)`
  with `Transfer { src: Source, dst: Dest, len, signal: Signal }` (sources and destinations a GDDR `DramRange` or a
  Tensix L1 address), `Mover::ring`, `set_queue_limit`, `queue_issued`, `wait_word`.

## Phases

Gates in the 290s. ttsim's dual-chip build (`libttsim_bh_x2.so`) for every mesh gate; silicon gates are compiled with
`--no-run` in this lane and run when the owner grants card time.

### T1. F2: one hop and a two-card exchange, device-driven
- [x] Queue mode in the E1 image and `tt_isa::eth::mover::queue`; the host API in `tt_kernels::link` (`Mover::load_queue`,
  `ring`, `set_queue_limit`, `wait_word`; `Transfer`, `Doorbell`, `Signal`). 2026-11-29.
- [x] `step290_eth_queue` (ttsim, dual chip; 6 of 6, 2026-11-29; a firmware mutation that ignores the doorbell fails 2): a list delivered in order, Tensix and GDDR endpoints, the signal counted
  once a transfer; an E1-only ping-pong of N round trips with no host write after the first ring; a two-card exchange
  (each card's half into the other's slot, both directions on separate links). **Negative controls:** a transfer whose
  doorbell is never rung does not move (the destination keeps its sentinel, the signal stays 0); a wrong signal
  address is refused by the host before the list is loaded.
- [x] `silicon_bench_eth_hop` (silicon, cards 0 and 1, run by the owner 2026-11-29; release, AICLK 1350 MHz, E1 counter
  1350 MHz; the host shared with another agent's ttsim builds, so host-timed rows may be noisier): **stage 1, run
  `1795960778`, passed** (both processes); **stage 2, run `1795960810`: its first process passed** (exchange,
  two links, GDDR), **its second process stalled** in `exchange`'s 64 KiB chain (below). Medians of 7 chains of
  1,000 round trips, host-timed; checked bit for bit:

  | | 4 KiB | 8 KiB | 16 KiB | 64 KiB |
  |---|--:|--:|--:|--:|
  | hop, one link, Tensix -> Tensix (host / E1 counter) | 1.41 / 1.47 us | 1.58 / 1.65 | 1.96 / 2.02 | 4.16 / 4.22 |
  | hop, two links (each E1 sends or receives only) | 1.56 | 1.74 | 2.10 | 4.31 |
  | hop, one link, GDDR -> GDDR | 1.65 | | 2.25 | |
  | **exchange round, two cards, two links, rung and signalled through Tensix credit words** | **2.46** | **2.63** | **3.00** | **5.20** |

  **Kill criterion 1 at the E1 level: passed** -- an exchange of 4-16 KiB is 2.5-3.0 us, a fifth of the 15-us line
  and about tt-metal's all-gather (~5 us). The doorbell read over the NoC and the signal's atomic cost ~1 us over a
  plain hop. What it does not include -- the exchange op's `CREDIT` / `WAIT_CREDIT` and its barrier on each card --
  is stage 3's (`silicon_bench_mesh_exchange`), which gives the final verdict.
- [x] **A bug in the bench's start, found by rerun `1795962449`, fixed** (`866ad97`). Each card's credit word is both
  its sender's doorbell and the other card's arrival word; the bench rang card 0 and then posted card 1's write, which
  could land after card 0's first half had added to it and overwrite the addition (card 1's word 1,000 of 1,001 in
  chain 0, every end idle at its limit). Both words are now set, fenced, before either queue loads; `load_queue`
  accepts a doorbell already rung; ttsim gate `the_benchs_exchange_sequence_runs_to_the_end_at_every_size` and its
  negative control `a_host_write_after_an_arrival_loses_it_and_stops_the_chain`.
- [ ] **But additions are still lost, and an E1 hung: open, the lane's first priority** ("E1 hangs and lost
  additions" below). Runs with the fix (2026-11-29, cards 0 and 1, run by the coordinator):
  - `1795962800`, `exchange`, **first** process: 4 KiB passed (2.465 us a round), then at 8 KiB card 0's word stopped
    at 6,000 of 6,001 **mid-run** (chain 5), every end idle at its limit with no error, both receivers at 6,000
    signals. Chain 0's wait passed, so the preset was not lost: an acknowledged atomic addition did not count. The
    first stall (`1795960810`, 64 KiB, chain 5, card 0's word) is the same signature.
  - `1795962852`, `ping_pong_striped`, second process: **card 1's E1 at the X 3 end stopped** (heartbeat frozen, no
    error) with transfer 2,014's record in its inbox and 2,013 received, in the striped 128 KiB step (two links, a
    64 KiB half each, both into the same two Tensix tiles). No atomics and no remote doorbell in that test.
  - Striping, its first process (passed): one link against both links, a hop 1.584 -> 1.522 us at 8 KiB, 2.687 ->
    2.076 at 32 KiB, 7.098 -> 4.279 at 128 KiB (1.66x; the bound below said ~2x for one-way bulk, ~0 for decode).
- [x] `silicon_bench_mesh_exchange`, run `1795962825` (cards 0 and 1, sessions on every tile; 4 of 4 passed in both
  processes, checked bit for bit): a traced chain of 96 `Mesh::exchange`s, **38.72 us an exchange at F32 `[1, 512]`
  (64 KiB of tiles), 59.27 at `[1, 2048]` (256 KiB)**; eager (enqueue and sync both cards) 79.2-79.6 / 101.4-102.0 us.
  The bench printed KILLED against 15 us; **not accepted as the lever's verdict yet**: ~33 us of it is card-side
  overhead this bench adds (an allocation op an exchange, whole tiles for one row) that a split step need not pay.
  Taken apart by `traced_exchange_decomposed` ("Transfer speed").

### T2. Per-card sessions on every tile
- [x] `tt_kernels::mesh::Mesh`: two sessions, each opened by the caller on the tiles it chooses (`TileChoice::All` for
  a model; `Session::open_card` keeps the driver's cleanup), joined by a link each way. The old `Fabric` (one tile a
  chip, chip 0 doing everything else) stays for `Topology::Cards` until T4 replaces it.
- [ ] `tt_tests::burn_device::with_mesh_device` opens the cards the run selected (`--device`), not `0..chips`.
- [x] Gate: `step291_mesh_gather` (below) runs both sessions on 4 tiles each on ttsim's dual-chip build.

### T3. A gather between per-card sessions, in a trace
- [x] `Mesh::exchange`: each card's tensor into a new tensor on the other card, device-driven and asynchronous. Each
  sender's queue is (re)loaded with the tile slots (coalesced where adjacent) once it is idle (`queue::BASE`); each
  card enqueues one op on unit 0: `CREDIT` its doorbell by its sends, `WAIT_CREDIT` its arrival word for the other's,
  `CREDIT` the word back down. The words are credit words 6 and 7 of unit 0 (`mesh::BELL`, `mesh::ARRIVED`), above
  `tile_op::reuse`'s; the session's linked-op check skips `ARRIVED`. A sent tensor may be freed after `Mesh::settle`.
- [x] Mesh traces with the exchanges inside each card's trace: `Mesh::begin_trace` / `end_trace` / `replay`; a replay
  reloads each sender's list with the capture's transfers, in order. No `Step::Transfer` returns to the host.
- [x] Gate: `step291_mesh_gather` (ttsim dual chip, 5 of 5, 2026-11-29): an `N`-split product exchanged is bit for bit
  the single card's (fractions, `K` = 256) and the host's exact product (integers); an op after the exchange reads the
  received half with no host wait between; a trace of products, exchange and consumer replays three new inputs as
  fresh runs; **negative control:** card 1's receiving E1 parked, card 1's sync is reported failed (the wait cancelled
  at the deadline), not hung. A mutation dropping one transfer an exchange fails all three positive tests.
- [ ] The row form: a decode row's halves sent as their face rows, not whole 32-row tiles (2 KiB, not 64 KiB, a
  `[1, 1024]` BF16 half).
- [x] **Vectored entries** (`queue::VECTORED`, `link::Entry::Pieces`): a tensor's slots in many channels gathered into
  one send, scattered on arrival, one acknowledgement and one signal; `Mesh::exchange` merges each channel's slots into
  one piece. A decode row's half is one transfer (`step290`'s vectored gate: GDDR pieces in four channels and a Tensix
  piece, nothing before the ring, one signal). Limits: 512 entries and 1,024 pieces a loaded list (a trace's
  exchanges together), 128 KiB a transfer.
- [ ] The E1 reads its doorbell over the NoC (one read a loop pass while a queue is loaded): measure against a mover
  `CREDIT` into E1's own L1 (a coordinate check in the B/NC images) in F2's third bench.

### T4. The 1.7B's decode split
**Go (coordinator, 2026-11-29): started on queue mode; hand-off state for a fresh agent.** Nothing of T4 is built yet.
- **Prediction (before building):** the split step ~2.90 + 2.73 ms halves + ~97 gathers at queue mode's ~3.1-3.5 us
  (`1795975987`) = **~5.9-6.0 ms against one card's 7.66 ms, ~1.28x**. **Kill criterion 2:** the measured split step
  not faster than the single-card step by 3% (same build, same day, performance contract stated), or a gather over
  15 us in the trace.
- **The transport it uses, as built:** `tt_kernels::mesh::Mesh` (queue mode; `exchange_into` / `exchange_many_into`
  into persistent tensors, lists loaded once a trace, both cards issued at once, `Mesh::each_card` for per-card host
  work; gates `step291_mesh_gather`, 12 of 12). The ring (`tt_isa::eth::mover::ring`) is not needed for decode.
- **Order of work, each gated before the next:**
  1. [x] Column views in `tt-kernels`: `DramTensor::cols_view(c0, cols)` on a one-tile-row tensor (a run of tile slots
     with a first-tile offset, as `rows_view`); a split product writing its `N` half into the view of a whole-width
     tensor (ttsim gate, bit for bit against the whole product; padding claims of the parent untouched, AGENTS.md).
     **Built 2026-11-29:** `DramTensor::cols_view` (interleaved, at most 32 rows; a parent laid by column, more
     rows, columns off a tile or past the end refused by name); `Session::matmul_dram_into` (the product's own jobs
     with its result's `TensorRef` the view's: `tensor::matmul_dram_prefetching_into`, `TileOp::build_into`; no
     packed twin of the result; any twin of the view's allocation dropped, `drop_twin` now matching the allocation).
     **Padding:** making a view drops the parent's claim to `Undefined` (the view may be written; a consumer needing
     zeros repairs a copy) and the view starts with the parent's; nothing written through a view raises the
     parent's. Gate `step299_column_views` (ttsim 4 of 4; runs on silicon as is): two `N` halves into views are the
     whole product bit for bit (fractions; `K` 256 and 1,024; one row on the packed-`A` path; BF16 `A` with BFP8 `B`;
     a ragged last column) and the host's exact product (integers), the other half's sentinel untouched after the
     first; products into views in a trace replay as fresh runs with a consumer of the whole row; the padding claims
     and refusals. Negative control: a view one tile column early is caught. Mutation (every view at column 0) fails
     three of four.
  2. [x] `Mesh::exchange_into` on views (the halves' slots into the same view on the other card), ttsim gate in
     `step291` (an `N`-split product gathered into one whole-width tensor, no join op). **Built 2026-11-29:** no
     mesh change was needed for the slots (`slot_ranges` names a view's tiles through `DramTensor::tile`); the
     exchange now drops any twin of a destination's allocation and notes it written in a capture. Gates (bodies in
     `tt_tests::tp`, shared with silicon): `step291::an_n_split_product_gathered_into_views_needs_no_join` (eager:
     `[32, 256] @ [256, 128]`, a decode row `[1, 1024] @ [1024, 256]`, a ragged `n` = 160 with BF16 `A` and BFP8
     `B`; bit for bit against card 0's whole product and the host's; a consumer of the whole row enqueued with no
     host wait) and `a_traced_chain_of_gathers_into_views_replays` (three split products in a mesh trace, each
     gathered and read whole as the next one's `A`, replayed with new inputs: every row card 0's chain, bit for bit;
     F32 and BFP8 `B`). step291 14 of 14; the column-view mutation fails both. Silicon twin `silicon_tp_gather`
     (cards 0 and 1, every tile): `o`-sized `[1, 2048] @ [2048, 2048]`, `[1, 2048] @ [2048, 8192]` and `[32, 512] @
     [512, 320]`, each with F32 operands, BF16 `A` + BFP8 `B`, and BF16 `A` + BFP8 `B` + **BF16 result** (the
     performance contract; ttsim cannot pack BF16); the traced chain at `[1, 2048]`, F32 and the performance contract.
     **Silicon (`61279f3`, cards 0 and 1, coordinator):** `step299_column_views` 4 of 4 on card 0 (the BF16 results
     too); `split_products_gathered_into_views_are_the_whole_product` passed (every shape and form);
     **`a_traced_chain_of_gathers_into_views_replays` failed (run `1795981347`)**: the second replay's layer 1 on
     card 0 wholly wrong, layer 0 right.
   - [x] **Found and fixed (2026-11-29): the capture's barrier pruning dropped the exchange's barriers.**
     `tt_kernels::barriers` (decode-small-ops S5) reads each captured op's moves to keep only the barriers data
     needs; it read the exchange op (`CREDIT` of `BELL`, `WAIT_CREDIT` / `CREDIT` of `ARRIVED`, unit 0) as touching
     unit 0's own L1 alone, so in a replay the barrier before it (the bell rang before the product's other units had
     written what the E1 sends) and after it (the next op read the gathered row before it had come) were gone. The
     capture's own run keeps every barrier, which is why eager gates, the capture and luckier replays passed. ttsim
     reproduces it on 12 tiles a card (a product's units leave some out): both cards' received halves stale in the
     tiles of four channels, from the second replay. **Fix:** a `CREDIT` or `WAIT_CREDIT` of the mesh's bell or
     arrival word is a dependency on every unit both ways (`barriers::crosses_cards`). Gates:
     `step291::a_traced_chain_of_gathers_keeps_its_barriers_with_a_card_behind` (12 tiles; in step, and each card
     held back by a long product before each replay; **negative control** `barriers::probe_mesh_words_local` (the
     old classification) fails it) and the unit test `a_mesh_exchange_keeps_the_barriers_on_both_sides`; step291
     15 of 15, step235 (pruning) 3 of 3, step299 4 of 4. Silicon twin adds
     `silicon_tp_gather::a_traced_chain_with_a_card_behind_replays`. **Every traced mesh exchange was exposed,
     the data-parallel lane's included** (its traces' replays may have read gradients before they came); they get
     the fix from `tt-kernels/src/barriers.rs` alone.
  - **A rule for step 3, found building step 2: an exchange's tensors outlive the next exchange.** A card passes
    exchange `i` once the other card's half has arrived, not once its own send has been read, and the other card
    sends exchange `i + 1` once it passed `i`, possibly while this card's consumers of exchange `i`'s destination
    still run. So exchange `i`'s sent and received tensors may be freed (or their slots reused) only after exchange
    `i + 1` is enqueued on both cards; a destination is never the next exchange's. Inside a capture the pool reuses
    freed slots, so the engine holds each gather's tensors one exchange longer (or keeps persistent, alternating
    destinations a gather site), and the trace's last gather's tensors to the next step's first. And a replay must
    not start on one card while the other still runs the last one's tail unless no slot of that tail is a
    destination of the first exchange (the decode loop reads its token each step, which syncs both).
  - **Step 3's design (2026-11-29, not built), from the burn-tt survey.** The model runs on `Tt` (burn-fusion over
    `TtBackend`); every op reaches an `Engine` method on 2-D `BufferId`s, views (`views.rs`) materialised by
    `copy_blocks` / `repack`; `KmdEngine`'s methods are one-line forwards to `DramBuffers` with a `&mut Session`.
    The perf contract's decode cannot run on ttsim (BF16 packs), so the engine is gated op by op on ttsim (F32,
    BFP8 `B`) and as a model on silicon only.
    - `TpEngine<T>` in `burn-tt` (`tp.rs`), over `Mesh` and a `DramBuffers` a card. A buffer is `Rep([id; 2])`
      or `Parts` (a weight's per-card column parts, each a segment's share: `place_split(id, dim, &segments)`,
      a new `Engine` method, a no-op on one card). **v1:** every op replicated on both cards (the same inputs,
      the same ops, the same bits); a product of a `Rep` `A` (at most 32 rows) and a `Parts` `B` writes each part
      into its view of a whole-width tensor on both cards and gathers it at once (`exchange_many_into`), the
      result `Rep`; a large `Rep` `B` (the tied head) is split by views of it, no weight moved. A `Parts` buffer
      read by any other op is refused by name. **v2** (after v1's step is measured): splits that stay split
      (`silu(gate) * up` on alike splits, column slices within a segment, by-head blocks of RoPE, the cache and
      attention), gathered only where an op needs the whole.
    - **Cross-card reuse rules** (beyond the barrier fix above, which orders an exchange against its own card's
      ops): a card passes exchange `i` once the other's half arrived; the other card sends `i + 1` once it passed
      `i`. So (a) a gather destination must never take slots freed after the previous exchange was enqueued (a
      session's own temporaries are freed inside ops, out of the engine's sight): destinations come from an
      engine-owned pool never given back to the allocator, and a pooled tensor freed (by Burn) after exchange
      `f` is a destination again only from exchange `f + 2`; (b) a sent tensor stays allocated until the next
      exchange is enqueued; (c) in a trace the same rules hold cyclically across the replay boundary, checked at
      `end_trace`, refused by name where a destination of the trace's first exchange is in use after its last.
      A ttsim negative control: the second exchange into a destination whose reader the other card has not
      reached (a card held back, as `step291`'s gate does).
  - **Fused weights split by segment, not by halves of the whole:** `qkv` (`[q | k | v]`) and `gate|up` split in
    halves give card 0 all of `q` and card 1 all of `v`; card `c` must hold `[q_c | k_c | v_c]` (its heads of each)
    and `[gate_c | up_c]`. The loader's call names the fused segments' widths (`place_split(param, dim,
    &segments)`, model-generic: a `Linear` of several outputs), and a narrow of segment `s` maps to the card's local
    columns.
  - **The performance contract's activations are BF16 (`Bf16Tensor` in `burn-tt`):** the view and the product into
    it work on `Elem::BF16` `DramTensor`s (`DramTensor::from_bf16`); the engine needs the same through its BF16 store.
  3. [x] **v1 built 2026-11-29** (`burn_tt::tp`, `02fdeb0` and after): `TpEngine` over `Mesh`, a `DramBuffers` a card;
     buffers replicated or `Parts`; `Engine::place_split(id, dim, &segments)` (a no-op on one card;
     `burn_tt::tp::place_split` for loaders, `Llama::place_split` called by `for_inference` between fusing and
     storing); a product of a replicated row (<= 32 rows) and a split weight into column views of a reserved
     whole-width tensor, gathered in one `exchange_many_into`; a transposed replicated table >= 4,096 rows (a
     tied head) dealt by row views (interleaved only: a table laid by column runs whole on both cards); every other
     op replicated. Refused by name: a split weight read by any other op, downloaded, split twice, read
     transposed or by > 32 rows; a gather the reserve cannot place. **The cross-card rules, enforced:**
     destinations are runs of a per-card reserve (`TT_TP_RESERVE_TILES`, 8,192 tiles of F32 and of BF16) never
     handed to the allocator; a freed run is a destination again only two exchanges on; a capture's runs are its
     trace's until released; a replay starts and ends with both cards idle. `Topology::TensorParallel`
     (`TT_TOPOLOGY=tp:0,1`), `tp::card_tp_engine` (the driver's `KmdOpener`) (both links found, sessions as every silicon engine's:
     `server::configure_session`). Gate `step292_tp_engine` (ttsim dual chip, 5 of 5): split products bit for bit
     the replicated weight's and the host's (1, 7, 32 rows; ragged segments; BFP8 parts); the tied head by row
     views against the whole product; the refusals; a traced chain replayed with new inputs; the two-exchange rule,
     **negative control** `tp::probe_reuse_at_once` with card 0 held by a long-`K` product (the consumer then reads
     card 1's next gather). Not in v1: planned L1 residency (refused unless 0), the profile mode, prefill chunks over
     32 rows.
     **v1's prediction:** products 2.90 ms (central), small ops 2.73 replicated, 97 gathers of whole `qkv`,
     `o`, `gate|up`, `down` rows and the logits: `qkv` and `gate|up` halves are 96 and 256 BF16 tiles (~200 /
     540 KB), `o` and `down` 32 (~68 KB); at queue mode's ~22 GB/s slope plus ~3 us that is ~12 / ~27 / ~6 us, ~51
     us a layer, ~1.25 ms a step: **~6.9-7.3 ms against 7.66**, at kill criterion 2's line. v2 removes the two big
     gathers (`silu(gate) * up` on alike splits, attention by head): back to ~6.0-6.3.
  3. Placement in `burn-tt` (`topology.rs`, beside `Topology::Cards`): a tensor's handle names per-card buffers and
     a placement (one card / replicated / `Split { dim, parts }`); a model-generic loader call
     (`burn_tt::place_split(param, dim)`); a tensor-parallel engine over `Mesh` routing by placement (product with
     `A` replicated and `B` split by `N` -> output split; elementwise on alike splits local; head-keeping reshapes
     local; RMSNorm / residual / a product's `A` gather first). Conformance must still match
     `expected-failures.toml` (one-card routing untouched).
  4. The decode step: products by `N`, attention by head (each card its heads' KV cache), small ops replicated, the
     head by vocabulary half, logits gathered, greedy pick on both cards (ties to the lower id). Captured as a mesh
     trace (`Mesh::begin_trace`): its exchanges' pieces must fit one loaded list (queue mode: 1,024 pieces).
     **Silicon (`e228f32`, cards 0 and 1, coordinator):** `silicon_tp_gather` 3 of 3 (traced chain 4.00 s, a card
     behind 4.51 s, split products 5.10 s): the barrier fix holds. `silicon_tp_decode` (run `1795983709`): the
     withheld gather **was reported, but after 83.7 s**, through Burn's `into_data` panic; the decode gate **was
     refused by name in a capture** (the `Chunk(32)` beside the two step traces): "no gather destination of 1536
     F32 tiles: 5056 of the reserve's 8192 tiles are free..." -- the chunk's `[32, 49152]` F32 logits gather (6 MiB)
     beside two kept traces' runs exhausted the fixed reserve.
   - [x] **Fixed (2026-11-29):** (1) the reserve is no fixed size: chunks grown as the work needs them
     (`TT_TP_RESERVE_TILES`, default 1,024 tiles, is the step; a gather's own size where more), both cards idle
     first and from the allocator's free space, never a capture's pool (`Session::empty_outside_pool`): eager
     work's runs plus each kept trace's own, each bounded by its gathers in flight and its held outputs. Traces do
     not share runs: a trace's outputs are held past its replays, and another trace's temporary in their slots
     would overwrite them. (2) `Session::sync` stops at the first unit that fails (the rest are reset anyway):
     waiting out each of 120 units' 1-s deadline in turn was the 84 s. (3) `generate::try_read` names a failed
     read (`try_into_data`), and the control prints the error it caught. step292 5 of 5 (a gather wider than the
     step grows the reserve; the traced chain grows it inside its capture), step291 15 of 15.
   - **Silicon (`97e8b43`, cards 0 and 1, run `1795984701`):** the reserve grew and the capture got past it;
     the decode gate was then **refused by name: "more pieces than queue::PIECES_MAX"**: a trace's exchanges
     outgrew one loaded list (1,024 pieces of 32 bytes, 512 entries). The withheld gather was reported after
     80.2 s, but the gate timed it from before the model's load: the 80 s were the load and the first capture
     (`download 803 ... an earlier device op failed`: the failure was found by an op's own sync).
   - [x] **Fixed (2026-11-29): one descriptor region, compact pieces, full transfers; the bound stated.**
     (1) A piece is 16 bytes (`queue::piece_words`: both `xy` in one word, offset and length in units of 16 in
     another), and entries and pieces share E1's 48 KiB from `queue::LIST` (`0x64000..0x70000`): the host puts
     the pieces after the entries and names where (`queue::PIECES_AT`); `queue::fits(entries, pieces)` is the
     one test, `32 * entries + 16 * pieces <= 49,152` (`PIECES_MAX` 3,070 with one entry, `MAX` 1,536 entries
     with none). (2) `mesh::pack` fills each transfer to `MAX_LEN` (a channel's run cut at a multiple of 64
     bytes where it crosses one, never below 2 KiB): `slot_ranges` no longer caps a run at half a transfer, so
     the 1.7B's 3-MiB F32 logits half is 25 transfers, not 48 (each a fixed cost) and ~33 pieces. (3) A capture
     whose exchanges would outgrow one list is **refused by name at the exchange that would**, before it is
     issued (`Mesh::run_exchange`: entries, pieces and the region named). (4) The control times from the park
     (`tp::probe_parked_at`), on the first 4 layers, parked at exchange 10, and asserts the report within 10 s.
     Gates (ttsim): `step290::a_list_of_many_pieces_runs_and_one_past_the_region_is_refused` (one entry of
     1,600 pieces, more than the old table, every piece moved; two of them refused before loading), the unit
     test `mesh::packing` (every byte once, in order; full transfers), step290 17 of 17, step291 15 of 15,
     step292 5 of 5, step299 4 of 4; firmware linted with and without `profile`.
     **The bound, a trace's list a sender** (bytes = `32 * entries + 16 * pieces`; entries scale with the bytes
     gathered, `MAX_LEN` each; pieces with the views a gather has, up to 8 a view, one a channel, plus a cut a
     transfer; `scratchpad` model of `pack`, F32 logits, BF16 activations, 8 channels):

     | model | v1 (every product gathered) | v2 (`silu * up` and attention by head) |
     |---|---|---|
     | SmolLM2-1.7B (24 layers) | 241 entries, 1,496 pieces: 30.9 KiB, **64%** | 169, 848: 18.5 KiB, **39%** |
     | Llama-3-8B (32) | 511, 2,182: 50.1 KiB, 104% (refused) | 383, 1,286: 32.1 KiB, 67% |
     | Qwen3-8B (36) | 543, 2,422: 54.8 KiB, 114% (refused) | 435, 1,450: 36.2 KiB, 76% |
     | 14B class (48, 5,120) | 150% | 98% |
     | 32B class (64, 5,120) | 241% | 153% (refused) |

     So the 1.7B fits either way, and an 8B fits as v2 (v1 is the stepping stone). Past ~14B, or v1 at 8B, the
     region is the limit, and the scaling step is **the list in GDDR**: the host writes a trace's entries and
     pieces once, to the sending card's GDDR, and E1 reads entry `n + 1`'s block while it waits for the doorbell
     after sending `n` (off the critical path when the next exchange is more than a GDDR read away, every decode
     gather), so the capacity is the GDDR's. Not built: no target model needs it yet. Prefill chunks (32 rows,
     one tile row) need the same list as a decode step; batch 32 too.
     **What the counts show for speed:** a decode row's gather moves whole tiles, 32 rows for 1 (BF16: the row
     is 64 of a tile's 2,048 bytes). v1 moves ~20 MiB a 1.7B step each way, ~0.9 ms at ~22 GB/s, and the F32
     logits 3 MiB more; v2 ~10.5 MiB. v2's prediction counts those bytes, and moving only the valid
     rows is the lever after it (a strided piece, or the product packing its row into a dense run).
  5. [x] **v1 bit for bit on silicon** (`a99b897`, cards 0 and 1, run `1795986110`): `silicon_tp_decode` (SMOKE
     entry, LONG 900 s): the 1.7B, performance contract, chat prompt (chunks of 32) and 16 greedy steps on cards
     0 and 1 against card 0 alone: **every logit row bit for bit**, tokens `[504, 3575, 282, 4649, 314, 7042, 30,
     2, 198, 2, 1, 9690, 198, 2, 198, 1]`; burn-flex F32's top-1 equal at **17 of 17** positions. The withheld
     gather (4 layers, parked at exchange 10) **reported 3.06 s after the park** (30.5 s with the load).
     `silicon_tp_gather` 3 of 3 on the new E1 image (3.95 / 4.65 / 5.10 s).
     **The corrupted-half control failed to bite:** `tp::probe_perturb_next_split` scaled card 1's first part by
     `1 + 2^-8` while it was F32, and the model then stores it BFP8 (dealt, then cast): the change rounded away in
     the 7-bit mantissas, the first logits row unchanged. **Fixed:** the part is doubled, a power of two, which
     survives every stored format (a BFP8 block's shared exponent moves by one, its mantissas unchanged). ttsim
     gate `step292::a_corrupted_half_changes_the_product_in_every_stored_format`: card 1's first part's columns
     exactly doubled and every other column bit for bit, stored F32 and stored BFP8 after it is dealt; step292 6
     of 6. Silicon rerun of the control pending.
  5. Gate `silicon_tp_decode` (silicon only, cards 0 and 1; `#[cfg_attr(not(feature = "silicon"), ignore = "model
     workload, ...")]`; a `SMOKE` entry in `xtask/src/silicon.rs`): tokens and logits bit for bit against the
     single-card step of the same contract, burn-flex at model scale (AGENTS.md); negative control: one exchange
     withheld (`Mesh::park_receiver`) is reported, not hung, and a corrupted half changes the tokens.
  6. Bench: the split step against the single-card step, same build, same day (`cargo xtask bench`). Decides kill
     criterion 2.
     **v1's bench (staged 2026-11-29):** `silicon_bench_models::traced_generation_stream_ceiling` runs over both
     cards unchanged with `TT_TOPOLOGY=tp:0,1` (`for_inference` deals the projections); `TT_GEN_CHUNKS=32` on both
     sides (v1 refuses products over 32 rows), `TT_GEN_PROMPTS=32`, ABBA, one build. **v1's prediction (before the
     run):** products 2.90 ms (the A/B midpoint), small ops ~2.6 (replicated; the single card's step is now
     7.54-7.58), gathers ~1.43 ms (a layer: `qkv` 192 KiB ~12 us, `o` 64 KiB ~6, `gate|up` 512 KiB ~28, `down`
     ~6, at ~22 GB/s and ~3 us fixed; the F32 logits' 3 MiB in 25 transfers ~0.18 ms) = **~6.9 ms (6.5-7.4)
     against ~7.56, central -9%**.
  7. **v2's parts, weighed by predicted gain (1.7B, 2026-11-29).** A gather's cost is mostly its bytes (whole
     32-row tiles for one row) at ~22 GB/s plus ~3 us; v1 and v2 both gather four times a layer, so v2 gains
     only bytes and the small ops it halves:

     | part | what it removes | predicted a step |
     |---|---|--:|
     | `silu(gate) * up` on alike splits | `gate\|up`'s 512 KiB gather becomes `silu*up`'s 256 KiB; `silu_mul` on half | **-0.29 to -0.35 ms** |
     | attention by head, each card its heads' KV cache | `qkv`'s 192 KiB becomes the context's 64 KiB; half the cache a card (scales) | -0.14 ms |
     | the head's pick on halves | the F32 logits' 3 MiB become a (value, index) pair a card | -0.17 ms |
     | the row form (valid rows only) | bytes: an upper bound of -1.1 ms on v1, -0.6 on v2 | **unknown: needs a meter** |

     The row form through E1 (a strided piece: a tile's row is two 32-64-byte runs, one a face pair) is a NoC
     request per run on each side: a `[1, 4096]` half is 256 requests against ~12 us of whole tiles, so it breaks
     even at ~47 ns a request, which nobody has measured; packing the row dense at the producer avoids the
     requests but makes the consumer read a row form. **Order:** `silu * up` first (the largest certain gain),
     then attention by head (the KV cache halved a card is the scaling win), then the head's pick; the row form
     after a meter of E1's small-request rate (measure before building). Striping a gather over both links
     (above) halves the byte time whichever is built.
  8. [x] **v2 part 1 built (2026-11-29): results held split, gathered when read whole; `silu * up` on alike
     splits.** `burn_tt::tp`: a split product's result is `Placed::Pending` (each card's columns of its whole-width
     tensor), gathered (one exchange, `TpEngine::gather`) only when an op reads it whole: an op's ids are mapped
     before it does any work, so `each` gathers what it was refused and runs the op again; a product's `A` and
     `B`, downloads and `place_split` gather first; a capture gathers everything at its start and end, so no
     trace leaves a result its replays would not complete. An element-wise op (`eltwise_blocks_as`,
     `eltwise_op_as`, no third operand) on blocks of split results whose cards' columns lie at the same places
     in each block runs on each card's columns into a new split result
     (`Session::eltwise_blocks_into`, a view of a reserve run) with no exchange; `silu(gate) * up` on the split
     `gate|up` is one. Anything else gathers first, still bit for bit. The model's `gate|up` product is F32 (its
     `silu_mul_as` rounds once to BF16), so v1 gathered 256 F32 tiles a card (1 MiB) a layer there; v2 gathers
     `silu * up`'s 128 BF16 tiles (256 KiB) as `down`'s `A`: **~-0.9 ms a step predicted at ~22 GB/s**
     (24 x ~37 us), more than the table above assumed. **v1 kept behind it:** `TT_TP_GATHER=at-once`
     (`tp::probe_gather_at_once`) gathers at the product, as before; delete it, and its row in
     failed-approaches if v2 loses, once v2 measures better. **The reuse rule holds for lazy gathers**: a
     destination is allocated (and the rule counted) at the product, and its gather comes then or later.
     Gates (ttsim): `step292::silu_times_up_on_alike_splits_stays_split` (the chain `gate|up`, `silu * up`,
     `down` bit for bit one card's, eager, in both modes: no exchange until `down`'s `A` in v2, the product's own
     in v1; a block one tile column off runs whole, gathered first, bit for bit); mutation (every card's block
     at its block's first column) fails it; the traced chain and the tied head now gather when read; step292
     7 of 7, step291 15 of 15.
     **Silicon (`4a316d0`, cards 0 and 1, coordinator):** `silicon_tp_gather` 3 of 3; `silicon_tp_decode` 2 of 2,
     every logit row bit for bit one card's (484 s; v1 at `7925d8e` 598 s, the same tokens, burn-flex top-1 17 of 17,
     the doubled-half control biting); the withheld gather reported 3.0 s after the park. **Bench pending:** ABBA A /
     V1 / V2 / V2 / V1 / A (`traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`; V1 =
     `TT_TOPOLOGY=tp:0,1 TT_TP_GATHER=at-once`, V2 = `TT_TOPOLOGY=tp:0,1`), predicted ~7.56 / ~6.9 / ~6.0 ms.
  8b. **The bench: kill criterion 2 fails for v1 and part 1 (2026-11-30, coordinator).** ABBA at `4a316d0`
     (part 1), `traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`, release, cards 0 and 1, the
     performance contract, every run's token digest `15722c463ea4d37f` (bit for bit one card's). Decode step median
     (p10 / p90), prefill:

     | arm | run | step ms | prefill ms |
     |---|---|--:|--:|
     | one card | `1795996025` | 7.543 (7.536 / 7.548) | 14.62 |
     | part 1 | `1795996200` | 9.972 (9.949 / 10.006) | 19.37 |
     | v1 (`TT_TP_GATHER=at-once`) | `1795996432` | 11.308 (11.292 / 11.314) | 21.91 |
     | v1 | `1795996666` | 11.337 (11.312 / 11.435) | 21.90 |
     | part 1 | `1795996899` | 10.036 (10.019 / 10.113) | 19.25 |
     | one card | `1795997131` | 7.724 (7.608 / 7.780) | 14.72 |

     Pooled: one card ~7.63, v1 ~11.32, part 1 ~10.00 ms. Part 1 saves ~1.32 ms over v1 (predicted ~0.9), but v1
     was predicted 6.9-7.3 and is 11.3: **the prediction missed by ~4 ms, and two cards are ~31% slower than one.**
     Kill criterion 2 fails for v1 and part 1 as they stand. It kills neither tensor parallelism (the goal's rule)
     nor the remaining parts by itself: **the step is decomposed before any more v2 work** (measure before guessing):
     (a) the two cards' compute alone (the step's trace replayed with every exchange a no-op, results wrong, a
     meter-only probe), (b) E1's trace rings over one replay (each exchange's pieces and bytes, NoC-in, wire, NoC-out,
     and each card's wait at it), (c) the per-op device time on each card in the profile mode.
     **Built: item 12.**
  9. [x] **v2 part 2: attention by head (design 2026-11-29, before building; built 2026-11-29, below).** Today `qkv`'s split result is gathered
     whole when RoPE reads it: F32 `[1, 6144]`, 96 tiles a card (384 KiB) a layer. By head, nothing of `qkv` is
     gathered: RoPE, the cast of `v`, the cache's writes and attention run on each card's heads, and the first gather
     is attention's context as `o`'s `A`, F32 `[1, 2048]`, 32 tiles a card (128 KiB).
     - **Prediction (big-bet rule):** at ~22 GB/s plus ~3 us a gather, 384 KiB is ~20.5 us and 128 KiB ~9 us: **-11.5
       us a layer, ~-0.28 ms a step** (-0.2 to -0.35) against part 1, under the performance contract, bit for bit one
       card's. RoPE and attention on half the heads gain ~nothing (a head a unit already, 32 heads under 120 units).
       **GDDR:** the KV cache halves a card (the 1.7B at 2,048 positions: 400 -> 200 MB a card; an 8B's 32 layers of 8
       KV heads of 128: 268 -> 134 MB), which is what scales a model or a context past one card.
     - **Kill:** the split step not at least 0.14 ms (half the prediction, ~1.9%) faster than part 1's in an ABBA the
       same day: the by-head forms (RoPE, cast, attention, the batched products) are deleted and a failed-approaches
       row added; the cache's placement by heads stays only if the capacity use wants it (a separate decision).
     - **Placement by heads.** `deal` rounds each segment's half up to a tile column; by head it rounds up to a
       *unit* a segment: `q`'s `groups * head_dim` (a key/value head's query heads stay with it), `k`'s and `v`'s
       `head_dim` (`Engine::place_split` takes `(width, unit)` segments; `burn_tt::tp::place_split` keeps units of
       32). The KV cache (position-major `[max_len, kv_heads * head_dim]` a layer) is placed by heads when it is made
       (`FixedCache`, a model-generic call: each card holds its heads' columns only, a narrow tensor: half the GDDR).
     - **Split forms** (each where its operands are split alike, else gathered first, bit for bit either way):
       RoPE (`Session::rope_into`, each card's heads into its columns of a destination), the cast of `v` (an
       element-wise op into a destination), the cache's writes (`scatter_rows_into` / `scatter_rows` on each card's
       part with its columns of the row), decode attention (`Session::attention_rows_into`: each card the items
       whose `k`/`v` blocks are in its part, rebased; the context held split, gathered as `o`'s `A`). A prompt
       chunk's composed attention (batched `Q K^T`, `softmax_rows`, batched `P V`, the context's copy) runs each
       product on both cards with every item, an item whose block is the other card's pointed at a block of its own
       part (its rows garbage): a result valid in each card's items' rows, never gathered; the context's copy
       makes it a column split again. Any other reader of the cache or of such a result is refused by name.
     - **Built (2026-11-29), ttsim-gated, silicon unrun.** *Placement:* `Engine::place_split(id, dim,
       &[(width, unit)])` (a unit whole tile columns, a multiple of 32, a segment a whole number of them;
       the rest refused by name: `tp::check_units`; `tp::deal_units`), `burn_tt::tp::place_split` keeps
       units of 32, `place_split_units` for loaders; `Llama::place_split` deals `q` by `groups head_dim`
       and `k`/`v` by `head_dim` (tile columns where `head_dim` is not whole tiles). `Engine::place_heads`
       / `burn_tt::tp::place_heads(tensor, head_dim)`, called by `FixedCache::zeros_batched_in` for a
       position-major cache (model-generic; nothing on one card, under `at-once`, or for a single head):
       each card a narrow `[positions, its heads' columns]` tensor (`TpEngine::probe_parts`). *Split
       forms* (each `None`, so gathered first, where not split alike): RoPE (`Session::rope_into`,
       `tensor::rope_blocks_into`), the cast of a block (`Session::cast_block_into`, `v` to a BF16
       cache), a block copy of a split result or of rows a card (`Session::copy_blocks_partial`,
       `tensor::copy_blocks_with`: moves cut where the cards' columns meet; a decode step's `v`
       copied out of `qkv` eagerly, the chunk's context), the cache's writes (`scatter_rows_into`,
       and the copying `scatter_rows` as a copy of each part then its rows; the values replicated or
       split with each card's part's columns its own, else gathered first), decode attention
       (`Session::attention_rows_into`, `attention::attention_rows_into`: each card the items whose
       keys and values are in its parts, rebased; the context `Pending`, its columns the union of
       its items' outputs; more than 32 output rows, sinks, an item straddling or split between the
       cards, and two cards' output columns meeting refused by name), a prompt chunk's batched
       products over the cache (every item on both cards, the other card's re-pointed at the
       part's first columns; `Placed::Rows`, a card's own items' rows valid, never gathered),
       `softmax_rows` over rows a card (row by row on each card), and the context's copy out of
       them (a column split again). `copy_into` between caches placed alike (a capture's
       write-back, `SharedStateTraces::write_state`). Refused by name: any other reader of the
       cache (download, element-wise, reduction, `slice_rows`, so `write_state_block`'s tile-row
       path and batched generation's) or of rows a card (`repack` too: a chunk not whole tiles).
       `at-once` places no cache by heads and runs no split form.
       *Gates* (`step292`, ttsim dual chip, 13 of 13): `decode_attention_by_head_is_one_cards_bit_for_bit`
       (8 heads/8 KV, 8/4 (GQA), 6/3 (odd KV count) of 64, a position-major cache of 64: three eager
       steps and a trace's capture plus three replays with new inputs, every output bit for bit the
       same layer replicated; one exchange a step, the context; each card's cache part its heads'
       columns); `a_prompt_chunks_attention_by_head_is_one_cards_bit_for_bit` (a 32-token chunk's
       composed attention then two decode steps, the three shapes; one gather a chunk, two with GQA,
       where `q` copied a head a block of 32 rows is more than one tile row and is gathered first);
       `rope_by_heads_stays_split` (1 and 32 rows, bit for bit one card's and the host's on integers,
       no exchange; heads that straddle the cards' columns gathered first);
       `a_bf16_cache_by_heads_is_one_cards_bit_for_bit` (BF16 rows written in place and copying,
       attention over them); `at_once_keeps_every_split_form_off`; `a_cache_by_heads_is_read_by_its_ops_alone`
       (download, element-wise, reduction, row slice of the cache and an element-wise op and a
       download of a chunk's rows refused by name; a head of 48 refused; a decode step after).
       **Negative control:** `tp::probe_heads_at_part_start` (every card's heads rebased to its part's
       first column) fails the decode and chunk gates. Unit test `tp::tests::segments_are_dealt_whole_units_first`.
       step291 15 of 15, step299 4 of 4.
     - **Open:** silicon: `silicon_tp_decode` (now with the cache by heads, BF16 RoPE and cast by heads,
       which ttsim cannot pack) and `silicon_tp_gather` on cards 0 and 1; then the ABBA against part 1
       (kill above). The chunk's GQA query copy (more than one tile row) gathers `q` (prefill only);
       a split form into rows a card would remove it. Decode attention that does not fit one op (the
       composition over a long cache, its context a `repack`) and batched generation's
       `write_state_block` are refused by name with a cache by heads. No performance claim yet.
  10. [x] **The meter of E1's small-request rate: the row form by strided pieces killed (2026-11-30).**
     `silicon_bench_eth_hop::ping_pong_pieces` (ttsim twin `step290::a_ping_pong_of_strided_pieces_round_trips`),
     run `1795995944` at `0c3d208`, cards 0 and 1, 2 of 2: **~430 ns a strided piece** (slopes 430.7 / 431.5 ns at 32
     / 64 bytes), flat over 32-256 pieces; one transfer of the same bytes 1.40-2.06 us, 256 pieces 111 us. Predicted
     40-80 ns; the decision line was ~47 ns: ~9x over it, so **strided pieces are not built** (failed-approaches row).
     Where it goes: E1 is not waiting a piece (`noc_issue` keeps up to 64 requests in flight and drains once), it is
     E1's software a request on each side (the descriptor's L1 reads and checks, the NIU command's registers, the
     descriptor copied into the stage and sent, then parsed again by the receiver), ~290 E1 cycles a side. **What
     remains of the row form:** the dense row packed by the producer (the product writing its valid row into a dense
     run that one transfer moves, the consumer reading a row form), weighed after the step's decomposition (below).
  9b. [x] **The model's route by head, fixed (2026-11-30).** Silicon run `1795995621` (`0c3d208`, parts 2 and 3):
     `silicon_tp_gather` 3/3, the withheld gather reported, but **`the_split_decode_is_one_cards_bit_for_bit` refused**
     at the prompt chunk's `SCALE_MASK_FILL` (`0x1f5`) on a chunk's rows a card: where `softmax_rows` does not take
     the shapes (its `Auto` leaves a row that fits one pass to the composition), Burn's attention composes the softmax
     (scale and mask, row maximum, `SUB_EXP`, row sum, `DIV`), which part 2's hand-built gates never routed. **Fix:**
     row-local forms (`TpEngine::row_op`): an element-wise op on whole rows and a reduction along a row run on each
     card's buffer where an operand holds a chunk's rows a card, the result the same rows (every such operand the
     same rows and as tall as the result; a reduction over rows, a block not whole rows, a download: refused by
     name; a `Rows` result cannot be gathered: it is many tile rows, past the one-tile-row reserve). **Gate on the
     model's own route:** `step292::the_models_own_route_by_head_is_v1s_bit_for_bit` runs Burn's Llama (two layers
     of 8 query and 4 KV heads of 64, a tied 4,160-row head, F32: ttsim packs no BF16) through `TracedGenerator` on the
     ttsim engine: a 40-token prompt (two chunks) and three greedy steps, every logit row by head bit for bit v1's
     (`at-once`). Negative controls: heads rebased to each part's first column changes the logits; the row forms off
     (`tp::probe_no_row_ops`) reproduces silicon's refusal (`0x1f5`, "attention by head"). With 4 KV heads (one a
     card) the rebase control was blind: two heads a card are needed. step292 18/18, step291 15/15, step299 4/4.
  11. [x] **v2 part 3: the greedy pick on vocabulary halves (design 2026-11-29, before building; built below).** The tied head
     leaves the logits `[1, vocab]` F32 held split; `argmax_row` reads them whole, so the step gathers the 1.7B's
     ~3 MiB a card (49,152 columns). Split: each card's argmax over its own columns as one *partial* of
     `crate::sfpu::select` (best key and its index, the index counted from the card's first column, so the row's
     own), written into its tile of a two-tile reserve destination; one exchange of that tile a card; then on both
     cards the argmax's own choice over the two partials: the same order (key, then the smaller index), so the
     single card's id bit for bit (ties to the lower id, the first NaN, `-0` = `+0`) and the same on both cards,
     replicated I32 `[1, 1]`, no host round trip. Logits not held split (v1 `at-once`, a gathered head, more than 32
     rows) take the old path. **Traces:** a decode step's trace outputs its logits and its token; `end_trace`
     gathered every split result, so the pick saved nothing there. A trace's split outputs are now left split and
     re-split after each replay (the replay rewrites each card's columns only), gathered only when read
     (`decode`/`prefill` reading logits, a sampler's ops), so greedy `generate_tokens` gathers no logits.
     - **Prediction (from item 7):** -0.17 ms a step (the F32 logits' 3 MiB in ~25 transfers at ~22 GB/s) replaced
       by one 4 KiB exchange a card (~3-5 us) plus two small ops a card (the choice over two partials).
     - **Kill:** less than 0.08 ms faster than part 2 in an ABBA the same day, or the pick not bit for bit one
       card's: deleted, with a failed-approaches row.
     - **Built (2026-11-29), ttsim-gated, silicon unrun.** No new kernel: `tensor::argmax_partials_from` (the
       partials' indices counted from a first column), `tensor::argmax_partial_into` (a row's partials chosen
       among as one partial into a given tile), `Session::argmax_partial_into` / `argmax_of_partials`
       (`argmax_row` now composes the same pieces, its jobs unchanged; step211 7 of 7). `TpEngine::argmax_row` on a
       row held split (`split_argmax`; F32, at most 32 rows, any column ranges a card): a partial a range into a
       reserve destination of one F32 tile a range, one exchange, the choice on both cards; else the old path.
       `end_trace` no longer gathers: a capture's split results stay split, split again after each replay
       (`split_outputs`), gathered when read (`run_generic_trace`'s outputs, any op). *Gates* (`step292`, 16 of
       16): `the_greedy_pick_on_a_split_row_is_one_cards_bit_for_bit` (`probe_split_row`: each card its columns,
       the other's NaN; 25 crafted and random rows at 4,209 (ragged) and 4,096 columns, one row and 13 at once,
       and a half past one choice's partials (131,239 columns): the single card's id, which is the host's; one
       exchange, the row still split after); `the_greedy_pick_on_a_tied_heads_logits_is_one_cards_in_a_trace`
       (a ragged tied head: eager, one exchange with the logits freed; captured with one exchange, four replays
       with new inputs, the id one card's, the logits gathered only in rounds that read them and this replay's;
       `at-once` the old path). **Negative control** `tp::probe_split_pick_local` (each card counting from its
       own first column) fails the cross-half tie, card 1's best and a NaN in card 1 alone. step291 15 of 15,
       step299 4 of 4.
     - **What a step saves:** greedy `generate_tokens` (the bench's `traced_generation_stream_ceiling`) reads the
       token alone, so its step gathers no logits (the 3 MiB a card): one 4 KiB exchange instead. A replay whose
       logits are read (`decode`, `prefill`, a sampler) gathers them after the replay, eagerly (before: inside the
       trace), plus a reload of the trace's list. **Open:** `silicon_tp_decode` and the ABBA against part 2 (kill above); no
       performance claim yet.
  12. [x] **The step's meter (built 2026-11-30, ttsim-gated; silicon staged).** Measure before guessing: where the
     split step's time goes, the exchanges against the compute. Nothing here changes a result or a default.
     - **(a) Compute alone:** `burn_tt::tp::probe_no_exchanges` (`TT_TP_EXCHANGES=none`, read by the engine;
       `#[doc(hidden)]`, process-wide, **results wrong, never for real work**): every gather from then on is the
       exchange's op alone (`Mesh::null_exchange`: its entries met at once, no E1 transfer, no wait for the other
       card, the op and its barrier kept), so a trace captured under it replays the step's compute with the
       exchanges taken out in place: `step - step(no exchanges)` is what they cost. The greedy pick's partials
       (one tile a card) stay real: the next token indexes the embedding, whose bound check would refuse a stale
       id. Tokens are not checked in that arm.
     - **(b) The exchanges, one replay of the step:** each capture records its exchanges
       (`tt_kernels::mesh::ExchangeRecord`, `MeshTrace::exchanges`): card 0's op label when enqueued, and per
       sender the transfers, pieces, the entries' bytes and the sent tensors' slot bytes. The engine labels each
       gather's exchange op `tp gather: <what made the result>[, read by <the op that read it whole>]`
       (`product 1x2048x6144`, `attention by head`, `element-wise of product ...`, `the greedy pick's partials`;
       interned, so the profile mode's tables carry it too). `Mesh::replay_metered` runs one replay with every
       E1's trace ring on, reading each sender's `SENT` before and after: a sender numbers its transfers in
       order, so exchange `i`'s are the next `transfers[s]` after exchange `i - 1`'s (`MeteredReplay::numbered`
       checks the count). `MeteredReplay::spans` joins the rings by those numbers: on the sender's E1 the pieces'
       reads (NoC-in), the data and record latched (wire), the rest until the acknowledgement (`remote`: flight,
       landing, NoC-out, signal, ack), the gaps between an exchange's transfers and its span; on the receiver's
       landing, NoC-out and the signal; and the sender idle between exchanges. Each span is within one E1's
       counter (the four are not aligned); a card's wait at the exchange op is on Tensix, so it is (c)'s.
       **Capacity:** a ring holds 1,024 events (five a transfer on a sender, four on a receiver): v2 as it stands
       (~169 transfers a sender a step, the plan's bound table) fits; v1 (~241) fills the sender's after ~204
       transfers, and the exchanges past it are reported unrecorded (`Mover::take_trace_prefix`), never as zero.
       `burn_tt::tp::probe_exchange_meter(device, on)` arms it (each trace's last replay kept, by name).
     - **(c) Per-op device time on each card:** the profile mode now works on `TpEngine` (it did not: the
       `Engine` default refused it): `Engine::profile_mode_cards` / `profile_reports` (and
       `burn_tt::profile::{profile_mode_cards, profile_reports}`) put both sessions in it, both idle first;
       `TT_PROFILE=<dir>` writes each card's `<dir>/chip<N>/` at detach; trace names and replays by each card's
       session trace. Each exchange op is its own label (`tp gather: ...`), so its span is the card's wait for
       the other card's half (bell to arrival, plus the op's ~1.15 us). Mesh exchanges and replays already
       issue both cards before either syncs (`defer_sync`); unrun on silicon since. ttsim refuses the profile mode.
     - **The bench:** `silicon_bench_models::traced_generation_stream_ceiling` over two cards prints, after each
       prompt's timed generations, one untimed generation's meter, for each step trace it replayed
       (`MEASURE ..., Step(<len>), tp exchanges, card <s> sends, <kind>: ...` a kind, then `all`), and under
       `--profile` each card's most-replayed step by label (`MEASURE ..., profile card <c>, Step(<len>),
       <label>: ...`: the top 12 and every `tp gather` label). `TT_TP_EXCHANGES=none` adds
       `, no exchanges (timing only)` to its keys and skips the token check.
     - **Gates (ttsim):** `step292::the_step_meter_records_each_exchange_by_what_made_it` (Burn's Llama, TINY, on
       the model's route as `the_models_own_route_by_head_is_v1s_bit_for_bit`: in v2 and v1 the step trace holds
       the exchanges TINY's dimensions predict, in order, by label, each sender's entries moving exactly its
       tensors' slot bytes, `SENT` advancing by exactly the records' transfers over each of 3 replays; ttsim has
       no E1 counter, so no rings); `step292::the_no_exchange_probe_replays_the_step_without_its_transfers` (the
       same labels, every exchange zero transfers, neither sender sends, the logits no longer v1's; **positive
       control:** the probe off, v1's bit for bit); unit tests `mesh::meter` (two transfers' stages summed across
       a receiver counter's wrap, gaps and idle; a missing event leaves its exchange and the rest unrecorded,
       never zero; a misnumbered replay reported). step292 19 of 19, step291 15 of 15, `mesh::` unit tests 5 of 5;
       the silicon benches compiled (`--features tt-tests/silicon`).
     - **What the gate's route showed (TINY, F32, ttsim):** `gate|up` is gathered whole every layer (F32
       `silu * up` runs `eltwise_blocks`, which has no split form; the performance contract's
       `eltwise_blocks_as` has), and the tied head ran whole on both cards (no logits gather, no pick exchange).
       Whether the 1.7B's route does either on silicon is the meter's first reading (the `tp gather` labels).
     - **Prediction to check (before the run; the coordinator's reading):** the gathers' bytes at ~9-13 GB/s
       (whole 32-row tiles for one row; each vectored transfer's NoC-in, wire and NoC-out in series, one transfer
       at a time a sender) dominate. At HEAD (parts 1-3, the performance contract) a sender moves ~0.54 MB a
       layer (the context 32 F32 tiles, `o` and `down` 32 BF16, `silu * up` 128 BF16, slot headers included),
       ~12.9 MB a step in ~169 transfers: **~1.0-1.4 ms of byte time plus ~0.3-0.5 ms fixed (~96 exchanges)**;
       the compute alone (a) ~5.6-5.9 ms (products halved 2.90, small ops ~2.6-2.7 replicated, ~96 exchange ops
       ~0.11). So `step(v2) - step(none)` ~1.3-1.9 ms, the senders' summed spans about that, at 9-13 GB/s on
       the senders' spans, NoC-in and NoC-out the largest stages. **The reading is wrong if:** step(none) > 7.0 ms
       (the compute did not halve: the gap is not the exchanges; the profile's top labels say where), or the
       senders' summed span is under half of `step(v2) - step(none)` (the exchanges cost waits and skew, not
       bytes: the profile's `tp gather` spans say on which card).
     - **Staged silicon commands** (cards 0 and 1; same build, one day; `cargo xtask bench` builds release):
       ```text
       # A: one card                      (V2: HEAD's split step, the meter after each prompt)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       # N: the compute alone (timing only)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_EXCHANGES=none \
         cargo xtask bench --release --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       # in the order A, V2, N, N, V2, A; then V1 and V1+N (add TT_TP_GATHER=at-once) for part 1's shape;
       # then V2 and N once each with --profile (each card's per-op step, the exchange ops' waits)
       ```
       Each V2/V1 run prints `MEASURE ... decode step` (the arm's step), `TOKENS ...` (V2 and V1: the single
       card's digest), the meter's `tp exchanges` lines (per kind and sender: exchanges, transfers, pieces, KiB,
       span = NoC-in + wire + remote + gaps, receiver landing / NoC-out / signal, GB/s; `all`, with the sender's
       idle between exchanges); N prints the same with every transfer gone but the pick's; `--profile` adds the
       `profile card <c>` lines and writes `target/silicon/profile/<stamp>/<test>/chip0` and `chip1`.
  13. **The meter's reading (2026-11-30, coordinator, `ff4af98`, cards 0 and 1, release, performance contract,
     `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`): the compute did not halve.** `silicon_tp_decode` 4 of 4 (parts 2 and 3,
     attention by head and the pick on halves, bit for bit on silicon). Every real arm's token digest
     `15722c463ea4d37f` (one card's). Decode step medians:

     | arm | runs | step ms |
     |---|---|--:|
     | A, one card | `1796001245`, `1796002306` | 7.563, 7.551 |
     | V2, split (HEAD) | `1796001415`, `1796002082` | 9.211, 9.459 |
     | N, `TT_TP_EXCHANGES=none` (compute alone) | `1796001639`, `1796001861` | 8.017, 7.953 |
     | V1 (`at-once`) / V1 + N | `1796002475` / `1796002707` | 11.430 / 7.825 |

     The exchanges (V2's meter, card 0 a step): span 1,478 us (NoC-in 446, wire 236, remote 737, gaps 60), the
     receiver's NoC-out 409, the sender idle 6,234; V1's span 1,791. **Item 12's prediction (N 5.6-5.9 ms) is wrong
     by its own rule (N > 7.0).** Profiles (`Step(64)`, V2 `1796002935`, N `1796003511`, one card `1796005006`, each
     `chip0`/`chip1`): one card replays in 7,654 us, products 5,064 (2,044 MB at 404 GB/s), the rest 2,635 (152
     ops), barriers 1,643; N's card 0 7,887, products 4,527 (1,168 MB at 258 GB/s; `B` 1,016 MB, exactly half), the
     rest 3,402 (296 ops, ~250 us of null exchanges), barriers 1,237. The replicated small ops did not change
     (`rms_norm` 878 / 844, rope 883 / 796, attention 654 / 654 us). A layer's products, one card against a card
     of N:

     | projection | one card | a card of N |
     |---|---|---|
     | `qkv` | one product, 120 units, 14.16 MB, 25.7 us | **three products** (`q`, `k`, `v` parts) on 32 units, 7.08 MB, 41.6 us |
     | `o` | 64 units, 4.72 MB, 14.8 us | 32 units, 2.36 MB, 13.0 us |
     | `gate\|up` | one product, 120 units, 37.75 MB, 69.0 us | **two products**, 120 units, 18.87 MB, 61.8 us (barrier 16.8) |
     | `down` (streamed) | 64 units, 18.87 MB, 55 us | 32 units, 9.44 MB, 33.5 us |

     plus two new "packed row" ops (4.9 / 6.7 us a layer): ~162 us a layer a card against ~164 on one card.
     **Halving the weights bought nothing**, for three reasons: (1) a half-width product gets fewer units, and a
     decode product is bound by each unit's reads, not by GDDR (corrected by 13d from these same profiles: `qkv`
     and `o` read their `B` ahead, 97-100% of it, so a unit's span is its `K` chain and the op's fixed costs, not
     its reads; only `down` reads most of its `B` in its span); (2) a fused weight's segments run as separate
     products, each with its own fixed costs; (3) a product's barrier and control costs do not shrink with its
     bytes. The link (~1.3-1.5 ms a step) is second; the replicated small ops (~2.6 ms) are a floor at batch 1.
     Next: 13a (one product per projection a card), then 13b / 13c (written up, owner's call).
  13a. **One product per projection a card (2026-11-30).** `place_split` dealt a fused weight into one part
     per segment per card, and `TpEngine::product` ran one product per part into its column view: three `qkv`
     products and two `gate|up` products a card a layer. Each card now holds its shares as **one weight**
     (`[q_c | k_c | v_c]`, `[gate_c | up_c]`) and runs **one product per projection**, as one card does.
     Bit for bit unchanged: each output column's `K` sum is its own whichever columns share a product.
     - **Prediction (before building):** one card's `qkv` (14.16 MB, 25.7 us) and `gate|up` (37.75 MB, 69.0
       us) at half the bytes on as many units: ~13-15 us and ~35-40 us a layer against 41.6 and 61.8 now:
       **~-50 us a layer, ~-1.2 ms a step** (V2 ~9.3 -> ~8.1 ms, N ~8.0 -> ~6.8). **Kill:** less than half
       of that (0.6 ms) in N on silicon: deleted, with a failed-approaches row.
     - **Built (2026-11-30), ttsim-gated, silicon unrun.** A card's output columns are not contiguous in the
       whole-width result (`q_c` at 0, `k_c` at 2,048, `v_c` at 4,096), so the product writes runs:
       `Session::matmul_dram_into_runs(a, .., b, .., into, runs)` builds the jobs of the product into a stand-in of
       its own shape over `into`'s slots, then `tensor::scatter_one_row_into_runs` cuts each `SCATTER` of the
       stand-in where its columns cross from one run to the next and names `into` at each piece's own columns
       (a K-blocked product's partial reloads mapped alike); any other record naming the result, a scatter of
       more than one tile row, or a column left unwritten is refused by name. The same jobs, units and deal as
       the product into a tensor of its own; the graph and the capture see `into` written (one allocation).
       Chosen over a local destination with a column map in `Pending`, which would have cost a copy op a
       projection to place a card's own runs and a column map in every split form (RoPE, the cast, the cache's
       writes, attention). `place_split` copies a card's parts side by side into one tensor (one `copy_blocks`
       a card; a part off a tile column, or ragged but not at the tensor's end, refused by name); casts run once
       a card; the tied head's row views are one run. `TT_TP_GATHER=at-once` (v1) unchanged: its `Pending` is
       the same runs, gathered at once.
     - **Units (the planner, unchanged):** a decode capture spreads over every tile (`Spread::All`, 120), and a
       one-row product with `K` >= 32 tiles and a packed `B` takes `THIN_STREAM_UNITS_BF16` = 96 own units plus
       the idle units that read ahead. One card's `qkv` (192 tile columns) and `gate|up` (512) and a card's
       concatenated `qkv` (96) and `gate|up` (256) all get those 96 (+ prefetching) units: the busiest unit reads
       one column of `qkv` (one card: two) and two or three of `gate|up` (one card: four or five). Before, each
       of `q_c`, `k_c`, `v_c` was a 32-column product on 32 units and `gate_c`, `up_c` two 128-column products.
       The measured block choice (`measured [m,k,n] ... chosen` in the bench) is the half-width shape's; silicon
       prints it.
     - **Gates (ttsim):** `step292::a_fused_weights_card_runs_one_product` (three segments, two, a ragged last
       one, segments dealt by heads; 1, 7 and 32 rows): in a trace card 0 runs as many ops for the product over
       the dealt weight as over the weight replicated (one product, not one a segment), its replays with new
       inputs one card's and the host's bit for bit; **negative control** `tp::probe_parts_one_tile_off` (each
       card's second part written one tile column on) changes the product.
       `step299::a_product_into_runs_of_columns_is_the_product` (every case: fractions against the whole product,
       integers against the host, out-of-order runs with a ragged last one, the other columns untouched; a BF16
       result on silicon; refusals by name). Mutation: the pieces written at the stand-in's columns fails both.
       step292 20 of 20 (the model's own route, the meter's two gates, the doubled-half control on the
       concatenated parts), step291 15 of 15, step299 5 of 5.
     - **Staged silicon** (cards 0 and 1, one build, one day; then the kill above on N):
       ```text
       cargo xtask silicon --release --device all --filter silicon_tp_decode
       cargo xtask silicon --release --device 0 --filter step299_column_views
       # ABBA A / V2 / N / N / V2 / A, item 12's commands:
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_EXCHANGES=none \
         cargo xtask bench --release --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       # then N once with --profile: each card's qkv and gate|up one product a layer, their us and units
       ```
     - **Silicon (2026-11-30, coordinator, `c1e76a4`, cards 0 and 1, release, performance contract,
       `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`): KEPT.** `silicon_tp_decode` and `step299_column_views` 7 of 7 pass;
       conformance at `c1e76a4` (ttsim) 3,025 run, 2,973 passed, 52 expected failures, 0 unexpected. Decode step
       medians: A (one card) `1796007707` 7.586, `1796008779` 7.553 ms; V2 `1796007883` 8.386 (exchange span
       1,502.7 us), `1796008552` 8.359 (1,499.9); N (`TT_TP_EXCHANGES=none`) `1796008107` 7.091, `1796008329`
       7.008. Every V2 digest `15722c463ea4d37f` (one card's). Against `ff4af98` (V2 9.21 / 9.46, N 8.02 / 7.95):
       **V2 -0.96 ms, N -0.94 ms**, predicted -1.2, kill below 0.6: kept. Profiled N (`1796008950`, `Step(64)`, card
       0): the replay 6,876 us, products 3,363 us at 340 GB/s (was 4,527 at 258); `qkv` one product on 96 units
       22.3 / 25.5 us (was three, 41.6), `gate|up` one product on 120 units 29.3 us (was two, 61.8); `o` 12.9 us and
       `down` 32.8 us, each on 32 units (unchanged: 13b / 13c's case, now item 14). Two cards are still ~0.8 ms
       slower than one (8.37 against 7.57): the exchanges ~1.5 ms a step, the compute alone ~0.5 ms faster than
       one card.
  13b. **Narrow-`N` decode products on all units (`o`, `down`): written up, not built; the owner's call.** A card
     of N runs `o` (`[1, 2048] @ [2048, 1024]`) and `down` (`[1, 8192] @ [8192, 1024]`) as 32 tile columns, a
     column a job, so on 32 units (13.0 / 33.5 us a layer); one card's whole `o` and `down` have 64 columns, on 64
     units (14.8 / 55 us). More units for the same columns means cutting each column's `K`.
     - **History** ([failed-approaches](../learnings/failed-approaches.md) "Split-K", [the
       proposal](../proposals/split-k-and-flash-decode.md)): split-K was parked at ~0.2 ms a 1.7B step (F32 weights,
       one card, `down` alone qualifying); its bit-for-bit form, **a column's `K` chain handed between two units**
       (`1792686180`), was built as two ops (the second continuing the chain after a barrier) and lost (16.88 ->
       17.07 ms): the halves' reads shared GDDR in `down`'s span, and `qkv` started later. No in-op wait between
       units exists: every cross-unit order today is op, barrier, op ([dataflow-compiler](../learnings/dataflow-compiler.md)
       §6 lists split-K as a different contract, opt-in by name).
     - **What the contracts allow:** a column's `K` sum is today one FP32 chain in `Dst`, ascending tiles (a
       streamed `K`'s chunks reload their partials into `Dst`, `Combine::L1Halves`: the order is the chain's).
       ADR 0005: a schedule chooses only among bit-equivalent options, so a `K` cut with an add is a contract, not a
       schedule. ADR 0006's performance contract allows "a split-K ... only with its combine order stated", with
       "`K` chunking fixed per op by its shape, never by the unit count" and splits "never by the grid or the
       card". So a split-K fixed by shape is the single card's order too: **under T4's contract (bit for bit one
       card's) it changes the single card's step**, and both then agree.
     - **Bit-for-bit forms:** (i) **the chain handed over inside one op:** unit `u` sums `K`'s first half and writes
       its F32 partial (one tile a column) into unit `u'`'s L1; `u'` reads its half of `B` meanwhile, waits on a
       semaphore, reloads the partial into `Dst` (exact) and continues the chain: today's order, so one card's step
       is unchanged and the split card stays bit for bit. Needs the in-op peer wait (a `WAIT_CREDIT` on a unit's
       semaphore credited by a peer's NC write, the mesh's own pattern within a card) and a deal of a column's two
       halves onto two units. (ii) **halves summed in a fixed order:** each half a chain from zero, `p_lo + p_hi` in
       F32, rounded once at the pack (FP32 math, round at pack), on one card and on each split card alike: a
       contract change of the performance contract's `o` and `down` (one card's bits change, then the two agree).
     - **Prediction (not a claim; for the owner's decision):** a split card's `o` and `down` on 64 units, each
       unit half a column: per unit 37 / 147 KB instead of 74 / 295. Decode products here are bound by each unit's
       reads, not GDDR (13's table), but `down` is not purely so (one card's 295 KB a unit takes 55 us on 64 units,
       a split card's 33.5 us on 32), so ~8-10 us and ~20-25 us plus ~2-3 us of hand-over: **~-15 us a layer,
       ~-0.35 ms a step** (-0.2 to -0.5) for (i). (ii) costs an add (inside the op, or ~4-5 us an op outside it).
       One card could take the same form for its own `o` and `down` (128 half-columns on 120 units).
     - **The owner's question:** for `o` and `down`, (i) a new in-op wait between units, bit for bit with today
       (the larger build), or (ii) a shape-fixed split-K in the performance contract, which changes one card's
       step too? Or neither until 13a's silicon result and 13c's decision (13c makes `o` and `down` full-width on
       each card, which removes this case).
  13c. **The Megatron layout: written up, not built; a contract change for the owner.** `o` and `down`
     row-parallel: card `c`'s rows of `o` are its heads' (the context columns it already holds by head), its rows of
     `down` its `silu * up` columns (already split alike), so neither `A` is gathered. Each card computes a full-width
     **partial sum** (`[1, 2048]` F32), one exchange of the partials, and the two added on both cards; `qkv` and
     `gate|up` stay column-parallel as now.
     - **What it saves (from item 13's meter, a sender a layer):** today four gathers, each card's half in whole
       32-row tiles: the context (32 F32 tiles, 128 KiB), `o` (32 BF16, 64 KiB), `silu * up` (128 BF16, 256
       KiB), `down` (32 BF16, 64 KiB): 512 KiB in 4 exchanges (the meter's ~0.54 MB with slot headers).
       Megatron: no `A` gathered, but each card sends its **whole** `[1, 2048]` F32 partial (64 tiles, 256 KiB)
       for `o` and for `down`: **the same 512 KiB in 2 exchanges**. (BF16 partials would halve it, but round
       each partial before the add: no contract's order.) So at batch 1 in tiles it saves the exchanges' fixed
       costs, not bytes: ~48 fewer exchanges a step at ~3 us (queue mode's exchange at 4 KiB, T1), **~-0.15 ms**.
       And `o` and `down` run full-width (64 columns on 64 units, half the `K`), which removes 13b's case: `o`
       ~8-10 us, `down` ~20-28 us against 13.0 / 33.5: **~-0.3 ms**. Less two adds a layer (the partials'
       sum, rounded once to BF16; ~4-5 us an op): **~+0.2-0.25 ms**, unless the sum is fused into the residual
       add or the product. Net **~-0.25 ms a step (-0.1 to -0.5)** on top of 13a. The bytes move only with the
       row form (each partial packed as the next product's `A` reads it, `[64, 32]`, two F32 tiles: 16 KiB a
       layer), which would shrink today's gathers alike (item 10: the dense row packed by the producer).
     - **The contract conflict:** T4's contract (above) is "products split along `N`, never `K`; joins are
       all-gathers, no adds": each output element accumulated whole on one card in its single-card `K` order. A
       `K`-split across cards gives `p_0 + p_1`, two chains from zero and one F32 add, which is not one card's
       chain: the tokens and logits stop being one card's bit for bit.
     - **What would make it bit for bit:** the single-card step summing the same two `K` halves in the same fixed
       order: `o` and `down` as two chains, split where the cards' rows meet (a function of the shape: half the
       heads, half the intermediate width, rounded to a head / tile column), `p_lo + p_hi` in F32 and rounded once
       at the pack. That is 13b's form (ii) on one card, so one decision covers both: a **performance-contract
       change** (ADR 0006 allows a split-K with its combine order stated, fixed by shape), and T4's contract reads
       "bit for bit with one card under the same contract" still. The reference contract (conformance, training)
       is untouched: it keeps one chain, and a split step under it would keep v2's layout. The chain handed across
       the cards instead (card 1 continuing card 0's partial) is bit for bit with today but serializes the cards'
       `o` and `down`, so it cannot gain.
     - **The owner's question:** may the performance contract define `o` and `down` (any model's row-parallel
       projections: generic, by the shape) as two `K` halves summed in a fixed order, on one card as on two? If
       yes: build 13c with the single card's split-K (13b (ii)), checked bit for bit against a host model of the
       halves' order, and the teacher-forced top-1/top-5 and PCC gates against the reference contract (ADR 0006's
       validation). If no: v2's layout stays, and 13b (i) is the remaining product lever.
  13d. **A per-unit GDDR read meter for decode products (owner: measure first; 13b(ii) / 13c wait on it).**
     Item 13 read each product's unit as reading `B` at a near-constant ~5 GB/s (one card's `o` 74 KB a unit on 64
     units in 14.8 us, a card of N's 74 KB on 32 in 13.0, `qkv` 118 KB on 120 in 25.7, a card of N's 221 KB on 32 in
     41.6), against a card's 512 GB/s that needs ~100 units at that rate. The meter answers: (1) one unit's read rate
     against its requests in flight and their size, on NoC #0, for 1, 8, 32, 64 and 120 units reading at once, by the
     channel each reads; (2) whether a decode product's `B` stream is latency-bound in its span or held elsewhere;
     (3) what deeper queues or larger reads would give.
     - **What existed (2026-11-30, read before building):** `silicon_bench_memory::gddr_readers_by_channel` (the
       deal's and H11's contiguous reads at 64 / 96 units, caps 1-3, 2,112 B-64 KiB entries, card-wide; per-unit rates
       only as p10/median/p90), `silicon_probe_read_loop` (one tile, one channel, 4 KiB: the shipped mover's plain
       entry ~359 cycles, 0.27 us, flat past cap 4), `silicon_probe_decode_stream` (`READ_RUN` streams, card-wide
       487-489 GB/s), the profile mode's per-unit `skew.tsv` (work, wait, bytes in the span and read ahead, the math
       role's push) and `TT_PROFILE_DETAIL=pipeline` (each batch's ring / issue / land / starve), and the knobs
       `TT_STREAM_CAP_BF16` (a packed stream's cap, 3), `TT_PREFETCH_CAP` (a read ahead's, 1 in 16 KiB pieces with
       weights laid by column), `TT_PROBE_CONTIGUOUS_B`, `TT_PROBE_STREAM=skip` (products read no `B`, nothing
       prefetches: their spans without reads). Missing: one unit's rate by depth at 1-120 readers by channel, and a
       per-product table that sets the bytes read in a product's span against its parts.
     - **The paradox, from the existing profiles alone** (`1796005006` one card, `1796003511` a card of N, `chip0`,
       `Step(64)`, medians over layers, each product's slowest unit from `skew.tsv`): the "~5 GB/s a unit" is bytes
       over a span the bytes were not read in. **`qkv` and `o` read their `B` ahead, 97-100% of it** (busy-unit
       read-ahead under the ops before them, one 16 KiB request in flight), on one card and on a card of N:

       | product | units | `B` a unit | read ahead | span us (barrier / kernels / control / data) | slowest unit: work, push, drain us | its `B` in the span |
       |---|--:|--:|--:|---|---|--:|
       | one card `qkv` | 120 | 118 KB | 100% | 24.7 (13.9 / 3.0 / 1.1 / 5.2) | 22.2, 10.2, 0.9 | 0 |
       | one card `o` | 64 | 74 KB | 100% | 14.5 (3.6 / 3.0 / 1.1 / 5.0) | 12.8, 5.5, 0.9 | 0 |
       | one card `gate\|up` | 120 | 315 KB | 47% | 68.9 (19.9 / 5.3 / 18.7 / 21.7) | 67.1, 58.5, 1.9 | 147 KB |
       | one card `down` (streamed) | 64 | 295 KB | 19% | 55.1 (7.7 / 3.3 / 15.1 / 27.6) | 53.2, 40.8, 3.8 | 295 KB |
       | N `qkv` (three products) | 32 | 221 KB | 99% | 42.0 (1.5 / 9.0 / 3.5 / 17.7) | 40.5, 20.8, 2.8 | ~0 |
       | N `o` | 32 | 74 KB | 97% | 12.9 (1.1 / 3.0 / 1.3 / 5.7) | 11.8, 7.0, 0.9 | ~0 |
       | N `gate\|up` (two products) | 120 | 157 KB | 93% | 61.6 (16.1 / 6.0 / 3.4 / 23.3) | 59.6, 44.2, 3.8 | ~0 |
       | N `down` (streamed) | 32 | 295 KB | 38% | 33.5 (3.5 / 3.2 / 4.8 / 20.0) | 32.2, 19.5, 3.8 | ~180 KB |

       So `o` and `qkv` take as long on a card of N as on one card because a unit's work is the same: **one column's
       `K` chain** (64 `K`-tile pairs at `K` = 2048) and the op's fixed costs, not its bytes. `push` (the math role
       pushing, which waits behind the unpacker and so behind data) is 5-7 us of `o`'s ~12; ~1 us control, ~1 drain,
       a ~3 us kernel tail on unit 0, 1-14 us of barrier skew. `down` alone reads most of its `B` in its span, and
       there a card of N is already faster at the same bytes a unit (33.5 against 55.1 us: half the readers).
     - **Prediction (before building):** (1) one unit alone, its share contiguous in one channel, plain `READ`s
       (~0.27 us an entry to issue): 1,152-byte (a BFP8 tile slot) entries **1.5-2.5 GB/s at depth 1, 3-4.3 at 2,
       4.0-4.3 at 4 and 8** (issue-bound: 1,152 B / 0.27 us); 16 KiB entries **12-20 at depth 1, 25-35 at 2, 45-65 at
       4, 65-81 at 8** (the NoC link; the scoreboard's one tile at 64 KiB: 81.4); 64 KiB as 16 KiB at depth 1 and
       ~81 from 2. Channels alike within ~10%. With `n` units at once a unit gets at most the card's ~470-500 GB/s /
       `n` (120: ~4, 64: ~7.5, 32: ~15, 8: ~60 at 16 KiB, depth 2), and at 1,152 B its own issue cap (~4) below
       that. So **~5 GB/s a unit on ~100 units is the card's bandwidth shared**, and one unit can far exceed it with
       16 KiB entries at depth >= 2 when few read. (2) Not latency-bound in their spans for `qkv`, `o` and a card of
       N's `gate|up`: their `B` is in L1 before the op (the table above); their spans are the `K` chain's compute and
       fixed costs, which `TT_PROBE_STREAM=skip` will show unchanged within ~10% of the spans with reads. `down`
       (and one card's `gate|up`) read in their spans at a stream cap of 3 16 KiB requests: depth-bound there,
       within ~20% of the raw meter's depth-3 rate at their unit counts. (3) A deeper in-span stream (cap 8) or a
       read-ahead cap of 2-4 moves `down` by <= ~15% and `qkv` / `o` by < 5%.
     - **Decision rule.** R1 (coordinator's): if one unit reaches well over 5 GB/s (>= 10 GB/s) with deeper queues or
       larger reads while <= 64 units read, the mover can feed more: the lever for products that read in their span
       (`down`, one card's `gate|up`) is the mover's depth and entry size (`TT_STREAM_CAP_BF16`, `TT_PREFETCH_CAP`,
       measured on the step), which helps one card and tensor parallelism alike, and split-K waits. R2 (added): a
       product whose `B` is >= 90% read ahead and whose span moves < 10% under `TT_PROBE_STREAM=skip` is not a read
       question: neither the mover nor halving its bytes changes it. Its span is a unit's `K` chain and the op's
       fixed costs, so the only lever that halves its per-unit work is cutting `K` (13b / 13c), judged on that work
       (the products table's push and work), not on bytes. If R1 and R2 both fire, as predicted, the mover's depth is
       tried first for `down`, and 13b/13c's case is `o` and `qkv`'s per-unit `K` chain, not their reads.
     - **Built (2026-11-30), ttsim-gated, silicon unrun; no firmware change.**
       - `silicon_bench_memory::decode_unit_read_rate` (silicon, `#[ignore = "benchmark"]`, the `profile` image:
         the spans are the movers' stamps), an extension of the memory bench's fleet and `measure`: each unit streams
         `tt_tests::bench::UnitStream` (a new `Mix::Unit`): its share contiguous in channel `(t + shift) % 8`, the
         units on a channel stacked, plain `READ`s rotating the port as `GATHER`'s do (NoC #0's endpoints only).
         Knobs: `UNIT_COUNTS` (`1,8,32,64,all`), `UNIT_CAPS` (`1,2,4,8`; requests of <= 16 KiB in flight),
         `UNIT_LENS` (`1152,4608,16384,65536`), `UNIT_BYTES` (`73728,294912`), `UNIT_CHANNELS` (a lone unit's, all
         eight). Prints, per configuration, `MEASURE unit-read <n> units [(channel c)] <len> B entries, <bytes> B a
         unit, cap <c>: a unit <median> GB/s (p10, p90), the card <x> GB/s, <bytes> B in flight -> <us> us a read by
         Little's law` and, past one unit, `... a unit by channel 0-7 (median GB/s) ...`, beside the bench's own
         `together` / `each tile` / spread / stall lines. Every configuration is built before the card reads; a rate
         over the card's ceiling fails; unit 0's and the last unit's rings are checked byte for byte.
       - The profile mode's summary has a **products table** (`ProfileReport::products_table`, every trace, every
         chip): a row per product class (label, what, units, `B` bytes; a product whose reads were skipped included),
         means over its ops: `B` a unit, the share read ahead, the span and its barrier / kernels / control / data,
         `B` a unit over the span (the item-13 reading), the slowest unit's work, push, drain, its `B` in the span and
         its reads over its own work, and the median unit's work. Host test
         `profile_mode::tests::the_products_table_sets_a_units_reads_against_its_span`.
       - **Gate (ttsim)** `step301_unit_read_meter` (1 of 1, 2026-11-30): 12 configurations (nine units at 1,152 B,
         4,608 B, 16 KiB and 64 KiB entries; one unit on each channel at 16 KiB), each at caps 1, 2 and 8, 132 unit
         runs: every list passes the mover's check and lands byte for byte (each unit's ring's last lap from the
         channel and offset the layout names; channel 0 holds two stacked shares); **negative control:** unit 0's
         ring fails the check for unit 8's share; a slot outside the arena is refused by the mover's check (code 4).
         Mutation: the reads one channel off fails the gate. Host tests `bench::tests::a_unit_stream_*` (the layout,
         and the refusals by name: no bytes, an entry not a multiple of 64 or past the ring, a shift past 7, more
         than 511 entries, past a 32-bit offset). The caps bind only on silicon (ttsim completes each request before
         the next, divergence row 72).
     - **Staged silicon (card 0 alone; not a multi-card question; one build, one day):**
       ```text
       # (1) and (3): one unit's rate by depth, entry size, readers and channel (~400 configurations, a few minutes)
       cargo xtask bench --device 0 --feature profile --filter silicon_bench_memory::decode_unit_read_rate
       #   prints MEASURE unit-read ... lines; decides R1 (>= 10 GB/s a unit at <= 64 readers)
       # (2): the 1.7B's decode products, one card, performance contract, as item 13's profile
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --device 0 --profile \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   summary.md's products table: each product's B in its span against its parts (the table above, measured)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_PROBE_STREAM=skip cargo xtask bench --device 0 --profile \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   the same table with no B read and nothing read ahead: the products' spans without reads (R2's < 10%);
       #   timing only. If its products still show B bytes, the skip did not engage (it needs a packed A).
       # (3) on the real products: a deeper in-span stream, a deeper read-ahead (each with --profile as above)
       TT_STREAM_CAP_BF16=8 ...;  TT_PREFETCH_CAP=4 ...
       #   down's and gate|up's rows against the default's; the step's host median beside each
       # optional: each batch's ring / issue / land / starve on every unit
       TT_PROFILE_DETAIL=pipeline TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --device 0 --profile \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       ```
     - **Silicon (2026-11-30, coordinator, `f89091d`, card 0): R1 fires; deeper queues lose or do nothing.**
       The meter (`decode_unit_read_rate`, `1796009645`): **one unit's rate is set by its entry size, not its queue
       depth**, ~0.33 us an entry whatever the size or cap: 1,152-byte entries 3.0-3.5 GB/s a unit at caps 1-8
       (120 units 335-409 GB/s card-wide); 4,608 B 10-14 GB/s (64 units 420-484); 16 KiB 25-45 GB/s (32 units
       410-470); 64 KiB 25-56 GB/s (32 units 440-470). So the prediction's issue-bound picture held (1,152 B at
       ~3.5 GB/s), its depth scaling did not (caps 2-8 bought nothing at any size). R1 (a unit >= 10 GB/s at <= 64
       units with larger entries) fires: the lever is the entry size (several tiles an entry), not the depth.
       Profiled one-card arms (`Step(64)` replay, chip 0): base `1796009724` 7,649 us (products 5,063 at 404 GB/s,
       barriers 1,635, the weights streamed at 264 GB/s); `TT_PROBE_STREAM=skip` `1796010133` 5,355 us (barriers
       986): **the weight reads cost ~2.3 ms of the step, ~5.3 ms is compute and fixed costs**;
       `TT_STREAM_CAP_BF16=8` `1796010512` 7,587 us (-0.8%, noise); `TT_PREFETCH_CAP=4` `1796010914` 8,095 us
       (+5.8%, worse). The queue-depth idea is a failed-approaches row; multi-tile entries for streamed products
       are item 13e (bounded, not built).
  13e. **Multi-tile entries for streamed decode products (bounded 2026-11-30, not built; a one-card lever too).**
     13d's meter: a unit pays ~0.33 us an entry, so its rate is its entry size over 0.33 us (1,152 B ~3.5 GB/s,
     4,608 B 10-14, 16 KiB 25-45), and `TT_PROBE_STREAM=skip` puts the weight reads at ~2.3 ms of one card's 7.65
     ms step. The products that read in their span are `down` (one card 81% of its `B` in span, 55 us; a card of
     N 62%) and one card's `gate|up` (53% in span, 69 us); `qkv` and `o` read 97-100% ahead.
     - **History (read first).** H11 / decode-bytes-in-flight Phase A ([log](../learnings/performance-log.md#h11s-then-step-contiguous-weights-in-16-kib-reads-2026-11-02-card-1),
       BF16 weights, interleaved): more requests at tile-sized entries bought nothing (A0, stream cap 3-8); each
       unit's share contiguous in one channel read in 16 KiB entries took `down` 1.34-1.43x and `qkv` 1.4x on their
       slowest units, the layout alone at tile entries nothing. Phase C1 then made weights **by column** the default
       (each column one run in one channel, a K-whole decode job reading it in pieces of up to 16 KiB): 9.1% on the
       step. The deleted `fast-reads` (host-encoded reads, 2026-11-28) was the per-entry *check* cost, not the size
       (its retry condition is unrelated); failed-approaches' W2 row (`TT_IN_FLIGHT_CAP`) already read "the entry's
       cost, not the cap". **Answered from the code (2026-11-30): 13e is not live.** A streamed product (`K` in chunks,
       `tile_op::matmul::Schedule::Stream`) with a packed `A` and a `B` laid by column marks its gathers
       `REF_L1_BY_COLUMN` (`Mma`'s `b_by_column`), so each chunk's column run is a `record::BSpan` read in pieces of
       `noc::niu::MAX_REQUEST_BYTES`, 16 KiB, the largest request a mover makes. The chunk is `tensor::stream_chunks`'
       `kq` (computed on the host for the shapes: one card's `down`, `K` 256 tiles, `kq` 64, a chunk 69.6 KB a
       column: four 16 KiB pieces and 4 KB; Megatron's `down`, `K` 128 tiles, `kq` 32, 34.8 KB: two 16 KiB and 2
       KB). `gate|up` is not streamed: a `K`-whole job reads its 64-tile column (69.6 KB) in 16 KiB pieces. So
       `down`'s ~285 GB/s is not a per-entry bound (13d's 16 KiB rate is 25-45 GB/s a unit; `down` gets ~4.5 on 64
       units): the stream's own pipelining (its cap of 3 requests a unit across a chunk's alternating halves) or the
       card's 64-reader share binds it, which this item does not reach. Closed; superseded first step (kept for the
       record): what entry a streamed (K-chunked, `Combine::L1Halves`) BFP8
       product issues today: each chunk's column run (`kq` tiles of 1,088 B, so up to `kq` x 1,088 B a piece) or a
       tile a read. If the chunks already read in 16 KiB pieces, this item closes (the lever is spent) and says so.
     - **Prediction (if the pieces are under ~4 KiB today):** `down` and one card's `gate|up` reading their in-span
       bytes at ~430-470 GB/s card-wide (13d's 16 KiB at 32-64 units) instead of ~264-290: `down` (15.3 MB in span)
       ~-15-20 us a layer, `gate|up` (17.6 MB) ~-20-28 us; **-0.3 to -1.1 ms a one-card step (4-14%), central
       ~-0.6 ms**, the performance contract, bit for bit (the same tiles, the same `K` order); on two cards the
       same for `gate|up`'s halves and Megatron's `down`. **Kill:** less than 3% (0.23 ms) on one card's step in an
       ABBA, or any product slower: a failed-approaches row. Not built: the owner's call after item 14's silicon.
  14. **The Megatron layout: the base of tensor parallelism (owner, 2026-11-30; 13c decided).** Column-parallel
     `qkv` and `gate|up` (13a: one product a card), **row-parallel `o` and `down`**: each card its `K` half over the
     full `N` (so `o` and `down` keep one card's 64 units), **one cross-card sum after attention and one after the
     MLP**, replacing the four gathers a layer. Attention stays by head: each card's heads' context is `o`'s `K`
     half on that card, already local; `silu * up` stays split, `down`'s `K` half, local. The residual add and
     RMSNorm run replicated on the summed row. Generic over Llama-family models (GQA, odd head counts, ragged
     segments); Inkling 2 Mini is the next target.
     - **The contract (owner's terms).** One card's default does **not** change. A row-parallel product is
       defined **by shape** as two `K` halves, each summed from zero in the product's own order, the halves added
       in F32, card 0's first, rounded once at the pack to the consumer's element (BF16 under the performance
       contract where the consumer reads BF16). The split point is the deal of the projection's `A`: `o`'s `K`
       by heads exactly as attention deals `q` (`deal_units(&[(heads head_dim, groups head_dim)])`: card 0 takes
       half the key/value heads' query heads, rounded up to a whole key/value head), `down`'s `K` by tile columns
       exactly as `gate|up` deals each of its segments and so `silu * up`'s columns (`deal(&[ff])`: half of `ff`
       rounded up to a tile column); a split not on a tile boundary is refused by name. **The one-card oracle:**
       `TT_ROW_PARALLEL=halves` (`burn_tt::tp::set_row_parallel_halves`; topology-independent, off by default):
       `Llama::place_split` names the same `K` splits on one card, and one card runs the same two-halves
       arithmetic on each such weight (held as two `K` row blocks, as two cards hold it). **Two cards are bit for
       bit that oracle and the host's model of it**; against one card's default the gate is a bound derived from
       the matrix specification model (`tt_tests::matrix_unit`), and burn-flex top-1 on the 1.7B (silicon).
       Whether one card's default adopts the halves order is decided later, with numbers (the A / A-oracle pair
       below). The reference contract keeps one chain: a reference-contract split step keeps the columns layout.
     - **The partials cross in F32**: `[1, 2048]` F32 is 64 whole tiles, **256 KiB a card each way, twice a
       layer: 512 KiB in 2 exchanges**, against V2's 512 KiB in 4 (the context 32 F32 tiles, `o` 32 BF16,
       `silu * up` 128 BF16, `down` 32 BF16; item 13's meter, ~0.54 MB a layer with slot headers). The bytes do
       not shrink (BF16 partials would halve them but round each partial before the add: no contract's order);
       the exchanges halve: **49 a step** (2 a layer and the pick's) against 97.
     - **Prediction (before building; against V2-13a, the 1.7B at batch 1, performance contract, cards 0 and 1).**
       From items 13 and 13d (a decode product's span is a unit's `K` chain plus ~5-6 us of fixed costs; `down`
       reads most of its `B` in its span):
       (1) `o` on 64 units a card at half the `K` (one column a unit, 32 `K` tiles): its push ~5-7 us of ~12 halves,
       **13.0 -> ~9-11 us**; `down` on 64 units, 147 KB a unit instead of 295 (it reads in its span: half the
       bytes a unit, twice the readers), **33.5 -> ~20-27 us**: **-9 to -18 us a layer, -0.22 to -0.43 ms a
       step**. (2) Two new ops a layer, the halves' sum (`[1, 2048]` F32 in, the consumer's element out, ~4-6 us
       with its barrier): **+0.19 to +0.29 ms**. (3) 48 fewer exchanges at the same bytes, ~2-4 us of fixed cost
       each: **-0.10 to -0.19 ms**. **Net -0.03 to -0.44 ms, central ~-0.24 ms: ~3% of V2-13a's predicted ~8.1
       ms, at the kill line.** The lever beyond it, not built: the halves' sum fused into the residual's add.
       GDDR a card unchanged (half the weights; the partials' reserve 128 F32 tiles a projection in flight).
     - **Kill:** V2-Megatron not at least **3% faster** than V2-13a in an ABBA the same day (same build, the
       performance contract stated; V2-13a measured 8.36-8.39 ms at `c1e76a4`, item 13a, so the line is ~0.25 ms,
       Megatron at or under ~8.12 ms): the row-parallel placement, the halves' product and sum and the knob are
       deleted, with a failed-approaches row; recorded either way. Also measured: the compute alone
       (`TT_TP_EXCHANGES=none`) and one `--profile` run showing `o`/`down` on 64 units a card.
     - **Knobs** (as built; **retired 2026-11-30** with the verdict below: `TT_TP_LAYOUT` and `TT_TP_GATHER` are
       now refused by name, Megatron the only layout, and the staged commands below ran at `598b418`).
       `TT_TP_LAYOUT=megatron|columns` (the engine; `tp::probe_layout_megatron`): **`columns` stays
       the default** until Megatron passes on silicon (it is bit for bit one card's default; Megatron is bit for
       bit one card's oracle only). `TT_TP_GATHER=at-once` (v1) keeps the columns layout whatever the layout knob
       says. `TT_ROW_PARALLEL=halves` on two cards in the columns layout is refused by name (the halves on two
       cards are the Megatron layout). The losers (v1, columns) are deleted once Megatron passes, with
       failed-approaches rows (not in this item: silicon unrun).
     - **Built (2026-11-30), ttsim-gated, silicon unrun.** *Session* (`tt-kernels`): `matmul_dram_half_into`
       (`A`'s columns `k0..` through a read-only column view, times a `K` half of `B` held as its own tensor, into
       an F32 view: the half's partial from zero; `A` of at most 32 rows; a split off a tile, a non-F32 partial
       refused by name), `halves_sum_as` (two blocks of an F32 partials tensor added on the SFPU, the first block
       first, rounded once at the pack to F32 or BF16; whole-tile blocks, a ragged `N`'s sum named by its `n`
       columns), `matmul_dram_halves_as` (one card's oracle: partials `[m, 2 np]`, half 0 at column 0, half 1 at
       `np`, as a card's destination lies). *The oracle knob* (`burn_tt::tp::set_row_parallel_halves`,
       `TT_ROW_PARALLEL=halves|chain`, read at a weight's placement): `DramBuffers::place_split` holds a `dim` 0
       weight as two `K` row blocks (`tp::row_split`: `deal_units`'s first half, one segment, `None` for one
       unit), cast (stored) half by half, freed together, read only as a product's `B` (anything else refused by
       name); `CardEngine` (silicon's one card) and the simulator's engine forward to it; an engine without
       resident buffers refuses the knob by name. *The engine* (`TpEngine`): `Placed::RowParts` (each card its
       rows `k[c]`, every column, a tensor of its own; `place_rows`), `row_product` (`A` held split by the same
       halves read where it lies, any other `A` gathered first then read by column views: the same halves either
       way; each card's partial into its block of a reserve destination `[m, 2 np]`; one exchange labelled `tp
       gather: row-parallel product MxKxN's partials, read by the halves' sum`; the sum on both cards; the
       destination freed under the cross-card rules), casts per card (`per_part`), refusals by name (an
       element-wise op, a reduction, a download, transposed, as `A`, > 32 rows, a second split, two segments, a
       unit not whole tiles). `Llama::place_split` names `o` by `(heads head_dim, groups head_dim)` and `down` by
       `(ff, 32)` along `dim` 0 (the engine decides: rows under Megatron, columns otherwise, nothing or halves on
       one card). Also: F32 `eltwise_blocks` on alike splits now stays split (the reference route's `silu * up`,
       as the performance contract's BF16 one already did), so item 12's v2 meter gate now predicts `silu * up`'s
       gather (`ff` / 2 columns, read as `down`'s `A`) where it had `gate|up`'s; the bench's keys carry
       `, megatron` and `, row-parallel halves`.
     - **Exchanges a layer: 2** (the partials of `o` and of `down`), and the pick's a step: **49 a step** on the
       1.7B. TINY's decode step trace (gated): exactly 2 a layer, each sender moving its whole F32 partial (8 F32
       tiles at `hidden` 256), nothing else.
     - **Gates (ttsim).** `step299` (one chip; silicon twin by its filter):
       `the_halves_order_is_the_host_model_and_within_the_chains_bound` (5 cases: 1/7/32 rows, even, uneven and
       ragged halves, a ragged `N`, `K` 512 split at a streamed chunk's edge, a BF16 `A` and BFP8 `B`): integers
       the host's exact product; fractions the host's model of the halves (each half's partial by today's product
       of that half's own operands, added on the host in F32 ties-even) bit for bit; against one card's default,
       every output within the bound the Matrix Unit's specification model derives
       (`tt_tests::matrix_unit::dot`: each chain's bound against the exact dot of its TF32-exact operands, plus
       half an ulp of the add), and **the one-chain control bites** (81 of 96, 398 of 504, 1,572 of 2,048, 222 of
       256 outputs differ from one chain on skewed operands); the halves added card 1's first are the same bits.
       `a_k_half_off_by_a_tile_is_caught_and_refusals_are_named` (**negative control:** the second half's `A`
       one tile early is not the host's product; refusals by name). `step292` (dual chip):
       `row_parallel_products_are_the_one_card_oracle` (3 shapes x integers/fractions x F32/BFP8 `B`, `A`
       replicated and `A` split by the same halves: bit for bit the oracle run on card 0's session alone, integers
       the host's, the oracle not one chain's on skewed fractions, **one exchange a product**, none for `A` split
       alike); `row_parallel_controls_bite` (**negative controls:** `tp::probe_k_half_one_tile_off` and
       `probe_perturb_next_split` on card 1's rows each change the product; a weight of one unit stays whole, no
       exchange; the columns layout deals a `dim` 0 weight by columns, the plain product);
       `a_row_parallel_weight_is_read_by_a_product_alone` (refusals by name, the knob refused in the columns
       layout); `traced_row_parallel_products_replay_as_fresh_runs` (a column-split product, an element-wise op on
       its columns, the row-parallel product: one exchange, three replays the host's);
       `the_models_megatron_route_is_the_one_card_oracles_bit_for_bit` (Burn's Llama, TINY, F32, through
       `TracedGenerator`: the oracle on ttsim's one-chip engine with the knob, in a fork of its own, its logits
       through a file, because the two-chip build serves the TP engine alone and an oracle inside that engine
       would share its code; the same seed makes the same weights on either engine, checked by the columns layout
       against one card's default bit for bit; Megatron every logit row the oracle's; the step trace's exchanges
       exactly 2 a layer by label and bytes; **negative control:** the `K` half one tile off changes the logits).
     - **What TINY showed:** on its random weights the halves are one chain's bits in every logit row (4 of 4):
       the Matrix Unit's group sums carry ~11 significant bits, so `Dst`'s F32 adds round only across a ~13-bit
       range; the orders differ on skewed operands (the product gates). So at model scale the one-chain control
       cannot bite on TINY, and the 1.7B's numbers (below) say how often they differ on real weights.
     - **Staged silicon** (cards 0 and 1 for the two-card arms, card 0 for the one-card pair; one build, one day;
       the performance contract):
       ```text
       # the gate: Megatron bit for bit the one-card oracle, burn-flex top-1, the oracle against one card's default
       cargo xtask silicon --release --device all --filter silicon_tp_decode::the_megatron_decode
       cargo xtask silicon --release --device 0 --filter step299_column_views
       # the ABBA: V2-13a / Megatron / Megatron / V2-13a (the kill: Megatron at least 3% faster)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_LAYOUT=megatron cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       #   (Megatron again, then V2-13a again); then the compute alone of each (timing only):
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_LAYOUT=megatron TT_TP_EXCHANGES=none \
         cargo xtask bench --release --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_EXCHANGES=none cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       # one profile of Megatron: each card's o and down on 64 units, half the K (the products table)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_LAYOUT=megatron cargo xtask bench --release \
         --device all --profile --filter silicon_bench_models::traced_generation_stream_ceiling
       # one card: A, then A-oracle (the numbers for the later decision on one card's default)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_ROW_PARALLEL=halves cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       ```
       Each Megatron run prints `MEASURE ... (..., megatron) decode step`, `TOKENS ...` (its digest is the
       A-oracle run's, not one card's default unless the halves are one chain's bits on the 1.7B), the meter's
       `tp exchanges` lines (49 a step expected: `row-parallel product 1x2048x2048's partials` and
       `1x8192x2048's`, 64 F32 tiles a sender each, and the pick's).
     - **Silicon (2026-11-30, coordinator, `598b418`, cards 0 and 1, release, performance contract,
       `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`): KEPT, and the default.** Correctness 8 of 8:
       `the_megatron_decode_is_the_one_card_oracles_bit_for_bit` (16 steps bit for bit the oracle; the oracle
       against one card's default: 0 of 17 logit rows the same bits, the largest difference 0.395, the same tokens;
       burn-flex top-1 17 of 17 for both), `step299` 7 of 7. Decode step medians and digests:

       | arm | runs | step ms | exchanges a step | digest |
       |---|---|--:|--:|---|
       | C, columns (V2-13a) | `1796011873`, `1796012555` | 8.485, 8.497 | 97 (span 1,505.5 us) | `15722c463ea4d37f` |
       | M, Megatron | `1796012099`, `1796012327` | **8.093, 8.186** | 49 (span 1,187.7 us) | `c708b02bac699b60` |
       | CN / MN, compute alone | `1796012780` / `1796013003` | 7.085 / 7.113 | (null) | timing only |
       | A, one card | `1796013230`, `1796013759` | 7.593, 7.554 | | `15722c463ea4d37f` |
       | AH, one card `TT_ROW_PARALLEL=halves` | `1796013399`, `1796013580` | 8.585, 8.544 | | `c708b02bac699b60` (Megatron's) |

       **M ~8.14 against C ~8.49: -0.35 ms (-4.1%)**, predicted -0.03 to -0.44 (central -0.24), kill below 3%:
       kept. The gain is all exchanges (C 1.40 ms, M 1.03 ms a step, step - compute alone); the compute alone is
       flat (7.09 against 7.11): the halves' sum ops cost what `o`/`down` on 64 units saved, and `o` did not gain.
       Two cards are still ~0.57 ms slower than one (8.14 against 7.57).
       **Decisions (owner, 2026-11-30, measured):** (a) one card keeps its default (one `K` chain): the halves on
       one card are **+1.0 ms (+13%)** (AH against A; two products and an add where there was one product);
       `TT_ROW_PARALLEL=halves` stays only as the two cards' oracle; (b) **a tensor-parallel step keeps its own
       deterministic order** (the halves), bit for bit its one-card oracle, not one card's default, under either
       contract; (c) **Megatron is tensor parallelism's only layout**: v1 (`TT_TP_GATHER=at-once`) and the
       columns layout deleted (`TT_TP_GATHER` and `TT_TP_LAYOUT` refused by name as retired), failed-approaches
       rows with these numbers. Nothing else depended on them: the gates that compared against v1 now compare
       against the one-card oracle (the model's route) or against the same run with the probe off (the
       no-exchange meter), and `silicon_tp_decode` has one model gate, against the oracle.
     - **The profile (`1796013933`, Megatron, `Step(64)`, both cards).** Card 0 replays in 8,022 us: products
       3,295 at 349 GB/s, everything else 4,772, barriers 1,211. A layer: `o` on 64 units 15.0 us (barrier 7.3;
       12.9 on 32 units in 13a: no gain, fixed costs and skew bind it, not its `K` chain); `down` on 64 units 33 us
       (9.44 MB, ~285 GB/s; 32.8 on 32 units in 13a: read-bound, 13e's lever); the halves' sum with the residual's
       add, one op of two SFPU programs (`float_matmul + float_add`) 17.0-17.5 us, twice a layer (841 / 847 us a
       step a card); `gate|up` 28-32 us on 120 units; `qkv` 22-23 us on 96.
     - **What remains:** item 15's levers; Inkling 2 Mini (T5) on this base.
  15. **The Megatron step's next levers (2026-11-30, each bounded before building, in the owner's order).**
     V2-Megatron 8.14 ms against one card's 7.57; its exchanges ~1.03 ms, the halves' sums 0.84 ms of ops.
     1. [x] **Why `o`'s partial exchange took ~38 us and `down`'s ~17 (answered from the profiles, no build).**
        It is not `o` against `down`: it is the card. Per layer (`1796013933`, ops 39 / 45 and 53 / 59): card 0
        waits 39.5 / 37.5 us at `o`'s exchange and 14.3 / 20.0 at `down`'s; card 1 the reverse, 14.5 / 18.0 at
        `o`'s and 37.6 / 32.1 at `down`'s, every other op the same span on both cards within ~1 us. Over a step
        both kinds average ~26 us a card (card 0: `o` 31.2, `down` 23.4, 1,309 us in all; card 1: 24.8 / 27.5,
        1,255 us). Mechanism: an exchange ends on each card when the other card's half lands; the card that sends
        first is released last (its wait is the other's arrival plus the other half's transfer), so the cards
        leave each exchange out of step by a few us and swap roles at the next one. The floor (the later card's
        wait) is ~14 us; the senders' span is 1,187.7 us for 49 exchanges, **~24 us each: the 256 KiB of whole
        tiles moving at ~11 GB/s**. So the exchange is byte-bound, and the skew is its own echo: lever 3 (fewer
        bytes) removes both. Nothing to build for (1).
     2. [x] **The halves' sum fused into the residual's add (and RMSNorm's read).** Built and kept as item 16 (b)
        (`9fe72ad`, `kind_sfpu::ADD_ADD`, -0.27 ms a step); RMSNorm's read not fused. Today one op of two SFPU
        programs: `p0 + p1` (to the consumer's element) then `x + sum`. 13a's profile prices the residual add
        alone at 10.1-10.9 us (ops 38, 47 of `1796008950`), so **the sum costs ~6.5 us an op, ~0.32 ms a step, not
        0.84**. One three-operand program (`x + (p0 + p1)`, the sum kept F32 in the register: FP32 math, rounded
        once at the pack; the oracle runs the same routing, so the two stay bit for bit) saves one program's reads
        and writes. **Prediction: -0.2 to -0.32 ms a step (2.5-4%)**; fused further into RMSNorm's statistic read
        (the next op), up to ~-0.5. **Kill:** less than 0.12 ms in an ABBA (half the low end), or the oracle and
        two cards not bit for bit. Needs: a lazily held sum (`Placed` of two partial blocks) taken by the next
        element-wise add on both engines, and an SFPU three-operand add (or the existing `c` operand path).
     3. [x] **Dense rows for the partials (the largest; built 2026-11-30, ttsim-gated, silicon staged).** A partial `[1, 2048]` F32 is 8 KiB of values in 64
        whole tiles (256 KiB) a card each way: the exchanges are ~1.03 ms a step at ~24 us each. Queue mode moves 4
        / 8 / 16 KiB in 2.5-3.2 us (T1, `1795960810`; lists loaded once a trace 3.1 us). The product writing each
        output tile's valid row into a dense run (`[1, N]` as `N / 1024` tiles of consecutive values: 2 tiles)
        and the halves' sum reading that form: **prediction -0.6 to -0.9 ms a step (7-11%)**, the exchanges
        ~1.03 -> ~0.15-0.3 ms (the echoing skew shrinks with the transfer). A repack op at each end instead costs
        ~10 us a side (13's small ops) and gains ~nothing: the dense write must be the product's (NC writing each
        tile's row 0, two 64-byte face-row pieces, into the dense run) and the read the sum's. **Kill:** less than
        0.3 ms in an ABBA, or a dense write more than ~3 us over today's product. Generic: any `m = 1` product
        whose result crosses the link; the same form shrinks prefill chunks' partials by nothing (32 rows fill a
        tile) and is decode-only.
     4. [x] **Closed: 13e is not live** (13e above: a streamed chunk already reads in 16 KiB pieces, the largest
        request). What binds `down` is to be metered (its stream's depth across chunks), not its entry size.
        *As bounded before the check:* **13e's multi-tile entries for streamed products.** `down` is read-bound on both topologies (one card
        55 us on 64 units, Megatron 33 us on 64 units at ~285 GB/s; 13d: a unit's rate is its entry size over
        ~0.33 us). Megatron's share: `down` 9.44 MB at ~450 GB/s ~21 us + ~5 fixed against 33, ~-7 us a layer;
        `gate|up` ~-3-5: **-0.2 to -0.3 ms a split step**, one card -0.3 to -1.1 (13e). First its open question
        (what entry a streamed BFP8 chunk issues today); kill as 13e.
     Order (owner, 2026-11-30): 3 first by predicted gain, then 2; 4 closed by its check.
     - **Lever 3 as built** (`TT_TP_PARTIALS=tiles`, the ABBA arm below, was deleted after it). `tensor::rows_to_dense_jobs` / `rows_from_dense_jobs`, `Session::rows_to_dense` /
       `rows_from_dense` (mover-only, `pack_row`'s pattern: B reads, NC writes, no kernel, so bit for bit): an
       FP32 `[m, n]` of one tile row goes to a dense run, tile `kk`'s rows `0..m'` of faces 0 and 1 (two reads of
       `64 m'` bytes) end to end at byte `128 m' kk` (one write), and back (one read, two writes). `m'` is `m`
       rounded up to a power of two so a tile's share divides a slot's 4,096 data bytes; **the bound: 1 to 16 rows**
       (`tensor::DENSE_ROWS_MAX`; at 16 a tile's share is already half its bytes): 17 to 32 rows (a prompt
       chunk's) keep whole tiles, and the dense ops refuse them by name. Any `n` (a ragged last tile moves its
       padding columns too). A `[1, 2048]` FP32 partial is 2 slots (8 KiB) instead of 64 (256 KiB). In
       `TpEngine::row_product`, at most 16 rows: each card's partials in a row-form temporary of its own, its half
       `rows_to_dense` into its block of a reserve destination `[1, 64 t]` (the cross-card rules unchanged), one
       exchange (`tp gather: row-parallel product MxKxN's dense partials`), the other card's half `rows_from_dense`
       into the temporary, then the same `halves_sum_as`: the same values, so the one-card oracle's bits (the
       oracle itself is unchanged). Refused by name: more than 16 rows, BF16, two tile rows, a dense
       tensor short of its slots, rows taken past a face; a one-element (4-byte) shift is refused by the mover's
       alignment (reads congruent mod 64, writes mod 16), so its smallest shift is 16 bytes.
     - **Gates (ttsim).** `step299::a_partials_dense_form_is_the_hosts_and_round_trips` (1, 7 and 16 rows; `N`
       2,048, 72 and 256; signed zeros, a NaN, infinities, a subnormal): every live value at the place the host's
       model of the layout names, and back bit for bit; **negative controls** `tensor::probe_dense_skew(16)` (the
       run read 16 bytes late) and `tensor::probe_dense_first_row(1)` (each tile's rows from row 1: another batch
       index's) each fail it. `step299::the_dense_forms_refusals_are_named`. `step292`: the products' gate (1 and
       7 rows dense, 32 whole tiles) the one-card oracle bit for bit, one exchange each; `row_parallel_controls_bite`
       (both dense controls fail the product; whole tiles the same bits); the meter's prediction now each sender's
       dense slots (TINY: 1 slot an exchange); the model's route bit for bit the oracle, the dense skew control
       changing its logits.
     - **Prediction (refined with what was built):** per projection the exchange ~26 -> ~3-5 us (8 KiB; queue
       mode's 2.5-3.2 us at 4-16 KiB, and less echo of skew) against two mover ops of ~5 us (`pack_row`'s 4.6-6.2
       us in the profiles): **-0.5 to -0.9 ms a step, central ~-0.6** (Megatron ~8.14 -> ~7.5 ms, at or under one
       card's 7.57). **Kill:** less than 0.3 ms in the ABBA (`TT_TP_PARTIALS=tiles` against the default, one
       build), or the dense ops more than ~3 us each over the exchange time they save.
     - **Staged silicon (one window, cards 0 and 1; covers `38be11c`'s confirmation too: the `tiles` arm is
       `38be11c`'s step, the same arithmetic and exchange form):**
       ```text
       cargo xtask silicon --release --device all --filter silicon_tp_decode
       #   the Megatron gate with dense partials (bit for bit the oracle, both controls), the withheld gather
       cargo xtask silicon --release --device 0 --filter step299_column_views
       #   the dense form's round trip and layout on silicon (card 0), and the halves' order
       # ABBA, one build: T / D / D / T  (T = TT_TP_PARTIALS=tiles, `38be11c`'s step; D = the default, dense)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_PARTIALS=tiles cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   expected T ~8.1-8.2 ms (digest c708b02bac699b60, 49 exchanges, span ~1,188 us); D ~7.5 (the same
       #   digest, 49 exchanges of 2 slots); then each once with TT_TP_EXCHANGES=none (compute alone) and
       #   D once with --profile (the exchange ops' spans on both cards, the two dense ops' spans)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   one card, the same window (A)
       ```
     - **Staged silicon for the default switch** (cards 0 and 1; nothing new in the arithmetic: Megatron as
       measured at `598b418`, now without a knob):
       ```text
       cargo xtask silicon --release --device all --filter silicon_tp_decode
       #   the Megatron gate (bit for bit the oracle, both controls) and the withheld gather
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   expected ~8.1-8.2 ms, 49 exchanges a step, digest c708b02bac699b60
       ```
     - **Silicon (2026-11-30, coordinator, `9197ea5`, cards 0 and 1, release, performance contract,
       `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`): KEPT.** `silicon_tp_decode` and `step299` 11 of 11. Every arm's
       digest `c708b02bac699b60` (the oracle's):

       | arm | runs | step ms | exchanges a step | KiB a sender | span us |
       |---|---|--:|--:|--:|--:|
       | T, whole tiles (`TT_TP_PARTIALS=tiles`, `38be11c`'s step) | `1796016658`, `1796017346` | 8.207, 8.138 | 49 | 12,484 | 1,189.6 |
       | **D, dense** | `1796016887`, `1796017117` | **7.543, 7.560** | 49 | 394 | 157.7 |
       | TN / DN, compute alone | `1796017575` / `1796017801` | 7.153 / 7.480 | | | |
       | A, one card | `1796018030` | 7.562 (`15722c463ea4d37f`) | | | |

       **D ~7.55 against T ~8.17: -0.62 ms (-7.6%)**, predicted -0.5 to -0.9, kill below 0.3: kept, and T
       confirms `38be11c`'s switch (Megatron 8.14-8.21 again). **Two cards now equal one card** (7.55 against
       7.56). The exchanges are ~0.07 ms of the step; the compute alone grew 0.33 ms (DN 7.48 against TN 7.15):
       the pack and unpack ops. The `tiles` knob (`TT_TP_PARTIALS`) is deleted (refused by name as retired), a
       failed-approaches row; whole tiles stay for 17 to 32 rows. Profile `1796018200` (dense, card 0,
       `Step(64)`): replay 7,512 us, products 3,313, everything else 4,251, barriers 1,362. A layer: `o` 15.1 us
       (barrier 7.4); the pack (op 43) 5.7 us (barrier 2.1, data 1.75); `o`'s exchange 6.2-7.6; the unpack, sum
       and residual add as one op (no barrier between them, `float_matmul + float_matmul + float_add`) 21.1 (17.0
       without the unpack); `down` 36.0 (barrier 9.0); the pack (op 50) 7.3 (barrier 3.4, data 1.9); `down`'s
       exchange 3.3; the unpack, sum and add 22.0. The pack and unpack cost ~20-22 us a layer (~0.5 ms a step).
  16. **After lever 3: the pack and unpack (2026-11-30, owner's order: (a), then (b)).**
     - **Why the pack was an op of its own and the unpack was not.** A trace drops a barrier where no unit of
       the next op reads what another unit wrote since the last kept barrier (`tt_kernels::barriers`, S5). The
       unpack's deal matched the sum's (each unit its tile), so the unpack, the sum and the residual add ran as one
       op; the pack ran on its own deal (`runs` over `spread_for`), not the product's (whose deal spreads over the
       planner's units), so its units read tiles other units wrote, and the barrier stayed.
     - (a) [x] **The product's rows written dense by the units that wrote them (built 2026-11-30, ttsim-gated).**
       `Session::matmul_dram_half_dense`: the `K` half's product, then its rows packed by the same jobs that wrote
       them (`tensor::tile_writers`: the product's jobs' moves as the movers expand them, each output tile's
       writer; `tensor::rows_to_dense_dealt_jobs`: job `j` packs job `j`'s tiles, submitted on the same spread,
       job `j` on unit `j % spread`). In a trace the barrier between them is then unneeded and dropped: the pack
       shares the product's op, so in effect the product writes its rows dense, with no record or firmware change.
       Bit for bit (data movement). Where no job writes a tile alone, the pack runs on its own deal (same bits).
       `TT_TP_DENSE=own` (`tensor::probe_dense_own_deal`) keeps `9197ea5`'s own deal for the ABBA, then deleted.
       **Not removed:** the pack's data (~1.8 us an op) and the unpack (~4 us inside the sum's op): the sum reading
       the other card's dense rows directly needs an element-wise operand read through a packed form (the
       unpacker pointed into it, as a product's packed `A` is), a kernel change, bounded below.
       - **Prediction (before silicon):** the pack's barrier and control go (op 43: 5.7 -> ~1.8-2.2 us; op 50:
         7.3 -> ~2.0-2.4): **-0.15 to -0.25 ms a step** (DN and D alike; less than the 0.4-0.5 the owner's (a)
         assumed, which counted the pack's data and the unpack too). **Kill:** less than 0.1 ms in the ABBA (`own`
         against the default, one build), or the product's op slower by more than the pack's data time.
       - **Gates (ttsim).** `step299::a_halfs_rows_packed_by_its_writers_share_its_op` (1 and 7 rows, `N` 2,048
         and 72): the row form and the dense form bit for bit the product and the plain pack, integers the host's;
         captured, one op `matmul gather + dense rows` (the barrier dropped) and three replays with new inputs the
         host's; **negative control** `tensor::probe_dense_misdeal` (each tile packed by the next job: another
         unit): the same bits and the barrier kept, the pack an op of its own. `step292`: the traced row-parallel
         chain holds a `matmul ... + dense rows` op; the products' controls (own deal the same bits); the model's
         route bit for bit the oracle.
     - **(a) on silicon, interim (coordinator, `38d98d5`):** `silicon_tp_decode` 2 of 2 (the Megatron decode bit
       for bit the oracle, 491.8 s); `step299::a_halfs_rows_packed_by_its_writers_share_its_op` **failed on card
       0** (`[7, 128] x [128, 72]: the pack in the product's op: ["matmul gather"]`): the trace held no pack at
       all. **Cause (fixed after `38d98d5`):** the dense target rode on the session (`dense_after`) and was taken
       by the first product built, which on silicon is a block question's measured candidate (`time_product`,
       timed in a trace of its own; ttsim measures nothing), so the real product packed nothing, and the
       fallback ran only if the target was still there. The captured values looked right because the
       candidate had packed into the same tensor; the gate checked only the row form after replays. **Fix:** the
       target is passed down the real product's own call (`matmul_dram_into_with`, `matmul_dram_inner`'s
       `dense`), never left on the session; `Session::probe_last_dense_dealt` says how the pack ran, and a call
       that built no jobs packs on its own deal. The gate now checks every live value of the dense form after
       each replay (against the host's layout model) and asserts on the session's own grid that the pack was
       dealt as its product and shares its op. The 1.7B's route did not meet it on silicon (its products are
       measured in the generator's first, eager build, before any capture): `silicon_tp_decode` was right; the
       profile of `38d98d5` says whether its packs merged.
     - **(a) on silicon (coordinator, `38d98d5`, cards 0 and 1, release, performance contract,
       `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`): KEPT.** `silicon_tp_decode` 2 of 2 (step299's dealt-pack gate failed
       there, fixed above in `9fe72ad`). Every split arm's digest `c708b02bac699b60`:

       | arm | runs | step ms |
       |---|---|--:|
       | O, the pack on its own deal (`TT_TP_DENSE=own`, `9197ea5`'s step) | `1796020150`, `1796020846` | 7.654, 7.785 |
       | **D, dealt as its product** | `1796020383`, `1796020616` | **7.522, 7.485** |
       | ON / DN, compute alone | `1796021074` / `1796021303` | 7.714 / 7.412 |
       | A, one card | `1796021533` | 7.551 (`15722c463ea4d37f`) |

       **D ~7.50 against O ~7.72: -0.22 ms**, predicted -0.15 to -0.25, kill below 0.1: kept (O drifted up within
       the window, 7.65 -> 7.79; the previous window's dense default was 7.55). **Two cards (~7.50) are now
       slightly faster than one (7.55) in the same window.** Profile `1796021707` (D, card 0): replay 7,462 us; the
       packs merged into their products: `o` `float_matmul + float_matmul` on 64 units 18.6 us (was 15.1 + 5.7
       apart), `down` 36.6 us (was 36.0 + 7.3); the dense exchanges 4.9 / 5.7 us; the unpack, sum and add 22.4 us.
       `TT_TP_DENSE` deleted (refused by name as retired), a failed-approaches row.
     - (b) [x] **The halves' sum fused into the residual add (built 2026-11-30, ttsim-gated).** *As bounded
       first:* Today one op of three
       programs (the unpack's moves, `p0 + p1` rounded to the product's element, `x + sum`): the sum's program
       ~4-6.5 us of it (17.0 - 10.1-10.9 us for the add alone in 13a). Fused: one SFPU program `x + (p0 + p1)`,
       the sum kept in the register (F32: FP32 math, rounded once at the pack; under the performance contract the
       intermediate BF16 rounding of the sum, if kept, is one more register step), reading `p0`, `p1` and `x`.
       **Prediction: -0.15 to -0.3 ms a step.** **Kill:** less than 0.1 ms in an ABBA, or the oracle and two cards
       not bit for bit. **Needs:** an SFPU three-operand add (no such kind today: a new `sfpu::ops` program,
       checked against the SFPU interpreter) and the sum held lazily on both engines (`TpEngine` and the one-card
       oracle in `DramBuffers`: a pending sum of two partial blocks, materialised for any other reader), so the
       residual add finds it. Not built in this round: it changes both engines' routing and adds an SFPU kind; its
       gain is half of (a)'s second step below.
       *As built:* `kind_sfpu::ADD_ADD` (`c + (a + b)`: `ADD` then `ADD(c, sum)` in one pass, two roundings, the
       first sum an `SFPMAD` result, flushed, so bit for bit the two ops; interpreter test
       `add_add_is_add_then_add_bit_for_bit` on signed zeros, infinities, NaNs, denormals and sums cancelling to
       denormals, **control**: another association differs). The performance route's `o`/`down` results are F32
       (the residual stream is F32; BF16 only as products' operands), so fusing changes no bit: **the one-card
       oracle is unchanged** (its sum then its add are the same bits), and only `TpEngine` holds the sum:
       `Placed::Halves` (each card's partials, the other card's half put back), returned by the dense path
       where the sum is F32 and `N` whole tiles; an add (`eltwise`, `eltwise_op(_as)`, `eltwise_blocks(_as)`
       on whole blocks) of it and a replicated F32 tensor of its shape is one `ADD_ADD` a card (BF16 out where
       the add asks, rounded once at the pack as the add's would be); any other reader makes the sum first
       (`gather_for`), as does a capture's end for a sum still held (a replay must make it: a trace's output
       found stale otherwise, gated). `TT_TP_SUM=apart` (`tp::probe_sum_apart`) keeps the sum an op of its own
       for the ABBA. **Gates (ttsim):** `step292::a_held_sum_is_taken_by_the_residuals_add` (bit for bit the
       oracle's sum then add, `x + s` and `s + x`, eager and traced over replays with new inputs, one SFPU pass
       fewer than apart, the same bits; read by a download or a product, the sum made, the oracle's; **negative
       control** `tp::probe_fused_sum_one_block`, card 0's half read twice, differs); the model's route bit for
       bit the oracle with fused adds counted (`tp::probe_fused_adds` > 0).
     - **(b) on silicon (coordinator, `9fe72ad`, cards 0 and 1, release, performance contract,
       `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`): KEPT.** Correctness 12 of 12 (`silicon_tp_decode`, `step299` with
       the fixed dealt-pack gate). Every split arm's digest `c708b02bac699b60`:

       | arm | runs | step ms |
       |---|---|--:|
       | P, the sum an op of its own (`TT_TP_SUM=apart`, (a)'s step) | `1796022990`, `1796023675` | 7.504, 7.466 |
       | **F, fused (`ADD_ADD`)** | `1796023220`, `1796023447` | **7.245, 7.180** |
       | PN / FN, compute alone | `1796023904` / `1796024132` | 7.564 / 7.089 |
       | A, one card | `1796024358` | 7.555 (`15722c463ea4d37f`) |

       **F ~7.21 against P ~7.49: -0.27 ms**, predicted -0.15 to -0.3, kill below 0.1: kept. **Two cards ~7.21
       against one card's 7.555: -4.5%.** Profile `1796024528` (F, card 0, `Step(64)`): replay 7,115 us; the
       residual's add with the sum (op 46, `float_matmul + float_add`: the put-back and `ADD_ADD`) 13.5 us (was
       22.4); `o` with its pack 18.4, `down` with its pack 37.0, the dense exchanges 4.9 / 5.4, `rms_norm` 20.3,
       `qkv` 23.5, `gate|up` 28.3, `silu * up` 16.9, the RoPE group 40.0, attention 26.7. `TT_TP_SUM` deleted
       (refused by name as retired), a failed-approaches row.
     - **The unpack removed: KILLED on silicon (`b61c101`, coordinator, cards 0 and 1), deleted.** Every
       arm's digest `c708b02bac699b60`: U (put back first, `TT_TP_UNPACK=apart`) `1796025737` 7.206,
       `1796026418` 7.181; F (read dense) `1796025965` 7.215, `1796026192` 7.107; FN `1796026646` 7.181; A
       `1796026871` 7.549. **F ~7.16 against U ~7.19: -0.03 ms**, predicted -0.12 to -0.2, kill below 0.08:
       killed. Profile `1796027044` (F, card 0): the residual's add (op 46, now `float_add + rms_norm`) 13.0 us
       against 13.5 with the put-back: **the put-back cost ~0.5 us inside its op**, not the ~4-9 us the
       prediction assumed (it overlapped with the add's own reads; the 22.4 us of `1796021707` was the sum's
       second pass, which (b) removed). Deleted: `Session::eltwise_blocks_dense_b_as`,
       `tile_op::Layout::DenseRows`, `tensor::dense_reads`, `TT_TP_UNPACK` (refused by name as retired) and the
       held sum's dense block; a failed-approaches row. The put-back is the default.
       *As built (deleted):* *Prediction
       (before building, from `1796021707`: the unpack, sum and add 22.4 us an op against ~17-18 without the
       unpack):* **-0.12 to -0.2 ms a step** (~3-5 us an op, 48 ops), on top of (b). **Kill:** less than 0.08 ms
       in the ABBA (`TT_TP_UNPACK=apart` against the default, one build). *As built:* the element-wise
       op's own gather reads the other card's half from its dense form, each tile's faces 0 and 1 rows
       `0..m'` straight into the tile's slot with two plain `READ`s (`tensor::dense_reads`), not the
       `GATHER` record variant first considered: a new operand layout (`tile_op::Layout::DenseRows`, lowered
       in `tile_op::lower::read` for an element-wise op of one tile row; any other reader refused by name)
       and `Session::eltwise_blocks_dense_b_as` (the op built with `a` standing in for `b`'s shape, then `b`'s
       layout and what the op reads made the dense form's). The mover checks plain `READ`s as it always does,
       so `step172`/`step173` do not apply. In `TpEngine` the held sum keeps the received dense block (its
       reserve run held until the sum is taken or made: the cross-card rules unchanged) and the residual's add
       is one `ADD_ADD` a card reading it there (`x + (own + other)`; IEEE addition commutes, so card 1's
       `p1 + p0` is card 0's `p0 + p1`); any other reader, or a capture's end, puts the half back first and
       makes the sum. `TT_TP_UNPACK=apart` (`tp::probe_unpack_apart`) keeps (b)'s put-back for the ABBA (the
       arm `9fe72ad`'s F measured, ~7.21 ms).
       **Gates (ttsim):** `step299::an_operand_read_from_its_dense_form_is_its_tiles` (`ADD` and `ADD_ADD`,
       1 and 7 rows, `N` 2,048 and 96, specials: bit for bit the op over the tiles; **negative control**
       the dense form read 16 bytes late differs; refusals by name: `a` of another row count, more than 16
       rows); `step292::a_held_sum_is_taken_by_the_residuals_add` (read dense, put back and made apart all
       the same bits over replays; read dense holds no `rows from dense` op; the control, a wrong operand,
       differs); the model's route bit for bit the oracle.
       *As first bounded (superseded):* the sum reading the other card's rows straight from the dense form
       (an element-wise operand addressed per tile into a packed slot, as `matmul::packed_a_pairs` does for a
       product's `A`): -~4 us an op, **~-0.2 ms a step**; a kernel/addressing change of the SFPU element-wise
       path, after (b).
       The dense form read by the sum directly needs a gather that reads a tile's face rows from the dense
       pieces into its slot (a `GATHER` variant, a record the B mover expands and checks: a firmware and
       `tt_isa::dm::record` change with its mover gates, `step172`/`step173`), or the SFPU element-wise path's
       unpacker pointed into a packed slot per tile (as a product's packed `A`). **Prediction: -~4 us an op,
       -0.15 to -0.2 ms a step; kill below 0.08 ms.** Not started: (a) and (b) first on silicon.
     - **Staged silicon for (a) (run at `38d98d5`; superseded by the window below).**
       ```text
       cargo xtask silicon --release --device all --filter silicon_tp_decode
       cargo xtask silicon --release --device 0 --filter step299_column_views
       # ABBA for (a), one build: O / D / D / O  (O = TT_TP_DENSE=own, `9197ea5`'s step; D = the default)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_DENSE=own cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   expected O ~7.55 ms, D ~7.3-7.4, both digest c708b02bac699b60, 49 exchanges of 2 slots;
       #   then each once with TT_TP_EXCHANGES=none, D once with --profile (the products' ops now
       #   `matmul gather + dense rows`), and one card (A) for the day's line:
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       ```
     - **Staged silicon for (b), the direct read and (a)'s fixed gate (one window, one build at HEAD,
       cards 0 and 1; supersedes the window below):**
       ```text
       cargo xtask silicon --release --device 0 --filter step299_column_views
       cargo xtask silicon --release --device all --filter silicon_tp_decode
       # ABBA for (b), one build: P / F / F / P  (P = TT_TP_SUM=apart; F = the default)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_SUM=apart cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       # ABBA for the direct read, the same build: U / F / F / U  (U = TT_TP_UNPACK=apart)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_UNPACK=apart cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       #   (F as above). Expected: P ~7.50 (the `38d98d5` default), U 0.15-0.3 ms under P, F 0.12-0.2 under
       #   U, every digest c708b02bac699b60; then F once with TT_TP_EXCHANGES=none, F once with --profile (the
       #   residual's add one op, `sfpu gather`, ~10-11 us, no `rows from dense`), and one card (A)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       ```
     - **Staged silicon for (b) and (a)'s fixed gate (as first staged; superseded above):**
       ```text
       cargo xtask silicon --release --device 0 --filter step299_column_views
       #   the fixed dealt-pack gate on card 0's grid (dealt, merged, the dense form after every replay)
       cargo xtask silicon --release --device all --filter silicon_tp_decode
       # ABBA for (b), one build: P / F / F / P  (P = TT_TP_SUM=apart, (a)'s step; F = the default, fused)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 TT_TP_SUM=apart cargo xtask bench --release \
         --device all --filter silicon_bench_models::traced_generation_stream_ceiling
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 TT_TOPOLOGY=tp:0,1 cargo xtask bench --release --device all \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       #   expected P as (a)'s D, F 0.15-0.3 ms under it, the same digest c708b02bac699b60; then each once with
       #   TT_TP_EXCHANGES=none, F once with --profile (the sum's op now `rows from dense + sfpu gather`, one
       #   SFPU pass, about the residual add's 10-11 us), and one card (A)
       TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32 cargo xtask bench --release --device 0 \
         --filter silicon_bench_models::traced_generation_stream_ceiling
       ```
- **Staged silicon order (mechanism first):** the column-view and view-exchange gates' silicon twins on cards 0 and 1,
  then `silicon_tp_decode`, then the bench; from the clean bench checkout.
- Then T5 (Inkling's expert split), as "Inkling 2 Mini across two cards" below.

Design (2026-11-29, not built; after F2's silicon numbers):
- **Placement in `burn-tt`.** A tensor's handle names per-card buffers and a placement: one card, replicated, or split
  along a dimension (`Split { dim, parts }`, each part a `DramTensor` in its card's session). A tensor-parallel engine
  (`burn-tt` `server.rs`, beside `MeshEngine`, over `tt_kernels::mesh::Mesh`) routes each op by its operands'
  placements. Weights are placed when the model is loaded, never uploaded whole to both cards first (capacity): an
  explicit call the model's loader makes (`burn_tt::place_split(param, dim)`), model-generic (it names `Linear`
  outputs, not SmolLM2's layers).
- **Routing.** A product with `A` replicated and `B` split along `N` runs on both cards and leaves its output split
  along its last dim; elementwise ops over operands split alike stay split and local (`silu(gate) * up`); reshapes that
  keep a split dim whole per card (`[1, H D] -> [H, D]` by head) stay split, so RoPE, the KV cache's append and the
  fused attention run on each card's heads with no exchange. An op that needs a split operand whole (a product's `A`,
  RMSNorm, the residual add) gathers it first: an exchange, the halves joined.
- **No join op.** A decode row is one tile row, so a column range of `[B <= 32, N]` is a run of consecutive tile
  slots: a view with a first-tile offset, as `DramTensor::rows_view` is for rows. A split product writes its half
  into its view of a whole-width tensor on its card, and the exchange sends that view's slots into the same view on
  the other card. The gathered tensor is the whole-width one; nothing concatenates.
- **The head.** Split by vocabulary rows (its product's `N`); the logits' halves gathered (96 KiB F32 a card) and the
  single-card greedy pick run on both cards: bit for bit, ties to the lower id as one card.
- **Traces.** The decode step captured as a mesh trace (`Mesh::begin_trace`); its 97 exchanges' pieces must fit one
  loaded list (1,024 pieces: ~8 a row half today).
- [x] Tensor placement in `burn-tt` (`topology.rs`): one card, replicated, split along a dimension (`burn_tt::tp`).
- [x] Column views of one-tile-row tensors; products writing into them (step 1 above).
- [x] The decode step split: products by `N`, attention by head (each card its heads' KV cache), small ops replicated,
  the head by vocabulary half with the logits gathered; then the Megatron layout (item 14).
- [x] Packed BF16/BFP over the mesh: BF16 activations and BFP8 weight parts cross as stored; the row-parallel partials
  cross as F32 dense rows by design (item 15).
- [x] Gate: `silicon_tp_decode` (silicon only, cards 0 and 1, a `SMOKE` entry): tokens and logits bit for bit with the
  one-card oracle of the same contract; burn-flex at model scale.
- [x] Measure: the split step against the single-card step, same build, same day: 7.19 ms against 7.55 (status above).

### T5. Inkling 2 Mini on two cards (plan only until T1-T3 land)
See "Inkling 2 Mini" below.

## The per-byte slope, and striping over both links (2026-11-29, from stages 1 and 2)

**Why ~22 GB/s a byte, not the wire's 48-51.** Stage 1's hop rises 1.41 -> 4.16 us from 4 to 64 KiB: 22.3 GB/s (the
same 16 -> 64 KiB; GDDR to GDDR 20.5). E1 is store and forward, one core: a transfer's bytes are read into its stage
over the NoC, then sent, then landed and written out over the other card's NoC, each stage done before the next
starts. Their measured rates ([log](../learnings/performance-log.md#ethernet-and-800g): NoC in 128 KiB in 1.76 us, 74
GB/s; the wire 48-51; NoC out 1.88 us, 70) in series give 1 / (1/74 + 1/49 + 1/70) = **20.8 GB/s**: the slope is the
three stages added, not a request size or an in-flight cap (the reads are 16 KiB requests, all issued before one
wait), and not Tensix L1 against GDDR (20.5 against 22.3). The fixed part, ~1.2 us a hop, is the record, the landing
check, the acknowledgement and the loop.

- **The lever for large transfers: pipeline a transfer's chunks** (read chunk `k + 1` while chunk `k` is on the wire
  and the partner writes out `k - 1`), towards the slowest stage, the wire: ~2.2x a byte. It needs the landing buffer
  in at least two halves and a record a chunk. Every large use gains: the data-parallel lane's gradient exchange
  (2 MB: ~94 us a direction now, ~43 pipelined), prefill activations, Inkling's per-expert outputs.
- **Striping a direction over both links** halves each link's bytes. Bounded from stage 1 (hop = 1.23 us + bytes /
  22.3 GB/s; a striped transfer is the slower half plus a second signal to wait for):
  - decode gathers: 4 KiB 1.41 -> ~1.32 us, 16 KiB 1.96 -> ~1.60: at most 0.4 us x 97 gathers = **0.04 ms a step
    (0.6%)**, under the 3% rule. Not built for decode.
  - an exchange (both directions at once, which every gather and all-reduce is) already uses both links, one a
    direction; striped, each E1 would both send and land, and one core does both stages of both directions in turn: the
    same bytes through each core, **no gain** for a symmetric exchange.
  - one-way bulk (a pipeline's activations card 0 -> card 1): ~2x a byte (2 MB: ~94 -> ~47 us; ~21 with chunks
    pipelined as well).
  - Costs: two lists to reload a transfer, two signals to wait for (one word counting to two: the same op), and a
    sender's E1 busier on both links.
  - `silicon_bench_eth_hop::ping_pong_striped` measures it (8, 32 and 128 KiB, one link against both).
- **Would stage 2 or 3 show the slope?** Stage 2's exchange does (3.00 -> 5.20 us, 16 -> 64 KiB: 22.3 GB/s); stage
  3's mesh bench does for GDDR pieces in vectored transfers (`[1, 512]` against `[1, 2048]` F32: 64 against 256 KiB a
  card, the latter two transfers).

## E1 hangs and lost additions (first priority, 2026-11-29)

**Observed** (above): an acknowledged NoC atomic addition to a Tensix credit word not counted, mid-run, twice (runs
`1795960810`, `1795962800`, each card 0's word, each in a process's exchange at 8 or 64 KiB); and an E1 that stopped
inside its receive (`1795962852`, striped 64 KiB halves on both links into shared tiles). Both appeared only with **two
Ethernet tiles of one chip issuing NoC requests at once**: the serialized ping-pongs (one link, or two links in turn)
never failed (~130,000 transfers in stage 1, ~64,000 in stage 2). ttsim runs the same sequences clean
(`step290_eth_queue`, 13 of 13), so the protocol does not deadlock and loses nothing by itself.

**What Blackhole does not give:** a `pc` for an Ethernet core (`EthernetTile/BabyRISCV/README.md`: "nor are snapshots
of RISCV `pc`s"). So the image says where it is:
- **`queue::PHASE`**, a breadcrumb: the step the loop is in (a `mover::event` code: pickup, NoC in, data sent, record
  sent, record seen, landed, NoC out, ack sent; `DOORBELL` while reading a remote doorbell; 0 between steps), written
  and fenced at each step.
- **Every NoC wait bounded** (20,000,000 polls of the counter, well inside the host's 2 s): a request that never
  completes is `error::NOC` with the count still outstanding in `queue::NOC_STUCK`, not a frozen loop.
- **Each signal's returned old value checked** (`queue::LAST_OLD`, `ANOMALIES`, the first pair): where an E1 is its
  word's only incrementer, a lost addition shows as the old value repeating (gated:
  `a_signal_whose_old_value_repeats_is_counted`).
- **The NIU from outside** (`Mover::niu`, silicon-only: ttsim does not model it, divergence row 106): every
  transaction ID's outstanding count, the completion counters, every initiator's `NOC_CMD_CTRL` and initiator 0's last
  request, read by the host while E1 is stopped. Dumped by every stalled wait in `silicon_bench_eth_hop` and
  `silicon_probe_eth_hang`.

**Confirmed 2026-11-29 (H1), `silicon_probe_eth_hang`, cards 0 and 1, run by the coordinator:**
- `e0_noc_activity` (`1795964913`, after a reset): NIU #0's counters move on every Ethernet tile of both cards with E1
  parked and idle (counters 2-5 and 14 up 120 in 3 s, 15 of 16 samples); NIU #1's never move. Base firmware uses NoC #0
  continuously.
- NoC #0 with every wait bounded (`1795965023`, `-26`, `-29`): **3 of 3 runs stopped**, `two_links_shared_tiles_noc0`
  at 4 KiB after ~8,700 transfers, card 0's X 13 end `error::NOC` in phase `LANDED`, one request on NIU #0's
  transaction ID 1 outstanding forever, the initiator idle, the link healthy: a request E1 issued never completed.
- NoC #1 (`1795965201`-`1795965347`, after a reset): **40 of 40 processes passed** (`two_links_shared_tiles_noc1`,
  `exchange_tensix_bells_noc1`, 20 back to back), no error, no receiver anomaly. The exchange 2.66 us at 4 KiB, 5.41 at
  64 KiB. A hop costs the same on either NoC (`1795965092`: 2.97 / 2.96 us a round trip at 4 KiB, 8.49 at 64 KiB).
- NoC #0 also took a link's base firmware down (`1795965092`, card 0's X 3: live status zeroed, down until a reset).
- **Done:** every E1 user starts on NoC #1 (`Mover::start`, `Mesh::new`, and so `shard::Fabric` and `Topology::Cards`);
  `Niu::Noc0` is refused on silicon by name, reachable only through the probe's negative-control door; Ethernet tests
  wait up to 10 s for both links. Failed-approaches row added.

**The cause, from tt-metal's own source** ([tt-metal-ethernet-review.md](../learnings/tt-metal-ethernet-review.md)
§4-§5, checked by the coordinator): on Blackhole, base firmware on E0 uses NoC #0 "concurrently", "occasionally",
"periodically ... for link health" (`active_erisc.cc:239-244`, `:298-305`; `erisc.h:29`), and tt-metal forces any user
ERISC onto NoC #1 (`erisc_datamover_builder.hpp:250-253`: "Base firmware may occasionally use noc0, so fabric on
'erisc0' is forced onto noc1"). E0 and E1 share an NIU's command-buffer numbers. **Our E1 issued everything on NoC #0's
initiator 0.** A base-firmware request between our register writes and our `CMD_CTRL` sends our request elsewhere (an
acknowledged atomic that never reaches its word) or leaves a count that never drains (a frozen loop in an unbounded
wait). It fits the rarity ("occasionally") and the trigger (queue mode made E1 a heavy NoC user). The old Phase 8
fabric (`link::Mover` host-posted, `shard::Fabric`, `Topology::Cards` / `MeshEngine`) runs the same image on NoC #0
too. **Base firmware stays** (owner): it owns link training and retraining, and tt-metal never replaces it either; E1
coexists with it the way tt-metal does.

**Built for the experiments (2026-11-29, gated on ttsim):**
- **E1 on NoC #1**, the default since H1's confirmation (`queue::NOC`, `Mover::start`, `Mesh::new`): every
  request through NIU #1 with its own coordinate from the NIU (`noc::me`); Tensix tiles by their translated
  coordinates (the same on both NoCs); GDDR only through each channel's NoC #1 port (`DramChannel::endpoint` hands out
  no other: SYS-1419); `Signal::Ethernet` refused (an Ethernet tile's NoC #1 coordinate is not established). Gates:
  `step290_eth_queue::the_exchange_runs_on_noc1` (4 and 64 KiB, every end, each word one ahead) and
  `gddr_pieces_move_on_noc1`.
- **Every E1 wait bounded, each with its own code:** `error::NOC` (a request's count never drained,
  `queue::NOC_STUCK`), `NOC_CMD` (the initiator never free), `LINK` (TXQ2 never idle; and BH-55: `CMD` read before every
  `STATUS` read, tt-metal `tunneling.h:73-82`), `NOC_INHERITED` (at start, a count left on the NIU by an earlier
  image). With `queue::PHASE` a stall names its wait and its step.
- **A quiesce handshake before every park (H4):** `link::park_quiesced` asks (`queue::QUIESCE`), E1 acknowledges at its
  loop's top, where nothing is in flight (`QUIESCED`), and only then is it held in reset; every bench, `Mover::start`
  and `Mesh`'s drop park this way. Gate: `a_running_e1_quiesces_before_it_is_parked` (its negative control, an
  already-parked E1, caught the first version reading a stale acknowledgement).
- **The outside view in every dump:** both NIUs (`Mover::niu`, `niu1`) and base firmware's link health
  (`Mover::link_health`: retrains, flaps, resends, drops, the PCS status `0xFFB9_800C`, TXQ2's registers; H2, H3), all
  host reads, silicon-only (ttsim models neither, divergence row 106).
- **Firmware versions** (roadmap F18): ARC tags `ETH_FW_VERSION` 24, `DM_APP_FW` 26, `FLASH_BUNDLE` 28, `CM_FW` 29, and
  each link tile's boot-results `eth_fw_ver`, on every probe's conditions line.

**The experiments, staged** (`silicon_probe_eth_hang`; each test one factor, 50,000 round trips a lane at 4 and 64 KiB,
three fresh starts a process, `--device all` two processes, repeated):
1. `e0_noc_activity`: no traffic; both NIUs of every link tile sampled for 3 s, E1 parked then idle. Counters or
   initiator-0 requests that move on NoC #0 are base firmware's; NoC #1 should not move.
2. NoC #0, the failure reproduced with every wait bounded: `two_links_shared_tiles_noc0`, `exchange_tensix_bells_noc0` -- a stall
   now names its wait (`error`, `PHASE`, the NIUs, the link).
3. NoC #1, the same sequences: `one_link_noc1` first (sanity), then `two_links_shared_tiles_noc1`,
   `exchange_tensix_bells_noc1`, many processes over. **H1 predicts no stall and no anomaly.**
4. Factors, if a stall remains on NoC #1: `two_links_no_noc` (links and E1s only), `two_links_own_tiles` against
   shared, `exchange_local_bells` (no Tensix atomic, no remote doorbell).

**If an E1 hangs, reset both cards before other Ethernet use** (`~/tt-smi-6.4.1-ubuntu-24.04 -r`): a request that
never completed may hold the NIU's count, which a restarted E1 would inherit (now reported as `NOC_INHERITED`).

**Later, once NoC #1 is clean and the slotted path exists: tt-metal's two-ERISC mode** (its Blackhole default). User
code on both ERISCs: E0's yields cooperatively to base firmware (`risc_context_switch`, syncing NoC #0's counters;
`erisc.h:20-58`, `active_erisc.cc:78-104`), E1 stays on NoC #1. Needs Ethernet firmware >= 1.7.0
(`firmware_capability.cpp:29`): the probe's conditions line reads ours.

## Transfer speed (second priority, 2026-11-29)

**The per-byte slope, ~22 GB/s:** the store-and-forward stages in series (above). Lever: pipeline a transfer's
chunks (~2.2x a byte for large transfers).

**The mesh's exchange, 39.2 us at 64 KiB of tiles on NoC #1** (`1795967612`; 38.7 on NoC #0) against the E1s' 5.4
us. Its parts, as built (corrected 2026-11-29: `Session::empty` is host-only, so no allocation op is in it):
- the **exchange op** on unit 0 (`CREDIT`, `WAIT_CREDIT`, `CREDIT`) and its barrier, in the trace, each card;
- the **E1's doorbell read** over the NoC (once a loop pass) and the **transfer**: vectored pieces from eight GDDR
  channels, 64 KiB of whole tiles for 2 KiB of row, then pieces scattered on the far card;
- the replay's start, spread over 96 exchanges (~170 us a replay, ~1.8 us an exchange: roadmap W0).

Per byte, `[1, 512]` -> `[1, 2048]` adds 21.7 us for 192 KiB: **~9 GB/s through GDDR pieces**, against 22 GB/s
Tensix to Tensix. Fixed: ~32 us an exchange. **`silicon_bench_mesh_exchange::traced_exchange_decomposed`** measures
the exchange op alone (`Mesh::null_exchange`: its entries met at once, no transfer), the chain into preallocated
tensors (`Mesh::exchange_into`) at one tile and sixteen, and each exchange's stages on the E1 counters.

**The E1 path itself, measured (`1795967599`, Z0 c):** the wire runs at 95-99% of the link (staged to landed, 0.85 us
fixed); a NoC #1 read of a Tensix source is ~71 GB/s and the NoC #1 write out ~62 GB/s at 128 KiB; Tensix to Tensix is
44-45% of the link because the stages run one after another. Pull from Tensix is not the problem; the serial stages
are (Z1).

**The floor for a split decode step's gather, estimated:** the E1 round at 4 KiB (2.5 us) + the exchange op in a trace
(the per-op control cost, ~4 us traced, roadmap W0's F16) + a share of the replay start: **~7-10 us**, under 15 us.
With a row's face rows (~2 KiB) instead of whole tiles, and the doorbell in E1's own L1 (a mover `CREDIT` to an
Ethernet coordinate), lower. The decomposition says which parts are real.

**Z0 of [zero-copy.md](../proposals/zero-copy.md), measure before building (2026-11-29):**
- [x] (a) built: `silicon_bench_mesh_exchange::traced_exchange_decomposed` now also replays each preallocated chain once
  with every E1's trace ring on (`Mesh::set_e1_trace` / `take_e1_traces`) and reports each exchange's stages on the E1
  counters (pieces read, wire, record, acknowledgement; landed, pieces written, signal; the chain's period between
  pickups), and with `TT_PROFILE` set (`cargo xtask bench --profile`) runs the same replays in the profile mode and
  writes each card's summary and per-op table. Its first run (`1795967612`) failed before measuring on a
  capture of allocations alone (host-only, no op); replaced by the exchange op alone (`Mesh::null_exchange`), the path
  gated on ttsim. Rerun pending.
- [x] (b) the cheap prototype, built 2026-11-29 (no firmware change): `Mesh::fold_begin` / `fold_end` fold a run of
  exchanges into one op a card -- each sender's list loaded once, every exchange's three entries in one unit-0 list,
  no op and no barrier an exchange; a chain keeps its order because exchange `i + 1`'s ring follows exchange `i`'s
  wait. A probe of the exchange path's floor, not an API (only unit 0 waits). Gate
  `step291_mesh_gather::a_folded_chain_of_exchanges_keeps_its_order`; timed by `traced_exchange_decomposed`
  ("folded into one op a card"). **Kill for item 1's shape: over 10 us a gather.** Run pending.
- [x] **(a)/(b) measured, `1795968174`** (unprofiled, both processes): the op alone **1.15 us**; the chain into
  preallocated tensors **10.48 / 39.27 us** at 4 / 64 KiB of tiles, folded 10.40 / 39.24 (**(b)'s kill does not apply:
  the op is not where the time is**); the E1 chain's period **2.88 / 7.47 us**. The rest (~7.6 / ~31.8 us an exchange,
  growing ~0.5 us a KiB) was **the host reloading both senders' lists over the uncached BAR every replay** (~95 ns a
  word; one 32-byte piece a tile), before either trace started: not Tensix work. Fixed 2026-11-29 (below); rerun
  predicted at ~8.9 / ~13.6 us an exchange, the bench reporting the replay's issue and wait apart.
- [x] **Persistent sender lists** (2026-11-29): `Mesh::replay` loads a sender's list only when it holds another
  trace's (or an eager exchange's) transfers; a list holding one replay's transfers, loaded with its first entry at
  the sender's next transfer (`queue::BASE`), lines up with every later replay. The sender is still settled (one
  read). The data-parallel lane gets it by merging (MNIST: ~0.76 ms of its 2.83-ms step was this reload). Gate
  `step291_mesh_gather::replays_reuse_each_senders_list_and_reload_only_on_a_change` (two traces of different
  lengths and an eager exchange interleaved, each replay moving fresh values; a mutation that keeps any loaded list
  fails it). Eager exchanges still load per exchange, word by word (a write-combining path into E1's customer L1
  would cut that ~10x; not built: ttsim cannot vouch for it, and Z1's rings remove the per-exchange list).
- [x] **The profile mode with a mesh** (`1795968219` failed on card 0, as did the data-parallel lane's profiled
  exchange): the profile mode (and batching off) syncs each op and replay at once, so card 0 waited for card 1's
  unissued half until the list's deadline. `Mesh` now issues both cards before either syncs (`Session::defer_sync`,
  `finish_deferred`). Gate `an_exchange_between_unbatched_sessions_issues_both_halves_first` (batching off is the
  same sync, and ttsim refuses the profile mode; fails with the deferral removed). Silicon: rerun `--profile`.
- [x] **Measured (`1795975987`; DP `3215cf9`):** the mesh bench's issue 33.6 / 26.9 us a replay (a handoff ~20-30 us
  on a one-unit trace); **MNIST DP 2.26 ms a step (~1.14x one card), transformer 4.25 ms (~1.78x)**. Open, low
  priority: skip the worker for a trivial half, or a spinning handoff.
- [x] **One kept thread, not a thread a replay** (`98f9547`, `mesh.rs` only, on `2fa2a06`): a spawned thread cost
  ~0.07-0.1 ms a replay (`1795972743`: the mesh bench's issue 5.3 -> 104 us; the transformer's step 4.20 -> 4.41 ms;
  MNIST 2.58 -> 2.44 ms, its issue 0.435 -> 0.318). Card 1's half of `Mesh::each_card` now runs on the mesh's own
  worker, started on first use on silicon, fed through a channel; a guard waits for the job's end on every path out
  (the scoped-thread pattern with a kept thread). Unit tests `mesh::worker` (both halves meet at a barrier on one kept
  thread over 1,000 calls; a panic in either half raised after both end). **Predicted:** the mesh bench's issue back
  to ~5-10 us; the transformer <= 4.20 ms; MNIST toward ~2.2 ms. The DP lane can route its per-card input writes and
  output reads through `Mesh::each_card` too.
- [x] **Both cards' replays issued at once** (`2fa2a06`, standalone on `aef418b`'s queue mode): the data-parallel
  lane's MNIST replay issue (0.435 ms at `f4aa420`) is each card's trace start, a few uncached writes a unit (~1.8 us,
  120 units a card), card 0's then card 1's on one thread, so card 1 started ~0.22 ms late. `Mesh::replay` now runs
  both cards' `Session::replay` at once (`Mesh::each_card`: card 1's on a second thread on silicon; card 0 then card 1
  on ttsim, which is not reentrant), each sync deferred until both have issued. `Session` is `Send`. **Predicted:**
  MNIST's replay issue 0.435 -> ~0.24 ms (one card's starts plus a thread), its step 2.58 -> ~2.1-2.2 ms; the
  transformer (0.058) unchanged within noise. ttsim: `step291` 12 of 12 (`each_card_runs_on_both_cards_in_card_order`);
  the concurrency is silicon's to show. The single-card lever under it is roadmap W0's "replay's start" (a firmware
  change: one entry a card that starts every unit).
- [x] (c) an E1 NoC #1 read's rate (`1795967599`): Tensix -> TX stage 1.835 us at 128 KiB (~71 GB/s), RX -> Tensix
  2.099 us (~62 GB/s); GDDR hop 1.65 / 2.26 us at 4 / 16 KiB (`1795967565`). A read is not the bound; the serial stages
  are.
- [x] (d) **built and gated on ttsim, 2026-11-29; silicon pending.** A Tensix NC `WRITE_L1` / `CREDIT` into an enabled
  Ethernet tile's L1 on NoC #1.
  - **The coordinate:** an Ethernet tile is named on either NoC by its *translated* coordinate, `(20 + rank, 25)`
    with the enabled endpoints in index order (`EthTile::translated`; `NoC/Coordinates.md`'s `Y = 25` diagrams, which
    show exactly our cards' mask; divergence row 59's silicon reads at E12 and E13). The raw row-1 coordinate is NoC
    #0's only (`Y < 2` keeps raw `X`, which runs the other way on NoC #1). ttsim's NIU #0 and #1 both read it on all
    twelve; E12 and E13, which ttsim keeps unharvested, have none.
  - **What is admitted:** the card's decode takes an Ethernet coordinate only for `WRITE_L1` into the ring's TX slots
    (`eth::tensix_may_write`, `0x20000..0x40000`) and `CREDIT` of the ring's doorbell (`eth::tensix_may_credit`,
    `ring::READY`); NC runs them only on NoC #1 with writes not alternating (`error::DIRECTION` otherwise, B always).
    The host also needs the tile named (`DataMover::set_eth_writes`, `EthWrites::of`, enabled tiles with a translated
    coordinate) and NC's writes on NoC #1. `READ_L1` and multicasts of an Ethernet tile stay refused. A PAIR packet's
    writer section is checked against B's state, so Ethernet entries there are refused until Z2 needs them.
  - **Gate `step297_eth_push`** (ttsim 4 of 4; runs on silicon too): each tile's `NOC_ID_LOGICAL` on both NIUs equals
    its translated coordinate (reads only); NC's writes of 64 B-16 KiB at three skews into two tiles' TX slots and a
    credit of each doorbell land byte for byte, a third tile untouched; the host's refusals; and 13 raw entries the
    card refuses with nothing written (NoC #0, alternating, B, RX slots, mailbox, firmware L1, past the slots, another
    word, `(19, 25)`, `(x, 24)`, a read). Mover gates `step172`, `step173`, `step218`, `step242` pass.

**Z1 of [zero-copy.md](../proposals/zero-copy.md): the slotted ring in E1 (2026-11-29, built and gated on ttsim; silicon
pending).**
- [x] `tt_isa::eth::mover::ring`: `depth` (1-8) slots of up to 32 KiB each way (TX `0x20000`, RX `0x40000`, 128 KiB
  each; a slot past one 16-KiB TT-link command goes as several, one a loop pass), per-slot 32-byte records, one
  acknowledgement count, the doorbell `READY` (the one word a Tensix may credit), descriptors placed by the host in
  one 48-KiB region where queue mode's list was (the TX side from its start, the RX side down from its end, refused
  where they would meet; 64 pieces and 128 NoC requests a page); error codes `RING_ORDER`, `RING`. The modes do not
  mix in one start (`ring::MODE`).
- [x] **Sender** (`eth_e1` `tx_fill` / `tx_send`): page `k` begins once `READY` reaches `k + 1` and its slot is free (the
  partner's count past `k - depth`); a pulled page's pieces are read over NoC #1 under read ID `10 + k % 4` (up to four
  fills in flight) while earlier pages are on the wire; a pushed page's slot is the producer's (`channel::Ring::eth`,
  `Ring::send` unchanged: `WRITE_L1` into the TX slot, `CREDIT` of `READY`, waits on a `freed` word E1 credits as
  slots free). Data then the record on the same TX queue, one queue command a loop pass, never a blocking wait.
- [x] **Receiver** (`rx_step`): records seen in order and each checked (its seq, its RX slot address, its TX entry
  against the receiver's own, else `RING_ORDER`); a **landing watermark** (records seen before a read of
  `OUTSTANDING_WR_CNT` that is zero are in L1: no wait per record, unlike tt-metal which trusts order alone);
  write-outs issued under write ID `2 + k % 8` without waiting; pages completed in order (each one's ID drained), a
  page's signal after its writes; one acknowledgement count, coalesced, frees TX and RX slot together.
  **One level of acks, not two:** depth x slot (128 KiB) covers the fill + wire + write-out + ack round trip (~1.3 us
  at 16 KiB against 2.7 us of wire for 128 KiB), so a first-level ack would free nothing the sender waits for. A count
  cannot go stale under a TX re-send (any value it carries is true).
- [x] **Persistent descriptors:** `Mover::load_ring` loads both ends' entries once, while idle; page `k` is entry
  `(k - BASE) % len` on both, so a list holding one replay's pages serves every replay unloaded.
- [x] Gate `step298_eth_ring` (ttsim dual chip, 6 of 6): pages in order bit for bit at depths 1 / 2 / 8 and 4 / 16 KiB
  slots, a list reused for a second run; GDDR to GDDR, four channels a page; a Tensix NC pushing seven pages through
  depth 2 (`Ring::eth`, `check_send`, `freed` counted); negatives -- a withheld doorbell credit is `RingStalled`
  naming the doorbell and the page goes once credited; three forged records (another page's, the wrong slot, the
  wrong entry) each `RING_ORDER`; the host refuses malformed pages and a busy reload (it caught `load_ring` reading
  queue mode's doorbell). Firmware mutation: a sender that refills a slot before its ack fails the pull and push
  tests. step290 (16), step291 (11), step297 (4) unchanged.
- [x] **Silicon (`0e23e41`):** `ring_small` passed (`1795971944`, 200 runs bit for bit); `ring_throughput`
  (`1795971955`) **slow**: ~19.5 GB/s from 16 to 128 KiB (under the kill line, and under queue mode's ~22), ~0.9 us a
  page fixed, 2,304 KiB GDDR -> GDDR in 209.9 us (11.2 GB/s). `Mesh` on the ring (`1795971979`) lost to queue mode
  (7.17 / 11.68 against 3.12 / 7.70 us; its replay issue 0.7-1.1 ms; the `[1, 2048]` chain's descriptors did not
  fit), so **`Mesh` is back on queue mode** with its lists loaded once a trace (`aef418b`).
- [x] **The decisive check (`1795976350`): the ring survives.** E1 L1 -> E1 L1 at 16 / 32 KiB pages: 38.05 / 37.52
  GB/s; 8 / 4 KiB: 19.35 / 9.72 GB/s -- 64 pages ~27 us whatever their size, a ~0.42-us floor a page.
- [ ] **Stage 1, the per-page floor** (built, ttsim-gated; silicon pending). Two causes: the meter's own stamps (~7 L1
  accesses each, ~6 a page, on in every timed run) and one record and one data command a page. Now:
  - **Batches:** the filled pages from the next to send whose reads have landed, in contiguous slots, all but the last
    whole, go as one data range (in 16-KiB commands) and **one record** carrying the page count; the receiver takes
    the count (each page's entry still read and checked; a count past the slots' end is `RING`), treats a whole record
    older than the one it waits for as stale and a newer one as `RING_ORDER`.
  - **A stamp-free span:** `ring::SPAN_FROM` / `SPAN_TO` (set by the host while idle) and `SPAN_START` / `SPAN_END`
    (E1's counter at that pickup and that acknowledgement); every timed run now uses it, the trace ring only for the
    per-page tables.
  - Gates: step298 6 of 6 (a mutation reading every record as one page fails four), step297 4, step290 16.
  - **Predicted:** 4 / 8 KiB pages 9.7 / 19.4 -> >= 30 GB/s (batches of 16 KiB or more); 16-32 KiB ~38-40 GB/s
    (unstamped); pull and push gain where pages queue up behind each other.
- [x] **Stage 1 measured (`69e1955`):** 4 / 8 KiB pages 13.6 / 23.6 GB/s (from 9.7 / 19.4), 16 KiB 36.6 (38.1), 32 KiB x 4
  **28.0 (37.5): a regression.** A batch could be the whole ring and is acknowledged whole, so each lap waited out the
  acknowledgement's round trip with nothing to send; small slots held too few bytes (8 x 4 KiB = 32 KiB, ~0.7 us of
  wire) to cover that round trip (~1.5 us).
- [ ] **Stage 1b** (built, ttsim-gated; silicon pending): **a batch is at most half the ring and one 16-KiB TT-link
  command** (a page past one goes alone: 16-32 KiB pages are sent as at `3df7e3d`); **up to 32 slots** (write IDs
  shared by slots 8 apart: pages complete in order), so 4 KiB x 32 or 8 KiB x 16 keep 128 KiB in flight; and a
  **data-only probe** (`ring::PROBE_DATA_ONLY`: no records, slots freed at once) for the wire-and-loop floor
  beside each geometry. step298 7 of 7 (depths 16 and 32 added). **Predicted** (`ring_l1_to_l1`): 4 KiB x 32 and 8 KiB
  x 16 >= 30 GB/s (batches of 16 KiB, half the ring in flight across the round trip); 16 KiB x 8 and 32 KiB x 4 back
  to ~38 (no page size under `3df7e3d`); 4 / 8 KiB x 8 bounded by bytes in flight (~19-24); the probe ~42-46 GB/s at
  16-32 KiB (wire + loop), the record and ack costing the difference.
- [ ] **Stage 2, push in batches** (built, ttsim-gated; silicon pending): `channel::Ring::send_batch` (one wait for the
  last slot, every page's writes, **one** `CREDIT` of `n`: the T7 wait for the writes is paid once a batch) and
  `check_send` for one-consumer rings (a write into a later, already freed slot counts toward that page; a credit of
  `n` completes `n` whole pages; unit test `a_batch_of_pages_is_one_wait_and_one_credit`, existing fault tests
  unchanged); gate `step298::a_tensix_producer_pushes_pages_in_batches` (12 pages through depth 4 in batches of 2 and
  4, bit for bit, `freed` exact). `ring_push_throughput` runs each geometry at one credit a page and at half the ring
  a credit. **Predicted:** a page's push cost ~1 us -> ~0.3-0.4 us at 16 KiB in batches of 4 (~35 GB/s), 2,304 KiB
  152 -> ~65-75 us.
- [ ] Stage 2', several producer NCs, only if batches fall short.
- [x] **Measured (`dfab01a`): the wire protocol is good** -- E1 to E1 39.4 / 46.9 GB/s at 16 / 32 KiB pages (51.3 /
  50.3 data only), 30.4 at 8 KiB x 16; 4 KiB pages are loop-bound (21 GB/s even data only). **The open problem is the
  two ends:** push 21.3 GB/s at best batched (2,304 KiB 127 us), pull 18.2 (2,304 KiB through GDDR 179 us). `Mesh`'s
  queue-mode exchange (3.1 / 7.7 us) stays the default.
- [x] ~~Stage 3's first step, fills six pages ahead~~ (`027f4ab`): slower everywhere (pull 7.22 -> 7.65 us, 2,304 KiB
  179 -> 207.5 us); reverted, failed-approaches row.
- [x] **The ends, measured (`1795977270`):** one NC writes ~21 GB/s into a Tensix L1 and into E1's slots alike (its
  cost an entry, not E1); E1's NoC #1 reads run 36.1 GB/s from a Tensix L1 and **15.4 GB/s from GDDR** (NoC #1's one
  GDDR port a channel). The run's credit-a-page case into a *parked* E1 never finished on silicon (ttsim finishes it,
  step297 `a_long_list_of_writes_and_credits_into_a_parked_e1_finishes`): **credit only a live E1** (every push run
  did); the bench now keeps E1 live and runs the credit cases last.
- [ ] **The design conclusion (2026-11-29): push, from several producers; never pull from GDDR on NoC #1.** A card's
  sources are GDDR tile slots (`Mesh`'s exchanges, DP's gradients). They are read where reads are fast, by B on NoC
  #0 (two ports a channel), into a producer's L1, and pushed by that unit's NC into the E1's TX slots on NoC #1, one
  batch credit a few pages (`Ring::send_batch`), **several units at once**, each its own pages (alternate slots: page
  `k` from unit `k % units`), since one NC writes only ~21 GB/s. That is the zero-copy design's own shape (each
  producing unit pushes its output) and tt-metal's (workers write the ERISC's slots). The receiving E1 writes out on
  NoC #1 (measured ~62 GB/s) as now. **`Mesh`'s exchange rethought around it:** its op becomes a `Step::Transfer` on
  `units` units (B reads a page's tile slots from GDDR, NC writes them into the E1 slot the page owns and credits once
  a batch), replacing the E1's GDDR pulls and the remote doorbell read; the arrival wait stays. **Predicted:** with 4
  producers at ~21 GB/s each the push is bound by the wire (~39-47 GB/s at 16-32 KiB pages): 2,304 KiB in ~55-65 us
  (from queue mode's ~0.26 ms and the pull ring's 179); a decode-size exchange (4-64 KiB) gains little over queue
  mode's 3.1 / 7.7 us (E1's period) and must not lose. Kill: the 4-producer push under 30 GB/s, or the DP step under
  3% better.
- [x] **`1795977504`: several producers do not scale past ~30 GB/s into one E1** (1 / 2 / 4 NCs: 21.2 / 26.2 / 29.3 GB/s
  combined), under the wire's 39-47; its inbound *read* data reached 71 GB/s, so it is the tile's write path (cause
  not established). GDDR pulled in 8 channels a page: 8.8 GB/s (worse than 4's 15.4). The credit-a-page stream hung
  again -- **a bench deadlock, not hardware** (`b88c5e5`'s isolated probes all pass: a gated list needing two
  enqueues behind a full 512-entry ring; operating notes); probes
  `credit_probe_{credits_only, writes_then_tensix_credits, writes_then_credits, writes_then_credits_paced}`
  separate its factors, each reading only the NC's tile after a stall (its last credit's returned count).
- [ ] **Striping the push over both links (bound, 2026-11-29):** each card has two E1s; with its producers split
  between them, a card's sends take 2 x ~29 GB/s of NoC #1 writes in (each E1 then also receives the other card's
  half on its link and writes it out at ~62 GB/s). Bound: **~50-58 GB/s a direction**, 2,304 KiB in ~40-50 us plus
  ~3-5 us fixed, against the push ring's single-E1 ~30 and queue mode's ~0.26 ms.
- [x] **`5d5c2bf`:** a `CREDIT` a page halves a producer (21.1 -> 10.2 GB/s; four 29.5 -> 16.9 combined): credits go once
  a batch.
- [x] **The gated-list deadlock refused by the API** (2026-11-29): `DataMover::enqueue_held` queues a list whose
  completion the host must enable (a start gate); until `release_held`, any enqueue that would wait for room behind it
  is refused, `DmError::RingFull { need, ring: 512, held }`, never left waiting; a held list must fit now. Gate
  `step297::a_list_behind_a_held_list_that_does_not_fit_is_refused_by_name` (a mutation removing the refusal times out
  instead). The benches' gates use it.
- [x] **Killed (`77c88f5` run): several producers on one ring, and the striped push.** One E1 with 1 / 2 / 4 producers
  19.08 / 11.16 / 6.43 GB/s; both links with 2 each 16.53 (kill line 40). The ring's 128 KiB of slots hold two 4-page
  batches: one producer overlaps writing with sending; several each hold one batch, write at once and wait out the
  send and acknowledgement together. Failed-approaches row (retry only with more slot space a producer: a
  one-direction link giving the sender the idle RX region too); `ring::PRODUCERS` and its code deleted. Kept: the
  single-producer ring, push (Z0 d), batched credits, `enqueue_held`, and the ring's words read only with a list
  loaded.
- [x] **The TP transport, as it stands (2026-11-29), for the owner:**
  - **`Mesh`'s exchange is queue mode,** lists loaded once a trace, both cards issued at once on a kept thread:
    **3.1 / 7.7 us an exchange** at 4 / 64 KiB of tiles (`1795975987`: 3.26 / 7.85), the E1's own period; kill
    criterion 1 (15 us) and the zero-copy 6-us bar met at 4 KiB. The data-parallel lane's MNIST step 2.26 ms (~1.14x
    one card), transformer 4.25 ms (~1.78x).
  - **The ring's wire protocol is good:** 39-47 GB/s E1 to E1 at 16-32 KiB pages (`dfab01a`), records batched.
  - **Its ends are the bound, ~19-21 GB/s an E1:** one producer NC writes ~21 GB/s (its cost an entry), an E1 takes
    ~29 GB/s of writes in, and E1's NoC #1 reads from GDDR run ~15 GB/s (pull is a dead end). Push from one producer
    reaches 19 GB/s (2,304 KiB in ~122 us, against queue mode's ~0.26 ms through GDDR pieces).
  - **Not the default, no consumer yet:** the ring would pay for bulk transfers (DP gradients: ~0.14 ms of MNIST's
    2.26-ms step, ~6%) once `Mesh` has a transfer op (B reading GDDR on NoC #0, NC pushing), not for decode gathers.
- [ ] **Recommendation: tensor parallelism itself next (T4), on queue mode.** A split 1.7B decode step pays ~97 gathers
  of 4-16 KiB; at queue mode's ~3.1-3.5 us each that is ~0.3-0.35 ms on a step whose halves are 2.90 + 2.73 ms, a
  predicted **~5.9-6.0 ms against one card's 7.66 (~1.28x)**, kill criterion 2 the measured step. The ring cannot
  help it (a 4-KiB page costs ~1.9 us on the ring against the E1's 2.9-us period: < 0.1 ms a step, ~1%). Then
  Inkling's expert split (per-expert outputs, ~37 KB a visit, 48 a token: also small, queue mode). More transport
  work (the DP transfer op on the single-producer ring, ~6% of MNIST's step) is the data-parallel lane's choice.
- [x] (superseded) **Several producers on one ring, each its own doorbell** (built, ttsim-gated; silicon pending; not for safety:
  atomics into E1 L1 are fine): pages in batches of `b`, batch `j` from producer `j % P` (`ring::PRODUCERS`,
  `BATCH`); producer `p` credits `ring::ready_word(p)` once a batch; E1 lets page `k` go once that word covers `p`'s
  pages through `k`, and credits every producer's `freed` word (`ring::freed_word`) as slots free
  (`Mover::load_ring_producers`). Gate `step298::several_producers_push_one_ring_each_on_its_own_doorbell` (two NCs,
  alternate batches of 2, 12 pages bit for bit, both freed counts exact; withholding producer 1's credits stops the
  ring at its first page with producer 0's later batch behind it, `RingStalled`). A one-consumer `Ring::check_send`
  does not model alternating producers: each producer's list is built by `send_batch`, unchecked across producers.
- [x] **`1795978440`:** one producer 18.81 GB/s on the E1's span (4 a credit); two producers stopped at once with
  `RING`: E1 read a half-written producer configuration mid-load (silicon only). Fixed and gated (step298
  `a_half_written_producer_configuration_is_not_read`; the old read fails it); failures now print the code's name and
  both ends' mailboxes.
- [x] (measured, killed above) **Bench `ring_push_producers`** (2,304 KiB, 16-KiB pages, 4 a credit, gated start): one E1 with 1 / 2 / 4
  producers, and both links' E1s with 2 producers each. **Predicted:** one E1 ~21 / ~26 / ~29 GB/s (its write-in
  cap); both links ~45-55 GB/s, 2,304 KiB in ~45-55 us (from 127 us). Kill for the striped push: under 40 GB/s.
- [ ] Next, in order: the credit probes; then the push ring striped over both links with 2-4 producers an E1; a unicast `WRITE_L1` of several
  requests an entry (as `WRITE_L1_MCAST` already loops), which would lift one NC past ~21 GB/s (a mover change: its
  read gates); then the push ring with 4 producers (`ring_push_throughput` extended); then `Mesh` on it.
- [x] (measured above) **The ends, measured before more change** (built, ttsim-gated; silicon pending):
  - `silicon_bench_eth_ring::nc_write_rate`: 1, 2 and 4 Tensix NCs writing 256 x 16 KiB each into one E1's TX slots
    at once, against one NC into a Tensix L1, and with a `CREDIT` a page; lists held at a start gate (an enqueue's BAR
    writes would be in the time). **Predicted:** one NC into a Tensix L1 ~70-75 GB/s (the log's 74.9), into E1's L1
    ~45-60; with a credit a page ~20 (the T7 wait ~0.5 us a page); two or four NCs into one E1 up to ~60-70 aggregate
    (E1's NoC #1 ingress). If one NC into E1 is near 60, push needs batches only (and lists with no per-page wait); if
    it is near 20-25, several producers (each unit pushing its own output, as the design has it).
  - `e1_read_rate` (`ring::PROBE_DATA_ONLY` = 2: a pull's reads alone, slots freed as they land; step298
    `the_read_probe_reads_pages_and_sends_nothing`): 1 and 64 pages of 16 KiB from one Tensix L1 (one read a page)
    and from GDDR (four 4-KiB reads a page, four channels). **Predicted:** Tensix ~55-70 GB/s (the log's 71 for a
    128-KiB read), GDDR ~25-35 (NoC #1's one port a channel). Whichever is under ~40 bounds the pull. (the T7 write-ack before `CREDIT` is
  the producer's bound). Stage 3, pull: several pages' NoC #1 reads in flight without waiting between requests.
  Then the ring's per-replay reload, descriptor capacity, and `Mesh` on the ring, which must beat queue mode's 3.1 /
  7.7 us exchange before it becomes the default.
- [x] (decided by the check above) **The kill decision (2026-11-29).** After the loop rewrite (`1795976112`-`136`): pull 18.7 GB/s at 8 x 16
  KiB, 13.1 GB/s for 2,304 KiB through GDDR; push 13.9-23.2 GB/s, 15.5 for 2,304 KiB; both under 30 (the predictions
  missed by ~2.5x). The sender alone sends 8 x 16 KiB in ~3.3 us (~39 GB/s); the losses are at the ends: a pull's
  NoC #1 reads issue ~0.3 us apart and sends wait behind them; a push's single producer NC pays ~1 us a page (its
  writes acknowledged before each credit). **Decisive check:** `ring_l1_to_l1` (E1 L1 -> E1 L1, no Tensix, 64 pages
  of 4-32 KiB). **Rule, stated before the run:** under 30 GB/s at 16-32 KiB pages, the slot protocol itself caps it:
  record the kill (failed-approaches), delete the ring path, keep queue mode (and Z0 d only if a consumer uses it).
  At or over ~35 GB/s, the protocol is sound and the ends are the work: pull reads issued without waiting for the
  initiator a request (several pages' reads in flight on more than one command buffer), and push credited once per
  several pages or by several producers; neither is built until the check says so.
- [x] **The meter (`1795972756`): H-a refuted, the sender's loop is the bound.** No landing stall; trusting order
  no faster; pickups ~0.5-0.8 us apart whatever the page size with the queue never busy: ~3 loop passes a page of
  ~0.35 us (one fill a pass, data and record on separate passes, every configuration and descriptor word re-read
  from L1 each pass, a fence a stamp). **Fixed:** tables cached while a side is idle (the host loads only then), each
  page's descriptor read once into its slot's cache, every eligible fill a pass, up to four queue commands a pass,
  stamps without a fence (step298 6 of 6; the early-refill mutation still fails the pull test). **Predicted:** 8 x 16
  KiB 8.4 -> ~3.5-4.5 us (~30-37 GB/s), 16 x 8 KiB 14.2 -> ~4.5-5.5, 2,304 KiB GDDR pull 210 -> ~70-90 us; **push**
  (`ring_push_throughput`, a Tensix NC writing the TX slots, E1 reading nothing: the zero-copy mode) ~40-45 GB/s,
  2,304 KiB in ~55-65 us. The kill decision waits on both against ~30 GB/s.
- [x] (superseded by the row above) **The meter before any kill** (`silicon_bench_eth_ring::ring_meter`): per-page stamps at both ends (pickup,
  reads done, data and record issued, ack seen; record seen, landed, written out, ack issued), the receiver's
  landing-watermark stalls and the sender's busy-queue passes, and the watermark against trusting the TX queue's
  order (a probe, bit for bit every run). Hypotheses, in order: (H-a) the watermark (`OUTSTANDING_WR_CNT` zero)
  holds while pages stream in, so nothing is written out until the sender pauses at `depth`: wire and write-out in
  series, in batches; (H-b) the sender's queue: data then record, each waiting for the last command to clear,
  ~0.9 us a page; (H-c) NoC #1 GDDR reads. If the ring cannot pass ~30 GB/s, record the kill, delete the ring path,
  and keep Z0 (d) only if a consumer uses it.
- The prediction made before the run (missed): a slope of **35-45 GB/s** a byte (today 22 Tensix -> Tensix, ~9 through GDDR
  pieces), a 4-KiB page **~1.6-2.0 us** doorbell to acknowledgement, the E1 chain period **~1.8-2.2 / ~3.5 us** at 4 /
  64 KiB (today 2.88 / 7.47: the next page no longer waits for the last one's 1.6-us ack), **2.25 MB in ~55-70 us**
  (today ~0.26 ms through GDDR pieces). **Kill:** a slope under 30 GB/s at 64-128 KiB, a 4-KiB page over today's 1.48-us
  hop, a gather over 6 us once `Mesh` runs on it, or the data-parallel step under 3% better.
- [x] ~~**`Mesh` on the ring**~~ (built `0e23e41`, **reverted**: it lost on silicon, above; kept here for when the
  ring beats queue mode): an exchange's tile-slot
  ranges (merged per channel, as before) as pulled pages of up to 32 KiB (`mesh::RING`: depth 4 x 32 KiB, so a
  96-exchange `[1, 2048]` trace's 768 pages fit the tables), the last page signalling `ARRIVED` once; each card's op
  rings its sender by its pages and waits for one signal; settles are ring waits; lists loaded once a trace. Gate
  `step291_mesh_gather` 11 of 11 on the ring; a mutation dropping one page's write-out fails all four positive tests
  run. The doorbell is still the Tensix `BELL` word E1 reads (the exchange op runs on B, whose credits go out on NoC
  #0; pushing it into `READY` needs the op's credit on NC: Z2).

**The levers, in the review's order** (after the hang; [review §5 "Speed gaps"](../learnings/tt-metal-ethernet-review.md)).
S1 and S3 are not built until [zero-copy.md](../proposals/zero-copy.md) lands (owner, 2026-11-29): one general
zero-copy mechanism -- a producer writes once into consumer-owned slots, credits for flow control, persistent buffers,
no staging -- extending today's channels and credits, of which E1's slots will be one case. `exchange_many` is the one
S1 piece built ahead, for the data-parallel lane.
- **S1, card-side orchestration:** persistent destination tensors (`Mesh::exchange_into`, built), semaphore waits in
  place of barriers, the exchange folded into its producer and consumer ops rather than an op of its own; and
  **several tensors in one exchange** (`Mesh::exchange_many` / `exchange_many_into`, built 2026-11-29 for the
  data-parallel lane: every tensor's slots in as few vectored transfers as fit, one `CREDIT` and one `WAIT_CREDIT` on
  the summed counts; gate `step291_mesh_gather::several_tensors_go_in_one_exchange`). DP's transformer does 19
  gradient exchanges a step and MNIST 6, each paying the ~32-us fixed cost today; one exchange a step pays it once.
- **S2, fewer bytes:** BF16/BFP8 slots, or a decode row's face rows, not F32 whole tiles (64 KiB for 2 KiB of row).
- **S3, slotted pipelining with E1 writing, not reading:** producers (Tensix) push their tiles into slots in E1's L1;
  E1 only sends and, on the far side, writes out; several slots in flight each way. NoC #1 reads collapse onto one
  link (this repo's NoC-ownership notes), so the design has E1 write over NoC #1, never read payloads: **measure an E1
  NoC #1 read's rate before relying on one** (`one_link_noc1` reads a Tensix payload a hop: its time against
  `one_link`'s is the first figure).
- **S4, the receive side's round trips** (record, landing check, acknowledgement a transfer).
- **S5, TXQ accept-ahead** (`DATA_PACKET_ACCEPT_AHEAD`, tt-metal 32).

## Inkling 2 Mini across two cards (expert parallelism)

Developed on branch `inkling-2-mini` by another lane ([inkling-2-mini.md](inkling-2-mini.md),
[inkling-speed.md](inkling-speed.md)); this lane does not edit those files.

- **Why two cards:** BFP8 experts (27 GB) do not fit one card beside the 8.6 GB of traces; BFP4 experts fit but cost
  quality (top-1 92.19% against HuggingFace).
- **Experts split by id:** experts 0-63 on card 0, 64-127 on card 1, each card's GDDR holding half (13.5 GB). The rest
  (attention, projections, router, message gates, norms) replicated, or its products split by `N` as in the 1.7B.
- **Bit for bit with one card:** each card computes the routed experts it holds (0-8 of a token's 8); the per-expert
  outputs, not their sum, are gathered, and both cards sum them in the single-card `moe_experts` order. A gather of at
  most 8 rows of the hidden width a visit (~37 KB at F32), 48 visits a token.
- **Load:** a token whose 8 experts all fall on one card gains no time; the capacity use holds regardless.
- **What each card runs:** `Session::matmul_routed` over its own experts only: the token's ids remapped to the card's
  local expert slots, ids it does not hold skipped (a routed product that takes an id range or a mask: the Inkling
  lane's code, asked for through this plan). The per-expert outputs land in fixed slots of a `[8, hidden]` tensor on
  each card, zero where the other card computes; an exchange of each card's rows (the vectored entry takes any rows'
  slots) gives both cards all 8, and the weighted sum runs replicated in the single-card order.
- **Coordination:** the routed products (`Session::matmul_routed`) and the ids carried from the router are that lane's;
  this lane adds the per-card expert placement and the gather once T4's placement lands.

### T5 design v2 (2026-11-30): the experts' `down` is row-parallel by expert

The per-expert gather above is **not** bit for bit one card: the routed `down` (`Routed::Rows`) sums a token's 8
experts inside one F32 `K` chain over their blocks in ascending id order (the dense form's chain with exact zeros for the
unchosen experts), not as 8 rows summed afterwards. With experts split by id range, card 0's chosen experts are a
prefix of that chain. So the split is the 1.7B's Megatron `down` with a data-dependent `K` mask, and it takes the
**owner's ordering contract for two cards as it stands**: two `K` halves (card 0's experts, card 1's), each its own
chain from zero, summed in F32, card 0's first, rounded once.

- **Layout.** A card's expert matrices are `[its 64 experts, one zero block]`: `gate`/`up` `[2304, 65 x 1152]` (columns),
  `down` `[65 x 1152, 2304]` (rows). The one-card oracle's are the two halves side by side, `[E0..63, Z, E64..127, Z]`,
  130 blocks (built only for the oracle and for two cards; one card's default keeps its 128).
- **Remap, on the card, per visit** (ids are the trace's own data, ascending, I32 `[1, 8]`): card 0
  `fill(id, id >= 64, 64)`, card 1 `fill(id - 64, id < 64, 64)` (the device's scalar compare, subtract and
  `mask_fill`; 2 and 3 ops). An id the card does not hold reads its zero block: its `gate`/`up` columns are `+0`, the
  activation `softcap(0) sigmoid(0) softcap(0) = +0`, its weighted block `+0`, and its `down` rows add exact zeros.
- **What each card runs:** `gate`, `up` (routed, `Columns`) over its own matrix: a result whose values differ per card
  (a new placement, each card's own: element-wise ops run on each card, anything else refuses it by name); the
  activation and the weighting by the router's (replicated) weights on each card; `down` (routed, `Rows`): each card's
  partial, held as `Placed::Halves`. Its reader is `mlp_sconv`, not an add, so the halves are summed on their own
  (one exchange of a `[1, 2304]` F32 row, then `p0 + p1`) where the 1.7B fuses the sum into the residual add.
- **The oracle** (`TT_ROW_PARALLEL=halves` on one card, as for the 1.7B): the model runs the two cards' pipelines in
  turn over the 130-block matrices (each half's remap, `gate`, `up`, activation, weighting, `down`), then `y0 + y1`:
  the two cards' operations op for op, so two cards must equal it bit for bit. One card's default (one chain, 128
  blocks) is unchanged. The full model's BFP8 oracle does not fit one card; the bit-for-bit gates run the oracle on
  **BFP4 experts** (the whole model) and on the toy model (ttsim), and quality under BFP8 is gated against
  HuggingFace and burn-flex on its stored values (`Inkling::emulating`), the margins `step278`'s.
- **Replicated:** everything but the experts (attention, sliding and full, the loop's passes, messages, convolutions,
  router, embedding, head: ~25 MB a layer at BFP8). Splitting them is a speed lever for later, not needed to fit.
- **GDDR a card:** experts 13.7 GB (BFP8, 65 blocks), tables 1.9 GB, projections ~0.6 GB, traces 8.6 GB: ~25 GB of 32.
  Risk: loading fragments the channels (inkling-2-mini.md: the one-card BFP8 load found no runs for whole tables).

**Prediction (big-bet rule; performance contract, BFP8 experts on two cards against one card's BFP4, 78.9 ms).**
- Per card the step runs what one card runs, the 8 routed blocks read at BFP8 instead of BFP4 (the zero block is read
  as a block). The routed products are 7.4 ms a step and bound by each unit's unpack, not its reads: BFP8's twice the
  bytes cost **+0 to +7.4 ms** (central +3).
- The remap: up to 3 small ops a visit at ~25 us (this model's small-op cost, barrier included): **+3.6 ms**.
- The halves' sum: one exchange (~10 us) and one add (~13 us) a visit: **+1.1 ms**.
- **Step: ~87 ms (80 to 95)**, against 78.9 on one card with BFP4. What it buys: BFP8's quality (eager top-1 99.22%
  against BFP4's 92.19%), at about 10% more time.

**Kill criterion:** the two-card BFP8 traced step **above 110 ms** (1.4x one card's BFP4), or no fit with its traces
after one loading fix, stops this form. Then the next form is the B mover reading only a card's own experts (an
index window on `GATHER_INDEXED`: no remap ops, no zero-block reads). Bit for bit with the oracle is not a
criterion that can fail: a difference is a bug.

**Results (2026-12-01).** Engine (`burn_tt::tp`): `Engine::place_experts` (`Placed::Experts`), each card's local ids
(cached a visit), `gate`/`up` giving each card's own values (`Placed::Local`: element-wise ops, repacks and casts keep
them; anything else refuses them by name), `down` giving `Placed::Halves` through the dense-row exchange. Model
(`tt_models::inkling`): `InklingConfig::expert_halves`, `Inkling::place_experts`, the oracle's two pipelines, the cache
whole (`FixedCache::zeros_whole_in`). Gates: `step302_tp_experts` (ttsim: the engine and the model's MoE layer, bit for
bit, F32 and BFP8, negative control `probe_expert_ids_one_off`), `silicon_tp_inkling` (above). On the way:
- a stored BFP matrix is laid by column for the products, which only a `GATHER` reads (`LAYOUT`, `1796078445`):
  experts are dealt as F32 and each card's half stored on its own, as the 1.7B's split weights; dealing a stored one is
  refused by name;
- a cache placed by heads meets attention with a bias and sinks, built only replicated (`1796079362`): Inkling's cache
  stays whole;
- **on `Tt` the oracle is not bit for bit two cards** (`1796081890`, `1796082099`, the prelude probe): two cards on
  `Tt`, two cards on `TtBackend` and the oracle on `TtBackend` agree bit for bit, the oracle on `Tt` differs (6 of 19
  rows, up to 8.7e-4), with one more fused sigmoid or element-wise graph in its stream. burn-fusion hands `Tt` Burn's
  composed `sigmoid`, which the chain fuser replaces by the native one only where the whole composition lies in one
  block (`step194`: the two differ in bits), so a `Tt` run's bits depend on the ops around each sigmoid. Not a split
  bug; a property of `Tt` worth closing in the fusion lane (roadmap). The bit-for-bit gate runs on `TtBackend`.

**The index window (2026-12-01, owner's decision, built next).** The profile (`1796090854` one card BFP4,
`1796091605` two cards BFP8) puts the step on op count (~3,700 ops a card, ~21 us each), not bytes: the routed
products' time rose 32% an op for 89% more bytes (a fixed ~8.5 and ~4.8 per BFP4-equivalent of bytes, in the profile's
units). The window reads only a card's own experts:
- `GATHER_INDEXED` takes a window (`base`, and the L1 slot of a zero tile): the index less `base` inside `bound` moves
  `B` as now; outside it the record reads its `A` as now and fills `B`'s slots from the zero tile in the tile's own L1
  (`op::READ_L1`), no GDDR read. Each routed job reads the zero tile once, beside its ids' tile, from the card's zero
  block. The bytes are the zero block's, so the results are the zero-block form's bit for bit.
- The per-card id remap ops go: both cards read the router's ids, each with its own `base`.
- **Prediction:** -2 to -4 ms a step (90.75 -> ~87-89 ms; the routed products' busiest card reads 5.06 of 8 blocks
  from GDDR on average, the other slots copied in its L1; the remap ops gone). **Kill:** less than 1.5 ms (the same
  day, ABBA) deletes the window and its code and records it in failed-approaches.
- **Killed (2026-12-01), deleted** (code at `335b064`, `9819c83`): ABBA on `Tt` with BFP8, window 92.78 / 92.85 ms
  against the remap's 91.04 / 90.98, **+1.8 ms**; with fills in runs of up to 11 slots, BFP4 on `TtBackend` 106.91
  against 105.63 and BFP8 on `Tt` wrong (top-1 7.81%: not found). Bit for bit its oracle while it held (BFP4, both
  forms); `step280`, `step12_mnist` on silicon, the mover's read gates on ttsim. Why: the routed products are bound by
  each unit's fixed and unpack work, so the reads saved were worth ~2.9 ms at most, and a fill through the mover's
  general entry path cost about what the batched read it replaced did. The remap (three small ops a visit) stays.
  ([failed-approaches](../learnings/failed-approaches.md)).

**Speed levers after it works** (each predicted before it is built): the step's op count and per-op cost (the profile:
~3,700 ops a card at ~21 us; G2's fusion work, shared with one card) first; the attention and message products split
by `N`; the halves' sum fused into `mlp_sconv`'s first op. The index window was tried and lost (above).

## Open questions

- Are `o` and `down` (32 columns a card) bound by column count or by a unit's read rate? Decides bound A or B; measured
  in T4. A `K` chain handed between two units (opt-in, slower on one card at the time,
  [log](../learnings/performance-log.md#a-columns-k-chain-handed-between-two-units-2026-10-22-card-0)) is the lever if B.
- Doorbell placement: E1 reading a Tensix credit word over the NoC (no mover change; T1) against a mover `CREDIT` into
  E1's own L1 (a coordinate check in the B/NC images). Measured in T1's third probe before deciding.
- Per-card submission (each card's trace replayed without the host between them) is T3's mesh trace; one server thread
  still drives both cards in `burn-tt`.
- **Resolved (2026-12-05): a capture reading another trace's split result.** Found serving
  ([serving.md](serving.md)): a sampler captured after a decode step's trace chose other tokens than the same ops
  run eagerly (`1796421571`). The cause: `begin_trace` joined every split result eagerly before the capture, so the
  capture held no join of the step's logits, and each replay, after the step's replay had re-split them, read the
  other card's columns of an earlier step. Now another trace's split results (`split_outputs`, still split) stay
  split into a capture: an op of it that reads one whole joins it inside the capture (recorded, replayed each
  time), and the joined result is whole after each of its replays; any other split result is joined before the
  capture as before (nothing rewrites it). One it does not read stays the other trace's split output. Gate
  `step292::a_capture_reading_another_traces_split_result_joins_it_at_each_replay` (failing before the fix from
  its first round).
