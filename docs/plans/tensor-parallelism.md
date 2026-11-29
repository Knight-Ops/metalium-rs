# Tensor parallelism across two cards

Status (2026-11-29): **T0 written; T1 built, gated on ttsim and measured on silicon (stages 1-2: an exchange of 4-16 KiB
is 2.5-3.0 us, under kill criterion 1 at the E1 level; one stall in stage 2: the bench's start, fixed); stage 3 (the mesh bench, the final
verdict) waiting; the stall in stage 2's second process was the bench's own start (fixed); T2 and T3's eager and traced exchange built and gated on ttsim (`tt_kernels::mesh`).** T4 not started. Lane: branch `tp-mesh`. Roadmap W10.
Tests of this lane are numbered `step290`-`step299` (other lanes are below 290).

Two cabled p150a cards. Targets, in order (owner, 2026-11-29):
1. **SmolLM2-1.7B batch-1 decode split across both cards** (the latency use).
2. **Inkling 2 Mini across both cards** (the capacity use: its 27 GB of BFP8 experts cannot run traced on one card).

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

**Kill criteria (the latency use):**
1. **F2:** a device-driven two-card exchange of 4-16 KiB, Tensix L1 signal to Tensix L1 wait, median over warm runs,
   **above 15 us** (bound B's step at 15 us is 7.45 ms, under the 3% rule) kills the latency use before any model work.
   The proposal's ~20 us hop and tt-metal's ~5 us all-gather bracket it.
2. **T4:** the 1.7B's split step on silicon not at least 3% faster than the single-card step it is bit for bit with
   (7.66 -> 7.43 ms or better, the same day, the same build) stops the latency use there.

**The capacity use stands either way.** Inkling 2 Mini's BFP8 experts (27 GB) do not fit one card beside its traces;
the same foundation (per-card sessions on every tile, device-driven transfers, placement) is what puts half the
experts on each card. Foundation work is not wasted if the latency use dies.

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
- [x] **The stage-2 stall, rerun `1795962449`: found, a bug in the bench's start, fixed 2026-11-29.** The rerun's first
  process passed again (exchange 2.460 / 2.632 / 2.999 / 5.208 us); its second stalled at **4 KiB**, chain 0, and the
  new dump named it: all four E1s running, no error, both senders at their limit (sent = acknowledged = issued = 1,000),
  both receivers at 1,000 received and signalled, card 0's word 1,001, **card 1's 1,000 of 1,001**. Each card's credit
  word is both its sender's doorbell and the arrival word for the other card's halves. The bench started round 1 by
  host writes *after* loading both queues: card 0's word (fenced), then card 1's, posted. Card 0's E1 sees its word,
  sends, and its half's atomic add can reach card 1's word before the host's posted write of 1 does, which then
  overwrites 2 with 1: card 1's sender is one round short from then on, and the chain stops one short at its limit.
  A race of one hop (~1.4 us at 4 KiB) against a PCIe read and a posted write, decided by microseconds: it passed in
  three processes and lost in one; nothing the first process left behind enters it (each size zeroes the words and
  restarts the movers). Not silicon-only and not a lost packet.
  - **Fix:** both words set to 1, fenced, before either queue is loaded; the host never writes them again.
    `Mover::load_queue` now accepts a doorbell already past what the end has sent (it sends from the new list at once),
    which it refused before. `Mesh` was not affected: it zeroes its words before any queue is loaded and never writes
    them again.
  - **Gates:** `step290_eth_queue::the_benchs_exchange_sequence_runs_to_the_end_at_every_size` (the bench's sequence in
    the fixed order, every end checked, each word one ahead of the rounds) and its **negative control**
    `a_host_write_after_an_arrival_loses_it_and_stops_the_chain` (the old order with the race made certain: the chain
    stops with card 1's word one short, `[21, 20]`, the silicon dump's state); `step290` 11 of 11.
  - **The first stall (`1795960810`, 64 KiB) does not match this cause:** it stopped mid-run (chain 5, round 5,932) on
    card 0's wait, while this race acts only at chain 0 and leaves card 1 short, failing card 1's wait in chain 0 --
    which that run, with the same waits, would have reported. It is still open; the dump and the parks stay in the
    bench to name it if it recurs.
- [ ] `silicon_bench_mesh_exchange` (silicon, cards 0 and 1, sessions on every tile; written and compiled, **not run**;
  its chain checked on ttsim by `step291_mesh_gather::a_trace_of_chained_exchanges_replays`): a trace of 96 chained
  `Mesh::exchange`s of a decode row's halves (F32 `[1, 512]` and `[1, 2048]`, the bytes of BF16 `[1, 1024]` and
  `[1, 4096]` as whole tiles), host-timed a replay over 96: **`g`, an exchange on the critical path as the split step
  pays it (ops, barriers, vectored transfers). Decides kill criterion 1.** Also the eager exchange (enqueue and sync).
  **Records:** scoreboard row, performance-log entry.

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
- [ ] Tensor placement in `burn-tt` (`topology.rs`): one card, replicated, split along a dimension.
- [ ] Column views of one-tile-row tensors; products writing into them.
- [ ] The decode step split: products by `N`, attention by head (each card its heads' KV cache), small ops replicated,
  the head by vocabulary half with the logits gathered.
- [ ] Packed BF16/BFP over the mesh (widened to F32 in `Topology::Cards` today; `Mesh::exchange` copies slots of any
  format).
- [ ] Gate: `silicon_tp_decode` (silicon only, cards 0 and 1, a `SMOKE` entry): tokens and logits bit for bit with the
  single-card step of the same contract; burn-flex at model scale.
- [ ] Measure: the split step against the single-card step, same build, same day. **Decides kill criterion 2.**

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

## Open questions

- Are `o` and `down` (32 columns a card) bound by column count or by a unit's read rate? Decides bound A or B; measured
  in T4. A `K` chain handed between two units (opt-in, slower on one card at the time,
  [log](../learnings/performance-log.md#a-columns-k-chain-handed-between-two-units-2026-10-22-card-0)) is the lever if B.
- Doorbell placement: E1 reading a Tensix credit word over the NoC (no mover change; T1) against a mover `CREDIT` into
  E1's own L1 (a coordinate check in the B/NC images). Measured in T1's third probe before deciding.
- Per-card submission (each card's trace replayed without the host between them) is T3's mesh trace; one server thread
  still drives both cards in `burn-tt`.
