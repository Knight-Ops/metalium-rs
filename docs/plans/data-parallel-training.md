# Data-parallel training

Status: **in progress** (lane started 2026-11-29, branch `dp-training`). Roadmap W10 "Data-parallel
training" (B14) and the DP half of W8 (LLM fine-tuning). See "Status for the owner" just below; the predictions
table further down is kept as written before the runs.

Targets in order (owner, 2026-11-29): `tt-mnist` data-parallel on the two cabled p150a cards (its MLP,
then its small transformer), then LLM fine-tuning, then Inkling 2 Mini (plan only; scope to be
confirmed with the owner before any build).

## Status for the owner (2026-11-29, at `05835e6`)

**What data-parallel training delivers now.** Two p150a cards, each a Burn device with a replica, the gradients
all-reduced in a fixed order over the cards' Ethernet (`tt-mnist --data-parallel 0,1 --ethernet`; the TP lane's
`tt_kernels::mesh`, E1 on NoC #1), the whole step one trace a card:

| Model (every tile, a step after the first) | One card | Two cards over Ethernet | Throughput |
|---|---|---|---|
| MNIST 784-512-256-10, 64 images a card | 1.12 ms / 64 (~57,100 images/s) | **1.82 ms / 128** (~70,200 images/s) | **~1.23x** |
| Transformer (tt-mnist's), 4 sequences a card | 3.73 ms / 4 | **4.25 ms / 8** (1,883 sequences/s) | **~1.76x** |

Host-staged (the oracle transport) is slower: 3.40 / 4.75 ms (0.80x / 1.58x, before the W9 sync fix). The results are
**bit for bit** the host-staged all-reduce's, which is bit for bit the host's IEEE fold of the cards' own gradients in
rank order (on normals; specials follow the cards' add, which flushes subnormals).

**Verified on silicon** (cards 0 and 1, the owner's runs): `step293_dp_all_reduce` 3/3 (host-staged all-reduce bit for
bit the host fold, specials, a corrupting transport caught); `step295_dp_traced` 1/1 (traced = eager); `step294_dp_mnist`
4/4 over the session's runs (the MLP: every step's all-reduce = the host fold, deterministic, replicas identical, step 0
within the derived bound of one card at <= 0.048 of it; traced = eager for the MLP and the transformer; over Ethernet,
one trace a card = the host-staged eager run, both models); `step296_dp_ethernet` 7/7 at `05835e6` (the exchange is a
copy, bucketed too; the all-reduce over Ethernet = the host fold; the traced step = the host-staged one; a panicked
capture leaves no card capturing; at twelve tiles a card, the exchange's barriers hold with either card held back).
Accuracy: 89.58% after 300 MNIST steps on two cards (128 images a step) against 89.63% on one (64).

**Not verified on silicon:** three ranks (no third card; `step293`'s rank-order gate runs on ttsim's four-chip build
only); Burn's own `DistributedBackend` path (`burn-autodiff/distributed`, plain and through `Fusion<TtBackend>`: host
engine tests only, since Burn's feature cannot be built beside `Autodiff<Flex>` in this workspace); BF16 gradients
(refused for now); the CNN under `--data-parallel` (refused); the barrier gate's negative control (ttsim only, by
design).

**Where MNIST's 1.82 ms go** (rank 0's breakdown): the batch write 0.168 (host tilize and staging of 200 KB a card, the
two cards at once), the replay's issue 0.244 (a `CALL` written to each of the trace's 120 units a card over the BAR,
~1.8 us each, the two cards at once), the wait 1.149 (each card's own work ~0.85, the gradient exchange ~0.25 at the
mover's ~9.5 GB/s with its read, send and write serial, and the fold), the loss read 0.012, and ~0.25 of host round trips.
The write and the issue are host-side, ~0.4 ms of the step; one card pays its own share of both too, so the two-card
step's host share is what keeps MNIST at ~1.23x. The transformer's traces run on 16 units and its batch is small, so its
host share is ~0.1 ms and it scales ~1.76x.

**Parked or killed:** the pipelined gradient ring (zero-copy item 3, Z-#3): alive by its first measurement (the exchange
~0.25 ms, over 3% of the step) but parked, since the TP lane's ring missed its own kill line on silicon. The card-side
replay start (W9's "go", one write unit 0 fans out): lost on the pair (+15% / +26%), killed by the W9 lane. In-place
parameter updates (zero-copy item 5): killed at 1.7% of MNIST's step (failed-approaches, "Training").

**What I would do next, in order:**
1. **The batch from a resident dataset**, only as a **general burn-tt / trace facility** any Burn training loop can use
   (MNIST is the example; burn-tt is never MNIST-tuned): a dataset uploaded once per card, and the traced step selecting
   its batch on the card by a row select (`Session::select_rows`, step171) at a step index the host writes (a few bytes),
   instead of writing 200 KB a card a step. **On hold** (2026-11-29): the owner decides whether this is next or DP
   pauses here. Removes most of the 0.17 ms write (one card gains its ~0.05 too): MNIST ~1.65 ms, **~1.35x**
   predicted. DP-lane work, a gate on ttsim (the select bit for bit the written batch), then silicon.
2. **The exchange's ~0.25 ms**: wait for the TP lane's next ring attempt (Z-#3), or exchange the first layer's gradients
   (the largest, ready last in the backward pass) in their own bucket so the rest go while it is computed; measure the
   split on the cards before building more.
3. **LLM fine-tuning, data-parallel**: waits on W8's single-card LoRA on the generic Llama loader (not started). Then the
   adapters' 18-25 MB a step over Ethernet (~1-2 ms at today's exchange rate) beside a step of hundreds of ms.
4. **Inkling 2 Mini**: waits on the owner's scope choice (Phase 6: LoRA of its attention with a frozen BFP4 base, one
   card then DP; or after expert parallelism).

## Landing (2026-11-29)

Branch **`dp-landing`** (local, not pushed): `main` at `2afb266` with `dp-training` merged (`a4f99be`). Two conflicts:
`tt-kernels/src/session.rs` (main's `OpDesc` on submissions against the mesh's deferred sync: both kept, the mesh's
ring-and-wait op given `OpDesc::new("mesh exchange", [], [])`) and the performance log's index. Checked there: fmt,
clippy (default and silicon), ttsim `step291` 12/12, `step293` 4/4, `step295` 1/1, `step296` 7/7, `step300` 3/3,
`step148`, `step27`; burn-tt (and `--features distributed`) and tt-mnist tests. The W9 sync fix is already on `main`
(PR #48), so its merge here is a no-op.

**What is ready for main, as units:**
1. **The all-reduce and Burn's `DistributedBackend`** (no `tp-mesh` dependency): `burn_tt::distributed` (contract, the
   `Transport` seam, `HostStaged`, `all_reduce(_with)`, `all_reduce_many_with`, `fold`; feature `distributed`:
   `DistributedBackend for TtBackend`, with `TtTensor::pending` / `fulfil`), `attach_together` / `Serve::serve_together`,
   `TracedInference::capture_training`; `tt-tests` `burn_device::with_devices`; gates `burn-tt/tests/distributed.rs`,
   `step293`, `step295`.
2. **The resident set** (no `tp-mesh` dependency): `burn_tt::resident`; gate `step300`.
3. **`tt-mnist --data-parallel` and `--resident-data`, host-staged** (no `tp-mesh` dependency): `tt_mnist::dp`
   (`replicate`, `all_reduce_grads`, `Reducer` / `Fold` / `TtReducer`, `step`, `TracedDp`, the meter), the MLP and the
   transformer; gates `tt-mnist/tests/dp_flex.rs`, `step294`'s host-staged and resident tests.
4. **The all-reduce over Ethernet** (**depends on `tp-mesh`**): `burn_tt::mesh_pair` (`Ethernet`, `exchange(_many)`,
   `PairTrace`, `attach_kmd`, `serve_pair`), `KmdEngine` as `CardEngine<SessionBox<Kmd>>` and `Engine::mesh_pair`;
   `tt_mnist::dp::{EthReducer, TracedDpMesh, Exchange}`, `--ethernet`; `tt-tests` `with_mesh_pair`; gates `step296`,
   `step294`'s Ethernet tests.
5. **Docs**: this plan, roadmap W10/W8, the performance log and scoreboard rows, failed-approaches "Training", the
   burn-tt and tt-mnist READMEs.

Units 1-3 and 5 can land without the mesh, but the code is not split that way today: `tt_mnist::dp`, `tt-mnist`'s
`main.rs` and `step294` carry unit 4's Ethernet paths beside them, so a mesh-free PR needs those paths cut out first.

**What unit 4 needs from `tp-mesh`, not on `main`:** the mesh itself (`e081408` E1 queue mode, `b76892b` `Mesh`,
`08cc2aa` vectored transfers, `6b23252`, `c39b0cb`, `866ad97`, `2ab827e`); `a728c1d` / `bd26a7d` (E1 on NoC #1,
`Mesh::new_on`, `exchange_many`); `228e776`, `223007b`; `aef418b` (lists loaded once a trace, `Session::defer_sync`);
`2fa2a06` (`Mesh::each_card`, `Session: Send`) and `98f9547` (the kept worker), here as cherry-picks `f5cfb4d` and
`f5b1db8`; `ed52c4b` (the exchange's barriers, `tt_kernels::barriers`), here as `e3cfef1`. They must land first or in
the same PR; the cherry-picked copies carry the same diffs, so a later merge of `tp-mesh` meets them unchanged.

## Stage 4: the batch from a resident dataset (owner's go, 2026-11-29)

A general burn-tt facility, not a tt-mnist shortcut (MNIST is the example): **`burn_tt::resident::ResidentSet`**, a
dataset's columns (inputs, targets; any rank-2 F32 or I32 table, a column a tensor of `[N, w]`) uploaded once to a
device, and a batch selected **on the card** from a 1-D I32 index tensor with Burn's own `select` along dim 0 (native:
`Session::select_rows`, reading only the rows it returns; a trace replays the indices it finds, step171). In a traced
step the index tensor is the trace's input: a replay writes `batch` indices (256 B for 64 rows) instead of the batch
(200 KB for MNIST). Any Burn training loop uses it the same way: `set.batch(&indices)` inside its step.

- **Defaults must scale:** opt-in (a caller builds a `ResidentSet`; `tt-mnist --resident-data`), and bounded: its
  constructor takes a byte budget and refuses a set over it, and refuses one over half the device's free GDDR, before
  anything is uploaded. Nothing grows GDDR with the dataset by default.
- **Contract:** bit for bit the host-written batch (a select copies rows). F32 and I32 columns; BF16 tables select too
  (step171) but are not taken here yet.
- **Prediction** (cards 0 and 1, every tile, `05835e6` baseline): one card's MNIST step 1.12 -> **~1.08-1.10 ms** (its
  0.045 ms batch write becomes ~0.01 of index write plus ~0.02 of on-card select); MNIST data-parallel over Ethernet 1.82
  -> **~1.67-1.72 ms** (each card's 0.168 ms write, host tilize of 200 KB, becomes ~0.01 + ~0.02 of select), so **~1.27-1.31x**
  one card (my earlier ~1.35x held the one card fixed; it gains too). The transformer: nothing (its batch is 1 KB).
- **Kill:** an A/B at one commit (`--resident-data` against written batches) giving the data-parallel MNIST step under 3%
  better (< 0.055 ms): the facility stays as a tested API but no consumer defaults to it, and the row goes to
  failed-approaches. Correctness is a gate, not a kill: bit for bit against host-written batches.
- **Gates:** `step300_resident_batch` (ttsim, op level): the selected batch of a float and an int column equals the host's
  rows bit for bit; captured in a trace with the index tensor its input, every replay's batch equals the host's rows for
  that step's indices; **negative control:** a replay given the wrong step's indices returns that step's rows, not the
  expected ones; the budget refuses a set before uploading it. Silicon (both cards): `step294` gains the traced MNIST run
  with `--resident-data`'s path against the written-batch run, bit for bit, single card and data-parallel.

**Built** (2026-11-29, ttsim only so far): `burn_tt::resident::ResidentSet` (`upload` with a byte budget, `indices`,
`batch`, `check`); gate `step300_resident_batch` 3 of 3 on ttsim (rows bit for bit; in a trace each replay reads its
own indices' rows, the targets reshaped on the card; another step's indices read that step's rows; over budget refused
with nothing uploaded). Consumer: `tt-mnist --resident-data` (opt-in, budget 512 MiB) for traced training on one card
and `--data-parallel` (host-staged and `--ethernet`). Silicon gate (not run):
`step294_dp_mnist::resident_batches_train_as_the_written_ones`, both transports, bit for bit the written batches.

**Measured on silicon** (owner, `9704020`, clean checkout, cards reset): `step300_resident_batch` **3/3** (card 0);
`step294_dp_mnist::resident_batches_train_as_the_written_ones` **pass** (cards 0 and 1). One card: written 1.10 ms a
step against **1.05 with `--resident-data` (-4.5%)**, the same loss trajectory (2.3095 -> 0.3457) and 89.63%.
Data-parallel over Ethernet, two pairs: written **1.77 / 1.82 ms** (write 0.169 / 0.174, issue 0.248 / 0.255, wait
1.153 / 1.153) against resident **1.62 / 1.63** (write 0.013 / 0.013, issue 0.268 / 0.272, wait 1.151 / 1.157):
**-9%**, past the 3% kill; the same losses (2.3095 -> 0.3840). Both resident, two cards against one: **~1.29x**, inside
the prediction (1.27-1.31x). **Kept**; still opt-in (`--resident-data`), as the scaling rule asks.

## The design decisions this builds on

From `git show 3e4cefd:docs/plans/roadmap.md`, "Track 3" (2026-10-14), restated in roadmap W10:

- **A Burn device is one card** (`TtDevice` per card, `Topology::single(n)`), which is what Burn's
  multi-device training assumes. A data-parallel run holds one model replica per card.
- **A native `DistributedBackend` (B14)** with a **fixed-order** all-reduce. `burn-collective` is a
  fallback only: its Ring/Centralized order comes from a `HashMap` (deterministic with two cards,
  from three only its Tree is).
- **Numerics.** The same bits run to run; bit-exact against a host all-reduce in the same order (the
  oracle); not bit-identical to one card (sums reassociated), and that difference bounded against
  single-card training beside the gate. ADR 0006's reference contract is the training default.

## The contract

`burn_tt::distributed::all_reduce(parts, op)`: `parts[r]` is rank `r`'s tensor, on its own card
(ranks are distinct devices, rank order is the order given). Every card gets the same result:

- **Sum:** `((p0 + p1) + p2) + ... + p(n-1)`, left to right in rank order, each `+` burn-tt's own
  element-wise add (`float_add`) **on the receiving card**. The host only moves bytes.
- **Mean:** the Sum, then `float_mul_scalar` by `fl(1/n)`, the F32 nearest `1/n`. With two (or four)
  cards that is an exact halving (away from subnormals); with three it is not `sum / 3`, and the
  contract says so rather than pretend.

Why the arithmetic is on the card, not the host: `burn-tt` has no host arithmetic (AGENTS.md), the
fold is then the same kernel single-card training already uses to accumulate gradients
(`Gradients::register` adds with `float_add`), and swapping the transport for the Ethernet ring
changes only how bytes move, not what is computed. Every card folds all `n` parts in the same
order with the same op, so every card holds the same bits.

What the oracle checks: the host downloads each card's pre-reduction part and folds them in the same
order with the same op semantics. On ordinary normals, burn-tt's F32 add and multiply equal IEEE
(burn-op-notes, D4), so the host fold in IEEE F32 is the oracle bit for bit. Subnormals, signed
zeros, NaN and infinities follow burn-tt's `float_add` (subnormals flushed), so for those the oracle
is the same fold run op by op on one card (`step293`).

**Two cards make the order moot:** IEEE addition is commutative, so `p0 + p1 == p1 + p0` bit for bit,
and every all-reduce algorithm over two ranks (ring, tree, centralized) gives the same bits. Order
starts to matter at three ranks, which the ttsim gate covers on the four-chip build.

**Not bit-identical to one card.** A global batch of `B` split into `n` shards of `B / n` sums each
weight gradient's `B` per-row terms as `n` partial sums then a fold, where one card sums them in one
pass. The difference is bounded beside the gate (`step294`, "the derived bound").

## The seam: transport

```text
all_reduce(parts, op)  =  transport.all_gather(parts)  then  fold on every card
```

`burn_tt::distributed::Transport::all_gather(parts) -> out[d][r]`: rank `r`'s part resident on card
`d`, bit for bit. Implementations:

| Transport | How | Status |
|---|---|---|
| `HostStaged` | Download every part (one thread per card, concurrently), upload each to every other card (the card's own DMA through pinned memory, `dm::op::HOST_READ` / `HOST_WRITE`). `n (n-1)` uploads: right for two cards, wrong past four. | built |
| Ethernet (TP lane's card-to-card primitive) | Copy a resident buffer GDDR to GDDR over the cabled QSFP-DD link, no host. | needs the TP lane's primitive |

**What this lane needs from the TP lane's primitive** (`tp-mesh`, owner of `shard.rs`, `link.rs`,
`mesh_trace.rs`, Ethernet in `tt-device`, `topology.rs`, `MeshEngine`):

1. A **resident-buffer copy between two cards' sessions**: `copy(src card, src buffer) -> dst card,
   dst buffer`, F32 (BF16 later) tile slots, any number of tiles (MNIST 2.1 MB, the transformer
   167 KB, a 1.7B's rank-16 LoRA 25 MB, its full fine-tuning 6.8 GB), bit for bit.
2. **Ordered with each card's own queue**: the send waits for the gradient's producer on the source
   card; the destination's consumer (the fold) waits for the arrival. No host round trip in between.
3. **Traceable**: send/wait entries inside a training trace's stream (roadmap W10 "cross-card
   send/wait entries in trace streams"), so a DP step is one replay a card, not two.
4. **Both directions at once** (two cards exchange simultaneously), and a ring order for three or
   more chips (p300, x4 ttsim). Bandwidth target: one 400G link, 48-51 GB/s measured (scoreboard).
5. Per-card sessions on every tile (W10 box), since DP trains each card on all of its tiles.

The fold stays in rank order on every card for any `n`, so a ring transport here is an *all-gather*
ring (each card receives every part), not a reduce-scatter ring with chunk-rotated sum orders.
Bytes on the wire are `(n-1)/n` of the gradients a card a step for a reduce-scatter ring, `(n-1)` for
an all-gather; for two cards both are one copy each way.

## Two ways in from Burn

**E, explicit (what `tt-mnist` uses).** One replica a card (`Module::fork` keeps `ParamId`s), each
card's own `loss.backward()` and `GradientsParams`, then one all-reduce a parameter in the module's
visiting order (`tt_mnist::dp`), then each card's optimizer step. Works with Burn's default
(non-distributed) autodiff, beside `Autodiff<Flex>` in the same build, and the burn-flex oracle is
the same function on `Flex` with the same fold.

**B, Burn's `DistributedBackend` (burn-tt feature `distributed`).** Burn 0.21's trait
(`burn-backend/src/backend/distributed/`): `all_reduce` and `sync_collective` default to
`unimplemented!()`. Autodiff with `burn-autodiff/distributed` submits each parameter's gradient as it
completes (`submit_gradient_sync`), and Burn's sync server calls `B::all_reduce` once per device's
tensor, one parameter at a time, then writes each result over its gradient. burn-tt's `all_reduce`
returns a pending tensor for the first `n-1` calls of a group and fulfils every one of them when the
`n`th arrives (`TtTensor` cells are shared); `sync_collective(device)` waits for that device's
groups and syncs it.

Found constraints:
- `burn-backend/distributed` needs `burn-backend/cubecl` too (its `ops.rs` names
  `cubecl::device::DeviceId`); burn-tt's `distributed` feature turns on both.
- `burn-autodiff/distributed` changes `Autodiff<B>`'s `AutodiffBackend` impl to require
  `B: DistributedBackend`. burn-flex does not implement it, and Cargo unifies features across a
  build, so turning it on anywhere `Autodiff<Flex>` is built (`tt-mnist`, `tt-tests`) breaks that
  build. Hence path E for the workspace's own training, and path B gated in burn-tt's own tests.
- `Fusion<TtBackend>`: burn-fusion implements `DistributedBackend` for `Fusion<B>` (feature
  `burn-fusion/distributed`) by queueing the all-reduce in the fusion stream; it runs when the
  stream flushes. A group then completes only when every device's stream has flushed, so each
  device must be driven from its own thread (as `burn-train` does): one thread driving both
  devices would wait in `sync_collective` for a flush it never issues. Its `ensure_collective_init`
  never records an initialised group (`contains` checked before `insert`), so it never flushes
  early either. Gated with a host engine standing in for the cards
  (`burns_autodiff_sync_through_fusion_reaches_the_same_mean`, two threads): it composes. Not on
  ttsim or silicon yet.

## Predicted step times (two cards against one, card 0 numbers from the scoreboard)

Inputs (scoreboard and log, card 0): MNIST default 784-512-256-10 traced **1.31 ms** a step,
eager 1.55-1.81; the transformer traced **3.75**, eager 9.42. Host transfers through the card's DMA
(`performance-log.md`, 2026-10-03): 4 MB at ~5.6 GB/s down, ~6.6 up (host tilize/detilize bound,
not PCIe: the DMA alone runs 20-27 GB/s); ~10 us a tensor a direction for small ones. A replay start
~170 us (W9 box).

Gradient bytes:

| Model | Parameters | F32 gradient bytes | Tensors |
|---|---|---|---|
| MNIST default 784-512-256-10 | 535,818 | 2.14 MB | 6 |
| MNIST `--hidden 128` (784-128-10) | 101,770 | 0.41 MB | 4 |
| Transformer (d 64, ff 128, 1 layer, vocab 64) | 41,728 | 0.17 MB | 19 |

Host-staged all-gather a card (both cards at once): download ~0.38 ms + upload ~0.33 + 12 x 10 us
= **~0.83 ms** for MNIST default; ~0.06 + 38 x 10 us = **~0.44 ms** for the transformer. The fold
(n-1 adds and a scale a tensor) is GDDR-bound and small traced (~0.05 ms), ~35 us an op eager.

| Step | One card | Two cards, host-staged (prediction) | Throughput, weak (batch a card fixed) |
|---|---|---|---|
| MNIST traced, 64 a card | 1.31 ms / 64 | 1.31 + 0.17 (second replay) + 0.83 + 0.05 = **~2.4 ms / 128** | **~1.1x** |
| MNIST traced, 32 a card (global 64) | 1.31 / 64 | ~1.2 + 1.05 = **~2.3 / 64** | ~0.57x (strong scaling loses) |
| MNIST eager, one host thread | 1.6 / 64 | 2 x 1.6 (op building serial) + 0.83 + 0.4 = **~4.4 / 128** | ~0.7x |
| Transformer traced, 4 a card | 3.75 / 4 seq | 3.75 + 0.17 + 0.44 + 0.1 = **~4.5 / 8** | **~1.7x** |
| MNIST traced, Ethernet ring (future, one trace a card) | 1.31 / 64 | 1.31 + 2.14 MB / 48 GB/s (~0.05) + 0.05 = **~1.4 / 128** | **~1.9x** |

So host-staged DP is the oracle and the plumbing, not the speed-up on MNIST: its gradients are large
against its compute. The transformer (small gradients, more compute a byte) is where host staging
can already pay. The ring is the performance path.

## Measured on cards 0 and 1 (2026-11-29, owner's runs)

Gates, release, one gate tile a card: `step294_dp_mnist` **3/3** (`1795962490`: the MLP gate 1.97 s,
MLP traced = eager 1.89 s, transformer traced = eager 5.48 s); `step293_dp_all_reduce` 3/3 and
`step295_dp_traced` 1/1 (`1795962504`). Step 0, two cards against one, worst `|diff| / bound`:
`l1.weight` 0.048, `l1.bias` 0.001, `l2.weight` 0.020, `l2.bias` 0.000 (on burn-flex alone the gate's
arithmetic gave 0.057). The specials on silicon are ttsim's bit for bit (subnormals flushed to a signed
zero, `inf + -inf` = `0x7fc00000`): no divergence.

Timings, `tt-mnist` release, every tile, a step after the first (host quiet but for ttsim work):

| Run | One card (card 0) | Two cards, host-staged | Throughput | Predicted |
|---|---|---|---|---|
| MNIST 784-512-256-10, traced, 64 images a card | 1.34 ms / 64 (~47,760 images/s), first step 7.52 s | **3.97 ms / 128** (32,255 images/s), first step 8.05 s | **0.68x** | ~2.4 ms, ~1.1x |
| MNIST, eager | (1.55-1.81, scoreboard) | 5.67 ms / 128 (22,568 images/s) | ~0.5x of one card traced | ~4.4 ms |
| Transformer, traced, 4 sequences a card | 3.76 ms / 4 (1,064 sequences/s); burn-flex 4.22 | **4.77 ms / 8** (1,677 sequences/s); burn-flex DP 8.34 | **1.58x** | ~4.5 ms, ~1.7x |

Quality: MNIST two cards 2.3095 -> 0.3840, 89.58% test accuracy after 300 steps (38,400 images), one
card -> 0.3457, 89.63% (19,200 images); the transformer's DP loss 4.4355 -> 3.5215 on the cards, 3.5199
on the burn-flex DP oracle.

**Against the kill criteria.** K1 holds (every step's all-reduce the host fold bit for bit, runs and
replicas identical, traced = eager for both models). K2 holds (step 0 at most 0.048 of the bound). **K3
fires**: the step costs 2.63 ms more than one card's (3.97 against 1.34) where the all-gather was
predicted at 0.83; meter before anything else (below). K4 holds: the transformer's 1.58x clears 1.3x, so
host-staged DP already pays where gradients are small against compute. DP stays opt-in; no default
changes.

**Where MNIST's 2.6 ms go (inferred, not yet metered).** Two models give two points: the DP step's excess
over one card's is 2.63 ms with 2.14 MB of gradients in 6 tensors (MNIST) and 1.01 ms with 0.17 MB in 19
(the transformer). A line through them: **~0.82 ms a MB** and **~0.87 ms fixed** a step. So:
- *The bytes, ~1.75 ms of MNIST's 2.63:* each card reads its 2.14 MB back and has the other's written,
  the two cards at once: ~2.4 GB/s a direction a card, where the prediction took 5.6-6.6 GB/s from
  one-card 4 MB transfers. The cards' DMA runs 20-27 GB/s; what bounds these is the host's side (the
  tilize and detilize, the page touches of each step's fresh buffers), and two cards at once share the
  host's 12 cores, each transfer spreading over up to 16 threads.
- *Fixed, ~0.87 ms:* the second replay a card (its start ~0.17 ms and two more syncs), four thread
  spawns a step (~0.12 ms, measured on this host), the per-transfer costs (13 transfers a card a step for
  MNIST, ~40 for the transformer, ~10 us each), the host staging (the gradients were copied once for
  each peer: ~0.13 ms for MNIST's two 2.14 MB copies measured on this host; now moved, not copied).
- Not the fold: it is on the cards, inside the update trace, ~12 element-wise ops over 2.14 MB.

**The meter, added off the cards:** `TracedDp::step` returns each rank's backward write / replay / read
and update write / replay as its server thread timed them, the host staging, and the bytes read and
written (`DpStepTiming`); `tt-mnist` prints their means (`DpBreakdown`) after a traced DP run, MLP or
transformer. The traces are named for the profile mode ("dp backward, rank r", "dp update, rank r").

**The PCIe counter.** `burn_tt::tensor_traffic` counts tensors moved outside traces (`server::upload` /
`download`); a trace's input writes and output reads go to the engine directly (`run_generic_trace`) and
are not counted, for one-card traced training too. So the transformer's "0.00 MB down, 23.2 KB a step up"
is the one-time uploads (model, replicas, capture inputs) spread over 50 steps; the all-reduce's
~0.33 MB a step each way (0.17 MB a card) is not in it. The breakdown prints the trace I/O bytes. Counting
trace I/O in `tensor_traffic` would change what one-card traced gates assert: left for the owner.

**Next on the cards (owner's time):**
1. `cargo run --release -p tt-mnist -- --data-parallel 0,1 --steps 300` and `--model transformer
   --data-parallel 0,1 --steps 50`: the breakdown splits the 2.6 ms into the backward read, the update
   write, the replays and the host's share, per card.
2. `cargo run --release -p tt-mnist -- --data-parallel 0,1 --steps 300 --hidden 128` (0.41 MB of
   gradients): a third point on the bytes-against-time line.
3. One card's transfer rate at these sizes alone against two cards at once (is it contention?):
   `cargo xtask silicon --release --device 0 --include-ignored --filter
   silicon_bench_host_dma::session_transfers` (1, 8 and 32 tiles; 64x784 to 8192x1024), then compare the
   breakdown's read and write times a byte.
4. With the profile build, the device side of each named replay: `TT_PROFILE=target/profile/dp cargo run
   --release -p tt-mnist --features burn-tt/profile -- --data-parallel 0,1 --steps 100` (a profiled
   build's steps are slower; not a timing).

**Metered on the cards (2026-11-29, owner's runs; means a replayed step, per rank, ms):**

| Run | Step | Backward write / replay / read | Host staging | Update write / replay | Trace I/O a step (both cards) |
|---|---|---|---|---|---|
| MNIST 784-512-256-10 | 3.38 (37,883 images/s) | 0.05 / 1.04 / **0.77** | 0.002 | **0.54** / 0.61 | 4.29 MB read, 4.69 written |
| MNIST `--hidden 128` | 2.10 (60,938 images/s) | - / 0.92 / 0.20 | - | 0.10 / 0.47 | 0.81 / 1.22 MB |
| Transformer | 4.76 | - / 3.41 / 0.34 | - | 0.17 / 0.50 | 0.33 / 0.34 MB |

One card alone (`silicon_bench_host_dma::session_transfers`, card 0, run `1795962943`, the host-tilize
path): 64x784 4.6 GB/s both ways; 1024x1024 8.0 up / 5.5 down; 8192x1024 9.6 / 6.7 (the card-tilize path
~1.1-1.3). So MNIST's gradients move at **~2.8 GB/s down and ~4.3 up a card with both cards at once**
(2.14 MB in 0.77 and 0.54 ms) against 5.5-8 GB/s for one card alone: the two cards' transfers contend for
the host, as inferred. The transformer's 0.17 MB a card take 0.34 ms to read back: 19 transfers, ~18 us
each, per-transfer cost rather than bytes. The update replay (0.47-0.61 ms) is its start, its syncs, the
fold (2 ops a gradient) and SGD; the second replay a step is ~0.6 ms that one trace a card would fold into
the first. The host's own staging is nothing (0.002 ms, the gradients moved, not copied).

**What would cut it, once metered** (not built): exchange the gradients as their stored tiles (both cards
lay a buffer out alike, so no detilize on the way down nor tilize on the way up); one flat bucket a step
instead of a transfer a tensor; one trace a card once the Ethernet primitive can wait inside a trace; and
the ring, which takes the bytes off PCIe (2.14 MB at ~48 GB/s is ~0.05 ms).

## Stage 2: the all-reduce over the cards' Ethernet (built 2026-11-29; ttsim only)

The owner's direction after the meter: take the all-reduce off the host. Built on the tensor-parallel
lane's `tt_kernels::mesh::Mesh` (`tp-mesh`, merged into `dp-training` at `21cf252`; no TP-owned file
edited, conflicts only in the two shared docs).

- **`burn_tt::mesh_pair`** (new): a mesh owns both cards' sessions, so both `TtDevice`s are served by
  one thread (`attach_together`, `Serve::serve_together`; since 2026-12-25 a thread a card on silicon, what both
  cards do on card 0's). Each device is a `CardEngine` (the silicon
  engine, `KmdEngine`, made generic over where its session lives: `KmdEngine` is
  `CardEngine<SessionBox<Kmd>>`, unchanged) whose session is its card of the mesh (`MeshCard`).
  `Engine::mesh_pair` (default `None`) lets a job reach the pair.
- **`mesh_pair::exchange` / `Ethernet`** (a `distributed::Transport`): each card's gradient copied to
  the other as its stored tile slots (`Mesh::exchange`: device-driven, ordered after each card's earlier
  ops), no detilize, no tilize, no PCIe; then the contract's fold on each card. Same bits as the
  host fold (K1) and as `HostStaged`. A transposed view is made plain first (a multiply by one, which
  flushes a subnormal as the fold's add does anyway). Outside a trace the exchange settles its senders
  before returning (the sent buffer may then be freed): a host wait, eager only.
- **`mesh_pair::PairTrace`**: both cards' work and their exchanges captured as one trace a card
  (`Mesh::begin_trace` / `end_trace` / `replay`), inputs written and outputs read per card around one
  replay of both. **`tt_mnist::dp::TracedDpMesh`**: the data-parallel step as one trace a card (forward,
  backward, one exchange a gradient, the fold, SGD, parameters in place): a step writes each card's
  batch, replays both, reads each card's loss. **`tt_mnist::dp::EthReducer`** for eager steps.
- **`tt-mnist --data-parallel 0,1 --ethernet`** (MLP and `--model transformer`; traced = one trace a
  card, `--eager` the eager steps over Ethernet).
- **Gate `step296_dp_ethernet`** (ttsim `bh_x2`, 3 of 3, 2026-11-29; on silicon cards 0 and 1, SMOKE):
  the exchange copies each card's tensor to the other bit for bit (shapes `[1, 10]` to `[784, 128]`);
  the all-reduce over Ethernet is the host fold and the host-staged transport's bits (Sum, Mean, a
  transposed part; one hand-written op in the report); a `Linear` trained three steps eager over
  Ethernet and as one trace a card equals the host-staged run, every loss and both replicas' weights.
  Mutation: an all-gather returning each card's own part instead of the received one fails both
  all-reduce tests. **`step294_dp_mnist::training_over_ethernet_is_the_host_staged_run`** (silicon only,
  not run): the MLP (32 steps) and the transformer (12) over Ethernet, one trace a card, bit for bit the
  host-staged eager runs.

**Prediction** (cards 0 and 1, every tile, a step after the first). Inputs: the meter's two-trace
breakdown (above) and the TP lane's stage 3 (`1795962825`): a traced exchange of 64 / 256 KiB of tiles
38.7 / 59.3 us, so ~32 us fixed and ~9.5 GB/s a direction over the slope (one link a direction; the
coordinator's ~22 GB/s for one link's wire is the optimistic per-byte cost). The update trace's
0.47-0.61 ms is its replay start (~0.17), its syncs and the fold and SGD; one trace a card keeps only
the latter (~0.3-0.45).

| Model | Tiles exchanged a card | Exchanges | Exchange time | Step (one trace a card) | Throughput vs one card | Host-staged (measured) |
|---|---|---|---|---|---|---|
| MNIST 784-512-256-10 | 561 (2.30 MB padded) | 6 | 6 x 32 + 2.30 MB at 9.5-22 GB/s = **0.30-0.43 ms** | 0.05 + 1.04 + 0.30-0.43 + 0.35-0.45 + ~0.05 = **~1.8-2.0 ms / 128** | **~1.35-1.5x** | 3.38-3.97 ms, 0.68-0.79x |
| Transformer | ~64 (256 KiB) | 19 | 19 x 32 + 0.01-0.03 = **~0.63 ms** | 3.41 + 0.63 + 0.35 + ~0.05 = **~4.4 ms / 8** | **~1.7x** | 4.76 ms, 1.58x |
| Transformer, one exchange a step (bucketed) | ~64 | 1 | ~0.05 ms | **~3.85 ms / 8** | **~1.95x** | |
| MNIST, bucketed | 561 | 1 | 0.14-0.27 ms | **~1.6-1.8 ms / 128** | **~1.5-1.65x** | |

**Bucketing** needs one exchange of several tensors a card (one ring-and-wait op for all of a step's
gradients): `Mesh::exchange` takes one tensor a card, and its fixed ~32 us an exchange is the transformer's
largest cost (19 exchanges). Asked of the TP lane: `Mesh::exchange_many([&[&DramTensor]; 2])` (the lists
concatenated, one `CREDIT` / `WAIT_CREDIT` with the summed counts). Packing the gradients into one buffer
on the card instead would cost a copy op a gradient each way.

**Risks carried from the TP lane:** an E1 stopped on silicon during a striping bench (card 1, heartbeat
frozen) and the raw exchange bench loses one credit-word increment; the mesh's own path passed 4 of 4.
The TP lane's tt-metal review (`docs/learnings/tt-metal-ethernet-review.md` on `tp-mesh`) found our E1
firmware on NoC #0, which Blackhole's base firmware on E0 also uses: the leading hypothesis for both.
The TP lane is moving E1 to NoC #1. **Until that lands, `Mesh::exchange` on silicon is unreliable: no
silicon run of `step296` or `--ethernet` before the fix is merged here.**
A lost arrival would hang the card's `WAIT_CREDIT` until the session's deadline (TP's negative control:
reported, not hung). Kill: if `step296` on silicon fails or hangs, the Ethernet transport stays off by
default (it is opt-in, `--ethernet`) and host staging remains.

## Measured over Ethernet (2026-11-29, owner's runs at `5d40530`, cards reset first)

Gates: `step296_dp_ethernet` **4/4** (`1795967663`); `step294_dp_mnist::training_over_ethernet_is_the_host_staged_run`
**pass**, 6.03 s (`1795967676`): the MLP (32 steps) and the transformer (12), bucketed, one trace a card, bit for bit
the host-staged eager runs. K1 holds over Ethernet.

| Run (every tile, a step after the first) | Step | Throughput | Against one card | Predicted |
|---|---|---|---|---|
| MNIST, one card | 1.36 ms / 64 | ~47,060 images/s | 1x | |
| MNIST, host-staged (two traces a card) | 3.40 ms / 128 | 37,649 | 0.80x | |
| **MNIST, Ethernet, bucketed, one trace a card** | **2.92 ms / 128** | **43,887** | **0.93x** | ~1.6-1.8 ms, ~1.5-1.65x |
| Transformer, one card | 3.77 ms / 4 | ~1,061 sequences/s | 1x | |
| Transformer, host-staged | 4.75 ms / 8 | 1,685 | 1.58x | |
| **Transformer, Ethernet** | **4.45 ms / 8** | **1,799** | **1.70x** | ~3.85 ms, ~1.95x |

MNIST's breakdown over Ethernet (rank 0): host wall 2.834 = one replay 2.833: write 0.170 (both cards' batches,
one after the other on the pair's one thread), replay **2.352**, read 0.012. Loss 0.3840 and 89.58% after 300 steps
(the host-staged run's). Ethernet beats host staging on both models; both miss their predictions.

**The miss is K3's question again** (a prediction off by more than the kill's margin: measure before fixing).
What the numbers already say, from the two models (step's excess over one card's: MNIST 1.56 ms with 2.30 MB of
padded gradient tiles a card, the transformer 0.68 ms with ~0.25 MB): a line through them gives **~0.43 ms a MB**
(~2.3 GB/s) and **~0.57 ms fixed** a step. Neither matches the exchange as measured alone, so the exchange is not the
whole of it:

- **The exchange, from its own measurements.** `exchange_many` merges each tensor's slots into one range a channel,
  at most 64 KiB (`MAX_LEN / 2`), and packs ranges as pieces into vectored transfers of at most 128 KiB
  (`tt_isa::eth::mover::MAX_LEN`): MNIST's 561 tiles (6 tensors over 8 channels: at least 48 ranges) make **about
  18-24 transfers a direction**, ~2 pieces each. The TP lane's mover breakdown (`1795967599`) has a Tensix -> Tensix
  transfer at 1.56 us fixed plus ~45% of the link's rate, its read, send and write stages serial; the stage-3
  exchange of tiles in GDDR is 38.7 / 59.3 us at 64 / 256 KiB (`1795962825`): **~9.5 GB/s** over the slope, ~32 us
  fixed an exchange. So 2.30 MB takes **~0.24-0.28 ms** a direction, not the 0.1 ms the wire's 22 GB/s gave the
  prediction: a 128 KiB transfer is ~6 us on the wire and about as long again to read and to write, one after the
  other. The two directions use different links and different E1s (card 0 sends on link 0, card 1 on link 1; each
  card's sender and receiver are two E1s), so they do not share one link's E1 work.
- **The pair's one thread** (not the exchange): the batch writes go card after card (0.170 against 0.045 a card in
  parallel threads), `Mesh::replay` reloads both senders' lists over the BAR and starts card 0's trace, then card
  1's, so card 1 starts a replay start (~170 us, W9) after card 0 and card 0's `WAIT_CREDIT` waits for it; and the
  replay is bracketed by `Mesh::sync` on both cards. These are fixed costs a step, the same for both models: the
  ~0.57 ms fixed.
- **The fold and its copies on the cards**: two element-wise ops a gradient (add, scale), and a copy of a gradient
  that a product left transposed (`plain`); GDDR-bound, ~0.05-0.1 ms for MNIST.

So the inferred split of MNIST's 1.56 ms: ~0.25 exchange bytes, ~0.57 fixed (thread, skew, syncs, reloads),
~0.1 fold and copies, and **~0.6 ms unexplained**. The transformer's 0.68 ms is almost all fixed. **Metered next**
(built off the cards): `PairTrace::run` now splits the replay into **issue** (lists reloaded, both traces
started) and **wait** (both cards and senders done), which `tt-mnist` prints; and `TT_PROFILE=<dir>` now works for a
mesh pair (profile mode on both cards, written to `<dir>/card0` and `card1`): each card's spans, the exchange's
ring-and-wait op among them, show the skew between the cards and the exchange's own time on the card.

**Z1 (the slotted ring, TP lane) predicts**, for the exchange alone: the stages pipelined (transfer k+1 read while
k is sent and k-1 written) take 2.30 MB to the wire's rate, ~22 GB/s on one link a direction (the proposal's
35-45 GB/s needs both links one way, which a symmetric exchange cannot use): **~0.10 ms against ~0.25**, saving
~0.15 ms, **~5% of MNIST's 2.92 ms step**; with each gradient's doorbell riding its producing op, the first layers'
gradients cross while the rest of the backward pass runs, hiding up to the whole remaining ~0.1 ms (~3%). **Nothing
on the transformer** (bytes ~0.03 ms). Z1 does not touch the ~0.57 ms fixed, which is the pair's structure: the
next lever for both models is issuing both cards' replays at once (two threads, or the TP lane's `Mesh::replay`
starting card 1 first or together), measured by the new issue / wait split before it is built.

**Z-#5 (training parameters in place): the kill measurement** (card 0, owner's profiles):
- **MNIST** (`target/profile/train/chip0`, 100 steps, 784-512-256-10): a replay is 831.5 us on the card (median of
  99; the host-timed step without the profile build is 1.36 ms). The six `copy_into`s are captured in one list
  with the twelve SGD ops (`float_mul_scalar` + `float_sub` x6 + `(outside an op)` x6: 101.5 us, 12.1% of the
  replay; GDDR 9.3 MB read, 6.9 MB written), so the profile cannot time them apart. By bytes: the copies read and
  write 2.30 MB each of that list's 9.3 / 6.9 MB, **~28% of it, ~29 us: 3.5% of the card's replay, 2.1% of the
  1.36 ms step**; bounded above by the whole list, 101.5 us (7.5% of the step).
- **Transformer** (`target/profile/train_tf/chip0`): **the directory is empty**; no profile was written. Needs a
  re-run.
- **Verdict: not decided.** Against the step as a user times it (the rule's "of the step"), MNIST's estimate is
  2.1%, under 3%: on MNIST alone the item would be killed; against the card's replay it is 3.5%. The estimate rests
  on bytes, not on spans. Wanted: the transformer's profile (19 copies of small tensors, where a copy's fixed cost
  matters more), and both with `TT_PROFILE_DETAIL=full` (data entries timed one by one), which may time the copies
  apart from the SGD in their list.

## The meter's runs (2026-11-29, owner's, at `c60e0eb`, cards reset before and between)

| Run (Ethernet, bucketed, one trace a card) | Step | Throughput | Per rank: write / replay (issue + wait) / read |
|---|---|---|---|
| MNIST | 2.83 ms / 128 | 45,220 images/s | 0.153 and 0.144 / 2.360 (**issue 0.759** + **wait 1.601**) / 0.012 and 0.010 |
| Transformer | 4.51 ms / 8 | 1,775 sequences/s | 0.025 and 0.019 / 4.253 (issue 0.314 + wait 3.940) |

- **The issue is 0.76 ms on MNIST, 0.31 on the transformer**: `Mesh::replay` reloads both senders' lists over the BAR
  every replay (MNIST's ~18-24 transfers a direction, with their pieces; the transformer's fewer, larger-grained
  ones), then starts card 0's trace and card 1's, one after the other. It grows with the list, so it is the largest
  part of the ~0.57 ms "fixed" the two-model fit found, and for MNIST more than the exchange's own ~0.25. It is
  the TP lane's (`mesh.rs`): **load the lists once into E1 and reuse them** (a replay's transfers are the capture's,
  in order), or start the traces before the reload of the other sender, each card's list reloaded only as its sends
  are rung. With the lists resident, MNIST's step predicts ~2.83 - 0.76 + ~0.05 (start both) = **~2.1 ms, ~1.3x one
  card**; the transformer ~4.2 ms, ~1.8x.
- **The wait is 1.60 ms on MNIST**: the backward pass, the exchange, the fold and SGD on the cards, and card 0's wait
  for card 1's later start. The TP lane's decomposition (`1795968174`): the exchange op alone is 1.15 us, E1's path per
  exchange 2.9 us (4 KiB) / 7.5 us (64 KiB), but a traced exchange is 10.5 / 39.3 us: ~0.5 us a KiB unaccounted on the
  Tensix side, which over MNIST's 2.30 MB is ~1.1 ms if it holds at this size. That, not the wire, is the likely
  largest part of the wait past one card's ~1.2 ms of work, and is the TP lane's to find.
- **The pair's profile panicked** (`TT_PROFILE=target/profile/dp_eth`): the first capture's exchange failed on card 0
  ("queued list 15846, `mesh exchange`, on tile (1, 2) failed at op 0x0: descriptor 15847 did not finish"), as the TP
  lane's profiled mesh bench did: the profile firmware and `Mesh` do not work together yet (TP lane). The second
  message ("a host-run kernel during a trace capture") was a consequence on the DP side: the panic left both cards
  capturing (the step panicked inside `PairTrace::capture`), so the profile's read at detach was refused. **Fixed**:
  `PairTrace::capture` ends and releases the capture if its step panics; gate
  `step296_dp_ethernet::a_capture_that_panics_leaves_neither_card_capturing` (ttsim: after a step panics inside its
  capture both cards read back and a new capture replays; fails with the fix disabled).
- **Z-#5's profiles** (card 0, `TT_PROFILE_DETAIL=full`): the transformer's directory was populated (16:07, the same
  minute as MNIST's): it is written when the device detaches at the end of the run, so an early look finds it empty.
  MNIST: in the update list (100.7 us a replay: twelve SGD ops and six `copy_into` lists), the copies' run reads are
  ~22.9 us on unit 0 (24 `READ_RUN`s; the SGD ops read by gathers), **1.7% of the 1.36 ms step, 2.8% of the card's 831
  us replay**. The transformer's update and copies fall outside its profile's stamp windows (51 ops, 47 covered, 12
  replays overflowed, 1.8 ms of a 3.9 ms profiled replay in no covered span): not measurable from it; its 19 copies of
  167 KB estimated 0.5-1.6% of the step. **Verdict: killed** under the 3% rule (MNIST measured, the transformer
  estimated); row in failed-approaches. No code was built.

**TP fix merged** (`tp-mesh` at `aef418b`, merged here as `162b5c6`): a sender's list is loaded once a trace and
reloaded only when it holds another trace's or an eager exchange's transfers (the ~7.6 / 31.8 us an exchange was
`Mesh::replay` rewriting both lists word by word over the uncached BAR, ~95 ns a word); both cards are issued before
either syncs (`Session::defer_sync` / `finish_deferred`), which also fixes the profile mode's deadlock with the mesh.
`step296` re-passes on ttsim (5 of 5), and `step291_mesh_gather` (11), `step293`, `step295`. Prediction for the next
run: the issue falls from 0.76 / 0.31 ms to ~0.05 (two trace starts), MNIST **~2.1 ms (~1.3x one card)**, the
transformer **~4.2 ms (~1.8x)**; the pair profile now runs and splits the wait.

**After the TP list fix** (owner's runs at `f4aa420`, cards reset first; `tp-mesh` held at `aef418b`, its ring
`0e23e41` having missed its kill line):

| Run (Ethernet, bucketed, one trace a card) | Step | Throughput | Against one card | Rank 0: write / issue / wait / read | Predicted |
|---|---|---|---|---|---|
| MNIST | **2.58 ms / 128** | 49,552 images/s | **1.00x** (one card 1.29 ms / 64) | 0.175 / **0.435** / 1.604 / 0.013 | ~2.1 ms, ~1.3x |
| Transformer | **4.20 ms / 8** | 1,903 sequences/s | **1.79x** (one card 3.77) | 0.025 / 0.058 / 3.941 / - | ~4.2 ms, ~1.8x |

**MNIST's 0.435 ms issue is not a list reload.** The transformer's issue fell to 0.058 with the same code, and the
lists are reloaded only for another trace or an eager exchange, neither of which a DP step has. What is left in
`Mesh::replay` is each card's `Session::replay`: per unit the trace runs on, a programs check, a catch-up check and a
`CALL` entry written to the unit's mover ring over the uncached BAR, card 0's units then card 1's, on the pair's one
thread. The one-card profiles (`target/profile/train`, `train_tf`, card 0) give the units: **MNIST's trace runs on up
to 120 units** (its ops on 64, 100 and 120), **the transformer's on at most 16** (4-8 mostly); neither puts programs
back (0 bytes restored) and neither has lists queued before a replay. So the issue is **2 x 120 = 240 unit starts for
MNIST and 2 x 16 = 32 for the transformer, ~1.8 us each in both** (0.435 / 240, 0.058 / 32): W9's "replay's start"
cost, which one card pays too (~0.22 ms of its 1.29 ms MNIST step), paid twice in a row here. Card 1's trace starts
~0.22 ms after card 0's, and card 0's first wait for an exchange includes it.

**MNIST's step, accounted** (2.58 ms): the batch writes 0.175 (both cards in turn, one thread), the issue 0.435, the wait
1.604 (each card's own work ~1.05, as one card's 1.29 less its write and issue; the exchange ~0.25; the fold ~0.1; card
1's later start ~0.2), the read 0.013, and ~0.35 of host round trips and staging between (the pair's jobs, the batch
payloads). The two cards' throughput only equals one card's because the host's share of the step (writes, unit
starts, round trips: ~1 ms) is paid once a card and serially.

**Lever 2 taken** (2026-11-29): `tp-mesh`'s `2fa2a06` cherry-picked (`Mesh::replay` issues both cards' replays at once,
card 1's on a second thread on silicon, through `Mesh::each_card`; `Session` is `Send`), and the pair's per-card input
writes and output reads go through `Mesh::each_card` too (`mesh_pair`'s `PairOps::replay`). `step296` 5 of 5 on ttsim
(where `each_card` runs card 0 then card 1: ttsim is not reentrant), `step291_mesh_gather` 12 of 12, `step293`,
`step295`. Predicted for MNIST: issue 0.435 -> ~0.24 ms, write 0.175 -> ~0.09, card 1's late start gone from the
wait: **step ~2.1-2.2 ms (~1.2x one card)**.

**Measured at `c5ba8ec`** (owner, clean checkout, cards reset): MNIST **2.44 ms** per 128 images (52,546/s, **~1.06x**
one card; was 2.58): rank 0 write 0.172, replay 1.889 = issue **0.318** (was 0.435) + wait 1.571, read 0.014. The
transformer **4.41 ms** per 8 (1,815/s; **worse** than 4.20): write 0.030, issue **0.131** (was 0.058), wait 3.916.
The second thread is spawned on every call of `Mesh::each_card`, three times a step here (inputs, the replay's start,
outputs), ~0.03 ms each: ~0.07-0.1 ms a step, which costs the transformer (whose issue was already small) more than
it saves and eats part of MNIST's gain. The write, per card, did not shrink (0.17 ms for MNIST's 200 KB a card): run
at once, the two cards' writes now overlap, but each is bound by its own host tilize and staging. Next (TP lane): a
persistent worker thread in `Mesh` for card 1, to merge when named. Lever 1 (one write that unit 0 fans out to start
a trace's units) has its own lane since 2026-11-29 (owner-approved, W9).

**The kept worker** (2026-11-29): `tp-mesh`'s `98f9547` cherry-picked (card 1's half of `Mesh::each_card` on one worker
thread that lives as long as the mesh, no spawn a call; a panic in either half raised after both end). No change to the
pair's calls. `step296` 5 of 5 on ttsim, `step291_mesh_gather` 12 of 12, `step293`, `step295`. Predicted (TP): the
transformer at or under 4.20 ms, MNIST towards ~2.2 ms.

**Measured at `3215cf9`** (owner, clean checkout, cards reset; the kept worker): `step296_dp_ethernet` **5 of 5 on
silicon**. MNIST **2.26 ms** per 128 images (56,596/s, **~1.14x** one card's 1.29 per 64): rank 0 write 0.162, replay
1.836 = issue **0.259** + wait 1.577, read 0.013. The transformer **4.25 ms** per 8 (1,883/s, **~1.78x**): write 0.027,
replay 4.002 = issue 0.073 + wait 3.929 (back near its 4.20 without the per-call spawn). MNIST's remaining host share:
the issue's 0.259 is the replay start itself; the W9 lane measured it on card 0 at 120 units as 107 us of host issue,
97% of it the per-unit `CALL` writes, the units starting one after another (the last at about the issue's end), and is
building the card-side start (lever 1, in progress). Its prediction here: MNIST's issue to ~0.03-0.05 ms and card 1's
last unit no longer ~0.1 ms behind, **~2.0 ms a step, ~1.3x one card**. MNIST's wait (1.58) is each card's ~1.05 of
work, the exchange ~0.25 (Z-#3, parked) and the fold ~0.1; the write (0.16 a card, host tilize and staging, now
overlapped between the cards) is the next host share.

**Lever 1 killed; the W9 sync fix instead** (2026-11-29, the coordinator's report of the W9 lane; nothing merged here yet):
- The card-side replay start ("go": one write unit 0 fans out) **lost on the pair, +15% / +26%**, and is being killed
  by the W9 lane: lever 1 as designed is dead (its row is the W9 lane's to write in failed-approaches).
- What W9 keeps is a **cheaper completion poll** (`dm.rs`: refresh / wait_for; no firmware), branch `w9-sync-read` at
  `9f816f9`, off main. One card: traced MNIST 1.31-1.34 -> **1.14-1.15 ms** (-13%), 784-128-10 -16%. Merged with
  `3215cf9` in the W9 lane's test merge, **DP MNIST over Ethernet 1.74-1.80 ms** a step (from 2.26) and the
  transformer 4.20-4.23. Against the faster one card (1.14-1.15 per 64): **~1.27-1.32x** for MNIST (128 / 1.77 against
  64 / 1.145), the transformer unchanged in ratio until its one-card time is re-measured.
- **Merged** (2026-11-29, as `26b7ee3`) after its 1.7B ABBA cleared (decode -3.2%, prefill -1.3%, card 0);
  `step296` 7 of 7, `step295`, `step293`, `step291_mesh_gather` 12 of 12, `step148` on ttsim. Re-timing pending.

**Measured at `05835e6`** (owner, clean checkout, cards reset; the W9 sync fix merged): `step296` 7/7 and `step294`'s
Ethernet test pass on silicon. MNIST **1.82 ms** per 128 images (~70,200/s; rank 0 write 0.168, replay 1.393 = issue
0.244 + wait 1.149, read 0.012) against one card's **1.12** per 64 (~57,100/s): **~1.23x**. The transformer **4.25 ms**
per 8 (1,883/s; issue 0.082, wait 3.871) against one card's **3.73**: **~1.76x**.

**Levers, in order of size** (none the DP lane's to build; asked of the owners):
1. **Start a trace's units without a `CALL` a unit** (W9, "The replay's start"; tt-kernels / firmware): one write that
   unit 0 fans out over the NoC. Saves ~0.4 ms a MNIST step here (~0.2 on one card): MNIST ~2.15 ms, **~1.2x**.
2. **Issue the two cards concurrently** (`Mesh::replay`'s `on_both`, and the inputs' writes, from two threads, TP
   lane): the serial halves overlap (~0.22 issue + ~0.09 writes) and card 1 no longer starts late (~0.2 of the wait):
   with 1., MNIST **~1.7 ms, ~1.5x**; alone, ~2.1 ms, ~1.23x.
3. The exchange's remaining ~0.25 ms (Z-#3; the TP ring missed its kill line, so it stays parked): ~0.15 ms more.
The transformer is at its prediction (1.79x); its host share is small (16 units a card).

**The exchange's barriers** (2026-11-29): `tp-mesh`'s `ed52c4b` cherry-picked (its `barriers.rs` change only, as
`e3cfef1`; its TP-lane tests left on `tp-mesh`). Before it, a trace's barrier pruning took the exchange op's bell and
arrival words for unit 0's own L1, so a replay (not the capture's own run) dropped the barriers on both sides of every
exchange: the sender could be rung before every unit had written the sent tensor, and the next op could read the
received tensor before it arrived. The silicon DP gates passed regardless. Why, measured on ttsim at twelve tiles a
card: the DP step's fold reads the card's own gradient as well as the received one, so the own gradient's producer keeps
a barrier after the exchange whatever the exchange's words are taken for, and the step's replays matched with the
fix undone (`probe_mesh_words_local`). That is structure, not a guarantee. New gates in `step296` (7 of 7 on ttsim):
- `traced_dp_keeps_its_barriers_at_twelve_tiles_with_a_card_behind`: the traced DP step (a `[256, 384]` `Linear`,
  gradients over the twelve units) equals the eager host-staged steps bit for bit over four replays, with neither card
  held back, card 0 and card 1 held back (a product queued on it before the replay).
- `a_pair_trace_keeps_the_exchange_barriers_at_twelve_tiles`: through burn-tt's `PairTrace`, a product over twelve units,
  its exchange and a consumer reading only the received tensor; each card reads the other's product bit for bit,
  with and without a card held back. **Negative control** (ttsim only): with the fix undone, round 1 already reads
  wrong.

## Stage 3: from the zero-copy proposal (queued; measure first)

The TP lane's proposal (`docs/proposals/zero-copy.md` on `tp-mesh`, read-only here) ranks two training items.
Owner's order (2026-11-29): bucketing over `exchange_many` first, once the NoC #1 commit is merged here; the
other two held until their measurements say they clear 3%.

- **H1 confirmed (TP lane, silicon):** E1 on NoC #0 collided with Blackhole's base firmware on E0 (a NoC #0
  request never completed; 3 stalls in 3), and E1 on NoC #1 passed 40 of 40 with no anomaly at the same speed.
  NoC #1 becomes the default on `tp-mesh`; the Ethernet runs here (`step296`, the `step294` Ethernet test, the
  `--ethernet` timings) follow its merge.
- [x] **Bucketing** (2026-11-29, after merging `tp-mesh` at `c703d99`): one `Mesh::exchange_many` a step, every
      gradient of a card in one exchange (one `CREDIT` / `WAIT_CREDIT` on the summed counts) instead of one a
      gradient. `burn_tt::mesh_pair::exchange_many`, `Transport::all_gather_many` (default one at a time; `Ethernet`
      one exchange), `distributed::all_reduce_many_with`; `tt_mnist::dp::TracedDpMesh` bucketed by default
      (`Exchange::PerGradient` kept for the gate). The mesh pair's `Mesh` is built with `Mesh::new_on(..,
      Niu::Noc1)`, the path that passed 40 of 40 on silicon. Gate `step296` now 4 of 4 on ttsim: one exchange of
      four tensors a card copies each to the other card in order; the bucketed all-reduce is the host fold; the
      traced step, per gradient and bucketed, equals the host-staged run. Mutation (the bucketed list rotated on
      one card) fails both bucketed tests. Predicted (Stage 2's table): MNIST ~1.6-1.8 ms a step, the transformer
      ~3.85. **Silicon pending** (`step296`, the `step294` Ethernet test, the `--ethernet` timings).
- [ ] **Z-#3, gradients over a pipelined ring, overlapped with the backward pass** (proposal item 3). **Alive**
      (2026-11-29): the bucketed exchange is ~0.25 ms of MNIST's 2.92 ms step (~8.5%, over 3%); Z1 predicts ~5%
      plus up to ~3% from overlap on MNIST, nothing on the transformer. Waits for the TP lane's Z1. Each gradient's
      doorbell rides its producing op's barrier, so the exchange of the first layers' gradients overlaps the rest of
      the backward pass; slots pipelined towards the wire's rate (35-45 GB/s est., against 9.5-22 for today's
      exchange). Proposal's estimate: MNIST ~1.45-1.65 ms (5-12% over bucketed); the transformer gains nothing past
      bucketing (fixed-cost bound). **Kill:** if the ring is not **3% better than one `exchange_many` a step**
      (same model, same contract, medians), or if the bucketed exchange is already under 3% of the step (the first
      measurement: the breakdown's exchange time on silicon, bucketed). Depends on the slotted ring in E1 (the TP
      lane's Z1).
- [x] **Killed** (2026-11-29, below and failed-approaches "Training"). **Z-#5, training parameters updated in place** (proposal item 5): the optimizer's update writes each
      parameter's own buffer (donated, as the KV cache's write is), instead of a new tensor and one `copy_into` a
      parameter a step (`burn-tt/src/trace.rs:1211-1228`, `TracedTrainingStep`; and the same pairs in
      `TracedInference::capture_training` and `PairTrace`, which DP's traces use). Bit for bit (same arithmetic,
      another destination). Estimated 2-5% of a 1.31 / 3.75 ms step (6 / 19 copies at ~5-10 us each), on one card
      and in each DP rank. **Kill:** the profiled `copy_into` spans summed **under 3% of the step**. First
      measurement (no build): `TT_PROFILE` on `bench_training` (MNIST, transformer), the summed `copy_into` spans
      against the step. Risk: aliasing in the trace's buffer lifetimes, the class `server::donate` solved for the
      cache.

## Kill criteria

- **K1 (correctness):** any bit difference between a card's reduced gradient and the host fold of
  the cards' own pre-reduction gradients, or two runs that differ: a bug, stop.
- **K2 (bound):** step 0's two-card gradients outside the derived bound of one card's: re-derive
  (the precondition, rows of the forward pass identical at `M = 32` and `M = 64`, is checked first).
- **K3 (host staging):** the measured MNIST-default all-gather above 1.5 ms (predicted 0.83):
  meter it before anything else (`performance` rule: measure before guessing).
- **K4 (value):** host-staged traced DP on the transformer below 1.3x weak-scaling throughput
  (predicted 1.7x): DP stays opt-in and waits for the ring; no default changes.

## Phases and gates

### Phase 1: the all-reduce and `DistributedBackend` (no cards)
- [x] Plan (this document).
- [x] `burn_tt::distributed`: `ReduceOp`, `Transport`, `HostStaged`, `all_reduce`, `all_reduce_with`.
- [x] `DistributedBackend for TtBackend` behind burn-tt's `distributed` feature (pending tensors,
      `sync_collective`).
- [x] Gate `burn-tt/tests/distributed.rs` (plumbing, a host engine standing in for cards; runs under
      plain `cargo test`): rank-order fold, Sum and Mean, refusals (one rank twice, shapes, dtypes),
      inputs left intact; with `--features distributed`, Burn's autodiff sync over two devices on
      two threads.
- [x] `burn_tt::Serve::serve_together`: several devices served by one engine thread, so ttsim's
      multi-chip builds (one process-wide simulator) can serve one `TtDevice` a chip.
- [x] Gate `step293_dp_all_reduce` (ttsim, op level): two chips (`bh_x2`) and three ranks on four
      (`bh_x4`); bit-exact against the host's IEEE fold on normals and against the same fold op by op
      on one card for specials. Negative controls: the reversed order on three ranks differs in
      bits for chosen operands (and the gate's oracle sees it), Mean against Sum, a corrupting
      transport is caught. **Passes** on ttsim (2026-11-29, 4 tests) and **on cards 0 and 1** (2026-11-29,
      owner's run `1795961031`: 3 of 3, the three-rank test being simulator-only), one gate tile a card. Measured there: the cards' add flushes
      subnormal operands and results to a zero of the same sign (`2^-149 + 2^-149` is `+0`,
      `MIN_POSITIVE + (-MIN_POSITIVE / 2)` is `MIN_POSITIVE`), and `inf + -inf` is `+NaN`
      (`0x7fc00000`, the host's `-NaN`); every normal case equals the host's IEEE fold.

### Phase 2: `tt-mnist` data-parallel (eager), the burn-flex oracle
- [x] `tt_mnist::dp`: replicas, shards, the module-order all-reduce of `GradientsParams`, generic
      over the backend: the same function on `Flex` is the oracle (same shards, same fold order).
- [x] `tt-mnist --data-parallel 0,1` (eager); `tt-mnist/tests/dp_flex.rs` checks the plumbing on burn-flex
      (it found that `replicate` must initialise Burn's lazy parameters before forking, or each replica
      draws its own).
- [x] Gate `step294_dp_mnist::the_mlp_trains_data_parallel_on_two_cards` (silicon only, both cards;
      SMOKE): the 784-128-10 MLP, 32 rows a card a step (a global batch of 64, so one card's run is the
      comparison), 32 steps: each step's reduced gradients equal the host fold of both cards' own
      (with the measured flush); two runs identical; replicas identical; step 0 against one card
      within the derived bound (`step0_bound`: the Matrix Unit's group rule, the same eight-row
      groups, the `dY` rows exactly twice one card's; precondition checked, each card's logits one
      card's rows bit for bit); the loss falls by step12's factor, which the burn-flex DP oracle also
      meets. **First run on the cards failed in 1.9 s** (owner's run `1795961060`): "unsupported method
      was called: (outside an op)". Not the arithmetic: the gate holds the run to hand-written ops in
      burn-tt's report, and the all-reduce's uploads ran outside every op, so the report charged them
      to its `(outside an op)` row, which no op claims (`hand_written: false`). Nothing silicon-only:
      this gate is a model workload and had run nowhere else, and `step293` did not look at the
      report. Fixed: `all_reduce_with` is one hand-written op, `dp_all_reduce`
      (`burn_tt::distributed::REPORT_OP`), on the calling thread and on each download thread.
      Caught off the cards now by `burn-tt/tests/distributed.rs::the_all_reduce_is_one_hand_written_op_in_the_report`
      (fails without the fix with the same message) and by `step293`'s two-card test. Re-run
      pending; the gate's other two tests did not run (the runner stops at the first failure). The gate's own logic run on
      burn-flex alone (a scratch copy, 2026-11-29): the oracle descends (2.31 to a last-epoch mean of
      0.41), its audits equal the host fold, its logits rows are one run's, and its step-0 difference
      is at most 0.057 of the bound (Flex sums in its own order, so this checks the arithmetic of the
      bound, not A1).

### Phase 3: traced DP steps
- [x] Two traces a card (`tt_mnist::dp::TracedDp`): A = forward + backward, the loss and gradients its
      outputs (downloaded: the all-gather's first half); B = the fold (`burn_tt::distributed::fold`,
      the eager all-reduce's own ops) and the optimizer, the peer gradients its inputs (written: the
      second half), the own gradients read where A left them, parameters written in place. Host per
      step: replay A on every card at once (a thread a card), then B likewise. Both are captured with
      `TracedInference::capture_training` (new): no transpose or relayout derived from a parameter is
      kept, since B's replays write the parameters A reads.
- [x] Gate `step295_dp_traced` (ttsim `bh_x2`, one `Linear`, three steps: a mechanism gate): every
      step's loss on both ranks and both replicas' final weights equal the eager data-parallel run
      bit for bit; negative control, rank 0 alone ends elsewhere. **Passes** on ttsim (2026-11-29) and
      **on cards 0 and 1** (owner's run `1795961046`, 1 of 1), one gate tile a card.
- [x] `tt-mnist --data-parallel 0,1` traced by default (`--eager` opts out), and
      `step294_dp_mnist::the_traced_data_parallel_run_is_the_eager_one` (silicon only). **Not run.**
- Found: a parameter a trace updates in place keeps its initial host copy, so `into_data` on it
  returns the initial weights (`TtTensor::download_device` reads the card). Gates read trained
  traced weights from the card; the host-staged all-gather reads a buffer written in place from the
  card too.
- [ ] With the Ethernet primitive: one trace a card, send/wait entries between A's end and B's fold.

### Phase 4: the transformer
- [x] `tt-mnist --model transformer --data-parallel 0,1` (traced by default, `--eager`), with the
      burn-flex data-parallel oracle beside it (`tt_mnist::transformer::{train_dp, train_dp_traced}`),
      and `step294_dp_mnist::the_transformer_trains_data_parallel_traced_as_eager` (silicon only:
      traced equals eager bit for bit over 12 steps, the loss falls as burn-flex's DP run's does,
      4.44 -> 4.10 there). **Not run.**
### Phase 5: LLM fine-tuning, data-parallel (plan; depends on W8)

No single-card LLM training exists yet: `tt-models` loads and runs models for inference only, and
W8's "LoRA adapters on the generic Llama loader" box is open. DP adds little to that work, and needs
it first. What DP then needs, in order:

- [ ] **W8 first, on one card:** LoRA (trainable `A`, `B` beside frozen weights) on the generic Llama
      loader, a training step on `Autodiff<TtBackend>` (embedding, RMSNorm, RoPE, attention, SwiGLU
      backward), traced (`TracedTrainingStep` or `TracedDp`'s two traces). Owned by W8.
- [ ] **DP over the adapters only**, path E: `dp::replicate` the model with its frozen base on each
      card (the base is not a parameter Burn differentiates, so `all_reduce_grads` meets only the
      adapters). Sizes, rank 16 on `q,k,v,o`, F32: SmolLM2-1.7B (24 layers, 2048 wide, 32 KV heads)
      6.3M parameters, **25 MB a step**; Qwen3-0.6B (28 layers, q 2048, kv 1024) 4.6M, **18 MB**.
      Host-staged: ~4.5 ms down + ~3.8 up for 25 MB, against a training step of hundreds of ms on
      512 tokens: < 5%, so host staging suffices and the ring is not a prerequisite here.
- [ ] **Bucketing:** one all-reduce of a flat buffer a few MB, not 192 adapters' tensors one by one
      (~10 us a tensor a direction of fixed cost, ~4 ms a step at 192): concatenate in visiting order
      on the card, reduce, split. Bit for bit the per-tensor fold (element-wise).
- [ ] **Overlap with the backward pass:** reduce a bucket as soon as its gradients are complete
      (Burn's `submit_gradient_sync` is the hook on path B; on path E, an autodiff checkpoint). Only
      worth it once the ring makes the all-reduce GDDR-to-GDDR.
- [ ] **Full fine-tuning** (not LoRA) of a 1.7B: 6.8 GB of F32 gradients a step: ~1.2 s down and
      ~1 s up host-staged, so it needs the Ethernet ring (6.8 GB at ~48 GB/s, ~0.14 s a direction,
      both directions at once) and the memory (weights, gradients and AdamW moments in F32: 27 GB of
      32) is W8's question before it is DP's.
- Gates: a DP LoRA step against one card's step within the derived bound (step294's derivation
  generalises: the batch's rows split across cards, each sum reassociated once), traced against eager
  bit for bit, and a silicon-only fine-tuning run whose loss falls as the burn-flex DP oracle's does.

### Phase 6: Inkling 2 Mini (plan only; scope to confirm with the owner)

Facts from `inkling-2-mini.md`: 26.4B parameters (3.4B active a pass), a looped mixture of experts;
on card 1 it runs with BFP4 experts (15.3 GB) or BFP8 (27 GB, eager only: the traces do not fit
beside them). F32 experts are 98 GB.

- **Full training does not fit** two cards in any form (F32 master weights alone are 105 GB against
  64 GB of GDDR), and DP replicates, so it would need it on each card. Not a DP target.
- **LoRA fine-tuning with a frozen quantised base** could be: each card holds the BFP4 base (15.3 GB)
  plus adapters, activations and their gradients; DP reduces only the adapters (attention and router
  projections, a few tens of MB). What it needs that does not exist: backward through BFP-stored
  matmuls (W8 "BFP under autodiff"), the routed MoE's backward (top-k routing, gather/scatter of
  tokens to experts), the loop's shared-weight passes accumulating gradients, the attention
  residuals' softmax-over-blocks backward, the short convolutions' backward, and a training
  trace small enough to sit beside 15 GB of experts.
- **Alternative split** (TP lane first): experts across the two cards (expert parallelism) for a
  model that then trains on both together, DP only later over replicas of that pair. Needs the TP
  lane's Ethernet primitive and expert routing across cards.
- Proposed scope for the owner to confirm: (a) LoRA of Inkling's attention projections only, base
  BFP4 and frozen, one card first, then DP; or (b) defer Inkling training to after expert
  parallelism. Nothing is built until the owner chooses.

**The gates' tiles.** On silicon `with_devices` attaches each card as `with_device` attaches one
(`tt_tests::burn_device::attach_engine`): the gate tile `(3, 4)` unless the gate's `Config::tiles`
or `TT_TILES` says otherwise, as every Burn gate does (step12's golden is single-tile). Intended for
the gates: the claims (bit-exact folds, determinism, traced against eager, the step-0 bound) do not
depend on the tile count, since splitting by output blocks keeps `K` whole. `tt-mnist
--data-parallel` uses every tile of each card (`TileChoice::All`), as one-card `tt-mnist` does; the
timings come from it, not from the gates.

## Commands

```bash
cargo test -p burn-tt --test distributed
cargo test -p burn-tt --features distributed --test distributed
flock <lock> nice -n 19 cargo test -p tt-tests --test step293_dp_all_reduce
flock <lock> nice -n 19 cargo test -p tt-tests --test step295_dp_traced
cargo test -p tt-mnist --test dp_flex
cargo test -p tt-tests --features silicon --test step293_dp_all_reduce --test step294_dp_mnist \
  --test step295_dp_traced --no-run
# silicon (owner-approved card time). The gates open cards 0 and 1 themselves (`with_devices`), as
# the mesh gates do, so `--device 0` runs each once; `--device all` would run each twice.
cargo xtask silicon --release --device 0 --filter step293_dp_all_reduce
cargo xtask silicon --release --device 0 --filter step295_dp_traced
cargo xtask silicon --release --device 0 --filter step294_dp_mnist
cargo run --release -p tt-mnist -- --data-parallel 0,1 --steps 300 --host
cargo run --release -p tt-mnist -- --data-parallel 0,1 --steps 300 --eager
cargo run --release -p tt-mnist -- --card 0 --steps 300          # one card, the baseline
cargo run --release -p tt-mnist -- --model transformer --data-parallel 0,1 --steps 50
cargo run --release -p tt-mnist -- --model transformer --card 0 --steps 50
```
