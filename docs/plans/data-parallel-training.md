# Data-parallel training

Status: **in progress** (lane started 2026-11-29, branch `dp-training`). Roadmap W10 "Data-parallel
training" (B14) and the DP half of W8 (LLM fine-tuning). No card has run any of it yet: everything
below that is not marked measured is a prediction.

Targets in order (owner, 2026-11-29): `tt-mnist` data-parallel on the two cabled p150a cards (its MLP,
then its small transformer), then LLM fine-tuning, then Inkling 2 Mini (plan only; scope to be
confirmed with the owner before any build).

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
is the same fold run op by op on one card (`step290`).

**Two cards make the order moot:** IEEE addition is commutative, so `p0 + p1 == p1 + p0` bit for bit,
and every all-reduce algorithm over two ranks (ring, tree, centralized) gives the same bits. Order
starts to matter at three ranks, which the ttsim gate covers on the four-chip build.

**Not bit-identical to one card.** A global batch of `B` split into `n` shards of `B / n` sums each
weight gradient's `B` per-row terms as `n` partial sums then a fold, where one card sums them in one
pass. The difference is bounded beside the gate (`step291`, "the derived bound").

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
   167 KB, a 1.7B LoRA a few MB, full fine-tuning GBs), bit for bit.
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
  early either. Not gated yet.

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
- [x] Gate `step290_dp_all_reduce` (ttsim, op level): two chips (`bh_x2`) and three ranks on four
      (`bh_x4`); bit-exact against the host's IEEE fold on normals and against the same fold op by op
      on one card for specials. Negative controls: the reversed order on three ranks differs in
      bits for chosen operands (and the gate's oracle sees it), Mean against Sum, a corrupting
      transport is caught.

### Phase 2: `tt-mnist` data-parallel (eager), the burn-flex oracle
- [x] `tt_mnist::dp`: replicas, shards, the module-order all-reduce of `GradientsParams`, generic
      over the backend: the same function on `Flex` is the oracle (same shards, same fold order).
- [x] `tt-mnist --data-parallel 0,1` (eager); `tt-mnist/tests/dp_flex.rs` checks the plumbing on burn-flex
      (it found that `replicate` must initialise Burn's lazy parameters before forking, or each replica
      draws its own).
- [x] Gate `step291_dp_mnist` (silicon only, both cards; SMOKE): each step's reduced gradients equal
      the host fold of both cards' own; two runs identical; step 0 against one card within the
      derived bound; the loss falls by the factor the burn-flex DP oracle meets. Compiled with
      `--no-run`; **not run** (needs cards).

### Phase 3: traced DP steps
- [x] Two traces a card (`tt_mnist::dp::TracedDp`): A = forward + backward, the loss and gradients its
      outputs (downloaded: the all-gather's first half); B = the fold (`burn_tt::distributed::fold`,
      the eager all-reduce's own ops) and the optimizer, the peer gradients its inputs (written: the
      second half), the own gradients read where A left them, parameters written in place. Host per
      step: replay A on every card at once (a thread a card), then B likewise. Both are captured with
      `TracedInference::capture_training` (new): no transpose or relayout derived from a parameter is
      kept, since B's replays write the parameters A reads.
- [x] Gate `step292_dp_traced` (ttsim `bh_x2`, one `Linear`, three steps: a mechanism gate): every
      step's loss on both ranks and both replicas' final weights equal the eager data-parallel run
      bit for bit; negative control, rank 0 alone ends elsewhere. **Passes** (2026-11-29).
- [x] `tt-mnist --data-parallel 0,1` traced by default (`--eager` opts out), and
      `step291_dp_mnist::the_traced_data_parallel_run_is_the_eager_one` (silicon only). **Not run.**
- Found: a parameter a trace updates in place keeps its initial host copy, so `into_data` on it
  returns the initial weights (`TtTensor::download_device` reads the card). Gates read trained
  traced weights from the card; the host-staged all-gather reads a buffer written in place from the
  card too.
- [ ] With the Ethernet primitive: one trace a card, send/wait entries between A's end and B's fold.

### Phase 4: the transformer, then LLM fine-tuning (plan)
- [x] `tt-mnist --model transformer --data-parallel 0,1` (traced by default, `--eager`), with the
      burn-flex data-parallel oracle beside it (`tt_mnist::transformer::{train_dp, train_dp_traced}`),
      and `step291_dp_mnist::the_transformer_trains_data_parallel_traced_as_eager` (silicon only:
      traced equals eager bit for bit over 12 steps, the loss falls as burn-flex's DP run's does,
      4.44 -> 4.10 there). **Not run.**
- [ ] W8 LoRA/SFT on the generic Llama loader, DP over two cards: only the adapters' gradients are
      reduced (a 1.7B with rank-16 adapters on q,k,v,o: ~12 MB F32 a step), so host staging costs
      ~4 ms against a step of hundreds of ms; full fine-tuning (3.4 GB of F32 gradients for 1.7B)
      needs the ring and gradient bucketing overlapped with the backward pass (`submit_gradient_sync`
      as each gradient completes is the hook).
- [ ] Inkling 2 Mini (26.4B MoE): does not fit one card for training; DP alone cannot train it.
      Plan only, scope to confirm with the owner: expert/tensor parallelism from the TP lane first,
      DP over replicas of a sharded model later.

## Commands

```bash
cargo test -p burn-tt --test distributed
cargo test -p burn-tt --features distributed --test distributed
flock <lock> nice -n 19 cargo test -p tt-tests --test step290_dp_all_reduce
cargo test -p tt-tests --features silicon --test step291_dp_mnist --no-run
# silicon (owner-approved card time, both cards):
cargo xtask silicon --release --device all --filter step291_dp_mnist
cargo run --release -p tt-mnist -- --data-parallel 0,1 --steps 300 --host
```
