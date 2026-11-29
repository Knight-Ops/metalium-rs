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
