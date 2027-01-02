# Plan: training parity and fine-tuning efficacy

**Goal.** Bring training up to parity with the traced, fused inference stack and reach Goal 4 of
[roadmap.md](roadmap.md): practical fine-tuning on one card (starting with LoRA on 1B-8B models), then adapter-only
data parallel over two cards' Ethernet.

How traces work: [traced-execution.md](../guide/traced-execution.md). Fusion: [kernel-fusion.md](../guide/kernel-fusion.md).
L1 residency: [l1-residency.md](../guide/l1-residency.md). Two cards and data parallel: [multi-card.md](../guide/multi-card.md).
Current numbers: [performance-scoreboard.md](../learnings/performance-scoreboard.md).

## Where it stands

### What works today

- **Native Burn `Autodiff` coverage.** `burn-tt-conformance` runs Burn's `autodiff`, `autodiff_checkpointing`
  (`BalancedCheckpointing`), `autodiff_f16`, and `autodiff_bf16` suites. There are no missing-op failures in
  [expected-failures.toml](../../crates/burn-tt-conformance/expected-failures.toml): listed items are unsupported `F64`,
  Matrix Unit TF32/group-adder precision tolerances (`gelu` grad, `conv3d`, `lu`/`det`, all passing under `--accurate`
  and `--exact`), and ttsim timeouts that pass on silicon.
- **Native backward overrides.** [module.rs](../../crates/burn-tt/src/ops/module.rs) and
  [gen_burn.rs](../../xtask/src/gen_burn.rs) route `linear_weight_backward` (`X^T @ dY` flattened into one resident
  matmul over a transposed view), `linear_bias_backward`, `embedding_backward`, `conv2d`/`conv3d`/`conv_transpose`
  backwards, `avg_pool2d`/`adaptive_avg_pool2d`/`max_pool2d_with_indices` backwards,
  `relu`/`sigmoid`/`gelu`/`log_sigmoid` backwards, `interpolate_backward`, `deform_conv2d_backward`, and
  `ctc_loss_backward`.
- **Traced single-card training.** `TracedTrainingStep` ([training.rs](../../crates/burn-tt/src/trace/training.rs)) captures
  forward, loss, backward, the optimizer's update, and the write-back of parameters and moments into one replayable
  stream, notes each later step on the host for the numbers that change, and refuses a step that is not the captured one.
  Gate: `step487_traced_training` (momentum SGD, Adam, AMSGrad, AdamW, RMSprop). It suppresses
  derived-tensor caches via `capturing_training()` so replays never read stale transposed or relaid weights.
- **Resident datasets.** `ResidentSet` ([resident.rs](../../crates/burn-tt/src/resident.rs)) keeps training columns in
  GDDR (budget-guarded) so a traced step writes only `I32` row indices per batch.
- **Two-card Ethernet data parallel.** [dp.rs](../../crates/tt-mnist/src/dp.rs) and
  [distributed.rs](../../crates/burn-tt/src/distributed.rs) provide `TracedDp` (host-staged, N cards, two traces a
  card) and `TracedDpMesh` (two cards over Ethernet via bucketed `Mesh::exchange_many`, one trace a card, bit-identical
  to the host fold).
- **Mixed BFP storage and checkpoints.** `StorageBackend` for `Autodiff<B, C>`
  ([storage.rs](../../crates/burn-tt/src/storage.rs)) keeps F32 masters with straight-through gradients
  (`step96_mixed_bfp_mnist`). Lossless checkpoint resume is gated bit for bit in
  [step170_checkpoint_round_trip.rs](../../crates/tt-tests/tests/step170_checkpoint_round_trip.rs).
- **Burn fusion in training.** The steps of `tt-mnist` run on `Autodiff<Tt>` op by op and traced (`--fusion`), with the bits
  of a run without it. Gates: `step484_fusion_training`, `step490_traced_fused_training`.

### Measured hardware efficacy

Conditions: p150a, 120 Tensix tiles, 1350 MHz, reference contract ([performance-scoreboard.md](../learnings/performance-scoreboard.md),
[performance-log.md](../learnings/performance-log.md)).

| Workload | Card (traced) | Card (eager) | `burn-flex` (CPU) | vs CPU | What binds it |
|---|--:|--:|--:|--:|---|
| MNIST MLP (784-512-256-10, 535k params, B=64, F32) | 0.76-0.78 ms | 1.55-1.81 ms | 3.83-3.85 ms | ~5.0x | On an earlier 1.14 ms F32 step: ~0.18 TFLOPS (0.11% of 165.9 TFLOPS HiFi4 peak), ~9 GB/s (1.7% of 512 GB/s GDDR6); replay issue (~100 us), sync (~122 us), batch PCIe write (~160 us non-resident), small-op barriers |
| MNIST MLP `--bf16` (B=64) | 5.33 ms | 75.6 ms | — | — | ~6.9x slower than current F32 (0.76-0.78 ms): per-op widening/narrowing casts |
| MNIST CNN (938 params, B=64, F32) | 16.5 ms | 71.0 ms (154.1 ms 1-tile) | 1.31 ms | 0.08x | Not profiled since pooling became selects and sums |
| TinyTransformer (1L, d=64, B=4xS=32, F32) | 1.74-1.75 ms | 9.42 ms (8.52 ms 1-tile) | 3.83-3.87 ms | ~2.2x | ~16/120 tiles active, unfused LayerNorm/attention |
| 2-card DP MNIST (`TracedDpMesh`, resident, 128 imgs) | 1.41-1.43 ms | 5.67 ms (host-staged) | 7.71-7.88 ms (host DP) | ~5.5x | Two-card issue (~244 us) and 2.14 MB gradient exchange |
| 2-card DP TinyTransformer (`TracedDpMesh`, 8 seqs) | 2.97-2.99 ms | — | 7.71-7.75 ms (host DP) | ~2.6x | Small gradient payload (0.17 MB) amortizes the exchange well |

On realistic GEMM shapes (`2048x8192x2048`, `2048x2048x16384`), this same kernel stack already sustains 49-56 TFLOPS
(F32xBF16 HiFi4 / BF16 HiFi2) and 70-100 TFLOPS (BF16/BFP8 LoFi), 469-489 GB/s GDDR6 reads, 385-408 GB/s writes, and
33.5 GB/s each way over card-to-card Ethernet. LoRA/QLoRA over frozen BFP8/BF16 `ByColumn` base weights aligns directly with
those strengths: long chunks (`batch * seq >= 1,024`) saturate all 120 tiles, while only small adapter weights/gradients
are updated and exchanged.

### Gaps vs. inference

| Capability | Inference (`SharedStateTraces` / `TracedInference`) | Training (`TracedTrainingStep` / `capture_training`) |
|---|---|---|
| L1 residency planning (+ on-disk `.plan` cache) | On by default | On for `TracedTrainingStep`, its plans kept in the process alone; off for `capture_training` and `GroupTrace` |
| GDDR capture reuse (`set_capture_reuse`) | On for chunks and served models | Off by default; `set_capture_reuse` or `TT_CAPTURE_REUSE=1` turns it on |
| Cross-trace scratch sharing (`TT_SCRATCH_SHARING`) | On by default | Off |
| Burn fusion (`Tt`) | Default in `TracedGenerator` | `tt-mnist --fusion`, traced or not; off by default, and the transformer's step is the host's there: noting it takes 2.0-2.7 ms, where the replay takes 1.65 (0.8 and 1.69 without fusion) |
| Custom LLM ops (`rms_norm`, `rope`, `silu_mul_as`, `matmul_as`, `attention_*`, ...) | Dispatched on `TtBackend` and `Tt` | Run under `Autodiff` too, where the op has a gradient (`burn-tt`, `ops/differentiated.rs`); the others return `None` |
| Stateful optimizers, learning-rate schedules | N/A | On one card; data parallel (`GroupTrace`, `capture_training`) takes SGD without momentum at one learning rate only ([traced execution](../guide/traced-execution.md#training)) |

## Implementation steps

### Phase 3: Stateful optimizers and fused AdamW

- [ ] **Changing numbers and moments in data-parallel traces.** `TracedDp` and `TracedDpMesh`
  ([dp.rs](../../crates/tt-mnist/src/dp.rs)) capture on every card at once and take `(new, old)` pairs of parameters. Note
  each replica's step (`server/note.rs` notes one device's), give each card its own numbers, and hold every card's capture
  to its note. Gate as `step487_traced_training`, against the eager data-parallel step.
- [ ] **Changing numbers op by op.** An eager operation has its number built in, so each new value (a learning rate, a bias
  correction) makes new programs and sends them to every unit. Reading it (`Session::eltwise_with_number`) makes none, but
  costs a write of the number and a read of its 8 tiles. On the dummy card, the host takes 0.05 and 1.06 ms for an
  operation that reads its number at `[1, 256]` and `[2048, 2048]`, and 0.09 and 1.30 ms for one with a new number built
  in; a number seen before costs the same either way. A card has to show, for the eager MNIST MLP step under Adam with a decaying
  rate and in pairs turn about, that the whole step is faster with numbers read: after 1,000 new numbers and more, when
  each new program evicts one, and with the writes counted (40 us each if every operation writes its own). A number that
  does not change must cost no more than today. Only then route it, and only for numbers that change.
- [ ] **Evaluate and fuse AdamW.** Profile Burn's composed AdamW under `Autodiff<Tt>` (`DagFuser`) first. If op count
  or GDDR traffic still binds, add a fused AdamW kernel with F32 master weights.

- [ ] **Note a step faster under `--fusion`.** The host runs the closure for every step to get its numbers. On `Tt` that takes
  2.0-2.7 ms for the transformer, longer than the replay, so the card waits for it. Find what the fusion stream does again for a
  step it has seen.

### Phase 4: Autodiff for LLM primitives and LoRA fine-tuning

LoRA on SmolLM2-1.7B trains on one card ([how](../../crates/tt-models/src/llama/README.md#fine-tuning)), timed by
`silicon_bench_lora`. Attention, RoPE, the norm, the gated activation, the loss and products over stored weights have
gradients of their own (`burn-tt`, `ops/differentiated.rs`). A step of 24 layers and 1,024 tokens takes the card 0.34 s, or
0.28 under the performance contract. The host's note of it, 0.25 s, runs while the card is at the step before, so it does
not count until the card is 1.1 times as fast; two thirds of it writes the lists of tiles that ops move as text, and works
them out again. Open:

- [ ] **`tt-train`'s speed.** It takes the same step in 222 ms, with the same losses
  ([log](../learnings/performance-log.md)): 8.6 ms a layer, forward and backward. BF16 into the products alone gains nothing. Under
  the performance contract the large products go [round the grid](../guide/matmul.md#a-product-that-goes-round-the-grid),
  each weight read once. Open: the widest one, `[1024,2048] @ [2048,8192]`, whose blocks pass the packer's 64 tiles; and
  the program cache, which the 24-layer trace overfills at first. Captured again in parts, the same build took 322 ms for its 310.
  The reference contract still reads a weight up to five times over.
- [ ] **A plain BF16 matrix read transposed where it lies**, as a stored one is. Its backward product copies it first, bit
  by bit: 4.9 ms for a feed-forward matrix, about 39 of the 87.5 ms of an all-BF16 step of two layers. Without the copies that
  step is an estimated 48 ms, for 53 in F32. Needed before Phase 5's BF16 contract can be judged.
- [ ] **An 8B-class model**, which has to fit one card.
- [ ] **Adapter-only data parallel** over two cards' Ethernet, via `TracedDpMesh`.

### Phase 5: Scaling backward kernels and mixed-precision training contract

- [ ] **Port grouped and 3-D convolutions off 32-position chunks** in [conv.rs](../../crates/burn-tt/src/ops/conv.rs),
  forward and backward.
- [ ] **Define and gate a BF16 mixed-precision training contract.** Keep F32 master weights, run activations and
  gradients in BF16 with a derived loss-curve bound against F32 (addressing the current ~6.6x slowdown of
  `tt-mnist --bf16` against 0.76-0.78 ms F32), and support BF16 gradient reduction in [distributed.rs](../../crates/burn-tt/src/distributed.rs).

## Verification and acceptance

- Host checks after each phase:
  ```bash
  cargo fmt --all --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo xtask sim
  cargo test --doc --workspace
  cargo test --workspace --features tt-tests/silicon --no-run
  cargo clippy --workspace --all-targets --features tt-tests/silicon -- -D warnings
  cargo xtask check-features
  cargo xtask check-no-sim-in-ship
  cargo xtask check-no-flex-in-backend
  cargo xtask check-quality
  ```
- Silicon training gates (card 0; `--device all` only for `step294`/`step295`/`step296`):
  `step12_mnist`, `step40_burn_trace`, `step59_burn_transformer`, `step89_mnist_cnn`, `step96_mixed_bfp_mnist`,
  `step484_fusion_training`, `step487_traced_training`, `step490_traced_fused_training`, `step294_dp_mnist`, `step295_dp_traced`, `step296_dp_ethernet`, `step300_resident_batch`, plus the new
  stateful-optimizer and LoRA gates.
- Benchmarks: `cargo xtask bench --filter bench_training` (plus the new LoRA benchmark). Update
  [performance-scoreboard.md](../learnings/performance-scoreboard.md) and append conditions/run IDs to
  [performance-log.md](../learnings/performance-log.md) for every phase that moves a row.
- When a phase completes, fold lasting behavior into [traced-execution.md](../guide/traced-execution.md),
  [kernel-fusion.md](../guide/kernel-fusion.md), [burn-op-notes.md](../guide/burn-op-notes.md), and
  [crates/tt-mnist/README.md](../../crates/tt-mnist/README.md).

## Deferred

- Multi-card model-parallel and pipeline training traces (`TpEngine` / `TracedPipeline` stay inference-only until
  single-card and two-card DP LoRA land).
- LoRA adapters for non-Llama architectures (add after generic Llama LoRA proves out).
- `burn-tt` `Learner` integration (separate roadmap item).
