# Nemotron-3.5-Bolt-E4B (Gemma 4 E4B, text)

A dense decoder in the shape of Gemma 4's "E" models, fine-tuned by NVIDIA. Each layer gets a **per-layer embedding**
of the token beside the residual stream, and the last layers **share** an earlier layer's keys and values.

- **Shape** (`NEMOTRON_3_5_BOLT_E4B`): 42 layers of width 2,560, 8 query and 2 key/value heads, an MLP of 10,240, a
  vocabulary of 262,144 with the head tied to it, logits soft-capped at 30.
  - Every sixth layer attends to all positions, with heads of 512 of which a quarter of the pairs rotate (theta 10^6).
    The others see a window of 512 positions, with heads of 256 (theta 10^4).
  - The last 18 layers compute only queries. Each reads the keys and values of the last earlier layer of its own kind.
  - The per-layer table is 262,144 x 42 x 256, 2.8 billion entries: more than half of the model.
- **Checkpoint:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, 15.9 GB: `cargo xtask fetch-weights --model
  nemotron-3.5-bolt-e4b`. The vision and audio towers are left in the file, by name.
- **Code:** [`../gemma4.rs`](../gemma4.rs). Its header lists the details `config.json` does not state (norms, scales,
  the "proportional" rotary embedding).

## Use

```rust
let (model, _) = Gemma4::<TtBackend>::nemotron_3_5_bolt_e4b(Precision::F32, &device)?;
let model = model.with_f32_tables().with_bf16_weights();
let reply = model.generate(&prompt, 8, Precision::F32, &device); // EagerDecoder
```

| Setting | What it does |
|---|---|
| `Precision::F32` | Every matrix widened exactly to F32, but the two embedding tables: they stay BF16 and each looked-up row is widened |
| `Precision::Bf16` | Computes in the checkpoint's BF16 |
| `with_f32_tables()` | The two tables in F32 too |
| `with_bf16_weights()` | Every other matrix stored in BF16, F32 arithmetic: what makes the model fit one card |

The gate runs both `with_` calls. That is the one combination known to fit and agree.

## Checks

| What | Where |
|---|---|
| The host model is HuggingFace's: three prompts, one longer than the window, and a greedy answer | `tests/gemma4_host.rs` (values printed by `reference/gemma4_reference.py`) |
| The card agrees with burn-flex, teacher-forced top-1 at every position | `step261_gemma4` (card 0; not in the smoke run) |

Both hold the model on the host more than once. Give a run its own memory limit, so that running out ends that run
alone:

```bash
systemd-run --user --scope -p MemoryMax=40G cargo xtask silicon --release --device 0 --filter step261_gemma4
```

## Limits

- **Eager only.** It does not implement `FixedShapeDecoder`, so there is no traced generation, no benchmark and no
  serving. A step recomputes its shapes as the cache grows.
- Its caches keep every position in every layer; a window's worth would do for the sliding ones (`glimmer`'s ring is
  the pattern).
- One sequence, one card, no performance contract.
