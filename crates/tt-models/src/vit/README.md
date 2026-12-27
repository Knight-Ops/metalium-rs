# ViT-Tiny/16

An image classifier in the layout of timm's `vit_tiny_patch16_224`: a 16 x 16 patch convolution, a class token,
learned position embeddings, twelve pre-norm blocks of self-attention (3 heads of 64, width 192, an MLP of 768) and a
head on the class token. It exercises attention, layer norm and GELU end to end.

- **Checkpoint:** `timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k`, 23 MB, F32. `cargo xtask fetch-weights --model
  vit-tiny` (and `--model images` for the test photographs); both are part of the default `cargo xtask fetch-weights`.
- **Code:** [`../vit.rs`](../vit.rs). Field names follow the checkpoint, so nothing is renamed.

## Use

```rust
let (model, _loaded) = VitTiny::<burn_tt::Tt>::pretrained(FULL_DEPTH, &device)?;
let logits = model.forward(pictures); // [batch, 3, 224, 224] -> [batch, 1000]
```

- `depth` is the one setting: the first `depth` blocks are loaded and run, the rest left in the file. A whole model is
  `FULL_DEPTH` (12).
- The picture is 224 x 224 (197 tokens), normalised by the caller with `image_input::{HALF_MEAN, HALF_STD}`
  (`image_input::load_chw`).
- The model computes in the checkpoint's F32.

## Checks

| What | Where |
|---|---|
| The host model classifies a photograph correctly | `tests/vit_host.rs` (`cargo test -p tt-models --features weights`) |
| The card's top-1 is burn-flex's, with nothing computed on the host | `cargo xtask silicon --release --device 0 --filter step166_vit_tiny` |
| Time | `cargo xtask bench --release --device 0 --filter silicon_bench_models::vit_tiny_forward` (eager; `_traced` for the replay) |

The gate prints the largest logit difference and does not hold it to a tolerance.

**Performance:** 7.89 ms a traced forward on every tile of one card
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)).
