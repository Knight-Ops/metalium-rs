# ResNet-18

An image classifier: 1,000 ImageNet classes from one picture. It is the model that exercises convolution, batch norm
in inference, max pooling and adaptive average pooling end to end.

- **Checkpoint:** `timm/resnet18.a1_in1k`, 47 MB, F32. `cargo xtask fetch-weights --model resnet18`; the test
  photographs are `cargo xtask fetch-weights --model images`. Both are part of the default `cargo xtask
  fetch-weights`.
- **Code:** [`../resnet.rs`](../resnet.rs). The field names follow the checkpoint, so the only renames are
  `downsample.0` and `downsample.1`. PyTorch's `num_batches_tracked` is the one tensor left unread.

## Use

```rust
let (model, _loaded) = ResNet18::<burn_tt::Tt>::pretrained(&device)?;
let logits = model.forward(pictures); // [batch, 3, h, w] -> [batch, 1000]
```

- The input is normalised by the caller: `image_input::load_chw(name, size, IMAGENET_MEAN, IMAGENET_STD)` reads,
  resizes and normalises one photograph.
- There are no settings. The model computes in the checkpoint's F32, under whichever contract the device has.
- Any height and width run. The gates and benches use 224 x 224.

## Checks

| What | Where |
|---|---|
| The host model is right: a photograph of a cat is a cat | `tests/resnet18_host.rs` (`cargo test -p tt-models --features weights`) |
| The card's top-1 is burn-flex's, with nothing computed on the host | `cargo xtask silicon --release --device 0 --filter step165_resnet18` |
| Time | `cargo xtask bench --release --device 0 --filter silicon_bench_models::resnet18_forward` (eager; `_traced` for the replay) |

The gate prints the largest logit difference and does not hold it to a tolerance.

**Performance:** 12.90 ms a traced forward at 224 x 224 on every tile of one card
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)).

**Limits:** the traced forward needs every tile (`TT_TILES=all`); its trace does not capture on one tile.
