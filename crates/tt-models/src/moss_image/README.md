# MOSS-Image-Base

Text to image by flow matching, in three parts that are loaded and dropped in turn:

| Part | What | Weights |
|---|---|---|
| Text encoder (`moss_image::text_encoder`) | A Qwen3.5 of width 4,096 without a head ([`../qwen35`](../qwen35/README.md), `MOSS_TEXT_ENCODER`): the prompt's last hidden states | BF16, 14.8 GiB |
| Transformer (`moss_image::transformer`, [`dit.rs`](dit.rs)) | 42 blocks of width 3,072 over one stream of image and text tokens: non-causal attention of 24 heads, a four-axis rotary embedding, a bounded gated MLP of 8,192, all blocks modulated by one projection of the timestep | BF16, 9.5 GiB |
| Decoder (`Vae::pretrained`, [`vae.rs`](vae.rs)) | The FLUX.2 VAE's decoder: convolutions, group norms, attention over the pixels, nearest upsampling | F32 |

- **Checkpoint:** `OpenMOSS-Team/MOSS-Image-Base`, 27.2 GB: `cargo xtask fetch-weights --model moss-image-base`.
- **Code:** [`mod.rs`](mod.rs) has the schedule, the guidance and the loading; the headers of `dit.rs` and `vae.rs`
  list the details the configuration does not state.

## Use

```rust
let (encoder, _) = moss_image::text_encoder::<Flex>(Precision::F32, &host)?;
let (cond, uncond) = (encode(&encoder, &prompt, DType::F32), encode(&encoder, &empty, DType::F32));
drop(encoder);
let (dit, _) = moss_image::transformer::<B>(Precision::F32, &device)?;
let latents = denoise(&dit, noise, cond, uncond, &Schedule::new(50, 5.0), GUIDANCE, &UNCOND_SKIP);
drop(dit);
let (vae, _) = Vae::<B>::pretrained(&FLUX2_VAE, WEIGHTS, &device)?;
let picture = vae.decode(vae.unpatch(latents));
```

The caller tokenises the chat-templated prompt and draws the noise, `[1, 128, H, W]` in F32. A latent token is 16 x 16
pixels.

| Setting | The pipeline's default |
|---|---|
| Steps and shift, `Schedule::new(steps, shift)` | 50, 5 |
| `GUIDANCE` | 3: `uncond + 3 (cond - uncond)`, against the empty prompt |
| `UNCOND_SKIP` | block 22 is left out of the empty prompt's pass |
| `Precision` | F32 is what the gates run; the predictions and the Euler update are F32 either way |

## Checks

| What | Where |
|---|---|
| Schedule bit for bit, decoder and every part as the reference pipeline's | `tests/moss_image_host.rs` (values printed by `reference/moss_image_reference.py`, which runs the checkpoint's own `pipeline_moss_image.py`) |
| One transformer step (1, 8 and 42 blocks, 256 image and 12 text tokens) and one decode on the card against burn-flex | `step262_moss_image` (card 0; not in the smoke run) |
| The wide broadcast its decoder needs | `step271_wide_expand` |

```bash
cargo test -p tt-models --release --features weights --test moss_image_host
cargo xtask silicon --release --device 0 --filter step262_moss_image
```

## Limits

- The gate's bound (0.25 of the output's RMS) catches a wrong block, not a small error: none is derived yet. The
  products of F32 operands run in TF32 on the Matrix Unit, and the difference grows with depth.
- **No gate runs the encoder on the card**: `step262` feeds the transformer synthetic text. Encoder and transformer
  fit one card together in BF16, not in F32.
- Eager only: no traces, no benchmark, no whole picture made on the card by a gate, and no route in `tt-serve`.
