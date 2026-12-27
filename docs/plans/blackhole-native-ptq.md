# Plan: Blackhole-native post-training quantization (PTQ)

**Goal.** Hold weights in BFP4, and in BFP2 where a matrix allows it, within
[ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)'s thresholds, with nothing added
at inference. BFP4 nearly halves BFP8's traffic (640 B a tile slot against 1,152 B; BFP2 384 B), and both multiply in one
fidelity phase against BFP8's two.

**Scope.** Only formats the unpacker reads natively: BF16, BFP8, BFP4, BFP2. No unmeasured `FP8`, `INT8` or `BFP*a` codes
and no dequantization in the SFPU ([dataflow-compiler.md](../learnings/dataflow-compiler.md) T2).

The tool, how it rounds and how to run it: [crates/tt-quant](../../crates/tt-quant/README.md). This document holds what is
left to do.

## What the hardware decided against

- **SmoothQuant / AWQ scales on a matrix's inputs.** An exponent is shared by 16 *outputs* of one input channel, so an
  input scale multiplies a group and its error alike. The scales and reorderings that help act on outputs (`--equalize`).
- **A Hessian-weighted exponent choice.** For the same reason the weight inside a group is one number: plain least squares.
- **A container of its own (`.ttq`) for accuracy.** BF16 holds every block-float value, so a quantized model is an
  ordinary safetensors checkpoint and a manifest. Packed tiles on disk are a question of startup time only: see below.

## Open work

### SmolLM2-1.7B, the test vehicle

Settled: 24 of 96 matrices in BFP4 pass on card 0 and take about 5% off a decode step, none passes in BFP2
([performance-log.md](../learnings/performance-log.md#smollm2-17b-which-matrices-can-take-bfp4-or-bfp2-2026-12-26-host-and-card-0)).

### Choosing the options for each model

Plain GPTQ is the default for a new model. On SmolLM2 no option was worth its cost, and a comparison over a few layers
would have chosen wrongly, `--align` having the least error in the early ones. What decides quality is the mix of formats.

- [ ] On Glimmer, compare `--equalize` with plain GPTQ once, over the whole model. If plain GPTQ holds there too, delete the
  options; if not, `tt-quant` needs a command that tries those that apply to a model and keeps the best on held-out text.
- [ ] `--tune` is not compared: its gradients run on the host, which makes it by far the slowest. Only if a model misses its
  thresholds narrowly, and then on the card.

### The models that matter

Both are too large for how SmolLM2 is handled: neither fits in host memory in F32, and a bank of BF16 copies takes about
60 GB a format for Glimmer and 70 GB for Qwen4. Keep BFP4 and BFP2 only, or packed tiles (about 0.8 B a weight for the two).

- [ ] **Muse Glimmer 1.5** (30B, two cards): solved and timed ([performance-log.md](../learnings/performance-log.md#muse-glimmer-15-in-fewer-bits-its-mixes-and-what-one-gains-2026-12-27-cards-0-and-1)).
  `tt-serve --quantized <dir>` serves a mix; BFP8 stays the default. Left for the one of 18.0 GB (18% off a decode step), which
  is estimated to miss the contract's floors: `step398_glimmer::four_sequences`, and its answers against BFP8's.
- [ ] **Qwen4-35B-A3B**: `Stages`, with a second moment an expert from the tokens routed to it. Eight of 256 experts take a
  token, so 98k tokens give an expert about 3,000 on average for matrices of 2,048 inputs, and the rare ones far fewer:
  plan on 500k tokens or more, and on rounding without calibration under a floor. Check first whether the grouped-expert
  products can read experts of different formats.
- [ ] The answer-level test ([`tt-serve-answers`](../../crates/tt-serve/README.md#whether-its-answers-are-right): code, tool
  calls) for each model before a mix of it is published. Agreement with the base model does not say whether an answer is right.

### Packed tiles on disk

- [ ] Decide with real sizes and load times whether to publish packed tiles (dense, without headers: 1,088 / 576 / 320 B a
  tile for BFP8 / BFP4 / BFP2) beside or instead of the BF16 checkpoint. Weights
  already load packed by the strip
  ([log](../learnings/performance-log.md#two-servers-starts-from-saved-traces-weights-packed-by-the-strip-2026-12-26-cards-0-and-1)),
  which may leave too little to gain.

### BFP8 key/value cache

- [ ] An opt-in for long contexts, half BF16's memory. BFP8 lost on `attention_bounded` at 263,040 keys without a native
  unpack path ([failed-approaches.md](../learnings/failed-approaches.md)): measure attention first, and keep it only if
  accuracy and either speed or capacity win.

## Not scheduled

### A low-rank correction beside a BFP2 matrix

**When to take it up:** a model has to fit in less memory than its best BFP4 mix takes, and BFP2 alone fails on the
matrices that are left.

**The idea.** Store `W` as `Q + A B`: `Q` in BFP2, `A` `[K, r]` and `B` `[r, N]` in BF16. The correction restores the few
directions in which BFP2's error moves the product most.

| 2,048 x 8,192 matrix, tile slots | MB | Against BFP4 |
|---|--:|--:|
| BFP4 | 10.49 | |
| BFP2 | 6.29 | -40% |
| BFP2 and rank 32 in BF16 | 6.97 | -34% |
| BFP2 and rank 64 | 7.64 | -27% |
| BFP2 and rank 128 | 9.00 | -14% |

**Finding `A` and `B`.** Offline, in closed form with what `tt-quant` has: with the inputs' second moment `L L^T` and the
rounding error `E = W - Q`, the best rank-`r` correction for the calibration inputs is the truncated singular value
decomposition of `L^T E = U S V^T`, `A = L^-T U_r S_r` and `B = V_r^T`. Rounding `W - A B` again and repeating should help.

**What it costs.** Two more products and an addition for each corrected matrix. BFP2 and BFP4 both multiply in one
fidelity phase, so BFP2 saves traffic, not arithmetic: the correction can pay where a product waits for GDDR (decode) and
can only lose where it waits for the matrix unit (prefill). Screen the added ops on a card before building the fit
(`x A` is narrow, and a small product costs about as much to issue as a large one).

### Training with quantization on

Probably the strongest option for BFP2, whose values are only -1, 0 and 1 times a power of two, and the most expensive. It
waits for language-model training on the cards ([roadmap.md](roadmap.md)).

## Accuracy floors

| Model | Floor |
|---|---|
| SmolLM2-1.7B | top-1 and top-5 >= 98%, mean PCC >= 0.994998 (`step269_performance_contract`) |
| Muse Glimmer 1.5 | top-1 >= 98%, top-5 >= 99%, PCC >= 0.995 |
| Qwen4-35B-A3B | top-1 and top-5 within 2 points of the emulated reference, PCC >= 0.98734 |
