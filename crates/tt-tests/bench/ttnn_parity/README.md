# tt-metal parity scripts (development only)

These measure tt-metal (ttnn) on the same card as this stack, for the comparison in
[performance-scoreboard.md](../../../../docs/learnings/performance-scoreboard.md). They are never part of a build. The
recorded runs are in [`results-2026-11-09/`](results-2026-11-09), summarised in
[performance-log.md](../../../../docs/learnings/performance-log.md#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1).

## Environment

A built tt-metal tree with its own SFPI and `python_env`. The recorded runs used ttnn `0.77.1.dev0` (`d53c2a71fb0`,
SFPI 7.69).

```bash
export TT_METAL_HOME=<tt-metal tree> ARCH_NAME=blackhole PYTHONPATH=$TT_METAL_HOME
export TT_VISIBLE_DEVICES=1        # one card; check that /sys/class/tenstorrent/tenstorrent!1 is the PCI address you mean
export TT_AICLK_SYSFS='/sys/class/tenstorrent/tenstorrent!1/tt_aiclk'
source $TT_METAL_HOME/python_env/bin/activate
```

Hold the card's lock. Reset the card before the first tt-metal run after this repository's gates (without it the first
op hangs silently) and again before going back to the gates. Mesh gates need both cards reset
([silicon-operating-notes.md](../../../../docs/learnings/silicon-operating-notes.md)).

## Scripts

| Script | What it measures |
|---|---|
| `../ttnn_reference.py --device 0` | add, matmul and embedding: eager, batched and traced, timed on the host |
| `decode_mm.py [--plain]` | decode products (M = 32) at SmolLM2-1.7B's shapes, DRAM-sharded as `tt_transformers` does, for each weight format and fidelity |
| `decode_sweep.py` | the same over input grids and `in0_block_w`, the best kept |
| `prefill_mm.py`, `prefill_2d.py` | prefill products: ttnn's own configuration, and swept 2-D multicast ones |
| `all_bf16_*.json` | `tt_transformers` precision overrides for an all-BF16 model |

**`lora_step.py`** is a LoRA training step of SmolLM2-1.7B through tt-train, on `silicon_bench_lora`'s tokens, batch and rank. It
needs a tree built with `--build-tt-train`, a virtual environment of the same Python as the build's, and `.pth` files there for
`tt-train/sources/ttml` and `build/tt-train/sources/ttml` (tt-train's own installation guide says how).

**Importing `ttnn` or `ttml` opens both cards**, before a script asks for a device. So even a check of a script's imports runs
under the lock of both cards, with a reset of both before it and after it.

`decode_*` and `prefill_*` take `--only`, `--modes` and `--out`. An op's time is the slope between two traces that
repeat it a different number of times, so the replay's fixed cost drops out.

## Whole models

`HF_MODEL` is a directory of symlinks holding the model's config, tokenizer and weights from `vendor/weights/`.

```bash
# SmolLM2-1.7B-Instruct. Also "accuracy and batch-1" and "performance and batch-32"; a decoder JSON selects all-BF16.
HF_MODEL=<dir> TT_CACHE_PATH=<cache dir> MESH_DEVICE=P150 \
  pytest models/tt_transformers/demo/simple_text_demo.py -k "performance and batch-1" -s --timeout 2400

# Qwen3.5-4B, with tt-metal's demo for the 9B. The directory also needs a model.safetensors.index.json made from the
# shards' headers. "traced_128" alone would select traced_128k too.
HF_MODEL=<dir> TT_CACHE_PATH=<cache dir> MESH_DEVICE=P150 HF_HUB_OFFLINE=1 \
  pytest models/demos/blackhole/qwen36/demo/text_demo.py -v -s -k "traced_128 and not 128k" --timeout 1200
```

The Qwen demo times decode on the host, so it moves with the host's load.
`results-2026-11-09/qwen35-4b-timing-plugin.py` (pytest `-p`) adds back-to-back trace replays for the time on the
card. On one device that demo has no batch above 1.
