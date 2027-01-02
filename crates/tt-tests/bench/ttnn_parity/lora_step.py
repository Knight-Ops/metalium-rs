"""A LoRA training step of SmolLM2-1.7B through tt-train, beside `silicon_bench_lora`: the same checkpoint, tokens, rank and
batch. What differs is tt-train's own: adapters and activations in BF16, and one projection for the keys and the values, so that
its adapter covers the keys too. Development only; the environment is this folder's README's."""

import argparse
import re
import statistics
import time
from pathlib import Path

import numpy as np

RANK, ALPHA, RATE = 16, 32.0, 1e-3
BATCHES = 2


def prompt_set(path):
    """The token ids of `tt_models::prompt_sets::smollm2_1_7b::CASES`: each case's prompt, then its continuation."""
    source = Path(path).read_text()
    ids = []
    for found in re.finditer(r"\b(?:prompt|continuation):\s*&\[([^\]]*)\]", source):
        ids += [int(n) for n in re.findall(r"\d+", found[1])]
    return ids


def batch(text, step, n, t):
    """`silicon_bench_lora`'s batch `step`: tokens, and for each the one after it."""
    at = lambda row, i: text[((step % BATCHES * n + row) * 61 + i) % len(text)]
    return [np.array([[at(r, i + k) for i in range(t)] for r in range(n)], dtype=np.uint32) for k in (0, 1)]


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--weights", required=True, help="the checkpoint's folder")
    args.add_argument("--prompts", required=True, help="crates/tt-models/src/prompt_sets/smollm2_1_7b.rs")
    args.add_argument("--layers", type=int, default=24)
    args.add_argument("--batch", type=int, default=4)
    args.add_argument("--seq", type=int, default=256)
    args.add_argument("--warm", type=int, default=6)
    args.add_argument("--samples", type=int, default=9)
    args.add_argument("--check", action="store_true", help="stop before the device is opened")
    args = args.parse_args()
    n, t = args.batch, args.seq
    text = prompt_set(args.prompts)
    print(f"{len(text)} tokens of text; the first row starts {batch(text, 0, n, t)[0][0][:8].tolist()}")

    import ttml
    import ttnn
    from ttml.models import RunnerType, WeightTyingType
    from ttml.models.llama import Llama, LlamaConfig, load_from_safetensors
    from ttml.modules import LoraConfig, LoraModel

    if args.check:
        return
    mesh = ttml.Mesh([1, 1], ("_0", "_1"))
    ttml.open_device_mesh(mesh)
    context = ttml.autograd.AutoContext.get_instance()
    device = context.get_device()
    grid = device.compute_with_storage_grid_size()
    print(f"grid {grid.x}x{grid.y}")
    config = LlamaConfig(
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=args.layers,
        num_attention_heads=32,
        num_key_value_heads=32,
        vocab_size=49152,
        max_position_embeddings=t,
        rope_theta=130000.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
        runner_type=RunnerType.Default,
        weight_tying=WeightTyingType.Enabled,
    )
    model = Llama(config)
    load_from_safetensors(model, args.weights, config)
    lora = LoraConfig(rank=RANK, alpha=ALPHA, target_modules=["q_linear", "kv_linear"], lora_dropout=0.0)
    model = LoraModel(model, lora)
    trained = [p for p in model.parameters().values() if p.get_requires_grad()]
    print(f"{len(trained)} tensors trained, {sum(int(np.prod(p.shape())) for p in trained)} numbers")
    rates = ttml.optimizers.AdamWConfig.make(RATE, 0.9, 0.999, 1e-5, 1e-4)
    optimizer = ttml.optimizers.AdamW(model.parameters(), rates)
    model.train()

    def step(i):
        x, y = batch(text, i, n, t)
        x = ttml.autograd.Tensor.from_numpy(x.reshape(n, 1, 1, t), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, None)
        y = ttml.autograd.Tensor.from_numpy(y, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, None)
        optimizer.zero_grad()
        loss = ttml.ops.loss.cross_entropy_loss(model(x, None), y, ttml.ops.ReduceType.MEAN)
        loss.backward(retain_graph=False)
        context.reset_graph()
        optimizer.step()
        return loss

    read = lambda loss: float(loss.get_value().item())
    at, losses, alone = 0, [], []
    while len(alone) < args.samples:
        start = time.perf_counter()
        losses.append(read(step(at)))
        ttnn.synchronize_device(device)
        took = (time.perf_counter() - start) * 1e3
        print(f"step {at}: loss {losses[-1]:.6f}, {took:.1f} ms")
        if at >= args.warm:
            alone.append(took)
        at += 1
    # As a loop that does not look at its losses takes them: the host queues the next step while the card works.
    runs = []
    for _ in range(3):
        ttnn.synchronize_device(device)
        start = time.perf_counter()
        for _ in range(8):
            loss = step(at)
            at += 1
        ttnn.synchronize_device(device)
        runs.append((time.perf_counter() - start) * 1e3 / 8)
    print(f"RESULT layers {args.layers}, {n}x{t}: alone {statistics.median(alone):.1f} ms "
          f"(min {min(alone):.1f}, max {max(alone):.1f}); in a loop {statistics.median(runs):.1f} ms {[round(r, 1) for r in runs]}; "
          f"last loss {read(loss):.4f}")
    context.close_device()


if __name__ == "__main__":
    main()
