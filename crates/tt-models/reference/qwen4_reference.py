# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers @ git+https://github.com/huggingface/transformers@08641c5b43aff7e606734299c606e3a62171bc5f",
#     "torch==2.14.1",
#     "safetensors",
#     "huggingface_hub",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""What HuggingFace `transformers` computes for Qwen4-35B-A3B's language model, from the pinned FP8
checkpoint. `crates/tt-models/tests/qwen4_host.rs` holds `tt_models::qwen4` to it.

Dev-only (nothing builds or ships it). Run with uv, which installs the pinned versions above:

    uv run crates/tt-models/reference/qwen4_reference.py \\
        --weights-dir vendor/weights/qwen4-35b-a3b \\
        --layers 4 --hidden \\
        --prompt "The capital of France is"

**What "the model" is here.** The checkpoint's FP8 tensors are dequantised to F32, one rounding each:
- routed experts are `e4m3 * weight_scale_inv`, one F32 scale per `[128, 128]` block;
- the n-gram table's rows are `bf16(e4m3) * bf16(weight_scale)`, rounded to BF16, as
  `transformers`' `FP8Embedding` computes them.

Every other tensor is BF16, widened exactly. The model then runs in F32 on the CPU with eager
attention: a mask over keys in position order, which is exactly dense up to 2,051 tokens.
`tt_models::qwen4` dequantises the same way, so the two hold the same weights.

**Memory.** The full model does not fit the host as F32 (57B parameters), so two parts stay in the
memory-mapped checkpoint:
- **Experts.** Only the ones a token is routed to are dequantised (`LazyExperts`), one layer's
  worth at a time.
- **The n-gram table.** Only the rows the hash picks are decoded (`LazyRows`).

The dense rest is ~3.5B parameters, ~14 GB at full depth.

**Tokens.** Qwen4 uses Qwen3.5's BPE vocabulary (the repository's `README-tokenizer.md`), so raw
text is tokenised by Qwen3.5-4B's tokenizer at the revision `PINS.toml` pins, with no remote code.
`--ids` gives ids directly.

**Output, as Rust:**
- the checkpoint's text shape as a `Qwen4Config` literal;
- the n-gram hash's multipliers and moduli;
- for each prompt:
  - its ids;
  - the first token's 16 table rows, and the first 8 BF16 bits of the first row's lookup;
  - the ten largest next-token logits;
  - with `--hidden`, after every layer, the last position's first four values of each stream;
  - with `--forced`, the argmax at every position.
- with `--generate N`, the greedy continuation of the last prompt.

With `--prompt-set OUT.rs` it writes instead the teacher-forced reference of the performance
contract's model gate as a Rust module (`tt_models::prompt_sets::Case`s), as
`inkling_reference.py --prompt-set` does for Inkling 2 Mini: the same four messages, chat-templated
with Qwen3.5-4B's template and `enable_thinking=False` (an answer starts at once), greedy
continuations of at most `--generate` tokens (default 32 there).
"""

import argparse
import glob
import json
import os

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

REPO = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
TOKENIZER_REPO = "Qwen/Qwen3.5-4B"
TOKENIZER_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PREFIX = "model.language_model."
BLOCK = 128


PROMPT_SET = [
    "What is the capital of France?",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is 17 multiplied by 24? Show your steps.",
    "Explain what a hash table is to a beginner.",
]


def rust_list(values, fmt="{}"):
    return "[" + ", ".join(fmt.format(v) for v in values) + "]"


def rust_f32(value):
    """`value` to five decimals, without the trailing zeros clippy calls excess precision."""
    text = f"{value:.5f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def rust_str(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def chat_ids(tokenizer, text):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def write_prompt_set(path, model, tokenizer, generate):
    """The teacher-forced reference over `PROMPT_SET` as a Rust module (see the module doc)."""
    import transformers

    cases = []
    for text in PROMPT_SET:
        ids = chat_ids(tokenizer, text)
        out = model.generate(torch.tensor([ids]), max_new_tokens=generate, do_sample=False)
        continuation = out[0, len(ids):].tolist()
        logits = model(torch.tensor([ids + continuation]), use_cache=False).logits[0]
        # Position p predicts token p + 1: the prompt's last position predicts the first token.
        rows = logits[len(ids) - 1 : len(ids) - 1 + len(continuation)]
        top = torch.topk(rows, 5, dim=-1)
        cases.append((text, ids, continuation, top.indices.tolist(), top.values.tolist()))
        print(f"// {text!r}: {len(ids)} prompt tokens, {len(continuation)} continuation: "
              f"{tokenizer.decode(continuation)!r}", flush=True)

    lines = [
        "//! The performance contract's model gate's reference for Qwen4-35B-A3B (ADR 0006): what",
        "//! HuggingFace `transformers` computes, teacher-forced over a fixed prompt set.",
        "//! **Generated; do not edit.** Written by `crates/tt-models/reference/qwen4_reference.py",
        "//! --prompt-set` (see its doc for the command):",
        f"//! transformers {transformers.__version__}, torch {torch.__version__}, CPU float32, FP8 dequantised,",
        f"//! {REPO} at {REVISION}, the pinned checkpoint, chat-templated with",
        f"//! `enable_thinking=False`, greedy continuations of at most {generate} tokens.",
        "",
        "use super::Case;",
        "",
        f"pub const CASES: [Case; {len(cases)}] = [",
    ]
    for text, ids, continuation, top_ids, top_logits in cases:
        lines.append("    Case {")
        lines.append(f"        chat: {rust_str(text)},")
        lines.append(f"        prompt: &{rust_list(ids)},")
        lines.append(f"        continuation: &{rust_list(continuation)},")
        lines.append("        top5: &[")
        for row in top_ids:
            lines.append(f"            {rust_list(row)},")
        lines.append("        ],")
        lines.append("        logits: &[")
        for row in top_logits:
            lines.append("            [" + ", ".join(rust_f32(v) for v in row) + "],")
        lines.append("        ],")
        lines.append("    },")
    lines.append("];")
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"// wrote {path}")


class Checkpoint:
    """Every tensor of the pinned shards, by name, read when asked for."""

    def __init__(self, directory):
        self.files = {}
        self.where = {}
        for path in sorted(glob.glob(os.path.join(directory, "model-*-of-*.safetensors"))):
            f = safe_open(path, framework="pt")
            self.files[path] = f
            for name in f.keys():
                self.where[name] = path
        assert len(self.files) == 33, f"{len(self.files)} shards in {directory}"

    def get(self, name):
        return self.files[self.where[name]].get_tensor(name)

    def rows(self, name, start, count):
        return self.files[self.where[name]].get_slice(name)[start : start + count]


def dequantise_blocks(values, scale_inv):
    """`e4m3 * scale` in F32, one scale a `[128, 128]` block."""
    rows, cols = values.shape
    scale = scale_inv.float().repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :cols]
    return values.float() * scale


class LazyRows(torch.nn.Module):
    """The n-gram table's rows, read from the checkpoint when looked up: `bf16(e4m3) * bf16(scale)`
    rounded to BF16 (`FP8Embedding`), widened to F32. Records the last ids it was asked for."""

    def __init__(self, checkpoint, prefix):
        super().__init__()
        self.ck = checkpoint
        self.prefix = prefix
        self.parts = sorted(
            (n for n in checkpoint.where if n.startswith(prefix + "shard_")),
            key=lambda n: int(n[len(prefix + "shard_") :].split(".")[0]),
        )
        self.part_rows = self.ck.files[self.ck.where[self.parts[0]]].get_slice(self.parts[0]).get_shape()[0]
        self.scale = checkpoint.get(prefix + "weight_scale").to(torch.bfloat16)
        self.last_ids = None
        # The reference asks the table's `weight` for its device; a stand-in, not in the state.
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids):
        self.last_ids = ids.clone()
        flat = []
        for i in ids.flatten().tolist():
            part, local = divmod(i, self.part_rows)
            flat.append(self.ck.rows(self.parts[part], local, 1)[0])
        rows = torch.stack(flat).to(torch.bfloat16) * self.scale
        return rows.float().reshape(*ids.shape, -1)


class LazyExperts(torch.nn.Module):
    """`Qwen4MoeTextExperts` with every routed expert dequantised from the checkpoint when a token is
    routed to it; the arithmetic is the reference's, expert by expert in ascending order."""

    checkpoint = None

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.act_fn = modeling.ACT2FN[config.hidden_act]
        self.layer = None
        # Empty stand-ins for the reference's parameters, which `_init_weights` initialises by name.
        self.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        self.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    def weight(self, expert, proj):
        name = f"{PREFIX}layers.{self.layer}.mlp.experts.{expert}.{proj}.weight"
        return dequantise_blocks(self.checkpoint.get(name), self.checkpoint.get(name + "_scale_inv"))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            gate = torch.nn.functional.linear(x, self.weight(e, "gate_proj"))
            up = torch.nn.functional.linear(x, self.weight(e, "up_proj"))
            h = torch.nn.functional.linear(self.act_fn(gate) * up, self.weight(e, "down_proj"))
            final.index_add_(0, tok, (h * top_k_weights[tok, pos, None]).to(final.dtype))
        return final


def lazy_ngram(table_rows):
    """`Qwen4MoeTextNGramEmbedding` built with its 160-million-row table left on the meta device and
    then replaced by `table_rows`; its buffers are recomputed on the CPU."""

    class LazyNgram(modeling.Qwen4MoeTextNGramEmbedding):
        def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
            with torch.device("meta"):
                super().__init__(config, embedding_dim, layer_idx, ple_layer_index)
            self.layer_multipliers = torch.nn.Buffer(
                modeling._build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, ple_layer_index, self.seed)
            )
            self.ngram_heads_vocab_sizes = torch.nn.Buffer(torch.tensor(self.head_vocab_sizes, dtype=torch.long))
            self.ngram_heads_offsets = torch.nn.Buffer(torch.tensor(self.head_offsets, dtype=torch.long))
            self.ngram_embedding = table_rows

    return LazyNgram


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--layers", type=int, default=40, help="the first N layers, then the mixer and head")
    p.add_argument("--prompt", action="append", default=[], help="raw text")
    p.add_argument("--ids", action="append", default=[], help="comma-separated token ids")
    p.add_argument("--hidden", action="store_true", help="print each layer's last streams")
    p.add_argument("--forced", action="store_true", help="print the argmax at every position")
    p.add_argument("--generate", type=int, default=0, help="greedy tokens after the last prompt")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--prompt-set", help="write the prompt set's reference as Rust to this file")
    p.add_argument("--synthetic", type=int, action="append", default=[],
                   help="a prompt of N ids, (1000 + 7919 i) mod 150000 (QSA past the dense range)")
    p.add_argument("--indexer-budget", type=int,
                   help="the QSA token budget (the checkpoint's 2048): a small one selects in short prompts")
    a = p.parse_args()

    # QSA's group choice among equal scores: `transformers`' deterministic one (a stable descending
    # sort, the earliest group first), which `tt_models::qwen4::qsa` computes; `topk`'s is unspecified.
    choose = modeling.select_topk_indices
    modeling.select_topk_indices = lambda scores, budget, deterministic=True: choose(scores, budget, True)

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    with open(hf_hub_download(REPO, "config.json", revision=REVISION)) as f:
        full = json.load(f)
    raw = dict(full["text_config"])
    raw.pop("model_type", None)
    text = Qwen4MoeTextConfig(**raw)
    text.num_hidden_layers = a.layers
    if a.indexer_budget:
        text.indexer_budget = a.indexer_budget
    text.layer_types = text.layer_types[: a.layers]
    text._attn_implementation = "eager"
    assert not text.tie_word_embeddings

    ck = Checkpoint(a.weights_dir)
    ple_prefix = f"{PREFIX}layers.{text.ple_layer_ids[0] - 1}.ple.ple_embedding.ngram_embedding."
    rows = LazyRows(ck, ple_prefix)
    LazyExperts.checkpoint = ck
    modeling.Qwen4MoeTextExperts = LazyExperts
    modeling.Qwen4MoeTextNGramEmbedding = lazy_ngram(rows)
    model = modeling.Qwen4MoeForCausalLM._from_config(text, dtype=torch.float32)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts.layer = i

    # The dense tensors: every one the model has, from the checkpoint, widened from BF16 (or
    # dequantised, should a dense FP8 one appear); nothing left over but what is read lazily or
    # is not text.
    state = model.state_dict()
    loaded, skipped = set(), []
    for name in ck.where:
        if name.endswith("_scale_inv"):
            continue
        if name.startswith(PREFIX):
            key = "model." + name[len(PREFIX) :]
        elif name == "lm_head.weight":
            key = name
        else:
            skipped.append(name)
            continue
        if key not in state:
            skipped.append(name)
            continue
        t = ck.get(name)
        if t.dtype == torch.float8_e4m3fn:
            t = dequantise_blocks(t, ck.get(name + "_scale_inv"))
        assert state[key].shape == t.shape, (key, state[key].shape, t.shape)
        state[key].copy_(t.float() if t.is_floating_point() else t)
        loaded.add(key)
    missing = [k for k in state if k not in loaded and not k.endswith(
        ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets", "inv_freq", "original_inv_freq",
         "experts.gate_up_proj", "experts.down_proj"))]
    assert not missing, missing[:20]
    unexplained = [
        n for n in skipped
        if not n.startswith(("model.visual.", "mtp.", ple_prefix))
        and ".mlp.experts." not in n
        and not any(n.startswith(f"{PREFIX}layers.{i}.") for i in range(a.layers, 40))
    ]
    assert not unexplained, unexplained[:20]
    model.eval()

    print(f"// transformers {__import__('transformers').__version__}, torch {torch.__version__}, "
          f"CPU float32, FP8 dequantised; {REPO} at {REVISION}")
    rope = text.rope_parameters
    raw_text = full["text_config"]
    full_layers = [i for i, kind in enumerate(full["text_config"]["layer_types"]) if kind == "full_attention"]
    every = full_layers[0] + 1
    print(f"""Qwen4Config {{
    mixer: Qwen35Config {{
        hidden: {text.hidden_size},
        heads: {text.num_attention_heads},
        kv_heads: {text.num_key_value_heads},
        head_dim: {text.head_dim},
        rotary_dim: {int(text.head_dim * raw_text["partial_rotary_factor"])},
        rope_theta: {float(raw_text["rope_parameters"]["rope_theta"])!r},
        linear_k_heads: {text.linear_num_key_heads},
        linear_k_dim: {text.linear_key_head_dim},
        linear_v_heads: {text.linear_num_value_heads},
        linear_v_dim: {text.linear_value_head_dim},
        conv_kernel: {text.linear_conv_kernel_dim},
        full_every: {every},
        ff: 0,
        vocab: {text.vocab_size},
        layers: {len(full["text_config"]["layer_types"])},
        eps: {text.rms_norm_eps!r},
        tied_head: {str(text.tie_word_embeddings).lower()},
        output_gate: GateActivation::{(text.output_gate_type or text.hidden_act).capitalize()},
    }},
    experts: {text.num_experts},
    top_k: {text.num_experts_per_tok},
    expert_ff: {text.moe_intermediate_size},
    shared_ff: {text.shared_expert_intermediate_size},
    hc_count: {text.hc_count},
    hc_lowrank: {text.hc_lowrank},
    indexer_heads: {text.indexer_n_heads},
    indexer_kv_heads: {text.indexer_kv_heads},
    indexer_dim: {text.indexer_head_dim},
    indexer_compress: {text.indexer_compress_ratio},
    indexer_budget: {text.indexer_budget},
    ple_layer: {text.ple_layer_ids[0] - 1},
    ngram: {text.ngram_size},
    heads_per_ngram: {text.heads_per_ngram},
    ple_dim: {text.ple_embed_dim},
    ple_conv_kernel: {text.ple_conv_kernel_size},
    ngram_vocab_base: {text.ngram_vocab_size_base},
    ngram_pad: {text.make_ngram_vocab_size_divisible_by},
    seed: {text.seed},
    eos: {text.eos_token_id},
}}""")
    print(f"// rope: {rope!r}, act: {text.hidden_act}, norm_topk_prob: {text.norm_topk_prob}, "
          f"attention bias: {text.attention_bias}, ple_layer_ids: {text.ple_layer_ids}")
    ngram = model.model.layers[text.ple_layer_ids[0] - 1].ple.ple_embedding
    print(f"multipliers: {rust_list(ngram.layer_multipliers.tolist())}")
    print(f"moduli: {rust_list(ngram.ngram_heads_vocab_sizes.tolist())}")
    print(f"// the table: {len(rows.parts)} parts of {rows.part_rows} rows, scale {rows.scale.item()!r} "
          f"(bf16 {rows.scale.view(torch.int16).item() & 0xffff:#06x})")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)
    if a.prompt_set:
        write_prompt_set(a.prompt_set, model, tokenizer, a.generate or 32)
        return
    prompts = [("prompt", t, tokenizer(t).input_ids) for t in a.prompt]
    prompts += [("ids", s, [int(x) for x in s.split(",")]) for s in a.ids]
    prompts += [("synthetic", n, [(1000 + 7919 * i) % 150000 for i in range(n)]) for n in a.synthetic]
    last = None
    for kind, t, ids in prompts:
        out = model(torch.tensor([ids]), output_hidden_states=a.hidden, use_cache=False)
        logits = out.logits[0, -1]
        top = torch.topk(logits, 10)
        print(f"\n// {kind}: {t!r} ({len(ids)} tokens, indexer budget {text.indexer_budget})")
        if kind != "synthetic":
            print(f"ids: {rust_list(ids)}")
        # `rows.last_ids` is `[1, t, 16]`: the first token's rows, and its first row's lookup.
        print(f"ngram_rows: {rust_list(rows.last_ids[0, 0].tolist())}")
        r0 = int(rows.last_ids[0, 0, 0])
        part, local = divmod(r0, rows.part_rows)
        bits = (rows.ck.rows(rows.parts[part], local, 1)[0, :8].to(torch.bfloat16) * rows.scale)
        print(f"lookup_bf16: {rust_list([b & 0xffff for b in bits.view(torch.int16).tolist()], '{:#06x}')}")
        print(f"top10: {rust_list(top.indices.tolist())}")
        print(f"logits: {rust_list(top.values.tolist(), '{:.5f}')}")
        if a.forced:
            print(f"forced: {rust_list(out.logits[0].argmax(-1).tolist())}")
        if a.hidden:
            for i, h in enumerate(out.hidden_states):
                streams = h[0, -1].reshape(-1, text.hidden_size)
                print(f"hidden[{i}]: " + ", ".join(rust_list(s[:4].tolist(), "{:.6f}") for s in streams))
        last = ids

    if a.generate and last is not None:
        out = model.generate(torch.tensor([last]), max_new_tokens=a.generate, do_sample=False)
        new = out[0, len(last):].tolist()
        print(f"\n// greedy, {a.generate} tokens: {tokenizer.decode(new)!r}")
        print(f"continuation: {rust_list(new)}")


if __name__ == "__main__":
    main()
