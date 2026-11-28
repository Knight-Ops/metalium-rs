# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers==5.24.1",
#     "torch==2.14.1",
#     "safetensors",
#     "tiktoken",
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
"""What HuggingFace `transformers` computes for the pinned Inkling 2 Mini checkpoint's language model:
the reference `crates/tt-models/tests/inkling_host.rs` holds `tt_models::inkling::Inkling` to.

Dev-only (nothing builds or ships it). Run with uv, which installs the pinned versions above:

    uv run crates/tt-models/reference/inkling_reference.py \
        --repo thinkingmachines/Inkling-2-Mini \
        --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
        --weights vendor/weights/inkling-2-mini/model-00001-of-00001.safetensors \
        --prompt "The capital of France is" --chat "What is the capital of France?" --generate 16

The model is `Inkling2LoopForCausalLM` on the checkpoint's `text_config`, in float32 on the CPU, with
two departures from `from_pretrained`, both of storage, not arithmetic:

- **The experts are dequantised when a token is routed to them.** The checkpoint's experts are NVFP4
  (layers 0-19) and MXFP8 (20-23); `from_pretrained` dequantises all of them on load, 98 GB in
  float32, more than this host holds. Here each `(layer, expert)` is dequantised on first use by
  `transformers`' own `Inkling2LoopDequantizeExperts` (and `w13` de-interleaved by its `Interleave`)
  from the memory-mapped file, the same values `from_pretrained` would make, and the experts'
  forward is `Inkling2LoopExperts.forward`'s with the weights read from that store.
- **The other tensors are renamed by `transformers`' own conversion mapping**
  (`get_checkpoint_conversion_mapping("inkling2_loop_text")`) and converted by its own ops (the
  vocabulary unpadded, the message queries merged), then assigned to a model built on the meta
  device. Every parameter but the experts' must be assigned and every checkpoint tensor but the
  vision tower's consumed.

The weights come from the local file `cargo xtask fetch-weights --model inkling-2-mini` verified
(its SHA-256 pinned in `PINS.toml`); `config.json` and the tokenizer come from the Hub at the same
revision. The chat template is applied with `reasoning_effort="none"`, so an answer starts at once.
Prints, as Rust:

- the checkpoint's text shape as an `InklingConfig` literal, to compare with the preset;
- for each prompt, its token ids and the ten largest next-token logits, and with `--hidden` the
  first four values of the last position's state after every one of the 48 layer visits;
- for the last prompt, the greedy continuation's token ids and text.

With `--prompt-set OUT.rs` it writes instead the teacher-forced reference of the performance
contract's model gate as a Rust module (`tt_models::prompt_sets::Case`s), as `llama_reference.py
--prompt-set` does for SmolLM2-1.7B.
"""

import argparse
import collections

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import (
    Inkling2LoopDequantizeExperts,
    Interleave,
    WeightConverter,
    WeightRenaming,
    rename_source_key,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopExperts,
    Inkling2LoopForCausalLM,
)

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


class _Float32Params:
    """What `Inkling2LoopDequantizeExperts` asks of a model: its target parameter's dtype."""

    def get_parameter(self, name):
        return torch.empty(0, dtype=torch.float32)


class ExpertStore:
    """Each `(layer, expert)`'s `gate_up_proj` and `down_proj` rows, dequantised on first use by
    `transformers`' own conversion ops from the memory-mapped checkpoint, the most recently used
    `capacity` kept."""

    def __init__(self, file, sources, capacity):
        self.file = file
        # sources[(layer, "gate_up_proj" | "down_proj")] = the four checkpoint names (weight,
        # scale, amax, outer scale denominator; the last two absent for MXFP8), in the converter's
        # source order.
        self.sources = sources
        self.capacity = capacity
        self.cache = collections.OrderedDict()
        self.dequantize = Inkling2LoopDequantizeExperts()

    def _one(self, layer, kind, expert):
        names = self.sources[(layer, kind)]
        stem = r"mlp\.experts\.w13_weight" if kind == "gate_up_proj" else r"mlp\.experts\.w2_weight"
        patterns = [stem, stem + "_scale", stem + "_amax", stem + "_outer_scale_denominator"]
        inputs = {}
        for pattern, name in zip(patterns, names):
            if name is None:
                continue
            if pattern.endswith("_outer_scale_denominator"):
                # One for the whole tensor (shape `[1]`), not one an expert.
                inputs[pattern] = [self.file.get_tensor(name)]
            else:
                inputs[pattern] = [self.file.get_slice(name)[expert : expert + 1]]
        # The op dequantises into its target parameter's dtype, and to BF16 without a model:
        # name a float32 parameter, as `from_pretrained` of a float32 model would.
        out = self.dequantize.convert(
            inputs, patterns, ["w"], model=_Float32Params(), full_layer_name="w"
        )["w"]
        assert out.dtype == torch.float32, out.dtype
        if kind == "gate_up_proj":
            out = Interleave(dim=1).convert({"w": [out]}, None, ["w"])["w"]
        return out[0]

    def get(self, layer, kind, expert):
        key = (layer, kind, expert)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        w = self._one(layer, kind, expert)
        self.cache[key] = w
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return w


class StoredExperts(torch.nn.Module):
    """`Inkling2LoopExperts.forward` with each expert's weights read from an `ExpertStore`."""

    def __init__(self, original, store, layer):
        super().__init__()
        assert isinstance(original, Inkling2LoopExperts)
        self.num_experts = original.num_experts
        self.act_fn = original.act_fn
        self.store = store
        self.layer = layer

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = F.linear(current_state, self.store.get(self.layer, "gate_up_proj", expert_idx))
            gate, up = gate_up.chunk(2, dim=-1)
            current = self.act_fn(gate, up)
            current = F.linear(current, self.store.get(self.layer, "down_proj", expert_idx))
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states.to(hidden_states.dtype)


def load(a, text):
    """The float32 model on `text`, every tensor but the experts' assigned, the experts stored."""
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(text)
    mapping = get_checkpoint_conversion_mapping("inkling2_loop_text")
    renamings = [t for t in mapping if isinstance(t, WeightRenaming)]
    converters = [t for t in mapping if isinstance(t, WeightConverter)]

    f = safe_open(a.weights, framework="pt")
    state, groups, skipped = {}, collections.defaultdict(dict), []
    for name in f.keys():
        if not name.startswith("model.llm."):
            skipped.append(name)
            continue
        target, pattern = rename_source_key(name, renamings, converters)
        if pattern is None:
            state[target] = f.get_tensor(name).to(torch.float32)
        else:
            groups[target][pattern] = name
    assert all(n.startswith("model.visual.") for n in skipped), skipped

    experts = {}
    for target, by_pattern in groups.items():
        converter = next(c for c in converters if set(by_pattern) <= set(c.source_patterns))
        if target.endswith(("experts.gate_up_proj", "experts.down_proj")):
            layer = int(target.split(".")[2])
            kind = target.rsplit(".", 1)[1]
            stem = r"mlp\.experts\.w13_weight" if kind == "gate_up_proj" else r"mlp\.experts\.w2_weight"
            order = [stem, stem + "_scale", stem + "_amax", stem + "_outer_scale_denominator"]
            experts[(layer, kind)] = [by_pattern.get(p) for p in order]
            continue
        inputs = {p: [f.get_tensor(n)] for p, n in by_pattern.items()}
        out = inputs
        for op in converter.operations:
            out = op.convert(
                out,
                converter.source_patterns,
                [target],
                config=model.config,
                model=model,
                full_layer_name=target,
            )
            out = {k: (v if isinstance(v, list) else [v]) for k, v in out.items()}
        for k, v in out.items():
            state[k] = v[0].to(torch.float32)

    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected, unexpected
    expert_params = {
        f"model.layers.{i}.mlp.experts.{k}" for i in range(text.num_hidden_layers) for k in ("gate_up_proj", "down_proj")
    }
    assert set(missing) == expert_params, sorted(set(missing) ^ expert_params)
    assert len(experts) == len(expert_params), len(experts)

    store = ExpertStore(f, experts, a.cache)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = StoredExperts(layer.mlp.experts, store, i)
    for n, p in model.named_parameters():
        assert p.device.type == "cpu", n
    for n, b in model.named_buffers():
        assert b.device.type == "cpu", n
    model.eval()
    return model


def chat_ids(tokenizer, text):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=True,
        reasoning_effort="none",
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def write_prompt_set(path, model, tokenizer, a):
    """The teacher-forced reference over `PROMPT_SET` as a Rust module (see the module doc)."""
    import transformers

    cases = []
    for text in PROMPT_SET:
        ids = chat_ids(tokenizer, text)
        out = model.generate(torch.tensor([ids]), max_new_tokens=a.generate, do_sample=False)
        continuation = out[0, len(ids):].tolist()
        logits = model(torch.tensor([ids + continuation])).logits[0]
        # Position p predicts token p + 1: the prompt's last position predicts the first token.
        rows = logits[len(ids) - 1 : len(ids) - 1 + len(continuation)]
        top = torch.topk(rows, 5, dim=-1)
        cases.append((text, ids, continuation, top.indices.tolist(), top.values.tolist()))
        print(f"// {text!r}: {len(ids)} prompt tokens, {len(continuation)} continuation: "
              f"{tokenizer.decode(continuation)!r}", flush=True)

    lines = [
        "//! The performance contract's model gate's reference for Inkling 2 Mini (ADR 0006): what",
        "//! HuggingFace `transformers` computes, teacher-forced over a fixed prompt set.",
        "//! **Generated; do not edit.** Written by `crates/tt-models/reference/inkling_reference.py",
        "//! --prompt-set` (see its doc for the command):",
        f"//! transformers {transformers.__version__}, torch {torch.__version__}, CPU float32,",
        f"//! {a.repo} at {a.revision}, the pinned checkpoint, chat-templated with",
        f"//! `reasoning_effort=\"none\"`, greedy continuations of at most {a.generate} tokens.",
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--weights", required=True, help="the pinned checkpoint")
    p.add_argument("--prompt", action="append", default=[], help="raw text")
    p.add_argument("--chat", action="append", default=[], help="a user message, chat-templated")
    p.add_argument("--generate", type=int, default=0, help="greedy tokens after the last prompt")
    p.add_argument("--hidden", action="store_true", help="print each visit's last hidden state")
    p.add_argument("--prompt-set", help="write the model gate's reference to this Rust file")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cache", type=int, default=400, help="experts kept dequantised")
    a = p.parse_args()

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.float32)
    config = AutoConfig.from_pretrained(a.repo, revision=a.revision)
    text = config.text_config
    text._attn_implementation = "eager"
    text._experts_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(a.repo, revision=a.revision)
    model = load(a, text)

    print(f"// transformers {__import__('transformers').__version__}, torch {torch.__version__}, "
          f"CPU float32; {a.repo} at {a.revision}")
    full = [i for i, kind in enumerate(text.layer_types) if kind != "hybrid_sliding"]
    print(f"""InklingConfig {{
    hidden: {text.hidden_size},
    layers: {text.num_hidden_layers},
    heads: {text.num_attention_heads},
    kv_heads: {text.num_key_value_heads},
    head_dim: {text.head_dim},
    swa_heads: {text.swa_num_attention_heads},
    swa_kv_heads: {text.swa_num_key_value_heads},
    swa_head_dim: {text.swa_head_dim},
    window: {text.sliding_window_size},
    full_layers: &{rust_list(full)},
    d_rel: {text.d_rel},
    rel_extent: {text.rel_extent},
    log_floor: {text.log_scaling_n_floor},
    log_alpha: {text.log_scaling_alpha!r},
    qk_clip: {text.qk_l2_clip_threshold!r},
    rel_clip: {text.rel_l2_clip_threshold!r},
    conv_kernel: {text.conv_kernel_size},
    block: {text.n_layers_per_attn_res_block},
    loop_start: {text.loop_layer_index_start},
    loop_end: {text.loop_layer_index_end},
    passes: {text.loop_num_passes},
    gate_rank: {text.loop_gate_rank},
    experts: {text.n_routed_experts},
    top_k: {text.num_experts_per_tok},
    expert_ff: {text.moe_intermediate_size},
    route_scale: {text.route_scale!r},
    gate_softcap: {text.mlp_gate_softcap!r},
    up_softcap: {text.mlp_up_softcap!r},
    logit_softcap: {text.final_logit_softcapping!r},
    vocab: {text.vocab_size},
    unpadded_vocab: {text.unpadded_vocab_size},
    eps: {text.rms_norm_eps!r},
}}""")
    print(f"// scoring: {text.scoring_func}, act: {text.hidden_act}", flush=True)

    if a.prompt_set:
        assert a.generate > 0, "--prompt-set needs --generate"
        write_prompt_set(a.prompt_set, model, tokenizer, a)
        return

    prompts = [("prompt", t, tokenizer(t).input_ids) for t in a.prompt]
    prompts += [("chat", t, chat_ids(tokenizer, t)) for t in a.chat]
    last = None
    for kind, t, ids in prompts:
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        out = model(torch.tensor([ids]), output_hidden_states=a.hidden)
        logits = out.logits[0, -1]
        top = torch.topk(logits, 10)
        print(f"\n// {kind}: {t!r} ({len(ids)} tokens)")
        print(f"ids: {rust_list(ids)}")
        print(f"top10: {rust_list(top.indices.tolist())}")
        print(f"logits: {rust_list(top.values.tolist(), '{:.5f}')}", flush=True)
        if a.hidden:
            for i, h in enumerate(out.hidden_states):
                print(f"hidden[{i}]: {rust_list(h[0, -1, :4].tolist(), '{:.6f}')}")
        last = ids

    if a.generate and last is not None:
        out = model.generate(torch.tensor([last]), max_new_tokens=a.generate, do_sample=False)
        new = out[0, len(last):].tolist()
        print(f"\n// greedy, {a.generate} tokens: {tokenizer.decode(new)!r}")
        print(f"continuation: {rust_list(new)}")


if __name__ == "__main__":
    main()
