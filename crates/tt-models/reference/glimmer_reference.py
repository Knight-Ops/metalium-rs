# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers==5.24.1",
#     "torch==2.14.1",
#     "safetensors",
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
"""What HuggingFace `transformers` computes for the pinned Muse Glimmer 1.5 checkpoint's language
model: the reference `crates/tt-models/tests/glimmer_host.rs` holds `tt_models::glimmer::Glimmer` to.

Dev-only (nothing builds or ships it). Run with uv, which installs the pinned versions above:

    uv run crates/tt-models/reference/glimmer_reference.py \
        --repo meta-models/Muse-Glimmer-1.5-30B \
        --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
        --weights vendor/weights/muse-glimmer-1.5 \
        --depth 4 --prompt "The capital of France is" \
        --repeat "The quick brown fox jumps over the lazy dog. " 200 \
        --chat "What is the capital of France?"
    uv run crates/tt-models/reference/glimmer_reference.py ... \
        --depth 52 --prompt "The capital of France is" \
        --chat "What is the capital of France?" --generate 10

The whole model in float32 would be 119 GB, more than this host may hold, so it is never built.
The language model runs **one decoder layer at a time**: each `MuseGlimmerTextDecoderLayer` is
built on the meta device, its tensors read from the memory-mapped shards and widened to float32,
run over every position, and dropped. Everything that computes is `transformers`' own module
(the normed embedding, the rotary embedding, the masks, the decoder layer, the final norm); the
loop over the layers is `MuseGlimmerTextModel.forward`'s, and the head's `output_multiplier` and
soft cap are `MuseGlimmerForConditionalGeneration.forward`'s, copied. At `--depth` 8 or less the
script first runs `MuseGlimmerTextModel.forward` itself on a model of that many layers and asserts
the streamed loop's output equals it bit for bit, so the copy is checked, not trusted.

`--depth N` keeps the first N layers (a truncated model: its final norm and head applied after
layer N - 1). Its rows are the cheap check of every layer kind: layers 0-2 slide, layer 3 is global
and has no rotary embedding. `--depth 52` is the whole model.

The weights come from the local files `cargo xtask fetch-weights --model muse-glimmer-1.5` verified
(their SHA-256 pinned in `PINS.toml`); `config.json`, the shard index and the tokenizer come from
the Hub at the same revision. The chat template is applied with `reasoning_effort="low"` and a
fixed `current_date` (it otherwise stamps today's). Prints, as Rust:

- the checkpoint's text shape as a `GlimmerConfig` literal, to compare with the preset;
- for each prompt, its token ids (when short) and the ten largest next-token logits, and with
  `--hidden` the first four values of the last position's state after every layer;
- with `--generate N`, the last prompt's greedy continuation (recomputed in full at every step, no
  cache: the layers are streamed again for each token).
"""

import argparse
import gc
import json
import os

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.initialization import no_init_weights
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextModel,
    MuseGlimmerTextNormedEmbedding,
    MuseGlimmerTextRotaryEmbedding,
)

PREFIX = "model.language_model."
CURRENT_DATE = "2026-12-19"


def rust_list(values, fmt="{}"):
    return "[" + ", ".join(fmt.format(v) for v in values) + "]"


class Shards:
    """The checkpoint's tensors by name, from the memory-mapped shards the index lists."""

    def __init__(self, directory, index):
        index = json.load(open(index))
        self.where = index["weight_map"]
        self.directory = directory
        self.files = {}
        self.read = set()

    def get(self, name):
        """The tensor widened to float32 (exact); its shard is opened on first use."""
        self.read.add(name)
        file = self.where[name]
        if file not in self.files:
            self.files[file] = safe_open(os.path.join(self.directory, file), framework="pt")
        return self.files[file].get_tensor(name).float()

    def assign(self, module, prefix):
        """Every parameter of `module` from `prefix + its name`, widened to float32."""
        module.to_empty(device="cpu")
        names = dict(module.named_parameters())
        for name, param in names.items():
            with torch.no_grad():
                param.copy_(self.get(prefix + name))
        for name, buf in module.named_buffers():
            raise AssertionError(f"unexpected buffer {name}")
        return module


def build(cls, *args, **kwargs):
    with torch.device("meta"):
        return cls(*args, **kwargs)


class Streamed:
    """The language model with its layers read one at a time."""

    def __init__(self, shards, text):
        self.shards, self.text = shards, text
        self.embed = shards.assign(
            build(MuseGlimmerTextNormedEmbedding, text.vocab_size, text.hidden_size,
                  text.pad_token_id, text.rms_norm_eps), PREFIX + "embed_tokens.")
        self.norm = shards.assign(
            build(MuseGlimmerRMSNorm, text.hidden_size, eps=text.rms_norm_eps), PREFIX + "norm.")
        self.head = shards.get("lm_head.weight")
        self.rotary = MuseGlimmerTextRotaryEmbedding(text)

    def layer(self, i):
        return self.shards.assign(build(MuseGlimmerTextDecoderLayer, self.text, i),
                                  f"{PREFIX}layers.{i}.")

    def hidden(self, ids, depth, trace=None):
        """`MuseGlimmerTextModel.forward`'s loop (no cache), over the first `depth` layers."""
        text = self.text
        inputs_embeds = self.embed(torch.tensor([ids]))
        position_ids = torch.arange(inputs_embeds.shape[1]).unsqueeze(0)
        mask_kwargs = {"config": text, "inputs_embeds": inputs_embeds, "attention_mask": None,
                       "cache": None, "position_ids": position_ids}
        masks = {"full_attention": create_causal_mask(**mask_kwargs),
                 "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs)}
        hidden_states = inputs_embeds
        position_embeddings = self.rotary(hidden_states, position_ids)
        for i in range(depth):
            layer = self.layer(i)
            hidden_states = layer(
                hidden_states,
                attention_mask=masks[text.layer_types[i]],
                position_embeddings=position_embeddings if text.layer_rope_theta[i] else None,
                position_ids=position_ids,
            )
            del layer
            gc.collect()
            if trace is not None:
                trace.append(hidden_states[0, -1, :4].tolist())
        return self.norm(hidden_states)

    def logits(self, hidden_states):
        """The head, then `MuseGlimmerForConditionalGeneration.forward`'s scale and soft cap."""
        text = self.text
        logits = torch.nn.functional.linear(hidden_states, self.head)
        logits = logits * text.output_multiplier
        logits = logits / text.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * text.final_logit_softcapping
        return logits


def check_loop(streamed, shards, text, depth, ids):
    """`MuseGlimmerTextModel.forward` on a `depth`-layer model equals the streamed loop exactly."""
    import copy
    small = copy.deepcopy(text)
    small.num_hidden_layers = depth
    small.layer_types = text.layer_types[:depth]
    small.layer_rope_theta = text.layer_rope_theta[:depth]
    with no_init_weights():
        model = build(MuseGlimmerTextModel, small)
    model.rotary_emb = MuseGlimmerTextRotaryEmbedding(small)
    for name, param in model.named_parameters():
        param_module = model
        *path, leaf = name.split(".")
        for p in path:
            param_module = getattr(param_module, p)
        # The table is the streamed model's own (5.4 GB once, not twice).
        value = (streamed.embed.weight if name == "embed_tokens.weight"
                 else shards.get(PREFIX + name))
        setattr(param_module, leaf, torch.nn.Parameter(value, requires_grad=False))
    model.eval()
    want = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state
    # Dropped before the streamed pass, so the two are never held at once.
    del model, param_module
    gc.collect()
    got = streamed.hidden(ids, depth)
    assert torch.equal(want, got), (want - got).abs().max()
    print(f"// the streamed loop equals MuseGlimmerTextModel.forward at depth {depth}, bit for bit")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--weights", required=True, help="the directory of the pinned shards")
    p.add_argument("--depth", type=int, required=True, help="the first N layers (52: all)")
    p.add_argument("--prompt", action="append", default=[], help="raw text")
    p.add_argument("--repeat", nargs=2, action="append", default=[], metavar=("TEXT", "N"))
    p.add_argument("--chat", action="append", default=[], help="a user message, chat-templated")
    p.add_argument("--generate", type=int, default=0, help="greedy tokens after the last prompt")
    p.add_argument("--hidden", action="store_true", help="trace each layer's last position")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    config = AutoConfig.from_pretrained(a.repo, revision=a.revision)
    text = config.text_config
    text._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(a.repo, revision=a.revision)
    # Which shard holds which tensor: the revision's index, from the Hub as `config.json` is.
    shards = Shards(a.weights, hf_hub_download(a.repo, "model.safetensors.index.json",
                                               revision=a.revision))
    assert 1 <= a.depth <= text.num_hidden_layers

    import transformers
    print(f"// transformers {transformers.__version__}, torch {torch.__version__}, CPU float32, "
          f"eager attention; {a.repo} at {a.revision}; the first {a.depth} of "
          f"{text.num_hidden_layers} layers, streamed")
    full = [i for i, kind in enumerate(text.layer_types) if kind == "full_attention"]
    every = full[0] + 1
    assert full == list(range(every - 1, text.num_hidden_layers, every)), text.layer_types
    thetas = set(text.layer_rope_theta)
    sliding_theta = {text.layer_rope_theta[i] for i in range(text.num_hidden_layers) if i not in full}
    global_theta = {text.layer_rope_theta[i] for i in full}
    assert len(sliding_theta) == 1 and len(global_theta) == 1, thetas
    assert text.rope_parameters["rope_type"] == "default", text.rope_parameters
    # The rotary embedding is built from the global theta; a layer's own value only says whether
    # it rotates (`MuseGlimmerTextModel.forward`), so a non-zero one must equal it.
    assert sliding_theta == {text.rope_parameters["rope_theta"]}, (sliding_theta, text.rope_parameters)
    (global_theta,) = global_theta
    global_rope = "None" if global_theta == 0 else f"Some({float(global_theta)!r})"
    print(f"""GlimmerConfig {{
    hidden: {text.hidden_size},
    heads: {text.num_attention_heads},
    kv_heads: {text.num_key_value_heads},
    head_dim: {text.head_dim},
    global_every: {every},
    sliding_window: {text.sliding_window},
    rope_theta: {float(text.rope_parameters["rope_theta"])!r},
    global_rope_theta: {global_rope},
    ff: {text.intermediate_size},
    vocab: {text.vocab_size},
    layers: {text.num_hidden_layers},
    eps: {text.rms_norm_eps!r},
    post_norm_eps: {text.post_norm_eps!r},
    qk_scale: {text.qk_scale_factor!r},
    output_multiplier: {text.output_multiplier!r},
    logit_cap: {float(text.final_logit_softcapping)!r},
}}""")
    print(f"// act: {text.hidden_activation}; tied: {text.tie_word_embeddings}; "
          f"bias: {text.attention_bias}; max positions: {text.max_position_embeddings}; "
          f"bos {text.bos_token_id}, eos {text.eos_token_id}, pad {text.pad_token_id}")

    prompts = [("prompt", t, list(tokenizer(t).input_ids)) for t in a.prompt]
    for t, n in a.repeat:
        once = tokenizer(t, add_special_tokens=False).input_ids
        bos = tokenizer("").input_ids
        print(f"\n// repeated: {t!r}: begin {rust_list(bos)}, then {rust_list(once)} x {n}")
        prompts.append(("repeated", f"{t!r} x {n}", list(bos) + list(once) * int(n)))
    for t in a.chat:
        messages = [{"role": "user", "content": t}]
        kw = dict(add_generation_prompt=True, reasoning_effort="low", current_date=CURRENT_DATE)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **kw)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, **kw)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        print(f"\n// chat template, rendered: {rendered!r}")
        prompts.append(("chat", t, ids))

    streamed = Streamed(shards, text)
    if a.depth <= 8 and prompts:
        check_loop(streamed, shards, text, a.depth, prompts[0][2])

    for kind, t, ids in prompts:
        trace = [] if a.hidden else None
        logits = streamed.logits(streamed.hidden(ids, a.depth, trace))[0, -1]
        top = torch.topk(logits, 10)
        print(f"\n// {kind}: {t!r} ({len(ids)} tokens), depth {a.depth}")
        if kind != "repeated":
            print(f"ids: {rust_list(ids)}")
        print(f"top10: {rust_list(top.indices.tolist())}")
        print(f"logits: {rust_list(top.values.tolist(), '{:.5f}')}")
        if trace is not None:
            for i, row in enumerate(trace):
                print(f"// after layer {i}: {rust_list(row, '{:.5f}')}")
        last = ids

    if a.generate and prompts:
        ids = list(last)
        new = []
        for _ in range(a.generate):
            logits = streamed.logits(streamed.hidden(ids, a.depth))[0, -1]
            token = int(torch.argmax(logits))
            new.append(token)
            ids.append(token)
            print(f"// step {len(new)}: {token} {tokenizer.decode([token])!r} "
                  f"(margin {float(logits[token] - torch.topk(logits, 2).values[1]):.5f})", flush=True)
        print(f"\n// greedy, {a.generate} tokens: {tokenizer.decode(new)!r}")
        print(f"continuation: {rust_list(new)}")

    unread = [n for n in shards.where if n not in shards.read]
    other = [n for n in unread if not (n.startswith(PREFIX + "layers.") or "vision" in n)]
    print(f"\n// tensors never read: {len(unread)} (the vision tower and the layers past the depth); "
          f"others: {other}")


if __name__ == "__main__":
    main()
