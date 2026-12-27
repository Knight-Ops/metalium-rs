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

With `--prompt-set OUT.rs` it writes instead the teacher-forced reference of the performance
contract's model gate as a Rust module (`tt_models::prompt_sets::Case`s), as `inkling_reference.py
--prompt-set` does for Inkling 2 Mini: the same four messages, `--generate` greedy tokens at most
each, every pass streaming the layers once for all four.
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
    """`text` as a user's message, the assistant's turn opened: the ids, and the rendered text."""
    messages = [{"role": "user", "content": text}]
    kw = dict(add_generation_prompt=True, reasoning_effort="low", current_date=CURRENT_DATE)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, **kw)
    return (list(ids["input_ids"] if hasattr(ids, "keys") else ids),
            tokenizer.apply_chat_template(messages, tokenize=False, **kw))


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
        return self.hidden_each([ids], depth, trace)[0]

    def hidden_each(self, sequences, depth, trace=None):
        """`hidden` of each of `sequences`, each run alone, a layer read once for them all;
        `trace` is the last one's."""
        runs = [self.begin(ids) for ids in sequences]
        for i in range(depth):
            layer = self.layer(i)
            for run in runs:
                self.apply(layer, i, run)
            del layer
            gc.collect()
            if trace is not None:
                trace.append(runs[-1]["hidden_states"][0, -1, :4].tolist())
        return [self.norm(run["hidden_states"]) for run in runs]

    def begin(self, ids):
        text = self.text
        inputs_embeds = self.embed(torch.tensor([ids]))
        position_ids = torch.arange(inputs_embeds.shape[1]).unsqueeze(0)
        mask_kwargs = {"config": text, "inputs_embeds": inputs_embeds, "attention_mask": None,
                       "cache": None, "position_ids": position_ids}
        masks = {"full_attention": create_causal_mask(**mask_kwargs),
                 "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs)}
        return {"hidden_states": inputs_embeds, "masks": masks, "position_ids": position_ids,
                "position_embeddings": self.rotary(inputs_embeds, position_ids)}

    def apply(self, layer, i, run):
        text = self.text
        run["hidden_states"] = layer(
            run["hidden_states"],
            attention_mask=run["masks"][text.layer_types[i]],
            position_embeddings=run["position_embeddings"] if text.layer_rope_theta[i] else None,
            position_ids=run["position_ids"],
        )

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


def write_prompt_set(path, streamed, tokenizer, stops, a):
    """The teacher-forced reference over `PROMPT_SET` as a Rust module (see the module doc)."""
    import transformers

    prompts = [chat_ids(tokenizer, t)[0] for t in PROMPT_SET]
    news = [[] for _ in prompts]
    # Greedy, no cache: each pass recomputes every sequence still going, so the rows a token was
    # chosen from are a teacher-forced pass's over the tokens before it.
    going = list(range(len(prompts)))
    while going:
        states = streamed.hidden_each([prompts[c] + news[c] for c in going], a.depth)
        for c, state in zip(list(going), states):
            token = int(torch.argmax(streamed.logits(state[:, -1:])[0, -1]))
            news[c].append(token)
            if token in stops or len(news[c]) == a.generate:
                going.remove(c)
        print(f"// {[len(n) for n in news]} tokens", flush=True)

    # Position p predicts token p + 1: the prompt's last position predicts the first token.
    states = streamed.hidden_each([ids + new[:-1] for ids, new in zip(prompts, news)], a.depth)
    lines = [
        "//! The performance contract's model gate's reference for Muse Glimmer 1.5 (ADR 0006): what",
        "//! HuggingFace `transformers` computes, teacher-forced over a fixed prompt set.",
        "//! **Generated; do not edit.** Written by `crates/tt-models/reference/glimmer_reference.py",
        "//! --prompt-set` (see its doc for the command):",
        f"//! transformers {transformers.__version__}, torch {torch.__version__}, CPU float32,",
        f"//! {a.repo} at {a.revision}, the first {a.depth} layers, chat-templated with",
        f"//! `reasoning_effort=\"low\"`, greedy continuations of at most {a.generate} tokens.",
        "",
        "use super::Case;",
        "",
        f"pub const CASES: [Case; {len(prompts)}] = [",
    ]
    for text, ids, new, state in zip(PROMPT_SET, prompts, news, states):
        rows = streamed.logits(state[:, len(ids) - 1:])[0]
        top = torch.topk(rows, 5, dim=-1)
        assert rows.shape[0] == len(new) and top.indices[:, 0].tolist() == new, text
        print(f"// {text!r}: {len(ids)} prompt tokens, {len(new)} continuation: "
              f"{tokenizer.decode(new)!r}", flush=True)
        lines.append("    Case {")
        lines.append(f"        chat: {rust_str(text)},")
        lines.append(f"        prompt: &{rust_list(ids)},")
        lines.append(f"        continuation: &{rust_list(new)},")
        lines.append("        top5: &[")
        lines += [f"            {rust_list(row)}," for row in top.indices.tolist()]
        lines.append("        ],")
        lines.append("        logits: &[")
        lines += ["            [" + ", ".join(rust_f32(v) for v in row) + "],"
                  for row in top.values.tolist()]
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
    p.add_argument("--weights", required=True, help="the directory of the pinned shards")
    p.add_argument("--depth", type=int, required=True, help="the first N layers (52: all)")
    p.add_argument("--prompt", action="append", default=[], help="raw text")
    p.add_argument("--repeat", nargs=2, action="append", default=[], metavar=("TEXT", "N"))
    p.add_argument("--chat", action="append", default=[], help="a user message, chat-templated")
    p.add_argument("--generate", type=int, default=0, help="greedy tokens after the last prompt")
    p.add_argument("--hidden", action="store_true", help="trace each layer's last position")
    p.add_argument("--prompt-set", help="write the model gate's reference to this Rust file")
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
        ids, rendered = chat_ids(tokenizer, t)
        print(f"\n// chat template, rendered: {rendered!r}")
        prompts.append(("chat", t, ids))

    streamed = Streamed(shards, text)
    if a.prompt_set:
        assert a.generate > 0, "--prompt-set needs --generate"
        # The end-of-turn token beside `config.json`'s end of text, as `generate` stops at both.
        with open(os.path.join(a.weights, "generation_config.json")) as f:
            stops = set(json.load(f)["eos_token_id"])
        write_prompt_set(a.prompt_set, streamed, tokenizer, stops, a)
        return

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
