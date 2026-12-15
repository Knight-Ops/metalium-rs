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
"""DSpark, Inkling 2 Mini's speculative-decoding draft (`mtp.safetensors`), transcribed in plain torch
from SGLang: the reference `crates/tt-models/tests/inkling_dspark_host.rs` holds
`tt_models::inkling_dspark` to.

Dev-only (nothing builds or ships it). `transformers` has no DSpark model, so the draft is written
here from SGLang at commit f78939950d2be702b4bd312e61a76643cd28b25a, each step against its source:

- `python/sglang/srt/models/inkling2_mtp.py`: `forward_embed` (the anchor's embedding, then
  `mask_embed`), `_mix_norm` / `write_target_hidden_kv` (context keys and values from
  `softmax(fuse_weight)`-mixed target features), `compute_f_rnn`, `Inkling2MTPHead._rnn_step`;
- `python/sglang/kernels/ops/speculative/inkling2_mtp.py`: `mix_rmsnorm`, `rnn_inputs`
  (`cat[state, markov_w1[prev], hidden, f_rnn]`), `rnn_gates` (`g = sigmoid`, `state' = g state +
  (1 - g) tanh(c)`, `latent = tanh(o)`; SGLang rounds each to BF16, here float32);
- `python/sglang/srt/models/dflash.py`: the Qwen3-style pre-norm layers (`is_causal=False`:
  `ENCODER_ONLY` attention); `layers/attention/flashattention_backend.py`: the block-anchored
  window of the local layers (keys from `len - window - 1`);
- `python/sglang/srt/speculative/dspark_components/dspark_draft.py`: `draft_markov_block` (rows
  1..8 of the block, seven sequential steps from the anchor) and
  `kernels/ops/speculative/dspark/markov_sample.py` `MarkovSampleStep.torch` (`softcap(base +
  bias)`, masked past the unpadded vocabulary, argmax at temperature 0);
- `python/sglang/srt/models/inkling2.py`: the target's features, `state.partial` entering visits
  5, 23 and 41 (a forward pre-hook on every decoder layer here) and the final normed state.

The target is `inkling_reference.py`'s (`transformers` 5.24.1, float32 on the CPU). Each round
recomputes the target over the whole sequence (no cache): slow and plainly right.

    uv run crates/tt-models/reference/inkling_dspark_reference.py \\
        --repo thinkingmachines/Inkling-2-Mini \\
        --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \\
        --weights vendor/weights/inkling-2-mini/model-00001-of-00001.safetensors \\
        --draft vendor/weights/inkling-2-mini/mtp.safetensors \\
        --chat "What is the capital of France?" --generate 16

Prints, as Rust: the first round's seven draft tokens and each step's ten largest logits, then a
greedy speculative run's tokens and the drafts accepted each round.
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_reference import chat_ids, load, rust_list  # noqa: E402


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, positions, theta):
    """`x` `[heads, t, d]` rotated (neox / rotate-half) at `positions`."""
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = positions.double()[:, None] * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1).float()
    sin = torch.cat([ang.sin(), ang.sin()], -1).float()
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class DSpark:
    def __init__(self, path, mtp, text, embed, lm_head):
        w = {k: v.to(torch.float32) for k, v in load_file(path).items()}
        self.w, self.c = w, mtp
        self.eps = mtp["rms_norm_eps"]
        self.embed, self.lm_head = embed, lm_head
        self.cap = text.final_logit_softcapping
        self.alpha = torch.softmax(w["fuse_weight"], -1)
        self.ctx = [([], []) for _ in range(mtp["num_hidden_layers"])]
        self.len = 0
        self.f_rnn = None

    def mix(self, feats, row, norm):
        """`feats` `[n, taps, hidden]`: row `row`'s mix, normed by `norm`."""
        return rms((feats * self.alpha[row][None, :, None]).sum(1), self.w[norm], self.eps)

    def inject(self, feats):
        c, w = self.c, self.w
        n = feats.shape[0]
        pos = torch.arange(self.len, self.len + n)
        hd, kvh = c["head_dim"], c["num_key_value_heads"]
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            ctx = self.mix(feats, i, p + "dflare_norm.weight")
            k = (ctx @ w[p + "self_attn.k_proj_ctx.weight"].T).view(n, kvh, hd)
            k = rms(k, w[p + "self_attn.k_norm_ctx.weight"], self.eps).transpose(0, 1)
            v = (ctx @ w[p + "self_attn.v_proj_ctx.weight"].T).view(n, kvh, hd).transpose(0, 1)
            self.ctx[i][0].append(rope(k, pos, c["rope_theta"]))
            self.ctx[i][1].append(v)
        self.f_rnn = self.mix(feats[-1:], -1, "markov_head.dflare_norm.weight")
        self.len += n

    def block(self, anchor):
        c, w = self.c, self.w
        b, h = c["block_size"], c["hidden_size"]
        hd, nh, kvh = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        x = w["mask_embed"].expand(b, h).clone()
        x[0] = self.embed(torch.tensor([anchor]))[0]
        L = self.len
        pos = torch.arange(L, L + b)
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            a = p + "self_attn."
            xn = rms(x, w[p + "input_layernorm.weight"], self.eps)
            q = rms((xn @ w[a + "q_proj.weight"].T).view(b, nh, hd), w[a + "q_norm.weight"], self.eps)
            k = rms((xn @ w[a + "k_proj.weight"].T).view(b, kvh, hd), w[a + "k_norm.weight"], self.eps)
            v = (xn @ w[a + "v_proj.weight"].T).view(b, kvh, hd)
            q = rope(q.transpose(0, 1), pos, c["rope_theta"])
            k = rope(k.transpose(0, 1), pos, c["rope_theta"])
            v = v.transpose(0, 1)
            start = max(0, L - c["sliding_window_size"] - 1) if i in c["local_layer_ids"] else 0
            ck = torch.cat(self.ctx[i][0], 1)[:, start:L]
            cv = torch.cat(self.ctx[i][1], 1)[:, start:L]
            keys = torch.cat([ck, k], 1).repeat_interleave(nh // kvh, 0)
            vals = torch.cat([cv, v], 1).repeat_interleave(nh // kvh, 0)
            att = torch.softmax(q @ keys.transpose(1, 2) * hd**-0.5, -1) @ vals
            x = x + att.transpose(0, 1).reshape(b, nh * hd) @ w[a + "o_proj.weight"].T
            xn = rms(x, w[p + "post_attention_layernorm.weight"], self.eps)
            y = F.silu(xn @ w[p + "mlp.gate_proj.weight"].T) * (xn @ w[p + "mlp.up_proj.weight"].T)
            x = x + y @ w[p + "mlp.down_proj.weight"].T
        return rms(x, w["norm.weight"], self.eps)

    def walk(self, anchor, k):
        """The step logits (soft-capped) and tokens of a round, `k` each."""
        w, r = self.w, self.c["markov_rank"]
        hid = self.block(anchor)[1:]
        state = torch.zeros(1, r)
        prev, out_logits, out_tokens = anchor, [], []
        for s in range(k):
            hs = hid[s : s + 1]
            e = w["markov_head.markov_w1.weight"][prev][None]
            proj = torch.cat([state, e, hs, self.f_rnn], -1) @ w["markov_head.rnn_proj.weight"].T
            proj = proj + w["markov_head.rnn_proj.bias"]
            g, cand, o = proj[:, :r], proj[:, r : 2 * r], proj[:, 2 * r :]
            g = torch.sigmoid(g)
            state = g * state + (1 - g) * torch.tanh(cand)
            latent = torch.tanh(o)
            z = hs + latent @ w["markov_head.hidden_out.weight"].T + w["markov_head.hidden_out.bias"]
            logits = z @ self.lm_head.T  # the target's head, the unpadded vocabulary
            logits = torch.tanh(logits / self.cap) * self.cap
            prev = int(logits[0].argmax())
            out_logits.append(logits[0])
            out_tokens.append(prev)
        return out_logits, out_tokens


def target_pass(model, ids, taps):
    """The target over `ids`: its soft-capped logits `[t, vocab]` and features `[t, taps, hidden]`."""
    inputs = []
    hooks = [
        layer.register_forward_pre_hook(lambda _m, args: inputs.append(args[0][0]))
        for layer in model.model.layers
    ]
    try:
        hidden = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0]
    finally:
        for hk in hooks:
            hk.remove()
    visits = len(inputs)
    assert taps[-1] == visits, (taps, visits)
    feats = torch.stack([inputs[i] for i in taps[:-1]] + [hidden], 1)
    cap = model.config.final_logit_softcapping
    logits = torch.tanh(model.lm_head(hidden) / cap) * cap
    return logits, feats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--weights", required=True, help="the pinned target checkpoint")
    p.add_argument("--draft", required=True, help="the pinned mtp.safetensors")
    p.add_argument("--chat", required=True, help="a user message, chat-templated")
    p.add_argument("--generate", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--cache", type=int, default=400, help="experts kept dequantised")
    a = p.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    config = AutoConfig.from_pretrained(a.repo, revision=a.revision)
    text = config.text_config
    text._attn_implementation = "eager"
    text._experts_implementation = "eager"
    mtp = dict(config.mtp_config)
    tokenizer = AutoTokenizer.from_pretrained(a.repo, revision=a.revision)
    model = load(a, text)
    taps = mtp["target_layer_ids"]
    draft = DSpark(a.draft, mtp, text, model.model.embed_tokens, model.lm_head.weight)
    gamma = mtp["block_size"] - 1

    ids = chat_ids(tokenizer, a.chat)
    print(f"// transformers target, SGLang f78939950d DSpark transcription, torch {torch.__version__}, "
          f"CPU float32; {a.repo} at {a.revision}")
    print(f"// chat: {a.chat!r} ({len(ids)} tokens)")
    print(f"ids: {rust_list(ids)}")

    logits, feats = target_pass(model, ids, taps)
    draft.inject(feats)
    anchor = int(logits[-1].argmax())
    steps, drafted = draft.walk(anchor, gamma)
    print(f"// the first round, anchor {anchor}")
    print(f"drafts: {rust_list(drafted)}")
    for s, row in enumerate(steps):
        top = torch.topk(row, 10)
        print(f"step{s}_top10: {rust_list(top.indices.tolist())}")
        print(f"step{s}_logits: {rust_list(top.values.tolist(), '{:.5f}')}")

    # A greedy speculative run, the target recomputed over the whole sequence each round.
    seq, out, accepted = list(ids), [anchor], []
    while len(out) < a.generate:
        window = [anchor] + drafted
        logits, feats = target_pass(model, seq + window, taps)
        rows = logits[len(seq) :].argmax(-1).tolist()
        n = 0
        while n < gamma and drafted[n] == rows[n]:
            n += 1
        draft.inject(feats[len(seq) : len(seq) + n + 1])
        seq += window[: n + 1]
        out += drafted[:n]
        anchor = rows[n]
        out.append(anchor)
        accepted.append(n)
        print(f"// round {len(accepted)}: {n} accepted", flush=True)
        if len(out) < a.generate:
            _, drafted = draft.walk(anchor, gamma)
    out = out[: a.generate]
    print(f"\n// speculative greedy, {a.generate} tokens: {tokenizer.decode(out)!r}")
    print(f"tokens: {rust_list(out)}")
    print(f"accepted: {rust_list(accepted)}")


if __name__ == "__main__":
    main()
