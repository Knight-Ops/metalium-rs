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
"""The reference of Qwen4-35B-A3B's multi-token-prediction layer (`tt_models::qwen4::mtp`), F32, CPU.

`transformers` ignores `mtp.*`. The layer itself is its decoder layer (`Qwen4MoeTextDecoderLayer`, an
attention layer without n-gram rows) and its mixer (`Qwen4MoeTextGatedResidual`); what comes before
them (two norms, two projections, their sum) is vLLM's `models/qwen4_exp/nvidia/mtp.py`.

The streams it is given are not a model's: they are made of the checkpoint's own token table, so that
the Rust gate makes the same ones: stream `s` of row `t` is `(s + 1)` times the row of token
`IDS[(t + 5 s) % n]`. Row `t` is given the token `IDS[t + 1]`. Printed: each row's five largest logits,
then those of the second step, which takes the last row's own streams and guess.

    uv run crates/tt-models/reference/qwen4_mtp_reference.py --weights vendor/weights/qwen4-35b-a3b
"""
import argparse, importlib.util, json, os
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
torch.set_grad_enabled(False); torch.set_num_threads(a.threads)

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ref", here + "/qwen4_reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
modeling = ref.modeling
choose = modeling.select_topk_indices
modeling.select_topk_indices = lambda s, b, deterministic=True: choose(s, b, True)
from huggingface_hub import hf_hub_download

IDS = [9707, 11, 1246, 525, 498, 3351, 30, 358, 1079, 14589, 369, 279, 9104, 311, 2525, 705, 323, 1221, 582, 646, 728]

cfg = json.load(open(hf_hub_download(ref.REPO, "config.json", revision=ref.REVISION)))
raw = dict(cfg["text_config"]); raw.pop("model_type", None)
one = ref.Qwen4MoeTextConfig(**{**raw, "num_hidden_layers": 1, "layer_types": ["indexed_attention"], "ple_layer_ids": []})
one._attn_implementation = "eager"
H, N = one.hidden_size, one.hc_count
ck = ref.Checkpoint(a.weights)

class Experts(ref.LazyExperts):
    def weight(self, expert, proj):
        at = f"mtp.layers.0.mlp.experts.{expert}.{proj}.weight"
        return ref.dequantise_blocks(ck.get(at), ck.get(at + "_scale_inv"))
modeling.Qwen4MoeTextExperts = Experts

def load(module, prefix):
    for key, to in module.state_dict().items():
        if key.endswith(("experts.gate_up_proj", "experts.down_proj")): continue
        t = ck.get(prefix + key); assert t.shape == to.shape, (key, t.shape, to.shape); to.copy_(t.float())

layer = modeling.Qwen4MoeTextDecoderLayer(one, 0).float(); layer.mlp.experts.layer = "mtp"; load(layer, "mtp.layers.0.")
mixer = modeling.Qwen4MoeTextGatedResidual(one, use_combine=False).float(); load(mixer, "mtp.hyper_connection_mixer.")
en, hn = (modeling.Qwen4MoeTextRMSNorm(w, eps=one.rms_norm_eps) for w in (H, N * H))
load(en, "mtp.pre_fc_norm_embedding."); load(hn, "mtp.pre_fc_norm_hidden.")
fe, fh = ck.get("mtp.fc_embedding.weight").float(), ck.get("mtp.fc_hidden.weight").float()
table = ck.get(ref.PREFIX + "embed_tokens.weight"); head = ck.get("lm_head.weight").float()
rotary = modeling.Qwen4MoeTextRotaryEmbedding(one)
layer.eval()

def run(streams, ids):
    """The layer over every row of `streams` and the token after each: the logits and its own streams."""
    n = len(ids)
    x = (hn(streams).view(n, N, H) @ fh.T + (en(table[ids].float()) @ fe.T)[:, None]).flatten(1)[None]
    pos = torch.arange(n)
    rope = rotary(torch.zeros(1, n, H), pos.view(1, 1, -1).expand(3, 1, -1))
    x = layer(x, position_embeddings=rope, attention_mask=torch.arange(n + 1))
    return mixer(x)[0] @ head.T, x[0]

n = len(IDS) - 1
ids = torch.tensor(IDS)
rows = torch.stack([ids[(torch.arange(n) + 5 * s) % n] for s in range(N)], 1)
streams = (table[rows].float() * torch.arange(1, N + 1)[None, :, None]).flatten(1)
logits, own = run(streams, ids[1:])
def show(v):
    t = v.topk(5); return [(int(i), round(float(x), 4)) for i, x in zip(t.indices, t.values)]
for t in range(n): print(t, show(logits[t]))
guess = logits[-1].argmax()
# The second step: one more row, whose streams are the layer's own at the last one.
second, _ = run(torch.cat([streams, own[-1:]]), torch.cat([ids[1:], guess[None]]))
print("second", show(second[-1]))
# Control: the streams of another row.
print("control", show(run(streams.roll(1, 0), ids[1:])[0][-1]))
