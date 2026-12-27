# NemoChonk (Mistral 5 Nano, 95B-A7B)

Checkpoint handling and the L1 forward for the NemoChonk release.

- **L0 gate** (`mod.rs`, `config.rs`, `inventory.rs`): validates a checkpoint
  directory (`params.json` + `consolidated.safetensors.index.json`) before any
  device path exists — config ranges, the 72-slot layer plan derived from tensor
  names, DSA sharing, and every index tensor consumed exactly once.
- **Loader** (`weights.rs`): mmap'd sharded safetensors read with the L0 gate as
  its precondition; `fp8_dequant` (BF16 E4M3 fake-quant times F32 UE8M0 qscale per
  32-block) and `mxfp4_dequant` (U8 E2M1 nibbles low-first times E8M0 scale per 32).
- **L1 forward** (`model.rs` + `runtime.rs`/`ops.rs`/`residual.rs`/`gdp.rs`/
  `dsa.rs`/`moe.rs`/`mtp.rs`): the assembled decoder as F32 burn tensors on any
  backend (burn-flex on the host), one token at a time so prefill and decode are
  the same path. Wide residual, GDP mixer, DSA attention with indexer, latent
  MoE (routed experts stay MXFP4-packed in the checkpoint and dequantize only
  when routed to), dense squared-ReLU FFN, and the MTP draft head. The tests
  assert determinism, prefill == decode bit-exact, finite logits, and MTP
  speculative greedy == plain greedy over 32 tokens.

The plan for the full model, with NemoChonk as the first user of the NVMe-backed
KV staging, is [docs/plans/nemochonk.md](../../../../docs/plans/nemochonk.md).
Formulas are the ones of burn-vllm's `docs/kernel-specs.md` §7
(`../burn-vllm` `src/nemochonk/`); the L0 validation logic is ported from its
`crates/model-loader/src/models/nemochonk/`.

Run the gates against a local checkpoint:

```bash
NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
  cargo test -p tt-models --lib nemochonk -- --ignored
```
