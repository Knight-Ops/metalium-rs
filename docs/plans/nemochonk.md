# NemoChonk (Mistral 5 Nano, 95B-A7B) on the card

Open work. What exists, how to gate it and its current numbers are in the
[crate README](../../crates/tt-models/src/nemochonk/README.md) and the
[performance log](../learnings/performance-log.md); what has lost is in
[failed-approaches.md](../learnings/failed-approaches.md).

## References

- The checkpoint: `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview/`
  — strict sharded safetensors (4 shards, 63.3 GB, consolidated index),
  `params.json`, `tekken.json`. FP8-block U8 weights with F32 `qscale_weight`
  scales, MXFP4-packed routed experts, megatron naming.
- Formula/layout reference: burn-vllm's `src/nemochonk/` +
  `crates/model-loader/src/models/nemochonk/` and its oracle ledger
  (`docs/nemochonk-oracle.md`, claim levels L0/L1/L2; `docs/kernel-specs.md` §7
  per-op tolerances).
- On-card layout/performance reference: rapidtt's `nets/mistral5.py` and
  `tools/convert/mistral5.py`. **Parity target**: rapidtt's `mistral-5-nano` is
  this same checkpoint (`NemoChonk-Nano-95B-A7B-Preview`) and measured 132-138
  decode tok/s (7.2-7.6 ms/token) over 512-1024-token generations on card 0,
  matching its published 147 tok/s one user on one card. A 64-token-request
  comparison reported 58-82 tok/s because per-request overhead dominates a
  64-token generation; it is not the steady decode rate.
- Constraints from the CPU lane's findings that bind the port: keep weights
  packed and dequantize at dot/stream time in L1-sized chunks (storing F32 at
  load costs a 4.2x byte ratio and ~3.1x decode gap); per-op FMA conventions
  are part of the numeric contract (GDP grouped dots are FMA, row/head dot4
  are non-FMA mul+add); the output head is DRAM-bound and stays packed; prefill
  wins come from chunked batches and grouped expert pages, not faster single
  products.

## What is in the way

The eager expert-pager path runs the real checkpoint end to end at about
16.2-16.5 s/token on 8 tiles of one card (performance contract, ADR 0008; greedy
baseline `[1594, 2296]` after the pager slot-assignment fix). The profile is
dominated by per-op submission/completion round trips: ~41k eager op rows, the
server thread spinning on device queue completion, the device mostly idle, and
~10.8 s/token of MoE host serve on the main thread. Op-count cuts (native
`rms_norm`, fused single-KV-head DSA) and the fusion stream did not move the
wall; the GDP one-op fusion moved real-dim tokens and was reverted. Details and
run IDs: performance log, "Decode wall decomposition" and the NemoChonk entries;
failed approaches: "Dispatch".

The old greedy baseline `[5162, 47457]` was produced by a pager bug now fixed:
`ExpertRing::assign` and `PackedRing::assign` checked every pick against the
previous step's slot table, so a miss that evicted expert X could make a later
pick of X look like a hit on the slot being overwritten by the miss.

Only submitting a step at trace scale changes the per-op term. Exact MoE staging
is decided:
[ADR 0012](../adr/0012-expert-weights-are-gathered-from-host-memory-by-the-card.md)
— expert weights live in host memory pinned read-only for the card, and the card
selects and reads each pick's expert block from host memory by the on-card
routing id during the traced step (`record::GATHER_HOST`,
`Session::matmul_routed_host`, `burn_tt::matmul_routed_host`). Measured facts:
- picks are produced mid-step, so a trace captured before the route cannot
  fill a ring with the current step's experts; a card-derived host address can;
- the card cannot DMA from NVMe itself (the bridge is host-staged);
- a ring indexed by expert id over all 512 experts needs 47.25 GiB of our BFP4
  slots (28 MoE layers × 2 matrices × 512 × 3,072 tiles × 576 B), beyond the
  32 GiB card;
- segmented capture around each host readback pins ~0.2-0.5 GB of GDDR per
  segment and does not fit beside the base weights even for one length;
- slot = rank-of-ascending-id with `pick_slots = arange(k)` pre-filled from
  the previous step is exact only when picks repeat (~20% per layer; 222
  distinct of 280), so it cannot serve greedy decode exactly.

A token's 280 picks span ~222 distinct experts, nearly disjoint per token and
per layer, so no ring size removes the misses: expert pages must either stream
from host or sit packed on card. The host-gather path is wired into NemoChonk
and produces the corrected greedy tokens `[1594, 2296]`, matching the fixed
packed-ring baseline token for token. With host experts staged (47.25 GiB,
31.6 s) and bound to the card's PCIe NUMA node (`numactl --membind=2`), eager
decode on the whole card is 2.18 s/token (run `1798735251`), while the
single-capture whole-step trace is **0.143 s/token (6.99 tok/s)** over 32 decode
tokens (run `1798755543`; one capture for 37 positions in 22.5 s, prefill 4
tokens 0.57 s). Rapidtt is 7.2-7.6 ms/token (132-138 tok/s), so the best traced
result is still ~19-20x slower: the host read floor for 280 picks is only
25.0 ms; a profile of the trace shows 17.51 GB moved per replay (34.2 ms at full
GDDR speed) and 3,237 ops, with the two host routed products still ~1.1-1.2 ms
each per MoE layer (the down product runs on 24 of 120 units).

## Open work

1. **Close the device-latency gap to parity** — the host-gather and
   position-independent trace plumbing are in place
   ([ADR 0012](../adr/0012-expert-weights-are-gathered-from-host-memory-by-the-card.md),
   [traced-execution.md](../guide/traced-execution.md)). Still to do:
   - reduce the ~0.155 s/token traced device time: the all-tile profile
     (`1798738303`) moves 17.51 GB per replay (34.2 ms at full GDDR speed) in
     3,237 ops; the two host-routed products cost ~1.08 ms (gate) and ~1.20 ms
     (down) per MoE layer, and the down product runs on 24 of 120 units (one
     job per output tile column). Fuse/batch the common op chains and widen the
     down product's unit use;
   - bucket trace capacities so attention cost does not follow the full state
     capacity for long contexts (the single-capacity `TracedNemo` is validated on
     silicon: `probe_nemochonk_ops` 7/7 run `1798737943`, real model
     `[1594, 2296]` run `1798737986`);
   - design the on-card expert table and slot cache: all 280 picks from host is
     945 MiB/token, 25.0 ms/token at the measured 39.6 GB/s (≤ ~40 tok/s), so
     parity at 132-138 tok/s needs most expert bytes resident in GDDR and only
     misses read from host;
   - move host expert store ownership from the bench's separate `Kmd` handle
     into the session/server for a real API.
2. **MoE host serve off the critical path** — the host-gather path removes the
   routing-id readback + MXFP4→BFP4 pack + slot writes from a staged model's
   step; eager without host staging still pays ~10.8 s/token main-thread CPU.
3. **Weight-page streaming** — mflashkv `ShardBackend` + `DmaSink` stage real
   expert pages bit-exact on silicon; open is routing-driven prefetch on top
   and taking misses off host pack. Dense weights (~25 GB dequantized) plus
   per-pick transients fill 32 GiB GDDR, so weight residency is a prerequisite
   before a broader device model lands.
4. **Long context on silicon** — paged KV beyond 4096 positions is covered on
   ttsim only; eager prefill at ~18 s/token (~0.4 s/token traced) makes a
   >4096-token prompt impractical to demo. Needs a feasible silicon long-context
   check.
5. **Serving and MTP** — `tt-serve` NemoChonk path and MTP speculative decode;
   eager MTP is slower than greedy, so this waits on traces.
   Fast-mode (performance-contract) agreement thresholds for ADR 0008 land
   with the serving model.
6. **Vision** — the text decoder and MTP draft exist; the vision tower and
   multimodal adapter are deferred (`ValidationMode::Text`).
7. **Landing** — when told to push: rebase `nemochonk-nvme-kv` on `origin/main`,
   split into reviewable PRs (mflashkv additions, `kv_page`, packed ring,
   docs), and run the full gate set per `AGENTS.md`.
