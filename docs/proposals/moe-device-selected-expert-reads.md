# Device-selected expert reads: a sparse MoE inside a trace

Status: **built** (2026-11-26): [sparse-moe.md](../completed-plans/sparse-moe.md), which records what was built and
measured. Proposed 2026-11-25: The next step of the roadmap's generic MoE item, out
of the Inkling 2 Mini lane's scope ([inkling-2-mini.md](../plans/inkling-2-mini.md)): it touches
`tt_isa::dm::record`, the mover and `Session`, all contended by W2/W3, and B's code room.

## The problem

A mixture-of-experts layer computes a few of its experts a token, chosen on the card by the router.
Today the card can only compute every expert and weight the unrouted ones zero
(`tt_models::inkling::moe_experts`'s dense form): a product's `B` is a fixed tensor, its reads
fixed when a trace is captured. Inkling 2 Mini routes 8 of 128 experts, so the dense form reads 16x
the bytes the routed experts hold:

| Inkling 2 Mini, a token, batch 1 | Dense (today) | Routed only |
|---|--:|--:|
| Expert elements read | 48 visits x 1.02B = 48.9B | 48 x 63.7M = 3.06B |
| BFP8 bytes (1.0625 B) | 52.0 GB | 3.25 GB |
| BFP4 bytes (0.5625 B) | 27.5 GB | 1.72 GB |
| At 460 GB/s (BFP8) | 113 ms | 7.1 ms |

The measured step and its share in the MoE products are in the plan's results.

## What is needed

**A product whose `B` column blocks are chosen by indices the card holds.** The routed form of
`moe_experts` is three products over the chosen experts' blocks, in ascending expert order:

- `gate` and `up`, `[1, hidden] @ [hidden, k ff]`: the `k` chosen column blocks (each `ff` wide,
  `ff / 32` tile columns) of the layer's `[hidden, experts ff]` matrix;
- `down`, `[1, k ff] @ [k ff, hidden]`: the `k` chosen row blocks (each `ff / 32` tile rows) of the
  `[experts ff, hidden]` matrix.

The arithmetic is the dense form's with the zero-weighted blocks left out (a zero-weighted expert
adds exact zeros there), so the routed form can be gated bit for bit against the dense one, which is
gated against burn-flex today (`step278_inkling`).

### The record

A `GATHER` (or `READ_RUN`) whose `B` tile coordinates are offset by an index read from L1, as
`SELECT_ROWS` offsets a table row:

- the routing step writes the chosen experts' ids, ascending, as one tile of I32 (`[1, k]`), to an
  L1 slot (a top-k on the card: roadmap W4's op, shared with sampling);
- the record names that slot, the block's width in tiles (`ff / 32`), and `bound` (`experts`); for
  output column block `j` of the routed product, the mover reads `B`'s tile column
  `idx[j / (ff / 32)] * (ff / 32) + j % (ff / 32)`;
- the mover refuses an index at or past `bound` before it issues a read (`error::DOMAIN`), as
  `SELECT_ROWS` does; the host's `expand` checks the geometry with every index 0, and
  `expand_reads` with the L1 reader.

`down` needs the same on `B`'s tile rows (its `K`): a `GATHER` whose `K` tile `kk` is read from row
`idx[kk / (ff / 32)] * (ff / 32) + kk % (ff / 32)`.

### Validation and safety

- The encoded-read path (`fast-reads`): an index-dependent read cannot be fully validated on the
  host. Either the record is safe-mode only (decoded and checked on the card, as `SELECT_ROWS`
  is), or `encoded::guard` gains the bound check. Gates `step172`/`step173` in both read modes.
- A ttsim gate with a negative control (an index past `bound` refused), before silicon.

### B's code room

The mover's code space is the binding constraint (roadmap W9: "when W2/W3 need B code past its
room"). Measure the record's cost in bytes (`cargo xtask fw-size`) before building, and reserve it
with the W2/W3 owners; the fallback is the `.ttinsn` cold-op loading W9 names.

## Order

1. Top-k on the grid (W4), writing the ids where the record reads them.
2. The record, safe mode, ttsim gate and negative control.
3. `moe_experts`' routed form on the card, bit for bit the dense form (`step278_inkling`).
4. Encoded reads, if the measured step wants them.
