# Operand reuse: a prefill chunk's per-row traffic

Status: **R1 built, ttsim-gated (step381, step384), not yet run on a card** (2026-12-19; [as
built](#r1-as-built-2026-12-19)); `step382`, a page's compute, is ready to run there. **R2's first form lost on host counts and is deleted; its [next
design](#r2-merged-pages-lost-held-runs-are-the-next-design-2026-12-19) is counted, not built.** **[R1b](#r1b-a-pages-b-read-a-column-a-request), larger
requests for a page's `B`, is designed and predicted on its kill line, not built.** R0's state is in its
section. The rest is a spec (owner via the roofline session, 2026-12-19). The row-layout card probe (row-layout.md
Phase 0) is held behind this.

Companion specs:
- [row-layout.md](row-layout.md): the movement ops' time;
- trace-records.md (perrun/trace-records): trace entries and the fixed cost per chunk.

This spec owns **P**, the per-row cost of a chunk.

## 1. The finding

Two dummy plans of the same tree and cache: main `64b37a96` (#98-#102), Inkling 2 Mini on two cards (`tp:0,1`), BFP8
experts, cache 8,448, block choices pinned (`blocks-pin/main.tsv`). Plans `s8k-c128-l8448` and `s8k-c256-l8448`; per
row = (c256 - c128) / 128.

| | 128-row chunk | 256-row chunk | Fixed a chunk | **Per prompt row** |
|---|--:|--:|--:|--:|
| Estimate | 328.7 ms | 543.4 ms | 114.0 ms | **1.677 ms** |
| GDDR read | 108.8 GB | 183.2 GB | 34.5 GB | **581 MB** |
| GDDR written | 27.2 GB | 48.8 GB | 5.6 GB | **169 MB** |
| Arithmetic | 2.97 TFLOP | 4.38 TFLOP | 1.57 TFLOP | 11.0 GFLOP (0.033 ms at peak) |

The per-row cost is traffic, not math: 750 MB a row over 1.677 ms is the estimate's 447 GB/s.

- **M2** (8k tokens in 3 s) allows 0.366 ms a token. An infinite chunk would still cost 1.677 ms a token, 4.6x over.
- **A bigger chunk** only amortizes the fixed 114 ms.
- **The estimate's own error.** The card took ~2x the estimate on main's 128-row chunk (1,016 ms of ops against
  465 ms estimated; §4.1 compares them class by class). Times are estimate-model times unless marked card.

## 2. Per-row traffic, by what causes it

Op rows are grouped by Burn op. Labels merge differently at the two sizes, so classes are summed before
differencing. "Sized by the cache length" means over 50 KB a row per op; a 2,304-wide F32 hidden row is 9.2 KB.

| Class | Read MB/row | Written MB/row | Why it grows with rows (from the code on main) | With the stationary operand read once a chunk |
|---|--:|--:|---|--:|
| Grouped expert products (`matmul_grouped*`) | 119.8 | 10.1 | Each 32-row page reads its expert's whole `B` (tensor.rs:4541-4670; `units: 1`, `resident_a: true`) | ~12 |
| Dense weight products (`float_matmul`, fused norm or clip prologues) | 106.6 | ~20 | `B` re-read once a row block of `mb` tiles, `A` once a column block | ~10 |
| Flash partials (`attention/partials`) | 40.4 | 4.4 | K/V and an F32 bias tile re-read once a (KV head, 32-row query tile) | ~6 (bias) / ~0 |
| Composed full-layer visits: all their ops (§2.2) | 162.9 | 69.6 | Full layers fall back to the composed path and materialize `[h, t, len]` scores | 0 after R0 (flash: ~33 MB, in the flash row) |
| Attention-shaped products outside the full visits | 16.1 | ~1 | `[h, t, len]` operands | 0 after R4 |
| Other ops sized by the cache length (§2.3) | 71.6 | 57.6 | Expands, row selects, SFPU gather chains, repacks | ~21 / ~16 (the experts' chains and dispatch) |
| Ops sized by the hidden row (element-wise, norms, small movement) | 63.5 | 7.7 | Activations' own round trips | 63.5 / 7.7 |
| **Total** | **580.9** | **169.0** | | **~95 / ~40** |

**The hypothesis holds, in part.**
- **Operand re-reads** (rows 1, 2 and the flash K/V) are ~230 MB a row: 39% of per-row reads.
- **Attention intermediates sized by the cache length** are as large: ~250 MB a row read and ~127 written, 44% of
  per-row reads. Two thirds of them (163 / 70 MB) are the full layers' composed fallback (§2.2). Operand reuse does not touch them; attention fusion does. Both are specified here, because the flash
  K/V re-read is the same item.

### 2.1 How each class deals its jobs (verified on main)

**Grouped expert products** (`tensor::matmul_grouped`):
- **Pages.** A page is 32 rows of one expert, and all of its blocks run on one unit with `A` held (#99). Pages go to
  units in turn.
- **Page count.** `RouteShape::pages() = ceil(t·k/32) + E` (route.rs:64-66; burn-tt server.rs:4957). On two cards
  E = 64 a card (`expert_halves`).
- **Unused pages.** `t·k` counts every pick on both cards, so about half of the pages a card gains per row hold no
  rows. They name the zero block (`Unused::ZeroBlock`, route.rs:40-47) and still gather `B`. That is inferred from the
  code, not measured.
- **Traffic.** At BFP8 (1,152 B slots) a page's `B` (`gate`, `up`, `down`: 3 x 2,592 tiles) is 8.96 MB. 0.25 pages a
  row a card x 48 layer visits is 107.5 MB a row, of 119.8 measured. **Half of it, ~54 MB a row, is unused pages.**
- **Read rate.** The plan has `staging: Slots`, `packed_a: None` (tensor.rs:4603-4625), and by-column `B` is chosen
  only for a packed `A` or `BlockStream`. So expert `B` is read one 1,152 B tile a NoC request (~214-330 ns a tile),
  not as by-column spans (roofline session). It did not limit the card on main: there the expert products read
  107.3 GB in 238 ms on all 120 units, 451 GB/s, 1.07x their estimate (§4.1). With all units reading, 1 KB requests
  still reach the GDDR rate. It matters once fewer units read `B`, which R1 already causes
  ([R1b](#r1b-a-pages-b-read-a-column-a-request)).

**Dense products** (`matmul_dram_prefetching_into`, tensor.rs:3600-3870; `Schedule::BlockStream {[mb, kq, nb]}`):
- **Deal.** The output is split both ways into `[mb, nb]` blocks, one a job, job `j` to unit `j % units`
  (tile_op/distribute.rs:144-185).
- **Bytes.** `B` is read `ceil(mt/mb)` times and `A` `ceil(nt/nb)` times (bytes model, tensor.rs:5148). Nothing holds
  `B` across row blocks: `holds()` is true for operand 0 only (tile_op/matmul.rs:618-625). `Reuse::Auto` pulls `A`
  from 4 holders and never `B` (session.rs:14407-14415).
- **Block choices at 128 rows**, measured, FP32 `A` x BFP8 `B`:

  | Tiles | Block | Reads |
  |---|---|---|
  | [4,72,96] | [2,12,7] | `B` 2x, `A` 14x |
  | [4,96,72] | [2,16,6] | `B` 2x, `A` 12x |
  | [4,72,32] | [1,14,5] | `B` 4x, `A` 7x |

  24-48 of 120 units are used. At 128 rows, re-reading `B` costs less than re-reading `A` (`B` 5.6 MB against `A`
  1.2 MB), which is why the measured choices make that trade.

**Flash attention** (`burn_tt::attention_partials`, ops.rs:6719-6870):
- **Items.** One item is (KV head, one 32-row tile of its folded query rows, one key block of 256). There is no
  causal skip.
- **Reads.** Each item reads its K and V blocks, its query tile, its bias tile `[32, 256]` F32 and its mask
  (tt-kernels attention.rs:1413-1560). K/V traffic is `h·(t/32)·l·256·bytes`, which grows as t·l, plus the bias at
  `h·t·l·4`.

**The full-attention layers do not take flash at 8k.**
- `attention_partials` refuses more than 32 key blocks (ops.rs:6776). At cache 8,448 a full layer has 33.
- `flash` then falls back to a composed, blocked path that materializes the `[b, h, t, l]` scores
  (attention_sinks.rs:243-262): the 8 full visits' `max_dim`, `sub`, `add`, `mask_fill`, `exp`, `mul_scalar`, at 1.6-2.5 MB a
  row each op.
- The band bias is materialized as `[1, hs, t, len]` on every path.

### 2.2 The composed fallback: silent, and a third of P

The refusal was **silent** when this was measured (R0 names it). `attention_partials`' op returned `None` at
`nb > 32`, and the attention was composed with no log, no profile label and no error: inside the custom op on `Tt`,
where the models run, or in `flash` (attention_sinks.rs) on plain `TtBackend`. That is a sharp edge: a model's slow
path must at least be named.

It is not new with #102. Before #102 the 8,320 cache had blocks of 128, so 65 blocks. #102 took it to 33. Either way,
Inkling's full layers have run composed at every 8k measurement.

Its cost: the ops that run once a full visit (8 or 16 at c256), differenced like §1.

| Op | Read MB/row | Written MB/row | Est ms/row |
|---|--:|--:|--:|
| `reshape + reshape` (`[b·h, t, nb, block]` transpose of the scores) | 58.8 | 7.1 | 0.140 |
| `reshape + matmul + reshape + cast` (q·kᵀ) | 16.9 | 15.3 | 0.075 |
| `max_dim` (x2) | 13.2 | 7.3 | 0.046 |
| `add` (bias), `mask_fill + cast`, `sub` | 39.6 | 19.5 | 0.132 |
| `sum_dim + matmul` (p·v) | 15.4 | 4.1 | 0.043 |
| `exp`, `mul_scalar`, `clamp_min`, the rest | 19.0 | 16.3 | 0.080 |
| **Composed full visits** | **162.9** | **69.6** | **0.516 (31% of P)** |

That is ~4.2 s of 8k in the estimate. The same visits on flash would read K/V once a query tile and the bias tile:
24 x 8,448 x 256 x 2 B / 32 + 24 x 8,448 x 4 B ≈ 4 MB a row a visit, 33 MB a row in all. **Lifting the cap alone
saves ~200 MB and ~0.45 ms a row, ~3.7 s at 8k.** That makes it R0, ahead of the operand-reuse phases.

### 2.3 The other ops sized by the cache length

Ops that run neither once a full visit nor in a product, over 50 KB a row an op, differenced like §1:

| Op (what it is lowered to) | Ops at c256 | Read MB/row | Written MB/row | Est ms/row |
|---|--:|--:|--:|--:|
| `broadcast/expand` (block copy lists; with a row gather list, 10 ops) | 316 | 23.2 | 23.3 | 0.109 |
| `float_select` (resident row select; with a repack, 48 ops) | 483 | 19.6 | 15.9 | 0.081 |
| `tt_chain` x4 (SFPU gathers; and a `mul`, 48 ops): **overstated, see R5** | 77 | 17.7 | 12.5 | 0.072 |
| `float_reshape` (native repack) | 120 | 10.8 | 5.5 | 0.037 |
| **Total** | | **71.6** | **57.6** | **0.30** |

**By model section** (sectioned plan `rowcensus-c128-l8448`, main `64b37a96`, 2026-12-19). These are totals of one
128-row chunk, not per-row differences; the chunk is 91.7M trace entries and 326 ms estimated.

| Ops | Section | Count | Read GB | Written GB | Trace entries | Est ms | Goes with |
|---|---|--:|--:|--:|--:|--:|---|
| `expand`, 104 MB each | `attn.scores` | 24 | 2.50 | 2.49 | **26.8M** | 11.8 | R0 |
| `reshape` | `attn.scores` | 10 | 4.21 | 0.48 | **11.8M** | 10.0 | R0 |
| `tt_chain` x4 and longer | `experts.gate_up` | 48 | 3.85 | 3.11 | 0.4M | 16.2 | **no phase** (R1 in part: unused pages) |
| `select` | `attn.bias` | 48 | 1.65 | 1.59 | 0.5M | 7.6 | R4 |
| `select + reshape` | `experts.dispatch` | 48 | 1.36 | 1.36 | 0.5M | 6.4 | row-layout.md |
| `reshape` | `attn.bias` | 48 | 0.65 | 0.64 | 0.1M | 3.1 | R4 |

- **The expands and large reshapes are the full layers' composition,** by inference: an expand's 104 MB is exactly
  `[24 heads, 128 rows, 8,448 keys]` in F32, and 24 is three a full visit. §2.2 missed them because its count of 8 or 16
  ops a label hid them among 300 small expands. Together they are **38.6M entries, 42% of the chunk's trace**, so R0
  should also shrink the trace. A plan of the R0 tree is to confirm it.
- **The SFPU gather chains are the experts',** not the flash combine's as first guessed. They are sized by expert
  pages, not by the cache length.
- **The experts' chains are R5.** Their 17.7 / 12.5 MB a row above is a differencing error: between the two plans, ops
  move from the five-chain label to the four-chain one, and only the second was counted. Both labels and the weight's
  `mul` together are **9.8 / 7.6 MB a row**. The class total is over by ~8 / ~6 and the hidden-row class under by the
  same, so §2's total stands.

## 3. The minimum, and what is in the way

| Class | Today | With reuse | How |
|---|---|---|---|
| Expert `B` | `(ceil(t·k/32) + E)` pages x 8.96 MB a visit | `E_used` x 8.96 MB a visit, fixed a chunk | skip unused pages; one job per (expert, column block) over all its pages |
| Dense `B` | `ceil(mt/mb)` x \|B\| | 1 x \|B\| | `mb = mt` (fits: `2(kq·mb·slotA + mb·nb·4 KB + kq·nb·slotB)` = 616 KB at `[8, 8, 1]` against an 896 KB `DATA` region), and `A` delivered to the column owners without re-reading GDDR |
| Dense `A` | `ceil(nt/nb)` x \|A\| | 1 x \|A\| (GDDR) | multicast or pull of `A`: the W2 lever |
| Flash K/V | `t/32` x a block, a block item | 1 x a block | an item = (KV head, key block) over every query tile, K/V held (K+V block 128 KB BF16) |
| Bias | materialized `[h, t, len]` F32 | none | computed in the kernel from relative positions |
| Full layers | composed above 32 blocks | flash at any length | lift the 32-block cap |

**What killed 2-D reuse before.**
- **W2 multicast** (`tile_op/multicast.rs`, `WRITE_L1_MCAST`, opt-in `TT_OPERAND_REUSE=mcast`): bit for bit, and
  reads fell 10x (121 against 1,246 MB). But the rate was 61.9 / 67.6 against the default's 70.5 / 76.9 TFLOPS.
  - The cause was **sender serialization**: a sender gathers (~8 µs) and multicasts (~6.6 µs) in series against
    ~9 µs of kernel (kernel-ceiling-and-l2-graph.md:529-533).
  - `[7,8,7]` beat the default at HiFi2 (80.5-82.7 against 71.1); LoFi still lost.
  - Retry once senders' supply rises, with chunk c+1's gather guarded by `Release::Consumed` (roadmap W2; bound
    +6-8%; not built).
- **D5 pull of `B`** cut reads to 205-273 MB but dropped the rate to 14-15 TFLOPS, against 26 for `A`-only pull. The
  holder's L1 fan-out was too wide (7 readers, a credit round trip a copy).
- **At 128 rows**, spreading over 88+ units lost, because narrower row blocks re-read `B` (perf-log, short chunks).

**What is different here.** Those were rate fights on one big product, with `B` re-reads already small. At prefill,
expert `B` re-reads and unused pages have no rate trade: a page that holds no rows needs no `B`. Dense `B` once a
chunk needs `A` delivered to column owners, which is the W2 lever. The phases put it third and gate it on its own
measured rate.

## 4. Projection

**Traffic only, and from the estimate.** §4.2 and §4.3 add the compute term; §4.4 starts from the card's measured time.

Per-row estimate ≈ per-row bytes / 447 GB/s (the plans' own rate). The fixed cost stays 114 ms; the fixed-cost
reduction is trace-records.md's. Times at 8k are `8,192 × (per row + 114 ms / c)`.

| After | Read + written MB/row | ms/row | 8k at c256 | 8k at c1k | 8k at c2k |
|---|--:|--:|--:|--:|--:|
| Today | 750 | 1.677 | 17.4 s | 14.7 s | 14.2 s |
| R0 full layers on flash (cap lifted) | 551 | 1.231 | 13.7 s | 11.0 s | 10.5 s |
| R1 skip unused expert pages | 497 | 1.111 | 12.7 s | 10.0 s | 9.6 s |
| R2 expert `B` once a job | 443 | 0.990 | 11.8 s | 9.0 s | 8.6 s |
| R3 dense `B` once a chunk | 347 | 0.775 | 10.0 s | 7.3 s | 6.8 s |
| R4 attention fused (K/V once, bias in kernel) | ~136 | ~0.30 | 6.1 s | 3.4 s | **2.9 s** |
| R4, with the experts' chains and dispatch kept (§2.3) | ~173 | ~0.39 | 6.8 s | 4.1 s | 3.6 s |
| M2 | | 0.366 a token | 3 s | 3 s | 3 s |

- **From R2 down, every row assumes R2's 54 MB a row,** which its build does not show up to 1,024-row chunks. Without it,
  add ~0.12 ms a row, ~1.0 s at 8k (R5 has the range).
- **R0** is the cheapest and largest single step: ~3.7 s at 8k for a cap that already has a candidate fix.
- **Operand reuse (R1-R3)** takes a further ~3.7 s at c2k in the estimate.
- **Attention fusion (R4)** is the larger remaining term. **R0-R4 as specified miss M2 even in the
  estimate:** 3.6 s at 2,048-row chunks. The 2.9 s row also needs the experts' chains and dispatch gone (§2.3). That
  chunk size needs trace-records.md and the channel-0 fix, and the card has to meet the estimate.
- **Writes left after R4:** ~40 MB a row (products' outputs 30, hidden-row element-wise 8), against 169 today.

### 4.1 Card against estimate

The estimate moves bytes at the plan's GDDR rate. Where the card is slower than that, a phase's card gain is larger
than the table above, and what remains after R0-R4 costs more.

Main `88a53ca0`'s card profile (`1797668322`, Chunk{128, 8320}) is joined op by op to the same tree's plan
(`p8k-c128`): 12,703 of 12,802 ops, matched by label in order. Classes:

| Class | Ops | Est ms | Card ms | Card / est | Card GB/s | Bound by |
|---|--:|--:|--:|--:|--:|---|
| Grouped expert products | 101 | 218.9 | 234.2 | **1.07** | 451 | GDDR traffic |
| Flash partials | 40 | 12.5 | 18.2 | 1.45 | 309 | traffic, mostly |
| All products over 1 MB | 1,105 | 63.3 | 184.3 | 2.91 | 140 | |
| of which, on 120 units: weight products alone (`float_matmul`, `sum_dim + matmul`) | 64 | | 15.1 | | 274-393 | traffic, mostly |
| of which, on 120 units: joined with movement or norms (`reshape + matmul + reshape`, `rms_norm + mul + matmul`, `reshape + expand + matmul`) | 177 | | 68.4 | | 44-109 | the joined movement |
| Element-wise and norms over 1 MB | 3,637 | 82.6 | 180.7 | 2.19 | 176 | per-tile SFPU work and entries |
| Movement over 1 MB | 3,685 | 74.5 | 247.4 | **3.32** | 117 | entries (96.2M) |
| Ops under 1 MB | 4,135 | 12.7 | 151.1 | **11.9** | 5 | ~37 µs an op: fixed, not traffic |
| **All** | 12,703 | 464.5 | 1,016.0 | 2.19 | | |

Applying these ratios to §2's per-row classes gives ~4.0 ms a row on the card today, against 1.68 estimated. That
leaves ~0.5 s of the 1.03 s chunk fixed, against 114 ms estimated. Both are derived (one chunk size was profiled), and
measured on main before #98-#102.

**Which phases are traffic-bound:**
- **R1, R2 (experts): traffic-bound.** The card gain ≈ the estimate's.
- **R3 (dense `B`): mostly.** Weight products alone run at 274-393 GB/s. The rate risk is delivering `A` (the W2
  lesson), so its kill line is measured per product.
- **R0 and R4 (attention): not traffic-bound.** They remove element-wise (2.2x) and movement (3.3x) ops, and the
  products joined with movement (44-109 GB/s). Their card gain is ~2.5-3x the estimate's. R0 by itself: the
  composed visits at ~2.7x is ~1.4 ms a row on the card. Flash would read ~33 MB a row at ~300 GB/s, ~0.11 ms, so R0
  saves **~1.3 ms a row on the card, ~10 s at 8k**, against ~0.45 ms estimated.
- **Not traffic-bound, and not this spec's:**
  - ops under 1 MB (fixed ~37 µs each) and the fixed half of the chunk belong to trace-records.md;
  - movement's entries belong to row-layout.md.

**Card range for 8k at c2k after R0-R4:**
- **Per row:** 0.30 ms a row estimated. On the card that is 0.32 ms if what remains is traffic-bound like the expert
  products, up to 0.87 ms if it keeps main's product and element-wise ratio (2.9x). With the experts' chains and
  dispatch kept (§2.3), 0.41-1.1 ms.
- **Fixed:** 4 chunks at 114-500 ms each.
- **Total: ~3.9-11 s** with the experts' chains and dispatch kept, which is what R0-R4 as specified leave;
  3.1-9.2 s if both go too.
- **The lower end, which is M2,** needs three things:
  1. the hidden-row element-wise traffic and the products to run at the GDDR rate;
  2. trace-records.md to bring the fixed cost to its estimate;
  3. the experts' chains and dispatch removed (§2.3), which R0-R4 do not do.
- **Arithmetic floor:** 11 GFLOP a row at 70-100 TFLOPS (H1's measured default) is 0.11-0.16 ms a row, 0.9-1.3 s at
  8k. It is under M2, but a third of it.

### 4.2 The compute term (modelled)

§4's table is traffic only. A unit also has to do the arithmetic, and the expert products are dealt by page, so the
busiest unit sets their time. **Every number here is modelled**; a page's compute has not been measured on a card.
`step382` measures it (built, not run): `cargo xtask silicon --release --device 0 --filter step382_page_compute`.
It times an F32 and a BF16 `A`, each at HiFi4 and HiFi2, so it also bounds R6's products before they are built.

**A page's compute** is `gate`, `up` and `down` over one tile row, 7,776 tile pairs. Values for it:

| Source | ms a page |
|---|--:|
| Peak arithmetic at HiFi2 | 0.18 |
| **Peak arithmetic at HiFi4, what these products run at** | **0.37** |
| **Measured on other products:** kernels with every gather skipped, BF16 `A`, HiFi2 or LoFi, 52-60 ns a pair (`1794535991`) | **~0.43** |
| The blocked product's fitted constants, HiFi4 (`BLOCK_PAIR_US` 0.2) | 1.69 |

The measured one is the best guess, and probably low. It is not these products: their `A` is F32, their blocks are
narrower, and **they run at HiFi4**, not HiFi2. `TtConfig`'s default is HiFi4, no model changes it, and the performance
contract does not either (`burn_tt::numerics`). So 0.18 is out of reach, 0.37 is the floor (16 `MVMUL`s a pair a phase at
1.35 GHz), and only 0.08 ms is left under the 0.45 line that decides 2,048-row chunks.

**Where it binds.** A visit takes the longer of the card's traffic (447 GB/s) and the busiest unit's time, where a
page's reads (1.37 ms at 7 GB/s a unit) and its compute add, as they share one set of slots. This is after R1 and
without R2, 128 uniform experts, with the page counts of the R1 build (#113):

| Chunk | Busiest unit's pages, read / computed | Card traffic, ms a visit | Busiest unit, ms a visit at 0.18 / 0.43 / 1.69 | Unit binds above | Added to 8k at 0.18 / 0.43 / 1.69 |
|--:|--:|--:|--:|--:|--:|
| 128 | 1 / 1 | 1.41 | 1.6 / 1.8 / 3.1 | 0.05 ms a page | 0.4 / 1.2 / 5.1 s |
| 256 | 1 / 2 | 1.41 | 1.7 / 2.2 / 4.8 | 0.02 ms | 0.5 / 1.3 / 5.1 s |
| 1,024 | 2 / 3 | 3.37 | 3.3 / 4.0 / 7.8 | 0.21 ms | 0 / 0.3 / 1.7 s |
| 2,048 | 3 / 5 | 6.37 | 5.0 / 6.3 / 12.6 | 0.45 ms | 0 / 0 / 1.2 s |

- **At 128 and 256 rows the busiest unit binds,** at any of the three values. At 256 the last page first shared a unit
  with a used one, and two pages' reads alone outlasted the card's traffic (2.6 / 3.4 / 7.2 s). It is now dealt to a unit
  with none ([R1 as built](#r1-as-built-2026-12-19)); that unit still computes two.
- **At 1,024 rows it binds** at the measured value, slightly.
- **At 2,048 rows it is a tie** at the measured value (6.3 against 6.4 ms), so nothing is added, and nothing is spare.
- **So 8k at 2,048 rows after R0-R5, without R2, is ~4.2 s of traffic plus 0-1.2 s: ~4.2-5.4 s** (estimate).
- **Cutting the products' traffic further moves the bound to compute.** Any later saving of expert `B` at 2,048 rows
  gains little in time unless the pages' reads or arithmetic on the busiest unit fall too.
- **Skipping the math on unused pages** saves nothing at 2,048 rows at the measured value, and 0.65 s at the fitted one.
  Measuring a page's compute decides whether it is worth firmware.

**The other products** do 4.9 GFLOP a row, 40 TFLOP at 8k: 0.4-0.6 s at the 70-100 TFLOPS the large product runs at
today, against ~0.5 s of traffic left after R3. So compute is close to binding there too at large chunks. At 128 rows
these products run on 24-48 units, and no rate is claimed.

### 4.3 What §4.2 gets wrong: these products run at HiFi4

§4.2's best guess, 0.43 ms a page, was measured at HiFi2 and LoFi with a BF16 `A`. The grouped products run at HiFi4 with
an F32 `A`. The nearest measurement at HiFi4 is 0.14-0.23 us a tile pair (kernel alone, gathers left out, the comment on
`BLOCK_PAIR_US`, run `1793037314`): **~1.1-1.8 ms a page**, against a floor of 0.37 at 1.35 GHz. Still modelled;
`step382` (#113) measures it.

| 2,048-row chunk, busiest unit reads 3 pages and computes 5 | ms a visit | Added at 8k |
|---|--:|--:|
| Card traffic | 6.4 | |
| Unit at 0.43 ms a page (§4.2) | 6.3 | 0 |
| **Unit at 1.1-1.8 ms a page** | **9.6-13.1** | **0.6-1.3 s** |

So compute binds at 2,048 rows, and 8k after R0-R5 without R2 is ~4.2 s of traffic plus 0.6-1.3 s: **~4.8-5.5 s**
(estimate). R6 is the phase that acts on it.

### 4.4 From the card's baseline (R0 measured, 42.34 s)

R0 took 8k from 50.06 to 42.34 s at 128-row chunks: 662 ms a chunk, where the estimate says 272 (§4's fixed 114 ms and
1.231 ms a row). **The card is 2.4x the estimate,** as it was before R0 (782 against 329). The estimate is from the plans of
`64b37a96`; the runs are on `5918d67b`, with a few later merges.

This table starts from the measured time and takes each phase's card gain at §4.1's class ratios. **Its split between
fixed and per-row time is assumed,** not measured: one ratio on both, 278 ms a chunk and 3.0 ms a row. A card run at a
second chunk size would measure it.

| After | Card ratio used | ms a row | 8k at c128 | 8k at c1k | 8k at c2k |
|---|---|--:|--:|--:|--:|
| **R0** | | 3.00 | **42.3 s, measured** | 26.8 s | 25.7 s |
| R1 | 1.07 | 2.87 | 41.3 s | 25.7 s | 24.6 s |
| R3 | 1.14-1.63 | 2.52-2.63 | 38-39 s | 23-24 s | 22-23 s |
| R4, with the experts' chains and dispatch kept | 2.5-3 | 1.36-1.66 | 29-31 s | 13-16 s | **12-15 s** |

- **M2 is further away than §4 says.** §4's 3.6-4.6 s at 2,048 rows needs the card to meet the estimate. If it stays 2.4x
  over, the same phases leave 12-15 s. §4.1's own range, 3.9-11 s, used an older profile's split.
- **So the gap to the estimate is worth more than any phase after R4.** §4.1 names its parts: movement (3.3x, entries),
  element-wise and norms (2.2x), and ops under 1 MB (11.9x, ~37 us an op).
- **Ops under 1 MB, ranked.** They were 151 ms of a 128-row chunk (`1797668322`, before #98-#102), ~9.7 s at 8k. That is as
  much as R4 and more than R1 and R3 together. It is a cost a chunk if the op count does not grow with rows: ~0.6 s at
  2,048 rows. So larger chunks remove most of it, and it needs its own work only if chunks stay small.

## 5. Phases

Each phase has an oracle, a ttsim gate with a negative control, a host byte count first (dummy plan, no card), a
predicted gain and a kill line. Gates are step380-step389 (assigned by the roofline session, 2026-12-19).

### R0: no silent fallback; flash at any length

Built and merged 2026-12-19 (#109, #111). **On the cards: 8k in 42.34 s against 50.06, -7.72 s (-15.4%),** decode
unchanged, tokens identical ([log](../learnings/performance-log.md#inkling-2-mini-flash-attention-at-any-block-count-kept-2026-12-19-cards-0-and-1)).

- **Against the prediction:** 0.94 ms a row of ~1.3, and 7.7 s of ~10.6: 73%. It is above the stop rule's half, so
  nothing stops.
- **The missing ~2.9 s is not explained.** First suspect: the online combine's ops a key block, which the full layers now
  run too (~7 Burn ops a block before fusion, over 33 blocks). A plan of the merged tree will count its ops, bytes and
  entries, and say whether R4 should take the combine into the kernel.
- **The trace shrank more than the time:** card 0's chunk went from 76.3M entries to 42.3M (-44.5%).

- **The warn and the label** (step380, PR #109). Each distinct refusal is said once on standard error (`burn-tt:`). On
  `Tt` the composition's jobs are charged to `attention/partials composed` in the report, a capture's records and the
  profile. On plain `TtBackend` the model composes, so only the warn appears.
- **The lift** (step385, branch `perf/flash-any-length`). The 32-block limit is the 32 registers of a chosen-block
  index; blocks read in order never needed it. It now applies to chosen blocks alone. The online combine
  (`perf/flash-online-combine`) and two-level partials are not needed for it.
- **What still refuses,** named by the warn: more than 32 blocks the card chooses (a sliding window's index), and a job
  that does not fit L1. step380 gates the first, at 33 chosen blocks.
- **Numerics.** None new: the op is its composition bit for bit (the reference contract).
- **ttsim gates.** step385: 33 and 65 blocks equal the composition, with the one op charged and nothing named; the
  model path over 33 blocks of 256 has equal bits with the op on and off. Negative control: changing the last block's
  keys gives other bits. step380's control: 32 chosen blocks run the one op and name nothing.
- **Predicted.** Inkling at 8k: -0.45 ms a row and -200 MB a row, ~-3.7 s (estimate); ~-1.3 ms a row, ~-10 s on the
  card (derived from §4.1's class ratios, not measured). Probably low: it leaves out §2.3's expands and reshapes
  (~0.14 ms a row estimated). The stop rule below stays on ~1.3 ms.
- **Qwen4.** No gain today: on main only Inkling calls `attention_partials`. An earlier version of this spec said
  Qwen4's 10 full-attention layers take the same fallback, which was wrong. R0 and R4 reach Qwen4 only once it adopts
  flash attention.
- **Kill.** A card gain under half the prediction stops the phase for a report before anything else is tried.

### R1: skip unused expert pages

- **Build.** A page whose expert is the zero block reads no `B` and runs no math:
  - `GATHER_INDEXED` gains a skip mode (index == bound). The B mover (`dm_b`) skips it.
  - T0/T1 read the same flag from the page table in L1, zero `Dst` and pack zeros, so the page's output slots hold
    zeros, not stale L1. A stale-L1 NaN times a zero weight would otherwise poison the sentinel row that the off-card
    picks read.
  - This is firmware (owner standing approval: well tested). `dm_b` is coordinated with the per-run session.
- **Oracle.** step350's per-page oracle with unused pages, plus the model agreement gates.
- **Host count.** `profile_mode::OpBytes` at Inkling's shapes; the unused pages' `B` must fall to 0.
- **ttsim gate.** Unused pages skipped bit for bit. Negative control: the skip flag ignored, so the byte count is
  unchanged and the gate fails.
- **Predicted.** -54 MB a row (Inkling, two cards; -7.2% of P). Qwen4 c256: 192 pages a card, ~128-150 used, so
  20-30% of its expert `B`.
- **Kill.** Less than half the bytes removed in the plan, or any agreement change.

### R2: one job per (expert, column block) over all its pages, `B` by column

- **Build.**
  - A job holds `A` for all of its expert's pages: BF16 `A`, or at most 2 F32 pages within the arena. It streams its
    `B` column block once.
  - `B` is read as by-column spans (`REF_L1_BY_COLUMN`), not one tile a request.
  - The deal is interleaved by expert, so the skipped pages' work spreads over units.
- **Oracle.** step350.
- **ttsim gate.** Several pages of one expert in one job, bit for bit. Negative control: a permuted page order must
  mismatch.
- **Predicted.** -54 MB a row more (`B` once a job). Fewer units read `B` here than today, so the by-column spans
  are needed to keep the rate (§2.1).
- **Kill.** Less than half of the predicted bytes, or the products' card time does not fall.

### R1 as built (2026-12-19)

Generic: the route table and the grouped product know experts, picks and shapes, no model by name.

An indexed gather's sixth row holds a skip index (`record::GATHER_INDEXED` word 5). A page whose id is at or past it
reads neither `A` nor `B`. It differs from the plan above in three ways:
- **No math is skipped.** The kernels run on what the slots hold, and the page's rows are undefined. Skipping the math
  too is compute-role firmware, not built (its worth is [below](#what-skipping-the-math-would-add)).
- **The last page is still read and computed.** Its last row is the slot every pick not on the card reads, so it must be
  a real zero. The table never fills that page.
- **Nothing reads the undefined rows** (`step381`, `step384`): the used picks' slots, the sentinel, the activation and
  the combine are bit for bit those of the layer that reads every page, with 1e30 left in the L1 slots, `Dst` and
  freed GDDR beforehand. The poison must be finite: a NaN stored as BFP8 is zero, so a NaN control proves nothing.

Experts with no zero block (one card, plain layout) name a real expert in unused pages and get no skip.

**Host counts** (`tensor::tests::skipped_pages_read_no_weights`: the jobs built at Inkling 2 Mini's shapes and at twice
its experts, on one of two cards, each gather resolved by its page's id). MB a token a layer visit over `gate`, `up` and
`down`; skewed picks are weighted `1 / rank`.

| Experts | Chunk | `B` before | `B` after, uniform / skewed | `A` before | `A` after, uniform / skewed | Bytes a unit, max / mean after |
|---|--:|--:|--:|--:|--:|--:|
| 128 | 128 | 6.72 | 4.55 / 4.76 | 0.56 | 0.38 / 0.40 | 1.85 / 1.76 |
| 128 | 256 | 4.48 | 2.27 / 2.90 | 0.37 | 0.19 / 0.24 | 1.85 / 1.45 |
| 128 | 1,024 | 2.80 | 1.36 / 1.56 | 0.23 | 0.11 / 0.13 | 1.54 / 1.35 |
| 128 | 2,048 | 2.52 | 1.28 / 1.48 | 0.21 | 0.11 / 0.12 | 1.23 / 1.07 |
| 256 | 128 | 11.20 | 8.96 / 7.70 | 0.94 | 0.75 / 0.64 | 1.87 / 1.09 |
| 256 | 256 | 6.72 | 4.51 / 4.79 | 0.56 | 0.38 / 0.40 | 1.86 / 1.75 |
| 256 | 1,024 | 3.36 | 1.74 / 1.98 | 0.28 | 0.15 / 0.17 | 1.21 / 1.06 |
| 256 | 2,048 | 2.80 | 1.38 / 1.57 | 0.23 | 0.12 / 0.13 | 1.14 / 1.01 |

- **The spread** is mostly units with no used page (64 used pages on 120 units). Used pages come first and are dealt in
  turn, so no unit has more than `ceil(used / units)` of them.
- **The last page** goes to the unit least likely to have a used one (`tensor::page_unit`): of the units with the fewest
  pages, the one whose latest page is furthest on. That is fixed by the page and unit counts. Dealt in turn like the
  rest, it landed on a unit that had a used page. Max / mean bytes a unit, and the most pages read on one, uniform /
  skewed (the most pages **computed** on a unit never changes):

  | Experts | Chunk | Max / mean, in turn | Max / mean, as dealt | Read, in turn | Read, as dealt | Computed |
  |---|--:|--:|--:|--:|--:|--:|
  | 128 | 128 | 1.85 / 1.76 | 1.85 / 1.76 | 1 / 1 | 1 / 1 | 1 |
  | 128 | 256 | 3.69 / 2.89 | **1.85 / 1.45** | 2 / 2 | **1 / 1** | 2 |
  | 128 | 1,024 | 1.54 / 1.35 | 1.54 / 1.35 | 2 / 2 | 2 / 2 | 3 |
  | 128 | 2,048 | 1.23 / 1.42 | 1.23 / **1.07** | 3 / 4 | 3 / **3** | 5 |
  | 256 | 128 | 1.87 / 2.18 | 1.87 / **1.09** | 2 / 2 | 2 / **1** | 2 |
  | 256 | 256 | 1.86 / 1.75 | 1.86 / 1.75 | 2 / 2 | 2 / 2 | 2 |
  | 256 | 1,024 | 1.81 / 1.59 | **1.21 / 1.06** | 3 / 3 | **2 / 2** | 4 |
  | 256 | 2,048 | 1.52 / 1.34 | **1.14 / 1.01** | 4 / 4 | **3 / 3** | 6 |
- **A plan does not show R1.** A capture's count reads every page id as 0 (`profile_mode::OpBytes`), so plans keep the
  old bytes. `Session::matmul_grouped_bytes` takes the ids and is the count to use.

#### What skipping the math would add

A page's three products compute for ~1.69 ms on a unit by the blocked product's fitted constants. **That is a model**,
fitted at HiFi4, the fidelity these products run at, on a wider blocked product; `step382` measures it. What counts is
the busiest unit's pages:

| Experts | Chunk | Unused pages computed, uniform / skewed | Busiest unit's pages, now | With no math on unused | Saved a visit |
|---|--:|--:|--:|--:|--:|
| 128 | 128 | 31 / 28 of 96 | 1 | 1 / 1 | 0 |
| 128 | 256 | 63 / 45 of 128 | 2 | 1 / 1 | 1.7 ms |
| 128 | 1,024 | 164 / 142 of 320 | 3 | 2 / 2 | 1.7 ms |
| 128 | 2,048 | 283 / 238 of 576 | 5 | 3 / 3 | 3.4 ms |
| 256 | 128 | 32 / 50 of 160 | 2 | 2 / 1 | 0 / 1.7 ms |
| 256 | 256 | 63 / 55 of 192 | 2 | 2 / 2 | 0 |
| 256 | 1,024 | 185 / 158 of 384 | 4 | 2 / 2 | 3.4 ms |
| 256 | 2,048 | 324 / 282 of 640 | 6 | 3 / 3 | 5.1 ms |

For Inkling's 48 visits that is ~2.6 s of an 8k prompt at 256 rows and ~0.65 s at 1,024 and 2,048, if compute binds the
busiest unit ([§4.2](#42-the-compute-term-modelled)). So it may be worth a firmware phase at those chunks, and is worth
nothing at 128. Measure a page's compute on the card first (`step382`).

### R2: merged pages lost, held runs are the next design (2026-12-19)

**Merged pages (built, then deleted).** A job over "all of an expert's pages" has a size that depends on the data, which
a captured trace cannot hold. So the table padded pages of `G` tile rows, one `BlockStream` product each. Uniform picks,
MB a token a visit, unused pages skipped:

| Experts | Chunk | `B`, `G` 1 / 2 / 4 / 8 | `A`, `G` 1 / 2 / 4 / 8 | Rows computed, `G` 1 / 2 / 4 / 8 |
|---|--:|---|---|---|
| 128 | 128 | 4.5 / 4.5 / 4.5 / 9.1 | 0.4 / 2.7 / 7.3 / 14.6 | 3,072 / 5,120 / 9,216 / 17,408 |
| 128 | 256 | 2.3 / 2.3 / 2.3 / 4.5 | 0.2 / 1.4 / 3.7 / 7.3 | 4,096 / 6,144 / 10,240 / 18,432 |
| 128 | 1,024 | 1.4 / 0.8 / 0.6 / 1.1 | 0.1 / 0.5 / 0.9 / 1.8 | 10,240 / 12,288 / 16,384 / 24,576 |
| 128 | 2,048 | 1.3 / 0.7 / 0.4 / 0.6 | 0.1 / 0.4 / 0.7 / 0.9 | 18,432 / 20,480 / 24,576 / 32,768 |
| 256 | 1,024 | 1.7 / 1.1 / 1.1 / 2.3 | 0.1 / 0.7 / 1.8 / 3.6 | 12,288 / 16,384 / 24,576 / 40,960 |
| 256 | 2,048 | 1.4 / 0.8 / 0.6 / 1.1 | 0.1 / 0.5 / 0.9 / 1.8 | 20,480 / 24,576 / 32,768 / 49,152 |

- `A` is read once a column block and the padding is computed, so the best total at 2,048 rows saves ~0.3 MB (128
  experts) of the 1.1 predicted: under the kill line.
- **The cost rule could not be trusted to choose.** Its first form took the larger of a page's read and compute at `G` 1,
  where one set of slots makes them add. Corrected, it picked `G` 2 for 128 experts at 256 and 2,048 rows and 1
  elsewhere, on modelled times alone, and at 256 rows that reads more bytes.
- **The ops around the products grow with `G`** (the page gather, the activation's `tt_chain` and the weight's `mul`,
  [R5](#r5-the-experts-activation-joined-to-their-products)): they run over every slot, the skipped pages' too. One
  visit captured on a dummy card, KB read / written a token (entries a token):

  | Chunk | `G` 1 | `G` 2 | `G` 4 | `G` 8 |
  |--:|--:|--:|--:|--:|
  | 128 | 579 / 443 (10.1) | 965 / 738 (11.1) | 1,730 / 1,328 (11.1) | 3,242 / 2,508 (10.7) |
  | 256 | 391 / 296 (3.2) | 582 / 443 (3.7) | 960 / 738 (3.5) | 1,721 / 1,328 (3.5) |
  | 1,024 | 239 / 185 (0.8) | 288 / 222 (1.0) | 383 / 295 (1.0) | 575 / 443 (1.1) |

  The combine's gathers and sums run over tokens, not slots, and do not change. **R1 leaves all of these as they were.**

**Held runs (counted, not built).** Pages stay one tile row. A unit takes `W` consecutive pages and holds all their
`A`; column blocks are the outer loop, pages the inner, and `B` is read only where a run's id changes. `A` stays at R1's
bytes, and no padding is added. `B`, MB a token a visit, uniform / skewed:

| Experts | Chunk | R1 (`W` 1) | `W` 2 | `W` 3 | `W` 4 | Busiest unit's pages, `W` 1 / 2 / 3 / 4 |
|---|--:|--:|--:|--:|--:|--:|
| 128 | 256 | 2.27 / 2.90 | 2.27 / 2.62 | 2.27 / 2.48 | 2.27 / 2.48 | 2 / 2 / 3 / 4 |
| 128 | 1,024 | 1.36 / 1.56 | 0.95 / 1.07 | 0.79 / 0.89 | 0.77 / 0.83 | 3 / 4 / 3 / 4 |
| 128 | 2,048 | 1.28 / 1.48 | 0.76 / 0.86 | 0.63 / 0.68 | 0.52 / 0.56 | 5 / 6 / 6 / 8 |
| 256 | 256 | 4.51 / 4.79 | 4.51 / 4.55 | 4.51 / 4.44 | 4.51 / 4.37 | 2 / 2 / 3 / 4 |
| 256 | 1,024 | 1.74 / 1.98 | 1.49 / 1.55 | 1.36 / 1.41 | 1.32 / 1.31 | 4 / 4 / 6 / 4 |
| 256 | 2,048 | 1.38 / 1.57 | 1.00 / 1.06 | 0.85 / 0.92 | 0.78 / 0.81 | 6 / 6 / 6 / 8 |

The bar is half the predicted saving: 54 MB a row over 48 visits is 1.13, so 0.56 MB. **At 2,048 rows `W` 4 clears it for
both** (0.76 / 0.92 and 0.60 / 0.76); `W` 3 does for 128 experts (0.65 / 0.80) and only with skew for 256 (0.53 / 0.65);
`W` 2 only with skew for 128. At 256 rows there is nothing to save.

**The bytes clear the bar; the time may not.** Runs are dealt whole, so the busiest unit gets more pages. With the fitted
constants, 128 uniform experts at 2,048 rows take 12.6 ms a visit at `W` 1, 13.0 at `W` 3 and 17.9 at `W` 4; 256 take
14.3, 13.0 and 17.9. Compute, not reads, is most of it.

Checked against the code (read, not run):
- **L1.** `gate` and `up` hold 72 `A` tiles a page, 300 KB in F32, beside a 166 KB `B` column block, in a 918 KB arena.
  `W` 2 fits; `W` 3 and 4 fit only with a BF16 `A` (152 KB a page), which changes the arithmetic (performance contract).
  `down`'s `A` is half as wide, and `W` 4 fits in F32. **So the sizes that clear the bar need BF16.**
- **The math role.** Each kernel stays today's `[1, 72, 2]` (`down` `[1, 36, 4]`) block, `K` whole in `Dst`. Only the
  order of kernels changes, so every output tile's `K` chain is the same. It needs one unpack program for each of the `W`
  `A` slots.
- **One set of `B` slots.** A read after an id change waits for the page before to finish, as every block does today.
- **The "same id" record beside skip.** `B` may stay only if the page before in the run has the same id **and was itself
  read**. The unused pages and the last page share the zero block's id, so comparing ids alone would give the last page
  stale weights, and that is the page every off-card pick reads. A run's first page always reads, at every column block.
  Word 6 of the sixth row is free for the previous page's index.
- **Ids lie 32 a tile**, and a unit holds one tile of them, so a run must not cross a tile (`W` 2 and 4 never do).

**Before building it:** measure a page's read and compute on the card (R1's run gives both), and count a deal that keeps
the busiest unit at `W` 1's pages. **Kill:** the experts' section no faster at 2,048 rows, or agreement lost to BF16 `A`.
Gates: several pages of one expert in a run, bit for bit against step350 at the same `A` format; negative controls, the
id compare without the "was read" test (the last page must differ) and a run's first page not reading.

**By-column `B`** was built and gated beside merged pages (the same bytes; reads 822 to 150 for `down` at a test shape)
and is left out of R1's change, so its card result is R1's alone. By `Layout::for_weight`'s rule `down` (72 tile columns)
is laid by column and `gate`/`up` on two cards (65 x 36 = 2,340) are not, as 2,340 is no multiple of 8 channels.

### R1b: a page's `B` read a column a request

**Design and prediction (2026-12-19). Approved for `step382` alone;** defaults and the stored layout stay as they are.
A grouped product reads its expert's `B` one 1,152 B tile a request, and computes nothing while it reads.
Once R1 leaves fewer units reading, the busiest unit's reads set a visit's time, not the card's GDDR rate.

**Measured: a page on one unit** (`step382`, run `1797717840`, card 0, HiFi4, F32 `A`, the only unit reading):

| Product | Compute, ms | Its id reads | Its `A` and `B` reads | Whole |
|---|--:|--:|--:|--:|
| `gate` or `up` (`Columns`) | 0.178 | 0.046 | 0.555 | 0.779 |
| `down` (`Rows`) | 0.188 | 0.046 | 0.500 | 0.734 |
| **A page, all three** | **0.544** | **0.137** | **1.611** | **2.292** |

- A request costs **~0.20 us** (1.611 ms over 7,776 `B` and 180 `A` tiles; ~270 cycles, W2's 248-284 a tile). That is
  5.6 GB/s. The whole page over its tiles gives ~0.295 us, but that counts the compute and the ids too.
- Reads and compute add: a job has one set of slots (why: below).
- These replace §4.2's modelled 0.43 ms of compute and 1.37 ms of reads.

**Does R1 gain little at 128-row chunks? Yes, as far as one unit's time goes.** With 128 experts the busiest unit reads
one page before and after, 2.29 ms, and all 96 pages were only 2.08 ms of card traffic. What R1 can still gain there is
less contention: 0 to 33 ms of a 662 ms chunk in the in-step model below. At 256 rows its busiest unit goes from two
pages read to one, so R1 does gain there (77-148 ms a chunk).

**How `B` lies in GDDR.** A by-column weight (`Layout::ByColumn`) holds each tile column in one run on channel
`column % 8`.

| Weight, one of two cards | Tile columns | Laid | A job's run in one channel | Requests a page, now / by column |
|---|--:|---|--:|--:|
| Inkling `gate`, `up` | 65 x 36 = 2,340 | **interleaved**: not a multiple of 8 | one tile; by column 72 tiles, 82,944 B | 2,592 / 216 each |
| Inkling `down` | 72 | by column | 36 tiles, 41,472 B | 2,592 / 216 |
| Qwen4 `gate`, `up` | 129 x 16 = 2,064 | by column | 64 tiles, 73,728 B | 1,024 / 80 each |
| Qwen4 `down` | 64 | by column | 16 tiles, 18,432 B | 1,024 / 128 |

A column is the largest run worth having, since a request carries at most 16 KiB.

**Why a page's reads and compute do not overlap (read from the code, 2026-12-19).** They are serial by construction, and
the four arms of `step382` show it: whole less compute is 1.748, 1.749, 1.749 and 1.749 ms, whatever the compute takes.
- **One set of slots.** `matmul_grouped` plans `Staging::Slots`, so its kernels carry no half and `streaming_segments`
  gives the stream a capacity of one batch. A batch is a whole job: two columns of `gate`/`up` (144 tiles), four of
  `down` (144).
- **The next job's reads wait for this job's results to be written to GDDR.** Before job `i`'s gather, B waits on
  `RELEASED i`. Where the gather's slots are known to miss the results' slots it waits only for the pack. But
  `l1_footprint` does not model `GATHER_INDEXED`, so it waits for NC's writes too. Decode's routed products have the same
  wait where they reuse a slot.
- **The compute waits for all of a job's reads.** The batch is pushed once every read has landed, not a tile at a time.
- **Between pages the unit drains:** an empty list ends the group, since the next page's `A` lands on this one's.
- So nothing of job `i + 1` is read during job `i`. No barrier stands between a page's jobs.

**Overlapping them is small and host only.** `SlotsHalf` does this for other products, but it stages `A` in each half,
and two such halves (474 KB each) do not fit. Here both sets share the held `A`:
- two sets of `B` and result slots, jobs alternating; the same pairs in the same order, so bit for bit;
- **L1 a unit: 474 -> 648 KB for `gate`/`up`, 332 -> 515 KB for `down`,** of a 918 KB arena. The plan already needs
  907 KB of it (it sizes the block with F32 slots for `B`), so no smaller arena would have done before;
- two programs a kernel instead of one, at most 192 KB of the 240 KB program cache;
- pages still drain between each other.

**What has to change:**
1. **The reader (host only).** `Mma::b_by_column` is set only for a packed `A` or `BlockStream`. Set it for a grouped
   product over a by-column `B`: the gather gets `REF_L1_BY_COLUMN`, and the kernel's pairs name the same tiles in the
   same order at the new slots. Bit for bit. It was built and gated on ttsim with R2's merged pages (`66dd7daf`, deleted
   with them).
2. **Firmware: none.** `indexed_gather` moves `B`'s first column or first row and keeps its marks, and `BSpan` takes
   both, a run starting at a row inside a column too.
3. **L1: none.** The same 144 slots of 1,152 B, in column order.
4. **The stored layout of Inkling's `gate` and `up`.** Let `Layout::for_weight` take by column where it costs at most
   1/256 more slots. Here that is four empty columns in 2,344: 332 KB a weight, 16 MB a card, 0.17%. One copy, and a
   relative bound, so it does not grow faster than the model. First list every stored weight the rule would move.
5. **The order of a page's jobs.** Every unit runs its page's jobs in the same order, and job `j` reads the same two or
   four channels on each. Started together, 65 units would share half the channels or fewer. So page `p` starts at its
   job `p` (as built; `5p mod 18`, the first draft, spreads the channels no better). Each output tile is computed as
   before. `down` reads four channels a job in step today, so this may help without the rest. The blocks are reordered
   before they are lowered (`Plan::col_runs`), so the page's first job, whichever it is, is the one that reads `A`.
6. **The ids read once a page, not once a job:** 0.137 ms a page becomes ~0.01. The slot is outside the arena, and a page
   stays on its unit.
7. **Two sets of `B` and result slots beside one `A`,** so a job is read while the one before computes (above).

**Decode gains from 4 alone.** A routed one-row product has a packed `A`, so it already reads a by-column `B` in large
requests. Inkling's routed `gate`/`up` reads one tile a request today ([per-run-overhead.md](per-run-overhead.md) §10.2:
1.23 KB an entry, 355 GB/s, 7.4 ms a step), as an interleaved weight would. At the 427-432 GB/s of its streamed products,
**~1.2 ms of a 62.5 ms step (2%)**, not measured. Qwen4's weights do not move.

**Predicted.** One page on one unit, ms (16 KiB requests at 25-45 GB/s a unit, `1796009645`):

| Today | By column | And ids once | Overlap, today's requests | All |
|--:|--:|--:|--:|--:|
| 2.29 (measured) | 0.92-1.08 | 0.79-0.95 | ~1.78 | ~0.60 |

With overlap a page takes the longer of its reads and its compute, plus a job at each product's ends. A visit lies between
two estimates:
- **Bound:** the larger of the card's traffic at 447 GB/s and the busiest unit alone. Today's unit is serial in it (2.29 ms
  a page read, 0.68 a page skipped). Where traffic is the larger, it assumes that *different* units take turns at GDDR.
- **In step:** a fluid model of eight channels where all units start together and stay together, so GDDR idles while they
  all compute. It is pessimistic, and not calibrated against a card beyond the one-unit page.

Two cards, R1 in every column, uniform picks, ms a visit, bound / in step. Inkling's chunk times assume #118's split (278
ms fixed and 3.0 ms a row). Qwen4's scale that split to its 47.76 s at 8k (`1797715424`).

| Model | Chunk | Card traffic | Today | Rotated + overlap | All changes | Saved of the chunk: rotated + overlap | All |
|---|--:|--:|--:|--:|--:|--:|--:|
| Inkling, 128 experts, 48 visits | 128 | 1.41 | 2.29 / 2.66 | 1.78 / 1.78 | 1.41 / 1.63 | 3.7 / 6.4% | **6.4 / 7.5%** |
| | 256 | 1.41 | 2.97 / 3.34 | 2.33 / 2.33 | 1.41 / 2.05 | 2.9 / 4.6% | **7.2 / 5.9%** |
| | 1,024 | 3.39 | 5.26 / 7.06 | 4.11 / 5.10 | 3.39 / 4.34 | 1.6 / 2.8% | 2.7 / 3.9% |
| | 2,048 | 6.36 | 8.24 / 12.04 | 6.44 / 8.43 | 6.36 / 8.84 | 1.3 / 2.7% | 1.4 / 2.4% |
| Qwen4, 256 experts, 40 visits | 128 | 1.18 | 1.81 / 2.52 | 1.41 / 1.80 | 1.18 / 1.34 | 2.1 / 3.9% | 3.4 / **6.3%** |
| | 256 | 1.19 | 1.81 / 2.52 | 1.41 / 1.80 | 1.19 / 1.34 | 1.4 / 2.5% | 2.1 / 4.0% |
| | 1,024 | 1.84 | 2.35 / 3.30 | 1.84 / 2.27 | 1.84 / 2.31 | 0.5 / 1.1% | 0.5 / 1.1% |
| | 2,048 | 2.93 | 3.52 / 5.15 | 2.93 / 3.58 | 2.93 / 3.55 | 0.3 / 0.9% | 0.3 / 0.9% |

- **From 1,024 rows on, rotation and overlap give nearly all of it,** with no layout change and no larger requests. Larger
  requests and the new layout matter at 128 and 256 rows.
- **Rotation is not optional with larger requests.** In step, by column without it is **slower than today**: 3.42 against
  2.66 ms at 128 rows, 15.65 against 12.04 at 2,048.
- As R3 and R4 shorten the chunk, the same ms are a larger share.

**Kill line: under 5% of a chunk at every size.** Inkling at 128 and 256 rows passes it in both estimates with every
change, and with rotation and overlap alone only in the in-step one. Qwen4 passes only at 128 rows, in step. The card
decides before the layout or a default changes.

**First on the card: step382 with 1, 64 and 120 units reading at once,** a page each, of different experts. One unit
gives the unit's limit, 120 the card's, and 64 is a 128-row chunk after R1. It prints ms a page, GB/s a unit and GB/s for
the card. Predicted ms a page (one unit: the measured page or the model; 64 and 120: in step):

| Units | Traffic | Today | Rotated | By column | + rotated | + ids once | + overlap (all) | Rotated + overlap |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 0.02 | 2.29 | 2.29 | 1.07 | 1.07 | 0.94 | 0.60 | 1.78 |
| 64 | 1.39 | 2.65 | 2.29 | 3.35 | 2.03 | 1.93 | 1.49 | 1.78 |
| 120 | 2.61 | 4.09 | 3.29 | 5.69 | 3.20 | 3.15 | 2.83 | 2.77 |

- **Kill:** at 64 units the best arm saves under 0.69 ms a page (5% of 662 ms over 48 visits).
- If rotation, or rotation and overlap, gives most of the best arm's gain, keep only that.
- If 64 units by column without rotation are no slower than today, the units do not stay in step, and the bound is the
  better estimate.

**Splitting pages over units: not built, no arm (2026-12-19, on paper).** Pages go to units in turn, so the busiest unit
may hold one more than the mean. R1 already makes most of those extra pages unused ones. The Inkling session simulated
the grouped products of an 8k prefill by page, with R1 and `step382`'s page times. Seconds, and the same as ms a visit
beside this section's bound (nothing in step):

| Rows | Its R1 | Split evenly | Two slot sets | Both | Its ms a visit: R1 / two sets / both | Here: today / rotated + overlap / all |
|---|--:|--:|--:|--:|--:|--:|
| 128 | 7.0 | 4.3 | 5.4 | 4.3 | 2.28 / 1.76 / 1.40 | 2.29 / 1.78 / 1.41 |
| 256 | 4.6 | 2.4 | 2.9 | 2.1 | 2.99 / 1.89 / 1.37 | 2.97 / 2.33 / 1.41 |
| 512 | 2.3 | 1.8 | 1.6 | 1.6 | 2.99 / 2.08 / 2.08 | 2.97 / 2.33 / 2.08 |
| 1,024 | 2.0 | 1.5 | 1.4 | 1.3 | 5.2 / 3.6 / 3.4 | 5.27 / 4.11 / 3.50 |
| 2,048 | 1.6 | 1.4 | 1.2 | 1.2 | 8.3 / 6.2 / 6.2 | 8.24 / 6.44 / 6.28 |

- **The models agree** on today's visit at every size, on two slot sets at 128 and 2,048 rows, and on the floor: its
  "both" and this section's "all" are the card's GDDR limit. They differ on two sets at 256-1,024 rows, where this one is
  0.25-0.5 ms higher. There the busiest unit also holds an unused page, charged here as ~0.55 ms of compute after the
  pages' drain.
- **Two slot sets are the main fix.** After them an even split adds 1.1 s at 128 rows, 0.8 at 256, and nearly nothing
  from 512 up.
- **Its even split is the mean, which no fixed deal reaches with R1,** since which pages are used is known only at run
  time. Each unit given a run of consecutive jobs leaves 2.05 ms at 128 rows and 2.66 at 256 without overlap, and with it
  saves 0.12 and 0.22 ms a visit: 0.4 and 0.3 s of an 8k prefill, not 1.1 and 0.8.
- **Retry if 128 or 256 rows stays the default.**

**As built (2026-12-20), reached only from `step382` and `step383`** (`tensor::GroupedReads`,
`Session::matmul_grouped_reading`; every model keeps today's reads):
- **The waits.** `l1_footprint` now models where a `GATHER_INDEXED` lands, for these gathers alone, so a job waits for the
  pack of the one before it and not for its writes. The host test `the_overlap_waits_for_every_slot_it_reuses` checks each
  gather, expanded record by record, against every slot still in use, at Inkling's shapes. It catches a footprint that
  misses a reused result slot, and a missing drain between pages.
- **L1.** The builder plans and checks the two sets. Where they do not fit it keeps one and says so once on standard error
  (an F32 `B` does not fit; BFP8 does).
- **Larger requests** (a commit of their own, so rotation and overlap can ship alone): `GroupedReads::by_column` reads a
  weight stored by column a column's piece at a time, and refuses any other weight. `step382` stores its own weights both
  ways. The layout rule (4 above) is not built: no model's stored weight changes.
- **On ttsim** every way gives today's bits, fresh and replayed, with and without skipped pages. By column the host counts
  the same bytes in fewer requests; the other ways make today's requests, and one id read a page where asked.

**Decode keeps its longer wait; what that can cost (2026-12-20, from the jobs the builder makes, not timed).** Decode's
routed products also wait for a job's results to be written, not only packed, before the next gather on the same slots.
Counted at the models' shapes, 8 picks, BFP8 experts and an F32 `A`:

| Product | Units | Jobs a unit | Waits for a write a unit, a visit | Visits a step | At most, ms a step |
|---|--:|--:|--:|--:|--:|
| Inkling `gate` and `up`, joined | 96 | 4 | 3 | 48 | 0.23 |
| Qwen4 `gate` and `up`, joined | 96 | 2 | 1 | 40 | 0.06 |
| `down`, either model | 72 / 64 | 8 parts of one product | 6 | 48 / 40 | ~0 |

- The last column takes 1.6 us a wait, an upper estimate of writing a job's one or two F32 tiles. For Inkling that is
  under 0.4% of a ~62 ms step.
- `down` is streamed over two halves, and only its last part writes results, so its other waits have no write to wait for.
- `gate` and `up` run one job at a time, so their reads also wait for the compute before them. That is separate from this
  wait, and modelling the footprint alone would not remove it.
- Nothing changes in decode here.

**Gates.** `step383` for the above; its negative control is the ids moved by one expert. `step382` checks every arm's
product on the card too. Not built: the gathers marked by column with the kernels left by row. If the layout rule is
built, for decode: step268, step280 and step310 with a
column count that is not a multiple of 8, then Inkling's two-card decode, timed and bit for bit. Mover gates only if the
firmware changes after all.

### R3: dense `B` once a chunk

- **Build.**
  - A block choice with `mb = mt` up to the L1 bound, and `A` delivered to the column owners. That is the existing
    `Reuse::Auto` `A` pull widened, or W2 multicast once its retry condition is met.
  - First, host only: the dummy plan with the forced block (`TT_MATMUL_BLOCK`) counts the bytes.
  - Then the card, product by product, against the measured choice.
- **Oracle.** The product's existing oracle; the reference contract is bit for bit.
- **ttsim gate.** `mb = mt` with pulled `A`. Negative control: a holder's stale `A` (credit skipped) must mismatch.
- **Predicted.** -96 MB a row.
- **Kill.** Any product slower than its measured choice (the D5/W2 lesson). The measured choice then stays, per
  shape.

### R4: attention fused, and its K/V read once

After R0 (full layers on flash), the two remaining parts land in this order:
1. **Items over (KV head, key block),** looping every query tile with K and V held.
2. **The band bias computed in the kernel** from relative positions. This replaces row-layout.md Phase 3; it is the
   route chosen there.

- **Oracle.** step332's composition, bit for bit under the reference contract.
- **ttsim gates.**
  - The held-K/V items, with step332's negative control.
  - In-kernel bias against the materialized bias. Negative control: an offset shifted by one must mismatch.
- **Predicted.** ~-410 MB a row (§4). The trace loses the band-bias reshapes and the composed path (trace-records'
  and row-layout's counts already name them; they are counted once, there).
- **Kill.** Each part measured alone. Less than half of its bytes in the plan stops that part.

### R5: the experts' activation joined to their products

Spec only (2026-12-19). Written against R1's pages (one tile row, `G` = 1; unused pages last and their rows undefined,
the sentinel page still computed).

**What the chains compute.** Not the page gather or the scatter back: the activation and the pick's weight, between the
`gate`/`up` products and `down` (`moe.rs` `grouped_experts`; `inkling.rs` `softcap`):

`h = 4 tanh(g / 4) · sigmoid(g) · 25 tanh(u / 25) · w`

The graph fuser cuts it into four or five runs (at most three operands, and a program must fit its slot), and the
weight is one more op. **Every run writes its result to GDDR and the next reads it back.**

| Inkling, two cards | Read MB/row | Written MB/row | Est ms/row | Fixed a chunk | 8k at c2k (est) |
|---|--:|--:|--:|--:|--:|
| Activation and weight (96 ops a chunk) | 9.8 | 7.6 | 0.040 | 15.2 ms | 0.39 s |
| Page build (`select + repack`, 48 ops) | 3.5 | 3.5 | 0.016 | 4.3 ms | 0.15 s |

- **A plane** is one `[32 P, 1,152]` F32 tensor: 14.2 MB at 128 rows. A visit moves ~12.7 planes there.
- **Most of it is padding.** A card's picks fill 17 / 25 / 40 / 44% of the slots at 128 / 256 / 1,024 / 2,048 rows.
- **On the card** the same ops took 34.5 ms of a 1,016 ms chunk (3.4%; main `88a53ca0`, `1797668322`), ~1.7x the plan.
- **Entries are not the issue:** 3.6k a row of ~620k.

**Minimum a row.** Activation: no GDDR at all if joined to its products; 3 planes (`g` and `u` read, `h` written; ~5.3
MB a row) as one op of its own. Page build: each used slot's row once, 1.8 MB a row (4 picks a token a card).

**Steps, each measured alone:**
1. **R5a, one op, its intermediates in L1.** A job runs the graph's runs one after another over its own tiles and keeps
   their results in L1. This belongs to the fuser (`fusion/dag.rs`, `sfpu::chain::plan`), so any graph cut into several
   runs gains, not only this one. ~12.7 planes to 3.
   - Predicted: ~-12 MB a row and ~-11 ms a chunk, ~-0.27 s at c2k (estimate).
   - Arithmetic: the same links in the same order, so bit for bit.
2. **R5b, unused pages skipped** in that op, as R1 skips them in the products. The sentinel page is still computed. Up
   to 56-83% of what R5a leaves. No math is saved, as in R1.
3. **R5c, a page's whole visit as one job:** `gate`, `up`, the activation and `down` on the unit that holds the page. It
   also removes the products' own writes of `g` and `u` and `down`'s read of `h`.
   - L1 at `G` = 1, F32: `x` 288 KB with `g` and `u` 144 KB each is 576 KB, then `h` 144 and the partials 288, against
     896 KB of `DATA` less the `B` stream's buffers. It looks feasible at `G` = 1 and not at larger `G`; the plan decides.

**The ends.** The page build can join `gate` and `up` if their `A` gather takes rows by index, which is row-layout.md's
`GATHER_INDEXED` by row; `x` is gathered twice then unless the pair is one job (R5c). The scatter back joins `down` if
it writes each partial to its token's row, row-layout.md's producer writes. Both stay counted there.

**Prior art.** The same epilogue on decode's routed products was built and killed (`step314_moe_epilogue`, -0.31% one
card, +0.06% two; failed-approaches). There the glue was one cheap entry; here it is 8.6 GB a chunk. Its retry condition,
the whole visit as one job, is R5c. **So R5c is gated on R5a's card result.**

- **Oracle.** The separate runs, bit for bit; the layer's bits as step384.
- **ttsim gates** (to be numbered). The joined op equals the runs at Inkling's and Qwen4's activations. Negative controls:
  a run reading the previous job's intermediate must mismatch; for R5b, finite poison in the unused pages must not reach
  the layer's result, and skipping the sentinel page must.
- **Kill.** R5a: under half the predicted bytes in the plan, or under 1% of the chunk on the card. R5c: no plan within
  L1 at `G` = 1, or under 1% beyond R5a and R5b.
- **Qwen4.** The same structure: `silu(g) · u · w`, 80 ops, 2.9 GB read and 1.9 written in a 256-row chunk, 11.3 of 312
  ms estimated. It runs as two or three ops, so R5a saves it less; R5b applies in full.

**What it does to the target** (estimate, 8k at c2k). Every figure is over 3 s:

| After | With R2's 54 MB a row | Without it |
|---|--:|--:|
| R0-R4 | 3.6 s | ~4.6 s |
| R0-R5 | ~3.2 s | ~4.2 s |
| R0-R5, and the page build gone (row-layout.md) | ~3.1 s | ~4.1 s |

**R2 decides which column.** Merged pages failed on host counts. Held runs of 4 would remove 36-44 of the 54 MB a row at
2,048 rows, but need a BF16 `A` and are not built ([R2](#r2-merged-pages-lost-held-runs-are-the-next-design-2026-12-19)).
Until they run on a card, the right column stands.

### R6: the experts' products at BF16 `A` and HiFi2

Spec only. Nothing is built until `step382` has timed a page at HiFi4 and at HiFi2.

- **Why.** §4.3: at 2,048 rows the busiest unit's arithmetic binds, 0.6-1.3 s at 8k.
- **What changes.** `A` of `gate`, `up` and `down` is stored BF16, and the three products run at HiFi2 under the performance
  contract. The reference contract keeps F32 and HiFi4.
  - The page gather (`x.select(0, pages.rows)`) writes BF16, rounded once there.
  - The activation's output, `h`, is rounded once at its pack, after the pick's weight.
  - The products' results stay F32, and so does the combine.
- **What is in the way on main** (`8df51192`).
  - `moe.rs` `grouped_experts` refuses an `x` that is not F32, as does the routed form beside it.
  - `burn-tt`'s `matmul_grouped` requires F32 on both the `Tt` and the `TtBackend` path, and declares an F32 result.
  - `tt-kernels` is ready: `Session::matmul_grouped` builds its route from the operands' formats
    (`SrcRoute::edges`), and `tensor::matmul_grouped` checks `A` against that route.
- **BF16 alone does not allow HiFi2 bit for bit.** `SrcB` takes a BF16 `A` as 6 + 1 fraction bits, and the last one is used
  only by phases 2 and 3. `full_precision_by_edges` gives BF16 x BFP8 HiFi4, and BFP8 x BFP8 HiFi2. The options:

  | `A` | Fidelity | What is lost against today |
  |---|---|---|
  | BF16 | HiFi4 | `A` rounded from 10 fraction bits to 7; no phases saved |
  | **BF16, rounded to 6 fraction bits where made** | **HiFi2** | `A` rounded once to 6 bits; HiFi2 is then exact |
  | BF16 as stored | HiFi2 | the 7th bit cut by the product: an error always toward zero |
  | BFP8 | HiFi2 | 7 bits a block of 16 sharing an exponent; half BF16's bytes again |

  The second row is the proposal. It costs the same as the third and has no bias.
- **Derived bound.** Rounding `A` to 6 fraction bits gives each element a relative error of at most 2^-7, so an output's
  error from it is at most 2^-7 x sum |a||b|, plus the accumulation's own. The gate checks this bound per output.
- **Predicted** (estimate).
  - Compute: from 1.1-1.8 to ~0.43 ms a page, where §4.2 has a tie with traffic: -0.6 to -1.3 s at 8k and 2,048 rows.
  - Traffic: `A` is 180 tiles a page (72 + 72 + 36), 0.74 MB, halved; the gathered rows and `h` are written at half.
    ~8 MB a row with 8 picks a token, ~0.15 s at 8k.
- **Agreement (ADR 0008).** Teacher-forced top-1, top-5 and logit PCC against the base model, within each model's recorded
  thresholds. Inkling and Qwen4 each need their own run: Qwen4's `experts.gate_up` and `down` are 88.8 of its 303.6 ms
  at 256 rows, so it gains too, and passing on one model says nothing about the other.
- **ttsim gate.** The grouped product at BF16 `A` and HiFi2 equals the specification model bit for bit, and stays in the
  bound against the F32 HiFi4 product. Negative control: the same operands with the 7th bit set must differ from HiFi4.
- **Kill.** `step382`'s HiFi2 page against its HiFi4 page:
  - HiFi2 saves less than a quarter of the page: fidelity is not what costs the time. The phase becomes BF16 `A` alone for
    its bytes, or a fix to the kernel.
  - HiFi4 is already under 0.45 ms: compute does not bind, and the phase is worth its ~0.15 s of traffic only.
  - Either model outside its thresholds: that model keeps F32.
- **The dense products have the same `A`.** Every dense product of Inkling's reads an F32 `A` beside its BFP8 weight, 6-14
  times over at 128 rows, so a BF16 `A` halves that share too. The form exists: `rms_norm_as` rounds a norm's output once and
  `matmul_as` reads it (the 1.7B's performance contract, and Qwen4's on `perf/qwen4-bf16-operand`). It is a second step
  of this phase, with its own agreement run, at HiFi4 unless that run also covers HiFi2.
- **It reopens R2.** Held runs of 3-4 pages (#113) did not fit L1 with an F32 `A`; a BF16 `A` is R2's retry condition.

### Coverage

| Phase | Inkling 2 Mini | Qwen4-35B-A3B |
|---|---|---|
| R1 | 128 routed experts, two cards | 256 routed experts, two cards (P = 192 at c256) |
| R2 | same | same |
| R3 | q/kv/o projections, messages, router, `row_products` | attention and DeltaNet projections, shared expert, router, hyper-connection products |
| R5 | `softcap` · `sigmoid` · `softcap` · weight, 48 visits | `silu` · `up` · weight, 40 layers |
| R0, R4 | full and sliding layers, band bias | nothing until its 10 full-attention layers adopt flash attention (no band bias; QSA's mask path). DeltaNet is its own lane |

The Qwen4 per-row table waits for the Qwen4 session's chunk-scale plans (c256 and c1k, caches 2,048 and 4,096, one
tree, main `64b37a96`). It will be added from them.

## 6. Open

- **Qwen4's per-row decomposition,** from the chunk-scale plans.
- **R0's missing ~2.9 s,** from a plan of the merged tree (R0).
- **The card's fixed cost a chunk,** assumed in §4.4: needs a run at a second chunk size.
- **The estimate's gap to the card,** compared class by class in §4.1 but not yet by model section. R0-R4's card gains are judged against
  measured time, not the estimate.
- ~~**Unused pages' `B`.**~~ They were read: R1's host count ([as built](#r1-as-built-2026-12-19)).
- **R1 on a card:** `step381` and `step384` in the smoke tier, then Inkling's and Qwen4's prefill sections before and
  after.
