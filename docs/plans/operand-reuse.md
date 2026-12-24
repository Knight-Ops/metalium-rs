# Operand reuse: a prefill chunk's per-row traffic

Status: **[R1](#r1-skip-unused-expert-pages) built, its gates passed on card 0** (`1797717840`, 2026-12-19; a prefill
before and after is not yet run). R2's merged pages lost on host counts and are deleted. R0's state is in its section.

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
  still reach the GDDR rate. It would matter once fewer units read `B`, as in R2's deal.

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

**A page's compute** is `gate`, `up` and `down` over one tile row, 7,776 tile pairs. Three values for it:

| Source | ms a page |
|---|--:|
| Peak arithmetic at HiFi2 | 0.18 |
| **Measured on other products:** kernels with every gather skipped, BF16 `A`, HiFi2 or LoFi, 52-60 ns a pair (`1794535991`) | **~0.43** |
| The blocked product's fitted constants, HiFi4 (`BLOCK_PAIR_US` 0.2) | 1.69 |

The middle one is the best guess. It is not these products: their `A` is F32 and their blocks are narrower.

**Where it binds.** A visit takes the longer of the card's traffic (447 GB/s) and the busiest unit's time, where a
page's reads (1.37 ms at 7 GB/s a unit) and its compute add, as they share one set of slots. This is after R1 and
without R2, 128 uniform experts, with the page counts of the R1 build (#113):

| Chunk | Busiest unit's pages, read / computed | Card traffic, ms a visit | Busiest unit, ms a visit at 0.18 / 0.43 / 1.69 | Unit binds above | Added to 8k at 0.18 / 0.43 / 1.69 |
|--:|--:|--:|--:|--:|--:|
| 128 | 1 / 1 | 1.41 | 1.6 / 1.8 / 3.1 | 0.05 ms a page | 0.4 / 1.2 / 5.1 s |
| 256 | 2 / 2 | 1.41 | 3.1 / 3.6 / 6.1 | always (its reads alone) | 2.6 / 3.4 / 7.2 s |
| 1,024 | 2 / 3 | 3.37 | 3.3 / 4.0 / 7.8 | 0.21 ms | 0 / 0.3 / 1.7 s |
| 2,048 | 3 / 5 | 6.37 | 5.0 / 6.3 / 12.6 | 0.45 ms | 0 / 0 / 1.2 s |

- **At 128 and 256 rows the busiest unit binds,** at any of the three values. At 256 that is the deal more than the
  arithmetic: two pages' reads alone outlast the card's traffic.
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

### 4.3 A page measured: its reads bind, not its arithmetic

`step382` on card 0 (`1797717840`, #113), one unit, a page = `gate` + `up` + `down`:

| ms a page | F32 `A`, HiFi4 (today) | F32, HiFi2 | BF16, HiFi4 | BF16, HiFi2 |
|---|--:|--:|--:|--:|
| Compute, no reads | 0.544 | 0.525 | 0.543 | 0.433 |
| Skipped, as R1 runs it | 0.681 | 0.663 | | |
| **Whole, with its reads** | **2.292** | 2.274 | | |

- **Compute is small.** §4.2's fitted 1.69 ms, and the 1.1-1.8 ms this section first took from the kernel's pair time, are both
  wrong for these products.
- **The reads are most of a page: ~0.20 us each,** (2.292 - 0.544 - 0.137 for the ids) ms over 7,956 tiles of `A` and `B`. The time
  follows the count, not the bytes: a BF16 `A` reads less and takes the same 0.779 ms (`Columns`).
- **Reads and compute add up.** The whole page less its compute is 1.748-1.749 ms in all four arms, whatever the compute
  (0.433-0.544). So on this unit they run in series, ~0.07 us of compute a weight tile beside each 0.20 us read.

§4.2's table with the measured page (read pages at 2.292 ms, skipped ones at 0.681):

| Chunk | Busiest unit's pages, read / skipped | Card traffic, ms a visit | Busiest unit, ms a visit | Added at 8k |
|--:|--:|--:|--:|--:|
| 128 | 1 / 0 | 1.41 | 2.29 | 2.7 s |
| 256 | 1 / 1 | 1.41 | 2.97 | 2.4 s |
| 1,024 | 2 / 1 | 3.37 | 5.26 | 0.7 s |
| 2,048 | 3 / 2 | 6.37 | 8.24 | **0.36 s** |

**Many units reading at once, in six other ways** (card 0, `1797732712`, HiFi4, F32 `A`, a page each; every product exact).
The timings are from branch `operand-reuse-grouped-by-column`; only reading by column, with the id once, was kept. ms a page, and the card's GB/s:

| How pages are read | 1 unit | 64 units | 120 units |
|---|--:|--:|--:|
| Today | 2.028 | 2.118 (300) | 3.484 (342) |
| Each page started at a job of its own (rotated) | 2.028 | 2.067 | 3.432 |
| Rotated, and read while the job before computes (overlapped) | 1.560 | 1.641 (387) | 3.225 (370) |
| `gate` and `up` stored by column, read up to 16 KiB a request | 0.861 | 1.683 (378) | 3.040 (392) |
| The same, rotated | 0.861 | 1.679 | 3.044 |
| The same, a page's id read once | 0.804 | 1.587 (392) | 2.914 (400) |
| All of it | 0.474 | 1.530 (407) | 2.809 (415) |

- **64 units read almost as fast as one; 120 do not.** There the card's GDDR binds, so larger requests and overlap gain less.
- **Rotation and overlap are killed** ([failed-approaches](../learnings/failed-approaches.md)). The line was set on the whole set
  before the run: 0.69 ms a page at 64 units, and it saved 0.588.
- **By column carries most of the gain alone** (-21% at 64 units, -13% at 120) with no second set of slots.

**At Qwen4's shapes** (card 0, `1797737273`, the same forms; blocks of 16 columns, two a channel, stored by column). ms a page:

| How pages are read | 1 unit | 8 | 64 | 120 | A 256-row visit, timed whole |
|---|--:|--:|--:|--:|--:|
| A tile a request, an id a job | 0.927 | 0.927 | 0.973 | 1.689 | 3.188 |
| Rotated | 0.928 | 0.928 | 0.938 | 1.551 | 2.639 |
| By column | 0.370 | 0.389 | 0.768 | 1.339 | 2.274 |
| By column, rotated | 0.371 | 0.372 | 0.707 | 1.313 | 2.031 |
| **By column, an id a page (built)** | 0.349 | 0.365 | 0.742 | 1.295 | 2.213 |

`gate` over 160 pages took 1.101 ms, against 1.027 in the model's profile (`1797728200`).

**Built 2026-12-20: a grouped product reads a weight by column wherever it is stored by column** (`tensor::matmul_grouped`,
`step383`). No option. A weight stored interleaved is read as before.
- **Who gets it:** all three of Qwen4's products, on one card and on two. Of Inkling's, `down` everywhere, and `gate` and `up` only
  in the plain one-card layout: with a zero block their columns are no multiple of 8, so they are stored interleaved.
- **What it costs: nothing counted.** The same L1 addresses, number of programs, program bytes and operand bytes, in about an
  eighth of the requests (`by_column_pages_take_the_same_l1_and_programs`).
- **Decode is untouched.** Its routed products are other code, and the grouped form starts at 32 rows.
- **On the card:** Qwen4's first four layers on card 0, a 2,040-token prefill 3.9% faster, decode +0.33%. The two runs with it differ
  by 4.4%, so the size is uncertain ([log](../learnings/performance-log.md#qwen4-35b-a3b-grouped-products-read-a-by-column-weight-by-column-four-layers-kept-2026-12-20-card-0)).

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

- **§4.5 explains the ratio,** and says which work closes it.
- **M2 is further away than §4 says.** §4's 3.6-4.6 s at 2,048 rows needs the card to meet the estimate. If it stays 2.4x
  over, the same phases leave 12-15 s. §4.1's own range, 3.9-11 s, used an older profile's split.
- **So the gap to the estimate is worth more than any phase after R4.** §4.1 names its parts: movement (3.3x, entries),
  element-wise and norms (2.2x), and ops under 1 MB (11.9x, ~37 us an op).
- **Ops under 1 MB, ranked.** They were 151 ms of a 128-row chunk (`1797668322`, before #98-#102), ~9.7 s at 8k. That is as
  much as R4 and more than R1 and R3 together. It is a cost a chunk if the op count does not grow with rows: ~0.6 s at
  2,048 rows. So larger chunks remove most of it, and it needs its own work only if chunks stay small.

### 4.5 Why the card is 2.4x the estimate: reads one by one, and a fixed cost an op

The estimate priced a unit's reads by bytes (81.4 GB/s) and counted only the entries of its own stream. A grouped product
is 2 of those on its busiest unit, and thousands of reads inside them. Two terms were missing, and are now in
`CostModel::prior`:

- **0.19 us a read** inside an entry on the op's busiest unit, plus its bytes (`step382`, §4.3), a tile or a face row alike;
- **~23.5 us an op.**

Tested on the one card profile with a plan of its own tree (`1797668322`, 12,695 of 12,802 ops joined). The read cost is
measured, not fitted; the cost an op is fitted on a random half, and these are the other half's times:

| Class | Card ms | Old estimate | With both terms | Card / new |
|---|--:|--:|--:|--:|
| Movement over 1 MB | 166.3 | 25.5 | 124.6 | **1.34** |
| Grouped products | 112.6 | 99.0 | 100.1 | 1.12 |
| Element-wise over 1 MB | 98.5 | 42.7 | 89.6 | 1.10 |
| Other products over 1 MB | 83.5 | 28.4 | 48.4 | **1.72** |
| Ops under 1 MB | 53.3 | 6.3 | 57.3 | 0.93 |
| Flash | 8.7 | 5.6 | 6.1 | 1.44 |
| **All** | **522.9** | **207.6** | **426.0** | **1.23** |

- **The read cost has a second witness.** Where a unit's reads do bind, the profile implies 0.18 us a face row (728 movement
  ops, 637k reads) and 0.16 a tile (470 element-wise ops). The products outside the experts imply 0.48: something else is in them.
- **0.295 us a read gives a closer total, and is wrong.** It is the whole page over its weight tiles, so it holds compute
  and the id reads. The sum comes to 458.7 ms (1.14x), but the error an op grows from 34% to 40%: it overprices the ops
  reads bind 1.6x (face rows), which hides what the others lack.
- **The grouped products do not test the read cost here.** All 101 wait for the card's traffic in this profile, not for their
  unit. Their compute in series (§4.3) is measured on one unit only, and is not in the prior.
- **On another tree,** nothing refitted: `64b37a96`'s 128-row chunk is 690 ms, against 782 on the card (`5918d67b`). The old
  estimate said 329.
- **Qwen4 is further off, ~1.6-1.7x low** (440 ms from an older tree's plan at a smaller cache, against 746 on the card). Not explained.
- **So ~1.1-1.2x is still missing on Inkling.** Use sums, not single ops. Every other estimate in this document is from the old
  prior.

**Chunk size, measured** (2026-12-19, R0, Inkling's first six layers, 8,192 tokens, cache 9,216, two cards, one run a size: `1797720142`,
`1797720631`, `1797721289`). The whole model is projected from the six layers, which read 8-10% low against two whole-model runs:

| Rows a chunk | Sliding layer, 8k (a chunk) | Full layer, 8k | Whole model, projected |
|--:|--:|--:|--:|
| 128 | 687 ms (10.7) | 1,302 ms | 38.4 s |
| 512 | 469 ms (29.3) | 985 ms | **26.9 s** |
| 1,024 | 459 ms (57.4) | 1,042 ms | 26.9 s |

- **One line fits all three sizes within 3.5%:** 215 ms a chunk and 2.98 ms a row for the whole model (a sliding layer 4.2 ms and 51 us a row). Two
  costs and three sizes leave one point of check. Counting the grouped products by whole pages does not fit better.
- **From 512 rows up the cost is per row.** 2,048 rows would give ~25 s (the line, not measured).
- **This section's model is too low at large chunks.** It prices 8k at 24.9 s at 1,024 rows *before* R0 (44.8 s at 128, the card 50.06). For a sliding layer
  it gives 9.8 ms against 10.7 at 128 rows and 23.3 against 29.3 at 512. Do not take a chunk-size gain from it.

**Where a sliding layer's row goes at 512 rows,** 57 us on the card. The plan is an older tree's (`stack-c512`) at a 1,024 cache, so its attention reads
1,024 keys; the ladder's reads 1,792 (`attention_sinks::window_blocks`), and the attention ops that follow the key count are scaled to that:

| | us a row |
|---|--:|
| GDDR traffic, 11.3 MB a row | 24 |
| Units' reads beyond that traffic, nearly all face rows | 12 |
| Fixed cost of 179 ops, their entries and barriers | 9 |
| Ops the model underprices, at their ratios in the 128-row profile (`1797668322`) | ~12 |

| Its bytes | MB a row | Modelled ms a layer |
|---|--:|--:|
| Expert products | 3.95 | 4.6 |
| Attention partials (K, V and the bias read) | 1.28 | 1.4 |
| **The position bias, built before them** | **1.92** | **5.2** |
| Expert pages: gather, activation, weights | 0.95 | 2.4 |
| Dense products | 1.08 | 1.6 |
| The rest: norms, element-wise, expands, repacks, combine | 2.14 | 8.1 |

- **The key count grows with the chunk:** 1,536 / 1,792 / 2,304 at 128 / 512 / 1,024 rows. That is one reason 1,024 rows gain nothing over 512.

**The underpriced ops run once a layer, and their cost is not reads:** a read costs the same in large ops as in small ones in that profile. Card against
model at 128 rows:

| Op | Card | Model | Note |
|---|--:|--:|---|
| `route_pages`' scatter of the picks | 446 us | 54 us | **on one unit**; ~0.44 us a pick, so ~1.4 s of 8k at any chunk size |
| `float_reshape + float_matmul + float_reshape`, in attention | 523 us | ~160-200 us | three merged ops: the bias's last tile move, the sink's projection and its repack. ~1.6 s of 8k in all; cause not found |
| The activation, five `tt_chain`s | 707 us | 392 us | SFPU work is not priced |
| `row_products` | 443 us | 203 us | |

- With those ratios, and the first two ops growing with rows, the 512-row layer comes to the measured 29.3 ms. Part of that is luck: the same ratios give 11.8
  ms at 128 rows, 10% too much, as the profile is of an older tree. The two ops were picked after seeing the result, so a profile at 512 rows has to
  confirm them.

**Where units work while the card's GDDR waits:**

| What the unit does | Waiting | What it reads |
|---|--:|---|
| Row selects (`float_select`: expert dispatch, combine) | 474 us a prompt row | 64-byte face rows |
| Row gathers (`broadcast/expand` of attention's scores, `float_cat`) | 290 us a prompt row | 64-byte face rows |
| Grouped products, without R1 | 0.6 / 2.8 / 0.3 / 0 / 0 s at 8k, at 128 / 256 / 512 / 1,024 / 2,048 rows | one weight tile at a time |

- **Face rows wait by count.** Dealt evenly over the same units, the selects and gathers of a 256-row chunk would still wait 208 of 240 ms. They
  need fewer or cheaper reads: [row-layout.md](row-layout.md) stores rows as rows. They are **~6 s at 8k**, before R0, which removed part of the
  row gathers.
- **Grouped products wait by the page.** A page goes whole to one unit. At 256 rows 128 pages meet 120 units, so eight units get two: that is the
  worst case, not a trend. From 1,024 rows every unit has enough pages that the card's traffic binds.

**By count, not by time (2026-12-23):** the paragraph below holds for pages a unit, but a page costs more in the grid's top rows. The fused op now
deals from the last unit, so the pages left over fall on the fastest ones: Qwen4's four-layer chunk -2.1%
([log](../learnings/performance-log.md#qwen4-35b-a3b-the-fused-moes-pages-dealt-from-the-last-unit-four-layers-kept-2026-12-23-card-0)).

**With R1 (#113)** unused pages read nothing and the used ones are dealt first, in turn. So the deal is already as even as whole pages allow, whatever
the routing. Simulated, two cards, 128 experts, top-8, `step382`'s page times, 447 GB/s; seconds of grouped products at 8k, uniform / 10% of the experts
taking 30% of the picks:

| Rows | Pages used of dealt, a card | R1 | Pages split evenly (ideal) | Reads and compute overlapped | Both |
|--:|--:|--:|--:|--:|--:|
| 128 | 64 / 64 of 96 | 7.0 / 7.0 | 4.3 / 4.3 | 5.4 / 5.4 | 4.3 / 4.3 |
| 256 | 64 / 72 of 128 | 4.6 / 4.6 | 2.4 / 2.6 | 2.9 / 2.9 | 2.1 / 2.4 |
| 512 | 95 / 86 of 192 | 2.3 / 2.3 | 1.8 / 1.7 | 1.6 / 1.5 | 1.6 / 1.4 |
| 1,024 | 160 / 161 of 320 | 2.0 / 2.0 | 1.5 / 1.5 | 1.4 / 1.4 | 1.3 / 1.3 |
| 2,048 | 289 / 302 of 576 | 1.6 / 1.6 | 1.4 / 1.4 | 1.2 / 1.3 | 1.2 / 1.3 |

- **Overlap gives nearly all of it from 512 rows.** Splitting pages is worth more only at 128 and 256 rows (1.1 and 0.5 s over overlap alone).
- **Skew hardly matters** while pages are dealt this way.
- Not in it: units slowing each other at GDDR, which makes the first three columns worse on a card.

### 4.6 Inkling's 512-row layer, by why each byte moves (2026-12-20)

The 11.3 MB a row of §4.5's table, split by cause. One sliding layer, one of two cards, 1,792 keys read. From the 512-row dummy plan (attention scaled to the window);
nothing was run. The five parts add up to the plan's total.

| Cause | MB a row today | With a layer pipeline | Floor | What removes it |
|---|--:|--:|--:|---|
| (a) Weights, first read | 1.18 | 1.15 | the same | only larger chunks |
| (b) Weights read again | 2.47 | 1.23 | 0 | unused expert pages 1.70 (R1, #113); an expert's second page 0.54; dense 0.23 (R3) |
| (c) Activations written to GDDR and read back | 6.03 | 3.7 | 0 | below |
| (d) Activations read again by many units | 0.74 | 0.44 | 0 | multicast of `A`: dense products 0.31, router 0.13, query 0.16, the experts' `x` 0.14 |
| (e) State (keys and values) | 0.89 | 0.45 | 0.02 | read once a chunk (R4): they are read ~54 times over today |
| **All** | **11.3** | **7.0** | **~1.2** | |

1 MB a row is ~0.73 s of the 8k prefill at 450 GB/s, over the 40 sliding visits. So today's traffic is ~8.2 s, a pipeline's ~5.1, and the floor ~0.85 s. The eight full layers
and all other time come on top.

**(c), the largest part, and whether it fits in L1** (896 KiB of data arena a unit, ~110 MB a card):

| What | MB a row | Size in L1 | Fits? |
|---|--:|---|---|
| The rest: norms, convolutions, gates, the combine | 2.05 | one `[512, 2304]` tensor is 4.8 MB, 40 KiB a unit | yes, several at once, if each op keeps the last one's deal |
| Position bias | 1.92 | 89 MB, ~730 KiB a unit | no: compute it in the attention kernel (R4) |
| Expert pages | 0.95 | `x` is 58 MB, ~470 KiB a unit; an activation 29 MB | only if a page stays on one unit from gather to `down` (R5) |
| Expert products' `A` and outputs | 0.45 | the same pages | the same |
| Dense products' `A` and outputs | 0.35 | 5-6 MB | yes |
| Attention's bias, query and output | 0.32 | the bias is most of it | goes with the bias |

- **Order by bytes, after #113:** position bias (1.9), the small-op chains (2.1, over ~100 ops, so also most of the fixed cost), expert pages (1.4), then keys and values (0.9).
- **Approximate:** the position bias's 1.92 also holds some repeated reads of (d)'s kind, not separated. The dense products' deals were solved from their
  bytes, all five to within 0.02 MB; the router's is a guess between two that fit. The pipeline column assumes picks spread evenly over the experts (186 of 256 pages used).

**Uneven row selects** (profile `1797668322`, card 0, 128-row chunks, before R0). A 16 MB select is cut into 160 pieces for 120 units, so 40 units do two and 80 do one:

| Select | A chunk | Busiest unit / mean, us | An even deal saves a chunk |
|---|--:|--:|--:|
| 16 MB | 40 | 555 / 364 | ~7.6 ms |
| 28 MB, 96 units in use | 48 | 820 / 649 | ~8 ms, ~14 on all 120 units |
| 107 MB | 8 | 2,489 / 2,284 | ~1.6 ms |

That is ~1.1-1.5 s of the 8k at 128 rows but ~0.3 s at 512, which has four times the pieces. Narrower pieces in `select_taps_jobs` would fix it (host only). **Low priority:**
512 rows is the target.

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

**Built 2026-12-19.** Generic: the route table and the grouped product know experts, picks and shapes, no model by name.
An indexed gather's sixth row holds a skip index (`record::GATHER_INDEXED` word 5). A page whose id is at or past it
reads neither `A` nor `B`.
- **Only reads are skipped.** The kernels run on what the slots hold, and the page's rows are undefined.
- **The last page is still read and computed.** Its last row is the slot every pick not on the card reads, so it must be
  a real zero. The table never fills that page. It goes to the unit least likely to have a used page
  (`tensor::page_unit`), fixed by the page and unit counts.
- **Nothing reads the undefined rows** (`step381`, `step384`): the used picks' slots, the sentinel, the activation and
  the combine are bit for bit those of the layer that reads every page, with 1e30 left in the L1 slots, `Dst` and
  freed GDDR beforehand. The poison must be finite: a NaN stored as BFP8 is zero, so a NaN control proves nothing.
- **Experts with no zero block** (one card, plain layout) are skipped too, since 2026-12-20
  (`route::Unused::Skipped`, `step410`). Unused pages name `E`, past the weight's `E` blocks, and the product skips
  from `E`: the last page as well, as no pick is off the card. Before, they named the last expert and read its
  weights. Four layers, 8k prefill -3.2% ([log](../learnings/performance-log.md#qwen4-35b-a3b-one-cards-unused-expert-pages-read-no-weights-four-layers-kept-2026-12-20-card-0)). Pages are dealt in turn (`page_unit`), so the busiest unit's pages read fall by
  whole rounds: 3 to 2 at 256 rows while a layer uses at most 240 of its 320 pages (real prose: 137-217).

**Host counts** (`tensor::tests::skipped_pages_read_no_weights`: the jobs built at Inkling 2 Mini's shapes and at twice
its experts, on one of two cards, each gather resolved by its page's id). MB a token a layer visit over `gate`, `up` and
`down`; skewed picks are weighted `1 / rank`.

| Experts | Chunk | `B` before | `B` after, uniform / skewed | `A` before | `A` after, uniform / skewed | Busiest unit's pages, read / computed |
|---|--:|--:|--:|--:|--:|--:|
| 128 | 128 | 6.72 | 4.55 / 4.76 | 0.56 | 0.38 / 0.40 | 1 / 1 |
| 128 | 256 | 4.48 | 2.27 / 2.90 | 0.37 | 0.19 / 0.24 | 1 / 2 |
| 128 | 1,024 | 2.80 | 1.36 / 1.56 | 0.23 | 0.11 / 0.13 | 2 / 3 |
| 128 | 2,048 | 2.52 | 1.28 / 1.48 | 0.21 | 0.11 / 0.12 | 3 / 5 |
| 256 | 128 | 11.20 | 8.96 / 7.70 | 0.94 | 0.75 / 0.64 | 2 (skewed 1) / 2 |
| 256 | 256 | 6.72 | 4.51 / 4.79 | 0.56 | 0.38 / 0.40 | 2 / 2 |
| 256 | 1,024 | 3.36 | 1.74 / 1.98 | 0.28 | 0.15 / 0.17 | 2 / 4 |
| 256 | 2,048 | 2.80 | 1.38 / 1.57 | 0.23 | 0.12 / 0.13 | 3 / 6 |

**A plan does not show R1.** A capture's count reads every page id as 0 (`profile_mode::OpBytes`), so plans keep the old
bytes. `Session::matmul_grouped_bytes` takes the ids and is the count to use.

### R2: one job per (expert, column block) over all its pages, `B` by column

**Merged pages were built and deleted (2026-12-19).** A job over "all of an expert's pages" has a size that depends on the
data, which a captured trace cannot hold, so the table padded pages of 2, 4 or 8 tile rows. On host counts they missed the
kill line ([failed-approaches](../learnings/failed-approaches.md)).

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

**R2 decides which column.** Merged pages failed, so the right column stands.

### R6: the experts' products at BF16 `A` and HiFi2

**Parked 2026-12-19 by its own kill line.** `step382` (§4.3): HiFi2 saves 3% of a page's compute with an F32 `A` and 20%
with a BF16 one, and reads are three quarters of a page. A smaller `A` does not shorten them: they cost by count. What is left
is ~0.15 s of card traffic at 8k. **Retry when** the grouped `B` is read several tiles an entry and a page's compute is then what its unit waits
for. BF16 with HiFi2 is worth 0.11 ms a page, 5% of a whole one today. The dense products' F32 `A` (last bullet) stands apart: those are read many times over, so it belongs
with R3's measurements. The spec as written before the measurement:

- **Why.** At 2,048 rows the busiest unit's arithmetic was modelled to bind, 0.6-1.3 s at 8k.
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
- **R1's card gain:** Inkling's and Qwen4's prefill sections before and after.
