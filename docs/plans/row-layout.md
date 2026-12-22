# Row layout: row-routed activations stored as rows

Status: **spec, awaiting owner approval. No card time until approved** (owner, 2026-12-19). Host-only work
(this document, host counts, dummy plans) is in scope now. Phase 0's probes are the first card work, and they wait
for approval.

Scope: generic backend (`tt-kernels`, `burn-tt`, `tt-isa`, `tt-firmware`) for every model. Evidence comes from
Inkling 2 Mini, which is on hold, and from Qwen4-35B-A3B. No model-specific path.

## 1. The finding

Every GDDR tensor is stored as 32x32 tiles of four 16x16 faces (`tt_kernels::tensor::Layout` is `Interleaved` or
`ByColumn`; both are tiles). One row of a `[t, 2304]` activation therefore lies in 72 tiles, as two face rows of
64 B each (F32; 32 B in BF16). Every step that picks, moves or writes rows by index becomes its own op, which reads
or writes 64 B face rows.

That read is the bound. A gathered 64 B face row costs ~400 cycles a unit, 25-35 GB/s over the card, whether each row
is its own `READ` or `SELECT_ROWS` expands it from 200x fewer entries (`step357_face_row_issue`, card 0, run
`1797679154`; failed-approaches row "A mover record assembling a tile from 32 rows..."). The mover's cost is
~0.33 µs an entry at any entry size (scoreboard; perf-log run `1796009645`). So bytes an entry decide the rate:

| Entry | Per unit | Card (units) | Source |
|---|--:|--:|---|
| 64 B face row | ~0.2 GB/s | 25-35 GB/s (120) | step357 `1797679154` |
| 1,152 B | 3.0-3.5 GB/s | 335-409 GB/s (120) | perf-log `1796009645` |
| 4,608 B | 10-14 GB/s | 420-484 GB/s (64) | same |
| 16 KiB | 25-45 GB/s | 410-470 GB/s (32) | same |
| whole tiles, `READ_RUN` traced | | 487-489 GB/s | scoreboard |

A row of a 2,304-wide activation is 4,608 B in BF16 and 9,216 B in F32. **Stored as a row, it is one entry at
~450 GB/s. Stored as tiles, it is 144 entries at ~30 GB/s.**

## 2. Census

Movement-only ops are those whose every merged part is one of: row gather list, resident row select, native repack,
block copy list, resident row scatter, row write list, fill-pad list, split row, BF16 bit repack. Emitters:
`tensor::gather_rows`, `index::select_rows_jobs` (`SELECT_ROWS`), `tensor::repack_many`, `tensor::copy_blocks_with`,
`index::scatter_rows_jobs` (`SCATTER_ROWS`), `tensor::write_rows`, `tensor::fill_pad`, `tensor::split_row`,
`bf16::repack_tiles`.

Columns:
- **ms, NoC entries, GB:** card profile, chip 0.
- **Trace entries:** dummy plans, top-level plus listed entries, the measure that sizes the trace and caps the chunk.

Mechanisms, the brief's (a)-(d), plus two more:
- **(a)** the consumer reads rows by index itself;
- **(b)** row-major storage, tilized on unpack;
- **(c)** the producer writes the consumer's layout;
- **(d)** irreducible here;
- **(R)** read in place: a broadcast or repeat read as a view (S1 #98 merged; R1 in review);
- **(e)** algorithmic: belongs to another lane.

### 2.1 Inkling 2 Mini

Profile `1797668322`: main `88a53ca0` with section labels, two cards, BFP8 experts, `Chunk { c: 128, len: 8320 }`,
performance contract. A replay is 1,332 ms on the card; 1,078 ms of it is covered by stamped ops (12,802 ops, 191 GB,
142.7M NoC entries).

Trace entries are given twice:
- **Main:** plan `p8k-c128` of the same tree and shape (173.8M entries).
- **Today:** plan `s8k-c128-l8448` of main + #98 + #99 + #100 + #102, which equals main `64b37a96` (92.1M entries).

| Model step | Ops | ms | NoC entries | GB | Trace main | Trace today | Mechanism |
|---|--:|--:|--:|--:|--:|--:|---|
| Broadcasts materialized (`expand`: attention combine, masks, residual and norm-weight broadcasts) | 4,676 | 216.4 | 5.05M | 6.57 | 72.0M | 27.9M | (R); the remainder (83 ops, 27.5M entries) has consumers that are not element-wise |
| attn.bias: band-bias rows selected (`float_select`, 66 B reads) | 48 | 41.1 | 22.98M | 2.96 | 0.47M | 0.52M | (b) + (a) |
| MoE dispatch: token rows into expert pages (`float_select + float_reshape`) | 48 | 39.4 | 21.57M | 2.72 | 0.46M | 0.46M | (a) + (b) |
| MoE dispatch: page tables, row scatter (`route_pages`) | 144 | 22.3 | 0.02M | 0.04 | 0.10M | 0.10M | (d): index work, 74% control |
| Reshape/transpose repacks (band bias transposes, head split/merge) | 160 | 21.6 | 5.30M | 2.31 | 47.5M | 22.3M | (c) |
| Small repacks (norm, L2 clip, split row, max) | 633 | 20.7 | 1.93M | 2.52 | 3.5M | 3.3M | (d), some (c) |
| `cat` (conv state, constant query, K/V) | 358 | 16.2 | 2.91M | 0.76 | 3.6M | 3.6M | (c) |
| MoE combine: expert outputs selected back to tokens | 336 | 13.6 | 6.19M | 0.40 | 0.39M | 0.39M | (a) + (b) |
| KV cache write (`scatter_nd`) | 96 | 9.3 | 0.18M | 0.38 | 1.5M | 1.5M | (c) |
| Other row selects | 61 | 2.5 | 0.31M | 0.05 | 0.05M | 0.05M | (d) |
| **Movement total** | **6,560** | **403.1** | **66.4M (46.6%)** | **18.7** | **129.5M (74.5%)** | **60.1M (65.3%)** | |

The row selects split by size. The 48 band-bias selects (40 sliding and 8 full visits) are 41.1 ms; the 336 combine
selects are 13.6 ms. The rest are small.

By mechanism, on the measured chunk. The 8k figures are the per-token cost times 8,192 tokens; movement grows with
rows, not chunks, so they hold at any chunk size.

| Mechanism | ms a chunk | Share of the replay | NoC entries | Trace entries today | At 8k |
|---|--:|--:|--:|--:|--:|
| (R) read in place | 216.4 | 16.2% | 3.5% | 27.9M (30%) | 13.8 s, mostly already removed on main |
| (a)+(b) row layout | 94.1 | 7.1% | 35.6% | 1.4M | **6.0 s** |
| (c) producer writes the consumer's layout | 47.1 | 3.5% | 5.9% | 27.4M (30%) | 3.0 s |
| (d) irreducible here | 45.5 | 3.4% | 1.6% | 3.4M | 2.9 s |

### 2.2 Qwen4-35B-A3B

Profile `1797605275`: four layers, `Chunk { c: 512, len: 512 }`, 248.7 ms covered. Movement-only ops are 310 ops,
122.7 ms (49.3%), 57.3% of NoC entries, at 41 GB/s. Plan `sec-qwen4-c256` (40 layers, 256-row chunks) puts 62.0% of
trace entries in movement-only ops. The model steps come from that plan's section tags (Qwen4 session).

| Model step | Ops | ms | NoC entries | GB | Mechanism |
|---|--:|--:|--:|--:|---|
| Rows selected: MoE combine (most), dispatch, router top-k, PLE | 39 | 36.6 | 2.04M | 0.16 | (a) + (b) |
| DeltaNet per-token products: single token rows gathered (`deltanet.rule`) | 45 | 26.6 | 3.45M | 0.66 | (e) chunkwise delta rule (Qwen4 lane); (b) would make each row one read |
| `cat`: hyper-connection streams (`hyper.rs:65`, `:168`), conv window | 61 | 12.3 | 0.54M | 1.05 | (c) |
| MoE dispatch: page tables, row scatter | 12 | 12.1 | 0.01M | 0.01 | (d) |
| MoE dispatch: token rows into expert pages | 4 | 10.0 | 6.39M | 0.81 | (a) + (b) |
| Reshape repacks: DeltaNet heads in and out | 23 | 8.6 | 0.68M | 0.95 | (c) |
| Small repacks (mul, split row, sum) | 56 | 7.7 | 0.63M | 0.78 | (d) |
| Broadcasts materialized | 57 | 3.4 | 0.57M | 0.16 | (R) |
| Norm over a head-split view, materialized first | 7 | 3.0 | 0.27M | 0.35 | (c) or (R) |
| q/k heads repeated to v heads (`repeat_dim`) | 6 | 2.5 | 0.80M | 0.10 | (R) |

By mechanism: (a)+(b) 46.6 ms (18.7% of the chunk; 31.4% of NoC entries), (c) 23.8 ms (9.6%), (e) 26.6 ms (10.7%),
(d) 19.8 ms (7.9%), (R) 5.9 ms (2.4%).

Scaled by ten to 40 layers (the four-layer stack keeps the 3:1 DeltaNet-to-attention ratio), (a)+(b) is 0.91 ms a
token: **7.5 s at 8k**.

### 2.3 What the census says

- **Row layout is necessary for M2 in both models.** M2 is 8k tokens in 3 s, ~0.37 ms a token for everything. Today
  the row-routed steps alone cost 0.73 ms a token (Inkling) and 0.91 ms a token (Qwen4). Their cost grows with rows,
  so a bigger chunk does not shrink it.
- **Two different problems.** Row layout attacks time and NoC entries: dispatch, combine and bias selects are a third
  of all NoC entries, read at 30 GB/s. Trace size, which caps the chunk, comes from (R) and (c): listed expands and
  repacks are 60% of today's trace entries.
- **Expected effect on trace size.** Phases 4 and 5 below take today's 719k entries a row (c128 at 8,448) to ~330k.
  Today's Inkling numbers to compare with:
  - c256 at 8,448 captures on main;
  - the trace-GDDR bound is 16.2 GB / (entries a row × 32.4 B);
  - the channel-0 contiguity wall is the Qwen4 session's.
- **Not in scope.** Compute ops over-read: 162 GB moved against ~28 GB needed in this chunk. That is weight
  re-streaming at 128-row chunks and the grouped product's reads (#99), which chunk size attacks.

## 3. Hardware

Row-major storage pays only if tiles can be made from row-major data in L1 cheaply. With tiles at the destination, a
contiguous source row still splits into 64 B writes. That is why R2 was killed and why this spec does not assemble
tiles with the NoC.

| Capability | Blackhole evidence | tt-isa | Firmware | ttsim | Silicon | Verdict |
|---|---|---|---|---|---|---|
| Unpack tileize, F32 into `Dst` | `UNPACR_Regular.md` (Blackhole points to the Wormhole page, which has Blackhole branches); `THCON_SEC0_REG2_Tileize_mode` (`vendor/cfg_defines.h:3283`), `Shift_amount_cntx0..2` (:3322-3341) | `tt_isa::unpacker::stage_tileize` (unpacker.rs:64) | builder `datapath::unpack_tileize_config` (datapath.rs:1216), test programs only | yes (step113) | step113 passed on card 0; no rate | **verified for correctness** |
| Unpack tileize, BF16 into `SrcA` in face order | same page; the "BH fast tilize" `SrcA` row wrap (`Row &= 63`, line 417) | field yes, builder F32 only | no | not gated | no | **UNVERIFIED** |
| Packer untilize (`PCK0_ADDR_CTRL_XY_REG_1_Ystride` with a `Flush` a row) | Wormhole tree only (`Packers/OutputAddressGenerator.md`) | fields yes, always 0 (datapath.rs:340) | no | not tested; BF16 pack mode `0x105` refused | no | **UNVERIFIED** |
| Mover `TILIZE` / `UNTILIZE` (`dm::op` 0x22/0x23) | software on B | yes | yes, F32 (`tile_layout`, mover.rs:2018) | step58 | ~2.6 µs a 4 KB tile (~1.6 GB/s a unit) | **verified, slow** |
| Plain `op::READ` of N contiguous bytes | | `MAX_REQUEST_BYTES` 16 KiB (noc.rs:534) | yes | yes | see §1 | **verified** |

Unpack tileize constraints (`UNPACR_Regular.md`, Blackhole branches):
- **Row width.** 32 datums for 2- and 4-byte formats (64 B BF16, 128 B F32), 16 for 1-byte formats.
- **Row stride.** `cntx0<<4 | cntx1<<8 | cntx2<<12` bytes: a multiple of 16 B, at most 65,520 B. That allows rows up
  to 32,760 BF16 or 16,380 F32 datums staged in L1.
- **Alignment.** The input start must be 16 B aligned.
- **Modes.** No compressed input and no upsampling. BFP2/4 are UB. BFP8's shared exponents do not follow the stride,
  so the Rows layout is BF16 or F32 only. Weights stay tiles.
- **Output order.** Rows land in order: input row r becomes two consecutive 16-datum rows. That is a row-major 32x32
  block, not face order. Element-wise and SFPU ops do not care; a matmul's `SrcA` does.
- **Rate.** Documented at the fastest fetch (`DiscontiguousInputRows` always wants x4). Never measured.

GDDR to L1 reads need congruence mod 64 (`tt_isa::dram::ALIGN`). A Rows tensor's row pitch is therefore padded to a
multiple of 64 B: 2,304 datums is already 4,608 / 9,216 B.

## 4. Earlier attempts

| Attempt | Result | Why killed | This spec |
|---|---|---|---|
| R2: a mover record assembling a tile from 32 rows (step357, `1797679154`, PR #97) | 25-35 GB/s; 400 cycles a face row | the 64 B NoC read is the bound | reads whole row segments (≥ 1 KB). Never assembles from 64 B pieces over the NoC |
| D5: device tilize by the mover (hardware-coverage, perf-log 2026-10-03) | ~2.6 µs a tile, slower than host tilize | host tilize was faster for host data | retry condition met: "only with an unpacker tilize, or rows read straight from the caller's memory". Here the rows come from GDDR, and Phase 0 measures the unpacker |
| RMSNorm row groups (failed-approaches) | 128 entries of 256-1,024 B at ~0.33 µs each | entries too small | rows ≥ 4 KB; segments no smaller than 1 KB |
| E1 strided face-row pieces | ~430 ns a piece | per-piece cost | same lesson: no small pieces |
| Cat product from packed twins | mid-tile seams became face-row runs | seams | (c) cats only at tile-aligned seams; others keep today's path |
| R1 / S1 read in place (#98 merged, R1 in review) | prefill -12.7% (R1, 8k) | kept | (R) here; Phase 5 extends it to non-element-wise consumers |
| Producers writing their consumer's layout (compute-bound-prefill Q12, item 5; step357's prescription) | not built | named as the later lever | Phase 4 |

`dataflow-compiler.md` X9 ("every GDDR operand is row-major tiles", storage chosen for the consumer) was about
weights. ADRs 0003-0006 say nothing about activation layout, so this spec needs no ADR change. A short ADR 0009
records the decision if Phase 1 lands.

## 5. Design

### 5.1 The layout attribute

`tt_kernels::tensor::Layout` gains `Rows { pitch }`. Row `r` is `pitch` contiguous bytes; `pitch` is
`cols × elem` rounded up to 64 B. Element types are F32 and BF16 only; `Packed(Bfp*)` is refused with a typed error.

Placement:
- **Channels.** Rows are dealt to channels in bands: rows `[32k, 32k+32)` on `channels[k % n]`. A 32-row page is then
  one channel's contiguous run (a single entry up to 16 KiB per row), and the banding keeps the SYS-1419 NoC endpoint
  ownership rule per channel.
- **Padding.** `Pad` applies per row tail, beyond `cols`, and to rows past `rows` in the last band.

Who decides: **the consumer, per edge.** A producer writes tiles unless every consumer of its output asks for rows.
Asking for rows happens when the consumer is:
- a row-indexed read (`select` dim 0, `gather_nd`, a grouped product's `A` by index);
- a row-indexed write (`scatter_nd` assign, the combine);
- a band read (the band bias).

A consumer that wants tiles from a Rows tensor reads it with an unpack tileize (Phase 0), or with a one-op conversion.
Conversion is rare by construction: the layout is chosen so that it isn't needed.

### 5.2 Carrying the layout

- **`burn-tt`.** The storage keeps a `Layout` beside `StorageFormat`. `views::Strided` over a Rows tensor:
  - row-axis slices, selects and permutations stay views (a row list);
  - a column-axis slice is a pitch offset;
  - anything else materializes to tiles.
- **Routing.**
  - `float_select` / `gather_nd` on dim 0 of a Rows tensor become a row read (5.3);
  - `scatter_nd` Assign of whole rows becomes a row write;
  - element-wise ops on a Rows input read it tilized on unpack (Phase 0) or convert once.
- **The plan pass.** The layout is decided at capture. The trace's planned layouts are fixed per op, and the dummy
  plan reports Rows tensors and conversions so a change can be counted before card time.

### 5.3 Mover records

Existing records are reused where they fit:
- **A contiguous run of rows** (a page band): plain `op::READ` / `WRITE`, up to 16 KiB an entry. A 32-row band of a
  2,304 F32 tensor is 18 entries of 16 KiB.
- **`SELECT_ROWS` on a Rows table: a new mode flag.** Per index, one `READ` of `pitch` bytes (or of a column segment)
  instead of two 64 B face-row reads a tile column. The index source is unchanged: I32 in L1 (device tensor).
- **`SCATTER_ROWS` on a Rows destination.** Per index, one `WRITE` of `pitch` bytes. The flag already special-cases
  32 consecutive indices; a Rows target makes every index one entry.
- **`GATHER_INDEXED` with `A` by row index: a new mode, for the grouped product.** The page table (32 token indices a
  page) is read from L1. Each token's row is one `READ` into the A staging buffer as a 32 x K row-major block. T0
  unpacks it with tileize.

Each new mode gets a ttsim refusal test before silicon (AGENTS.md), and `step172`/`step173` cover `mover.rs`.

### 5.4 Tiles from rows on the core

T0 stages the 32 x K block in L1 and unpacks it with tileize: `RowStride = pitch`, 32 rows a call, into `SrcA` for a
product, or `Dst` for element-wise ops. Phase 0 decides which of three paths holds:

1. **BF16/F32 tileize into `SrcA` in face order** (the "fast tilize" `SrcA` path). The best case: no extra pass.
2. **Tileize into `Dst`, then pack a face-ordered tile to L1 for the product** (datacopy). One extra unpack-math-pack
   per tile, all on the core.
3. **Fallback: mover `TILIZE`** (F32 verified, BF16 new). ~1.6 GB/s a unit. Still 5-7x the face-row path, but it
   takes B's time.

Rows out of a product (the combine) use the packer untilize if Phase 0 verifies it, else mover `UNTILIZE` before
`WRITE`.

### 5.5 Effect on trace entries and the chunk

Row reads replace listed face-row entries: a resident select of 128 rows is one record, not a list. The
trace-entry savings come mostly from Phases 4-5 ((c), (R)), not from row layout. Projection from today's plan
(c128 at 8,448, 92.1M):
- removing the remaining expands' 27.9M and the reshape repacks' 22.3M leaves ~41.9M (~330k a row, from 719k);
- at the trace-GDDR bound (16.2 GB / (e x 32.4 B)) that is ~1,500 rows a chunk;
- the contiguity wall (one unit's stream on one channel) is the separate cap, and the Qwen4 session is fixing it.

## 6. Phases

The order is by measured gain per unit of risk. Each phase has an oracle, a ttsim gate with a negative control, a
predicted gain and a kill line. The gates take numbers from my range:
- 361: Phase 2's combine from a `down` written as dense rows (`step361_rows_combine`);
- 367: Phase 0;
- 368: Phase 1;
- 369: Phase 2;
- 364/365 stay reserved for attention TP.

Phases 3-5 ask for numbers when they start.

### Phase 0: tiles from rows on the core (hardware; card time needs approval)

- **Build.** `datapath::unpack_tileize_config` for BF16 and F32 into `SrcA` and into `Dst`. A probe product
  `[32, K] (rows in L1) @ [K, 32]` and a probe element-wise op.
- **Oracle.** Host tilize plus the existing product and element-wise oracles, bit for bit (reference contract).
- **ttsim gate `step367_unpack_tilize`.**
  - Cases: F32 and BF16; pitches of 4,608, 9,216 and 65,520 B; a pitch that is not 16 B aligned is refused.
  - Negative control: the same program with `Tileize_mode` off must mismatch.
  - If ttsim does not model a path (BF16 into `SrcA`, packer `Ystride`), the gate says so and a divergence entry is
    written.
- **Silicon.** An isolated probe on card 0, after its ttsim refusal checks, measures:
  - cycles a tile for each path against a normal unpack;
  - a packer untilize probe of the same shape.
- **Predicted.** Path 1 or 2 at ≥ 0.5x a normal tile unpack.
- **Kill line.** If no BF16 path gives face order and the `Dst` datacopy path costs more than 2x a normal unpack,
  Phase 1 uses mover `TILIZE` (path 3) and its predicted gain drops by half. If path 3's cost on the dispatch shape
  exceeds the face-row gather's, row layout stops at Phase 0 and goes to failed-approaches.

- **Result (2026-12-22, card 0, runs 1797901562 and 1797901747).** Path 2's load holds, path 1 does not:
  - tileize into `Dst` is bit for bit for FP32 and BF16 (BF16 silicon-only: ttsim refuses it), and costs 1.00x a plain
    unpack for FP32 and 1.38x for BF16 (57.0 and 56.1 cycles a tile), under the 2x kill line;
  - into `SrcA` the block lands row-major, and a one-row `MOVA2D` reorder to face order failed past row 8 (not
    diagnosed), so there is no `SrcA` face-order path;
  - the packer's side (`step369_pack_rows`, the same day): a tileized `Dst` block packs to face order at 0.59x a plain
    pack, and the packer untilizes a tile to rows at a pitch at 1.18x (output `Ystride`, the Wormhole page's Blackhole
    branch; silicon-only).
  - So the combine (Phase 2) loads rows into `Dst` by tileize, adds on the SFPU and packs face order; a product writes
    rows through the packer untilize; numbers in `silicon-operating-notes.md`.

### Phase 1: MoE dispatch by row index ((a)+(b), the biggest slice in both models)

- **Build.**
  - `Layout::Rows` in `tt-kernels` (5.1).
  - The `GATHER_INDEXED` A-by-row mode (5.3).
  - The routed hidden (the MoE input after its norm) is written as Rows, converted from tiles by mover `UNTILIZE`
    (F32, verified) or by the packer (Phase 0).
  - `matmul_grouped` reads `A` per page from the page table with no dispatch op. The page table that `route_pages`
    builds is unchanged.
- **Oracle.** The grouped product against each page's plain product with host-gathered `A` (step350's oracle), and
  the model's agreement gates (step278, `silicon_tp_inkling`, Qwen4's).
- **Gates.**
  - ttsim `step361_rows_layout`: tiles to Rows and back, bit for bit. Negative control: pitch 0 refused, wrong band
    channel detected.
  - ttsim `step368_rows_dispatch`: grouped product from a Rows `A` by index equals step350's oracle. Negative control:
    a permuted page table must mismatch.
- **Predicted.**
  - Inkling: the dispatch select's 39.4 ms a chunk goes. Conversion costs ~0.05 ms a visit (16 units x 18 tiles x
    2.6 µs), 2.4 ms a chunk; A reads add ~0.5 ms. Net ~-36 ms a chunk (-2.7% of the replay; ~-2.3 s at 8k), and
    -21.6M NoC entries (-15%).
  - Qwen4 (four layers, 512 rows): -10.0 ms a chunk (-4%).
- **Kill line.** On the card, if dispatch plus `experts.gate_up` falls by less than half the prediction (18 ms a
  chunk at Inkling's c128), measure why before Phase 2. If the reason is the core tilize, revert to Phase 0's verdict.
- **Built instead, smaller (2026-12-21, owner's approval of the card test):** no `Layout::Rows` and no change to
  `matmul_grouped`. A row select whose rows are picked four times or more (`tt_kernels::index::dense_pays`) runs
  through a dense copy of its table: the mover reads each pick's row in one piece (`record::SELECT_ROWS_DENSE`, one read
  of `cols x 128` bytes where face rows took two 64-byte reads a tile column) and lays the block out as tiles
  (`op::TILIZE`). Unused page slots name the tokens in turn, not token 0, so no two channels carry the empty slots'
  reads. Gate `step368_dense_select`. Qwen4, four layers, 256-row chunks: 8k prefill -5.0% (log, "the MoE dispatch reads
  each pick's row in one piece"). Phase 1's full form (no dispatch op at all) stays open.
- **The dense copy built on the core (2026-12-22, kept; card 0).** The copy behind every dense
  select (`Session::dense_rows`) wrote 64-byte face rows and read each source tile about 8 times: at Qwen4's 1,024-row
  chunk 131,072 writes, 74 MB read for 8 MB of `x`, 0.55 ms a layer-chunk against a 0.16 ms bytes floor (NC-bound).
  Now (`index::dense_rows_jobs`, the table's layout unchanged) each unit's run of the table's tiles is cut into blocks
  of up to 16 tile columns within one slot; B reads a block's tiles once each, they are laid out as 32 row-major rows
  of `128 w` bytes on the unit, and NC writes each row's piece of its slot in one write (up to 2 KB). On the card a copy
  kernel lays them out (`index::DenseBuild::Packer`: T0 unpacks each tile into `Dst`, T2 packs it untilized,
  `datapath::pack_rows_untilized`); on ttsim, which refuses the packer untilize, B's `UNTILIZE` does
  (`DenseBuild::Mover`), with the same lists entry for entry otherwise. Two halves of 16 columns take 264,320 B of a
  unit's arena, under the face-row copy's 64 staged slots (266,240 B). Gates: `step368_dense_select`
  (the table against the host's layout on each build, a shifted-column control, Inkling's dispatch shapes), the host
  test `dense_rows_lists_put_every_datum_once_in_today_s_place`, census `dense_rows_census`.
  - **Card (2026-12-22).** `step368_dense_select` on card 0, the isolated probe and every arm, step413's dense-table
    arms included (runs `1797947860`-`1797947938`). Qwen4, four layers, 1,024-row chunks, profiled A B B A on card 0 against stage 3, the
    same tokens: the chunk replay 144.6 -> 142.2 ms (**-1.66%**, filed -1.2 to -1.4, kill under -1.0: kept); the
    dispatch's copy 0.548 -> 0.081 ms a layer-chunk (writes 131,072 -> 7,680; busiest NC 1,195 -> 98), attention's
    index select, which takes the same copy, 0.145 -> 0.052
    ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-dense-copy-built-on-the-core-four-layers-kept-2026-12-22-card-0)).

### Phase 2: MoE combine as row writes ((a)+(b))

- **Build.**
  - The down product's writer emits each (page, slot) output row to its (token, pick) row of a Rows `[t·k, H]`
    buffer: unique slots, no atomics.
  - The weighted sum over picks reads that buffer with unpack tileize, as a product with a `[t, t·k]` 0/1 selection
    matrix scaled by the routing weights. 32 rows hold 32/k tokens.
- **Oracle.** The composed combine (select, multiply, sum) on the host.
- **ttsim gate `step369_rows_combine`.** Negative control: a swapped pick index must mismatch.
- **Predicted.** Inkling -13.6 ms a chunk (-1.0%) plus the down product's `float_select` repack share; Qwen4
  -25-30 ms (most of its 36.6 ms of selects).
- **Kill line.** < 50% of the prediction.

- **Built, smaller (2026-12-22; stages 1-2, measured below):** no `[t·k, H]` buffer and no selection
  product. `down` (the grouped product, `tensor::matmul_grouped` with `dense`) writes its result as
  Phase 1's dense rows (`index::dense_rows_jobs`' layout, a slot of 1,024 datums for every 32 tile
  columns of a row), and the combine picks each token's rows from them with no copy
  (`Session::select_dense`, `index::select_dense_jobs`), then adds them in pick order as before: the
  same bits. The product's reads are unchanged entry for entry; only its pack and its writes differ
  (`tensor::RowsWrite`):
  - on the card the pack role packs a run's tile row with the packer untilize
    (`matmul::PackLayout::Rows`, `datapath::pack_rows_untilized_body` a tile, its first row's
    address set a tile) as 32 row-major rows, and NC writes each row's piece of a slot in one write
    (32 writes a run of up to 32 tile columns; a run crossing a slot, two);
  - ttsim refuses the untilize (divergence rows 111, 112), so on a simulated transport the kernel
    packs tiles as ever and NC writes each tile's rows as face rows (64 writes a tile): the same
    bytes in the same places, the ttsim gate's form and the card's cross-check.
  - burn-tt: `matmul_grouped_dense`, `select_dense`, `DenseRows`; tt-models: `grouped_experts` on
    one card's experts (not the halves' oracle, not two cards: those keep the tiled `down` and face-row
    selects), `moe::probe_dense_combine` to compare.
  - Face rows' 64 writes a tile do not fit a packet beside a 12-wide run's reads, so that writer
    narrows the runs to 4 tile columns (`tensor::FACE_ROWS_RUN`; the same datums, `K` whole).
  - Entries on the busiest of 120 units, a Qwen4 layer chunk (`t` 1,024, `k` 8, `H` 2,048, 512
    pages; host lists, records expanded, `tensor::tests::combine_entry_census`): today's eight
    face-row selects 11,272 on B, 176 on NC; the eight dense selects 784 on B (528 reads of up to
    2 KB, 256 tilizes), 256 on NC. `down` keeps B's 5,230; NC goes from 320 tile writes to 1,120
    row writes with the untilize (224 a page: a 12-wide run's 32 rows, 64 where it crosses a slot),
    20,480 with face rows (ttsim's).
  - Gate `step361_rows_combine` (ttsim: the face-row writer against today's combine and the host,
    a swapped pick as negative control; silicon arms ignored until run), and the host check of both
    writers' lists, `tt-kernels` `dense_rows_writes_put_each_row_in_its_slot`.
  - **Card (2026-12-22).** `step361_rows_combine` on card 0, all six arms (runs `1797922304`-`1797922311`): the
    untilize inside a product's pack role works on silicon. Qwen4, four layers, 1,024-row chunks, profiled A B B A
    on card 1, the same tokens: the chunk replay 151.4 -> 148.5 ms (**-1.99%**, filed -2.8 to -3.8%, kill under
    -1.4%: kept); the combine 2.51 -> 1.47 ms a layer-chunk (selects ~245 -> ~114 us each), `down` 1.57 -> 1.89 ms.
    `down` is bound by its bytes, and its row pieces of ~1.5 KB land slower than 4 KB tiles (busiest NC 156 -> 1,185
    entries, kernels +35 us of the +0.33 ms). A select's slowest unit works 114 us against a best of 4.7 us: B's
    software tilize and a 43% uneven deal ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-moe-combine-from-a-down-written-as-dense-rows-four-layers-kept-2026-12-22-card-1)).
- **Stage 3, built and kept (2026-12-22; card 0):** the combine as one op, `Session::combine_dense`
  (`tensor::combine_dense_jobs`; burn-tt `combine_dense(&DenseRows, picks [t, k] Int)`; `grouped_experts`' dense branch
  calls it in place of the eight selects and seven adds, no knob). Filed: the combine 1.47 -> 0.45-0.60 ms a
  layer-chunk, the fused op 0.22-0.35 ms (bytes floor ~0.15 ms: 67 MB of row reads, 8.4 MB written), -2.3 to -2.7% of
  the 4L chunk replay; kill under -1.0%, the op over 0.6 ms, or not bit for bit.
  - A block is 32 tokens by up to `w` tile columns inside one dense slot. B reads the tokens' index tile, lays each
    pick's column out as a row (two `COPY_WORDS` of 16 indices a pick: `SELECT_ROWS` reads its indices along a row),
    then each pick's 32 rows in one read a row (`SELECT_ROWS_DENSE`) into that pick's row-major block (pitch `w 128`
    bytes). A ragged last tile row's padding rows are read from the session's zeroed tile, so the sum's padding rows
    are `+0.0`, as a select's.
  - The kernel, a tile column at a time: T0 tileizes pick 0 into the sum's `Dst` rows (a copy: `-0.0` and NaN
    payloads kept) and each later pick into the pick's rows (`datapath::unpack_tileize_block_to_dst`); T1 adds each
    later pick in pick order with `kind::ADD`'s own program, the sum the first operand (`sfpu::ops::add_code_at`,
    instruction for instruction `code_for(kind::ADD)` at other rows: `add_at_is_code_for_add`); T2 packs the sum in
    face order (`datapath::pack_face_order_body`). Semaphores: `free` (T2 -> T0), `unpacked` (T0 -> T1), `pick free`
    (T1 -> T0), `computed` (T1 -> T2); NC writes the block's tiles.
  - Two halves of L1, double-buffered, the widest `w` that fits (`combine_width`): for `k` 8, `w` 12, 451,520 B a half,
    903,040 of the arena's 917,504 a unit. The deal: the output's tiles split as evenly as integer division allows
    (`runs`), each unit's run cut at tile rows and slots, then into near-equal blocks of at most `w`.
  - Entries on the busiest of 120 units, the Qwen4 layer chunk (`combine_entry_census`): B 819 (771 reads of up to
    1.5 KB, 48 `COPY_WORDS`), NC 18 writes; against stage 1-2's eight dense selects' 784 on B (528 reads, 256 software
    tilizes) and 256 on NC, before the seven adds. 264 blocks; the busiest unit has three (a run crossing a tile row
    or a slot), 257 reads each whatever its width.
  - Gate `step413_combine_dense`: against today's combine (dense selects and `kind::ADD` in pick order) and the host
    (the SFPU interpreter running `kind::ADD`'s program), bit for bit, F32, with signed zeros, NaNs, infinities and
    subnormals; `k` 8 at `H` 2,048, 1,056 and 64, `H` 1,000, `k` 1 and 3, `t` 5, 32, 37, 64, one unit and eight; a
    trace's replays. Negative controls: picks 1 and 2 exchanged (a non-associative sum), the unpacker's tileize off,
    the face order off, a pick at the row count or negative (`DOMAIN`), F32 picks and 33 picks refused by name.
  - **Card (2026-12-22).** `step413_combine_dense` on card 0, the isolated probe and all eight arms (runs
    `1797935051`-`1797935062`). Qwen4, four layers, 1,024-row chunks, profiled A B B A on card 0 against stages 1-2,
    the same tokens: the chunk replay 148.5 -> 144.6 ms (**-2.60%**, filed -2.3 to -2.7, kill under -1.0: kept); the
    combine 1.47 -> 0.48 ms a layer-chunk, one op where there were 18. That op is the combine fused by the trace with
    the shared expert's two products (A ran those with the last add in a 0.272 ms op of the same section), so the
    combine itself is about 0.23-0.25 ms, inside its estimate (0.22-0.35 ms); the op's 156 MB of reads are 68 MB of
    picked rows and the products' 87 MB
    ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-moe-combine-as-one-op-four-layers-kept-2026-12-22-card-0)).
  - **Next.** Not this op's deal: the busiest-unit figures belong to the fused op, and the combine itself is about
    0.23-0.25 ms of it, so balancing it is under 0.2% a layer-chunk. Next is Phase 1's full form (the dispatch without
    its `x` select, 3.81 ms of the 4L chunk).
- **`down` as whole 4 KB slot rows: killed (2026-12-22, card 0).** The pack role untilized each tile into its slot's
  L1 block at a 4 KB pitch and NC wrote each slot row once. Bit for bit (step361's silicon arms, a shifted column as
  negative control); `down` 1.870 -> 1.649 ms a layer-chunk, writes 114,688 -> 32,768, the chunk replay -0.50%: under
  the 1% line, for +212 KB of L1 a unit and six kernel variants a product. Code removed; row in
  [failed-approaches.md](../learnings/failed-approaches.md), the encoding in the silicon notes.

### Phase 3: band bias from a Rows table ((b)+(a))

- **Build.** The band bias's relative-position table is stored as Rows, offsets descending. A query row's bias over
  ascending keys is then one contiguous run. The scores add reads it tilized on unpack, replacing the select (41.1 ms)
  and its transposing reshapes (part of 21.6 ms; 22.3M trace entries today).
- **Alternative.** The bias computed in the flash kernel (Q12 (b)). Phase 0's numbers choose between them.
- **Kill line.** < 50% of 41 ms.

### Phase 4: producers write the consumer's layout ((c))

These need no new layout:
- **KV write.** Chunk starts are 32-aligned (128-row chunks; the last chunk padded), so K/V tiles are written into the
  cache at the chunk's tile offset by the projection's writer. This replaces `scatter_nd`'s rows.
- **Head split and merge at `head_dim` 128.** Tile placement by the producer's writer (`SCATTER` with a tile map), not
  a repack.
- **`cat` at tile-aligned seams.** The producer writes into its slice. This is coordinated with R3 (multi-source cat)
  in the Qwen4 session.

Predicted:
- Inkling: -47 ms a chunk (-3.5%), and -22M to -27M trace entries;
- Qwen4: -24 ms a chunk (-9.6%).

Gates per item, numbered when they start.

### Phase 5: read in place for every consumer ((R) remainder)

The 83 remaining Inkling expands (27.5M trace entries today) feed `mask_fill` or products, not element-wise ops.
Extending R1's zero-stride operand to those consumers removes them. This is coordinated with the R1 owner (Qwen4
session).

Predicted: -27.9M trace entries (30% of today's chunk trace). Time saved is to be measured; the old profile's expand
time a row was 1.69 ms/token before S1.

### Totals

| | Inkling, a 128-row chunk | Inkling at 8k | Qwen4, 4 layers, 512 rows |
|---|--:|--:|--:|
| Phases 1-3, row layout | ~-90 ms (-6.8%) | ~-5.8 s | ~-40 ms (-16%) |
| Phase 4, producers | ~-47 ms (-3.5%) | ~-3.0 s | ~-24 ms (-9.6%) |
| Phase 5, expands | to be measured | | ~-6 ms |
| Trace entries a row (today 719k) | ~330k | | |

In Inkling, the (a)+(b)+(c) movement costs 1.10 ms a token on the measured chunk. Phases 1-4 take it to ~0.08 ms
(conversions and row reads).

**This alone does not reach M2.** The (d) work stays: page-table building and small repacks, 0.36 ms a token. That is
already M2's whole budget of ~0.37 ms a token, so (d) needs its own look once this lands; `route_pages` is 74%
control time. Chunk size (the trace) and weight re-streaming remain the other terms.

## 7. Open questions

- **Phase 0's card time.** It needs the owner's approval.
- **Untilize.** Untilize on the packer is documented only for Wormhole. If it fails, combine rows go through mover
  `UNTILIZE` (F32) or a BF16 version to be written.
- **BF16 Rows.** These halve read bytes, but the BF16 repack today needs 64 B congruence tricks
  (silicon-operating-notes); Rows pitches of 64 B multiples avoid them.
- **Expand call sites** (answered, `rowcensus-c128-l8448`, main `64b37a96`). 24 expands in `attn.scores` hold 26.8M of
  the 27.9M entries. They are full-length `[24, 128, 8,448]` F32, the full-attention layers' composed path, so
  [operand-reuse.md](operand-reuse.md)'s R0 should remove them, not Phase 5. The same holds for 11.8M of the reshape
  repacks' 22.3M. Once a plan of the R0 tree confirms it, Phase 5 has ~1M entries left and is not worth building.
