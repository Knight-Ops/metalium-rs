# Slice 8: attention that scales (approved 2026-12-15)

Owner-approved spec (three crates: `tt-kernels`, `burn-tt`, `tt-models`). Proposed bit for bit; the owner
chose **flash-style** the same day (ADR 0006's performance contract allows it: "flash-style rescaling allowed,
its block size fixed per op; statistics in FP32"), and amended ADR 0006 so that a change of arithmetic may be made
for a large gain with approval, researched and written down. This file is that record. The benchmark is long
context (owner, 2026-12-15: the 56-token prompt in a 64-position cache is a toy).

## Why: what the long runs found

Baseline `1797348718` (cards 0 and 1, BFP8 experts, performance contract, chunks of 8, a 4096-position cache):

| | 64-position cache | 4096-position cache |
|---|--:|--:|
| prefill | 56 tokens 2.08 s (37 ms a token) | 4,080 tokens **280.4 s** (69 ms a token) |
| an 8-row chunk | 297 ms | **550 ms** |
| decode step, near the start | 60.4 ms | 60.4 ms |
| decode step, position ~4,080 | - | **104.9 ms** |
| build (load, warm-up, captures) | ~2.5 min | **22.5 min** |

Profile `1797356496` (same, a short prompt in the 4096 cache so every step and chunk runs the 4096 traces):

- **The fused attention op refuses long caches.** `burn_tt::attention_sinks` (`tt_kernels::attention`,
  `Softmax::BiasSink`) keeps a head's whole `K`, `V`, scores and bias in L1 and its gather in one list
  (`fits_with`: `2 m kt + m (2 nt + 2) + 16 <= LIST_MAX` = 512; at 4096, `nt` 128, 814). Past that the model's
  Burn composition runs, ~12 ops a visit.
- **Decode, a visit:** attention ~970 us of ~2,110 (46 ms of the step). The composition widens the whole BF16
  `K` and `V` to F32 every step (34 MB written a visit), passes over `[24, 32, 4096]` scores six times (mask,
  max, sub-exp, sum, div), gathers the bias a row a position, and the 40 sliding visits work over all 4096
  positions for their 1024. Floor: ~35 us a full visit (16 MB of cache), ~9 us a sliding one.
- **Chunk, a visit:** ~14 ms, ~9 of it layout: the mask expanded to `[1, 24, 8, 4096]` (2 ms), the sink's
  column cat to 4,097 columns (not tile-aligned: everything repacked, ~50 MB, 1.8 ms), the bias table
  permuted. The routed experts read at ~350 GB/s.
- **Build:** host list building that grows with the cache: `float_scatter_nd` 358 ms a job, `float_cat`
  116 ms, `float_reshape` 306 ms, in warm-up and captures alike.

## The new arithmetic: attention with sinks in blocks of 256 positions

Today (the composition, `tt_models::attention_sinks`): `s = q K^T * scale + bias`, masked to `-inf`;
`top = max_pair(max_dim(s), sink)`; `e = exp(s - top)`; `(e / (sum(e) + exp(sink - top))) V`.

New, with `l` cut into `nb` blocks of `B` = 256 positions (8 tiles; fixed for the op, never by the unit count):

```text
per block b:   s_b = q K_b^T * scale + bias_b, masked to -inf
               m_b = max(max_dim(s_b), -f32::MAX)          (clamped: a block all masked gives 0, not NaN)
               p_b = exp(s_b - m_b);  l_b = sum(p_b);  o_b = p_b V_b
combine:       top = max_pair(max_dim over b (m_b), sink)
               w_b = exp(m_b - top)
               den = sum over b (w_b l_b) + exp(sink - top);  o = sum over b (w_b o_b)
               out = o / den
```

The sums over `b` run in block order, `0` first, one at a time (a sum over rows, `sfpu::reduce`'s in-order rule):
the stated combine order. Statistics are F32. Its specification model is this composition in Burn's ops, each of
which already has its own (the products' group-adder rule, the SFPU interpreter, the reductions' orders); the
fused op is bit for bit that composition (ADR 0005 inside the new arithmetic).

**What it buys:** the blocks are independent, so a step's `8 kv heads x nb` blocks spread over the grid (128 jobs at
4,096) instead of 8 units reading 16 MB; no score row is ever whole; no length limit. **Leaving blocks out is exact
inside it:** a block all masked has `m_b = -f32::MAX`, `w_b = exp(-f32::MAX - top) = 0`, `l_b = 0`, `o_b = 0`, so a
block no row can see (past the position; before a sliding layer's window) can be skipped, the rest unchanged.

**What it costs:** the tokens differ from today's (`exp(s - m_b) exp(m_b - top)` is not `exp(s - top)` to the
bit). Validation: the fused op bit for bit against the composition (negative control: the combine in another order
differs); the flash composition against today's on burn-flex within a bound derived from `exp`'s and the sums'
errors; `step278_inkling`'s teacher-forced top-1/top-5 and PCC against HuggingFace at their recorded thresholds;
new token digests recorded here beside the old.

## Items

1. **Flash-style attention with sinks (tt-models composition, tt-kernels op, burn-tt route).** The composition
   above replaces today's in `tt_models::attention_sinks`. The op: a block job a `(kv head, block)` (its query rows
   `m`: 3 a decode step, `3 t` a chunk of `t`): `q K_b^T` (8 key tiles, read as they lie in the BF16 cache), scale,
   bias, mask, `m_b`, `p_b`, `l_b`, `o_b` written to a GDDR scratch; then a combine job a kv head over its `nb`
   blocks in order. Both from the kernels today's op uses (products, SFPU kinds, reductions).
2. **Chunks through the op (tt-models, burn-tt).** A per-row mask (`[1, 1, t, l]`), so a chunk's `t` rows of
   each key/value head (`3 t` rows: 24 at `t` 8) are one job; no expanded mask or bias, no 4,097-column cat.
3. **Only the blocks a row can see (tt-kernels, tt-models).** The full layers attend their step bucket
   (`Shapes::steps`). A sliding layer reads `1024 / 256 + 1` = 5 blocks at a block offset the position decides,
   through `record::GATHER_INDEXED` in its rows mode (`B`'s first tile moved down `v` blocks of 8 tile rows; the keys
   are read untransposed and the unpacker transposes them, so the mover needs no change). The bias, mask and
   values of those blocks the same way.
4. **The bias over its extent.** The position bias's band (`rel_extent` 1024) gathered once a step as
   `[heads rows, band]`, its tiles placed where the band lies, every other tile's bias `0` (left out).
5. **Bigger prefill chunks on two cards.** 8 rows (one card's limit, `inkling-2-mini.md`) to 32, 64 and up,
   measured: the chunk then reads its experts once for more rows.
6. **The cache written by its rows only.** `float_scatter_nd` into a 4096-position cache builds lists in
   proportion to the cache on the host (358 ms a job): the build's minutes.

## Gates

- `tt-models` (burn-flex): the flash composition against today's within the derived bound; one block (`l` 256)
  and a block all masked (no NaN); the sink alone.
- `tt-kernels` (ttsim): the block and combine jobs against the composition on burn-tt bit for bit (`l` 256 to
  2,048; `m` 3 and 24; BF16 and F32 keys); negative control: blocks combined out of order differ. Skipped blocks:
  bit for bit with them computed.
- Silicon, card 0: the op against the composition bit for bit at 4,096 and 8,192 positions, decode and chunk rows.
- `step278_inkling`: teacher-forced top-1/top-5 and PCC against HuggingFace at its thresholds; its tokens' new
  digest recorded. `silicon_tp_inkling`; the 64- and 4,096-position benches' new digests recorded (old:
  `aff9739b` two cards, `a9821fbb` one).
- Slice gate set and `silicon_serve_two_cards`; `full` before the merge; `step12_mnist` (an arithmetic change).

## Measure

Two cards, the long bench (`TT_GEN_MAX_LEN=4096`, `TT_GEN_PREFILL_LEN=4080`, `TT_GEN_DEEP=15`; and 8192),
B A against `inkling-loop` with one prefill a run (its p10-p90 spread is 0.06%). Expected: decode at 4,096
105 -> ~61 ms; the 8-row chunk at 4,096 550 -> under 300 ms; with item 5 the prefill's tokens a second up by
several times. The 64-position bench may not regress more than 0.5%.

## Results

(filled in as items land)

### Progress (2026-12-15)

- [x] **Item 1, the op and the composition** (`opt/slice-8`: 5ea9d99, 49b8181).
  `tt_models::attention_sinks::attention_sinks_flash` is the specification model. It is the composition above in
  Burn's ops, within a derived bound of the exact attention on burn-flex
  (`flash_blocks_are_the_attention_within_their_roundings`).
  - The block part is one op: `burn_tt::attention_partials` → `Session::attention_partials` →
    `tt_kernels::attention::attention_partials` (`Softmax::BiasPartials`). Each job covers one key/value head and
    one block: `q K_b^T`, read untransposed and transposed by the unpacker; scale; bias; mask; `m_b` clamped at
    `-f32::MAX`; `p_b`; `l_b`; `P V_b`. Its result is one `[rows, dv + 64]` tensor, with `m_b` at column `dv` and
    `l_b` at `dv + 32`.
  - On `Tt` it is a custom op in the fusion stream. The single-card, tensor-parallel (replicated) and simulator
    engines each implement it.
  - **Deviation from item 1 as written:** the combine runs in Burn's ops (max, exp, products, two sums over the
    blocks as rows, a division), not as a second job. The sums run over rows, so they are in block order from
    `+0.0`, as stated. A combine op is the follow-up if the profile shows those ops costing.
  - Inkling attends through it (`inkling.rs`, `attention_sinks_flash`).
- [x] **Item 2, chunks through the op** (e72b06d, ad6d8ee). The mask can be:
  - `[1, 1, t, l]`: a chunk's rows, each with its own causal end;
  - `[1, 1, groups t, l]`: every query row its own mask, which Qwen4's selected attention needs;
  - `[1, 1, 1, l]`: one row shared by every row.

  When `t` is a multiple of 32, a job is one tile row of 32 rows, read with `READ_RUN` and written with `WRITE_RUN`
  as whole tiles. Its list stays short at any `t`; read row by row, a 32-row job would need about 1,360 entries
  against `LIST_MAX` 512. Smaller `t` keeps face-row reads: a key/value head's rows per job, or each query head's
  `t` rows when those do not fit one list.

  The compositions mask the scores as they lie (`[.., t, l]`) and only then cut them into blocks with a float
  swap. A Bool swap would run on the host.
- Gates passed:
  - `step332_attention_flash` (ttsim): decode rows (`m` 3 and 24, `d` 32/64/128, 64 to 1,024 positions); a block
    all masked; nothing seen; chunk rows by face rows and by tile rows; each row its own mask at 16 heads over 2,
    `d` 256. All bit for bit, and the report shows the op ran. Silicon-only cases at 4,096 and 8,192 positions with
    a BF16 cache are written but not yet run.
  - `step281` and `step209` (ttsim) are unchanged.
  - The negative control: today's attention gives other bits on the same operands.
- [x] **Inkling's arithmetic is decided by the cache length** (58e3f35):
  `tt_models::attention_sinks::attention_sinks_by_length`.
  - Up to `FLASH_PAST` = 512 positions it is one softmax, today's bits. The decode step's one op reaches 800
    positions with a BF16 cache (544 F32), and 512 is the largest step bucket within that.
  - Past 512 it is flash-style blocks.
  - Why: combining the blocks in Burn's ops costs about 12 small ops a layer. At 10 to 20 µs an op in the decode
    trace (profile 1797356496), that is roughly 2.5 ms a step at every length, against one fused op today.
  - The choice depends only on `l`, so every backend computes the same arithmetic. The 64-position bench keeps its
    digest.
- [x] **Silicon, first pass** (`opt/slice-8` 58e3f35, card 0 and two cards):
  - `step332` on card 0 passes (run 1797363920), including the 4,096 and 8,192 cases with a BF16 cache.
  - The 64-position bench (two cards, BFP8): 60.298 ms, its tokens `aff9739b` as before (run 1797363988; the
    cache is below `FLASH_PAST`, so the arithmetic is today's).
  - **The 4,096 long bench failed at build** (run 1797364311). The chunk capture beside the step traces
    (`Step(64)`, `Step(4096)`, `Fresh`) found unit NoC0(1, 2)'s program cache full: 245,616 of 245,760 bytes held.
    The partials op's programs were built for each job's exact row count and mask broadcast. On ttsim
    (`probe_s8_programs`) one unit held 13,264 bytes in 25 programs for a decode step (`m` 3) and 15,136 for an
    8-row chunk, 20,800 for both.
  - Fixed (1ec2a2e): a face-row job reads a one-row mask row by row
    (`tt_kernels::attention::partials_row_mask`), and builds its programs for its live-row class (8, 16 or 32).
    Decode and 8-row chunks now run one set of 15,136 bytes. Bits unchanged (`step332`). The same lesson as
    failed-approaches' "a traced op's shape as SFPU immediates": count an op's programs over the model's shapes.
  - Long A (`inkling-loop` 532ecbe, run 1797365467): decode at 4,096 104.80 ms, the 4,080-token prefill
    280.57 s, the build 1,396 s.
- [x] **Item 3, the window's blocks** (`opt/slice-8-fw`: 385bc77, 1ec2a2e). The owner chose the firmware change
  over the ring cache, on condition that the mover does not slow down.
  - `record::GATHER_INDEXED` in rows mode now takes bit 1 together with `GATHER_B_UNPACK_TRANSPOSE`. Op(B)'s
    columns are then B's tile rows, so the record's columns must lie in one block
    (`first / ct + j0 + cols <= block`). Everything else is refused as before. The B image grows 44 bytes, all in
    `run_record` (`indexed_gather` is inlined there). `run_entries`, `record_entry`, `exec`, `issue` and `credit`
    are unchanged in size and address (`cargo xtask fw-size`; profile build room 36 bytes). `step172` and
    `step173` pass.
  - `BlockItem::block` names an index register. A job with one reads its keys and values with
    `GATHER_INDEXED` from the head's block 0, through a reference whose tile row is folded into the channel
    bases (`rebased_ref`): the record checks `first` against one block, wherever the head lies.
  - Burn: `attention_partials(.., blocks: Option<[1, n] I32>, ..)`. Its composition selects those blocks' rows.
  - Model: `window_blocks` gives `ceil((window - 1 + t) / 256) + 1` blocks from the one holding
    `positions[0] - (window - 1)`, moved back so that all lie in the cache (5 at decode, 6 for an 8-row chunk).
    `attention_sinks_window` is bit for bit the full flash, because every other block is masked for every row.
    Inkling's sliding layers use it past `FLASH_PAST`, with the pairs and the bias computed over the window's
    positions alone.
  - Gates: `step332::blocks_the_card_chooses_are_the_composition_bit_for_bit` (ttsim; another index gives other
    bits). Flex: `a_window_s_blocks_alone_are_every_block_s_attention_bit_for_bit` (control: a window wider than
    its blocks), `a_window_s_blocks_are_where_its_positions_are`, and Inkling windowed against the growing state
    (a block off by one fails it, 5.4e-3 against 1e-3).
  - **The mover is no slower** (B 385bc77 against A 93e9e84, B A B A, card 0 for the memory bench with the profile
    image, two cards for Inkling). `silicon_bench_memory`: `mover_read_sweep` -0.03%, `mover_gather_rate` -0.10%
    (GATHER at cap 8 214.43 -> 214.16 cycles a 2,112-byte tile), `mover_overhead` -0.13%, every row's pair inside
    its own spread (`1797375169`, `1797377201` against `1797376222`, `1797378174`). The Inkling step 60.265 against
    60.310 ms (-0.07%, noise), tokens `aff9739b` in all four (`1797375862`, `1797377850` against `1797376877`,
    `1797378823`).
  - On silicon (1ec2a2e): `step332` 4/4 on card 0 including the card's chosen blocks (`1797379471`); the
    64-position bench 60.187 ms, tokens `aff9739b` (`1797379551`).
  - **The 4,096 long bench refused at build again** (`1797379872`): the 8-row chunk capture's own programs fill
    unit NoC0(1, 2), the unit that runs a part of every op. The Qwen4 session's meter (`1797382910`, their
    548d400 applied in a probe worktree) names them, 238,864 bytes: `tt_chain` 36,816, `float_sum_dim` 26,784,
    `rms_norm` 26,240, `float_matmul` 23,184, `tt_softmax` 21,312, `tt_sum_products` 18,672,
    `attention/partials` 14,704, `matmul_routed` 14,128, `tt_l2_clip` 13,968, `topk/ids` 6,976. The trace sat near
    the wall before slice 8; the partials and the combine in Burn ops (sums, chains) tipped it.
  - **With the Qwen4 session's hashed start unit it fits** (their 7385a4d, `TT_DEAL_HASHED=1`, `1797384041`):
    decode at 4,096 **90.13 ms** (long A 104.80, -14.0%), the 4,080-token prefill **205.5 s** (280.6, -26.8%),
    build 1,039 s (1,396), the short step 59.95, tokens `aff9739b`. Confounded by the dealing, which moves every
    trace; the spec expected ~61 ms, and flash's fixed ~16.5 ms (the sweep) is most of the gap. Their landing
    design spreads only a capture refused as crowded (qwen4-loop 6.9); measure on it.
- [x] **The per-bucket sweep** (owner: measure before choosing the switch length). `slice-8-dev` 93e9e84 (items 1-2,
  no windows, no shared programs), two cards, a 1,024 cache, `TT_PROBE_FLASH_PAST` 0 against 512, 0 512 0 512
  (`1797368563`, `1797370147`, `1797371696`, `1797373261`; repeats within 0.2%), tokens `aff9739b` in all:
  - Decode attending 64 / 128 / 256 / 512: flash **76.93 / 77.39 / 78.39 / 81.46** ms against 60.32 / 61.01 /
    61.98 / 64.53 (**+27%**). At 1,024 both arms run flash (84.75 / 84.65).
  - Prefill of 56 / 120 / 248 / 504 / 1,016 tokens: +5.2 / +3.8 / +3.7 / +2.9 / +1.4%.
  - **Flash costs a fixed ~16.5 ms a step**: the step trace's ops 4,737 -> 5,841 and its busiest unit's entries
    88,478 -> 144,238 (+63%). The combine in Burn's ops (the deviation from item 1) was estimated at ~2.5 ms a step;
    measured it is most of the 16.5. Both paths grow ~8-9 us a position, so the gap barely closes with length.
  - The crossover lies past 1,024 and this sweep cannot place it. Queued on 1ec2a2e: a profile at 4,096
    (flash everywhere, the conditions of `1797356496`) and the curve to 2,048, flash against the composition
    everywhere.
- [ ] **Item 5 first** (owner, 2026-12-15: "bucket the prefill chunk sizes"): the 8-row chunk is a quarter tile
  and reads every expert once for 8 tokens. `generate::schedule` already takes buckets (the 1.7B runs to
  1,024). Queued on 1ec2a2e: chunks of 32, 128, 16, 64 and 8, each its own run, prompts of 56, 504 and 1,016.
- [ ] `step278_inkling` against HuggingFace, new digests at 4,096, the slice gate set.
- [ ] Items 4 to 6.

### Findings while measuring (2026-12-15)

- **The 8192 baseline (run 1797359862, two cards, BFP8, before this slice) did not finish.**
  - Building the traces took 3,152 s; capturing the chunk trace alone took 1,133 s.
  - The 3,600 s fork timeout then stopped it during the 8,000-token prefill, so there are no prefill or long-decode
    numbers.
  - Its short decode step is 60.39 ms, the same as with a 4,096 cache (60.44, run 1797348718). That step does not
    grow with the allocated cache.
- **Where the host's build time goes** (profile 1797356496, 4,096 cache):
  - Job lists written over PCIe: `List` 297 s for 6.38 M lists, and `Enqueue` 419 s.
  - By Burn op: `float_scatter_nd` 515 s (358 ms a job), `float_cat` 474 s, `float_reshape` 284 s,
    `float_mask_fill` 115 s.
  - The cat, reshape and mask fill are mostly the composition attention at the 4,096 bucket, which flash replaces.
  - The scatter's device time is small (46 µs an op in the chunk trace), so its cost is host-side. Whether item 6
    is still needed is decided after measuring with this slice.
- **Item 3 as written needs a mover change.**
  - `record::GATHER_INDEXED` refuses `GATHER` flag bit 1 (B transposed).
  - `GATHER_B_UNPACK_TRANSPOSE`, which the key read uses, requires bit 1.
  - So index-moved keys need the B mover to accept bit 1 together with the unpack transpose. That is a firmware
    change, with the mover's read gates (`step172`, `step173`).
  - The alternative, with no firmware change, is a ring cache for the sliding layers, which make up 5 of every 6
    layers: 1,280 slots (5 blocks of 256, a window of 1,024 plus a chunk of up to 256), position `p` written at
    slot `p mod 1280`.
    - Below 1,280 positions the layout is today's.
    - Past it, the slots' positions, mask and bias distances come from the query positions on the card
      (`RelativeIndex` with the slots' positions in place of `arange(len)`).
    - Its cost: keys sit in ring order once it wraps, so the blocks' sums run in slot order. That is a further
      arithmetic change, deterministic, and only in the flash regime.
    - **Decided (owner, 2026-12-15): the firmware change, measured for the mover's speed.** See item 3 above.
