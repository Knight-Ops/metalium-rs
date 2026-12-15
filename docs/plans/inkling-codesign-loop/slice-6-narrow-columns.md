# Slice 6: narrow weights laid by column on their own channels (L0-L3 Contract Spec)

Status: **kept 2026-12-15** (approved 2026-12-14, "looks good", after merging PR #68 into `inkling-loop`, `3867187`; landed `f0f1881`). Plan:
[inkling-codesign-loop.md](../inkling-codesign-loop.md) sections 2 (row N4b) and 3. Branch:
`opt/slice-narrow-columns`.

### L0-L3 Contract Spec: `narrow-columns`

- **Dossier reference:** `dossier-2026-12-11b` (section 6), row N4 (one-tile products with a long `K` on one or two
  units), its epilogue taken by slice 4 (N4a), its reads left as N4b. Measured again after slice 5, on `e6f4935`
  (`probe/n4b`, never merged; one card, performance contract):
  - **The whole products made free** (`TT_PROBE_CACHE=smallmm`, as `probe/n456` bounded N4 on 2026-12-12): **-3.765
    ms (-6.69%)** (`1797283990`-`1797284543`). Slices 4 and 5 left N4's ceiling where it was (-3.95 then).
  - **Only their `B` reads made free** (`TT_PROBE_THIN_B`: a contraction on at most two units, at most two output tile
    columns, `K` of 64 tiles or more reads no `B`; it hits two shapes, the mixes' scores `K` 72 one column and the
    message gates' `z D` `K` 144 two columns): **-2.233 ms (-3.97%) one card** (`1797285921`-`1797286484`), **-2.086
    ms (-3.39%) two cards** (`1797286725`-`1797287674`). The scores alone (`TT_PROBE_THIN_B=scores`): -1.105 ms
    (-1.96%, `1797288315`-`1797288871`); so `z D` about -1.13 ms.
- **Where the time goes (profile `1797284812`, pipeline detail, `Step(64)`):** a unit pays ~0.33 us a read entry
  whatever its depth (scoreboard, "one unit's GDDR read rate by entry size"; failed-approaches, T4 13d and W2), so a
  product's read rate is its entry size. Both products read small entries:
  - **`z D`** (`z = [rms(x); rms(m)] D`, 95 a step, two units): **288 entries of one 1,152 B BFP8 tile** for its
    332 KB, ~5.3 GB/s; 32.7 us an op, its reads ~20 us of it. `D` is `[144, 2]` tiles, and
    `tensor::Layout::for_weight` keeps a weight of fewer columns than channels **interleaved**: by column it would
    take `cols.div_ceil(8) * rows` = 144 slots on each of the 8 channels against 36 (4x its bytes). Its reads are
    all read ahead by idle units (`GATHER_PREFETCH`, chunks of 36 tiles), one tile an entry.
  - **The scores** (`q [nq, 2304] x stacked^T [2304, n <= 32]`, F32, 106 a step, one unit): 62 entries of ~5 KB for
    339 KB; 18.0 us of reads on the critical unit (41.9 us an op). Not this slice (below).
- **Reachable (measured, the mechanism as a probe, bit for bit):** `TT_PROBE_NARROW_COLUMNS=1` lays a weight of fewer
  tile columns than channels by column anyway (`probe/n4b` `942d793`: on all 8 channels, 4x its bytes; timing and
  bits only). Same build, ABBA, performance contract:

  | Configuration | Runs | Narrow by column / today | Change |
  |---|---|--:|--:|
  | one card, BFP4 experts, card 0 | `1797290416`-`1797290937` | 55.015 / 55.019 against 56.165 / 56.179 ms | **-1.155 ms (-2.06%)** |
  | two cards, BFP8 experts, `tp:0,1` | `1797291162`-`1797292058` | 60.369 / 60.267 against 61.535 / 61.508 ms | **-1.204 ms (-1.96%)** |

  Spreads apart; tokens `a9821fbb` in all four one-card runs, `aff9739b` in all four two-card runs. The weights it moves: the message gates' `D`
  (`[144, 2]` tiles, 4 a looped layer's controllers) and the MoE router's gate (`[72, 4]`, 128 experts); every other
  Inkling weight is 8 columns or wider.
- **Not the mechanism (measured):** splitting `K` over more units changes the bits (a streamed product reloads its
  partial into `Dst`, `Reload { prior }`: the sum is one sequence, ADR 0005). Raising the read cap is already a
  failed approach. Reading `z D`'s stream from a contiguous scratch (`TT_PROBE_CONTIGUOUS_B`, `1797289251`-
  `1797289798`, +0.06%) did not reach it: the probe leaves read-aheads alone, and all of `z D`'s reads are.
- **General mechanism (ADRs 0001/0003/0004):** a weight with fewer tile columns than the chip has GDDR channels is
  laid by column **on `cols` channels only**: column `c` consecutive on the `c`th of its channels, from slot 0 there.
  It holds its bytes once (`rows` slots on each of `cols` channels, the interleaved total), so the rule "a default
  holds a weight's bytes once" stands. A one-row product then reads each column in 16 KiB pieces, its reads ahead
  too, as every other stored weight's (Phase C1). The rule knows no model or op: any stored weight narrower than
  `channels * 32` outputs (routers, low-rank downs and gates, Qwen4's hyper-connections; on Blackhole's 8 channels,
  under 256 outputs).
  1. **`tt-kernels` (`tensor`, the GDDR allocator):** `Layout::for_weight` keeps `ByColumn` for a narrow weight;
     `DramAlloc::alloc_laid` places it on `cols` channels, `rows` slots each, as `alloc_on` places one: a
     `Placement` whose `channels` and `base` are those `cols` (a `Placement` and a `TensorRef` already carry up to 8
     channels with a base each, `n <= 8`). Which channels: the allocator's choice, rotating its start so narrow
     weights spread over every channel (the probe put every `D` on channels 0 and 1, and still won). Freed as any
     placement: each of its channels' regions goes back to that channel's free list.
  2. **`burn-tt`, `tt-models`, `tt-isa`, firmware:** none. The card's `GATHER` already addresses `channels[c % n]`
     for any `n`; host uploads already write a by-column weight's tiles by `Placement::slot`.
- **Numeric contract (ADRs 0005/0006):** performance contract, **bit for bit**: only where a weight's tiles sit
  changes; the same tiles reach the same slots, summed in the same order. Oracle: the model's 32 greedy tokens on
  both configurations (`a9821fbb`, `aff9739b`); `tt-kernels`' layout tests (a narrow weight's every tile read back
  through `Placement::slot` and through a card `GATHER` equal to its interleaved twin's).

#### Layer changes

- **L0, L1:** none.
- **L2 (`tt-kernels::tensor`):** the narrow by-column placement in `for_weight` and `alloc_laid`; the channel
  rotation. No knob: lands on by default or is killed. A temporary `TT_NARROW_COLUMNS=0` is the A/B on the slice's
  branch (ADR 0002: deleted at landing or kill).
- **L3 (`tt-isa`, firmware):** none.

#### Vertical-slice scope and structural gates

- **Unit tests (`tt-kernels`, no cards):**
  - `for_weight`: a `[144, 2]` and a `[72, 4]` grid are `ByColumn` on 8 channels; an 8-column and a 9-column grid as
    today (by column where it fits, else interleaved).
  - `alloc_laid`: a narrow placement takes exactly `rows * cols` slots in all (`rows` on each of `cols` channels),
    `n == cols`; its `TensorRef` decodes back; `slot` addresses each tile on `channels[c]` at slot `r`.
  - Rotation: successive narrow weights start on different channels; freeing returns each region to its own channel.
  - Negative control: a narrow placement given 8 channels (today's rule) takes 4x the slots, refused by the "bytes
    held once" assertion the test states.
- **ttsim (one gate, no model):** a one-row product with a narrow by-column BFP8 `B` read by a `GATHER` (and read
  ahead), bit for bit against the same product with the weight interleaved: the card's addressing for `n < 8`.
- **Model:** the bench's 32 tokens on both configurations; step278 on card 0.
- **Second workloads:** Qwen4's four
  layers (correctness: its router and hyper-connections are narrow); the 56-token Inkling prefill (its products read
  narrow weights a tile at a time as before; not worse than 0.5%). Qwen3.5-4B dropped (owner, 2026-12-15: Qwen4 and
  Inkling 2 Mini are the priorities).
- **Structural gates (before the model ABBA):**
  1. `z D`'s read entries a step, one card (profile, `reads` column): **288 -> <= 40 an op**; its span 32.7 us -> <=
     20 us (mean of 95).
  2. GDDR: the model's stored weight bytes unchanged (the allocator's high-water mark at load within 1 MB of
     today's); no narrow weight on more channels than columns.
  3. Bit for bit: tokens on both configurations; two cards against one card's halves (`silicon_tp_inkling`).
  4. Program cache: unchanged (no program changes; only addresses in records).
- **Predicted end-to-end gain:** the probe's ABBA, **-1.0 to -1.2 ms one card (1.8-2.1% of 56.2); two cards
  -1.1 to -1.2 ms (1.8-2.0% of 61.5)**. The slice's channels differ from the probe's (spread, not all on 0 and 1): no worse expected.
- **Kill line:** under 1% end to end on both configurations (or the prefill or Qwen4's four layers over 0.5%
  worse): `SLICE_KILLED`, a failed-approaches row, the knob and its code deleted.

#### Order of work on `opt/slice-narrow-columns`

1. `tt-kernels`: `for_weight`, `alloc_laid` on `cols` channels, the rotation, the unit tests and negative control;
   `cargo test -p tt-kernels --lib`; the ttsim gate.
2. Structural gates 1-4 (a profile, the load's high-water mark); the ABBA on both configurations, the prefill,
   Qwen4's four layers.
3. Land (knob deleted) or kill; the light set, then the full gate set (slice landed).

#### Rollback and isolation

One branch, one worktree, one temporary knob. The probes (`probe/n4b`: `TT_PROBE_CACHE`, `TT_PROBE_THIN_B`,
`TT_PROBE_CONTIGUOUS_B` on the Inkling bench, `TT_PROBE_NARROW_COLUMNS`) are never merged and are not on the slice's
branch.

#### Risks

- **Host paths that assume a by-column weight spans every channel** (uploads, `tp.rs`'s split by columns, dealing
  experts, the trace's restore of GDDR): `Placement` already names its channels; the unit tests and the two-card gate
  (a split weight's halves) are the check. A path that refuses is a typed error at load, never a wrong read.
- **Channel balance:** narrow weights are small (the 48 stored `D`s ~15 MB, the 24 routers a few MB more); the rotation
  keeps any channel from taking them all.
- **The scores' reads (the other -1.1 ms of N4b's bound) are out of scope:** their `B` is an activation (the mixes'
  stacked states, laid by the `cat` that makes them), not a stored weight. A later row (N4c): the cat's result laid
  for its one reader.

### Result (2026-12-14/15): kept

`d3a2cd2` (with the temporary `TT_NARROW_COLUMNS=0` A/B), landed `f0f1881` (the knob deleted). `tt-kernels` only:
`Layout::for_weight` keeps `ByColumn` for a weight of fewer columns than channels; `DramAlloc::alloc_narrow` places it
on `cols` channels, `rows` slots each, from the channel after the last narrow weight's (`narrow_next`). Unit tests:
the layout table (`[144, 2]`, `[72, 4]`, `[96, 5]` by column, `[96, 9]` interleaved), a narrow grid's slots and
reference (`n == cols`, each tile in its column's channel), the rotation and a refused grid's rollback, the negative
control (the same grid on every channel holds 4x its tiles); 427 `tt-kernels` lib tests pass. `step268` (ttsim)
6/6: one-row products over `D`- and router-shaped weights by column on 2 and 4 channels, bit for bit against
interleaved, eager and in three replays, `K` streamed and whole, BF16 and BFP8; the rotated-channel control differs.

Structural gates (one card, card 0):

| Gate | Target | Measured | Met |
|---|---|---|---|
| 1. `z D`'s read entries; its span (mean of 95) | 288 -> <= 40; 32.7 -> <= 20 us | **24**; **19.25 us** (profile `1797293102`) | yes |
| 2. stored weight bytes | unchanged | by construction: a narrow weight holds `rows * cols` slots (unit tests); the load's high-water mark not measured | by test |
| 3. bit for bit | tokens; `silicon_tp_inkling` | `a9821fbb` one card, `aff9739b` two, in every run; `silicon_tp_inkling` in the full set | yes |
| 4. program cache | unchanged | not measured (no program changes; addresses in records only) | not run |

The router's products (`tt_sum_products`, 196 entries a visit) did not change: their weight is read by the sum
products path, not a `GATHER` of a stored by-column weight. The gain is `z D`'s.

Performance contract, B A A B on `d3a2cd2`:

| Configuration | Runs (B / A) | Slice / knob off | Change |
|---|---|--:|--:|
| one card, BFP4 experts, card 0 | `1797293679`, `1797294220` / `1797293852`, `1797294039` | 55.003 / 54.994 against 56.164 / 56.185 ms | **-1.176 ms (-2.09%)** |
| two cards, BFP8 experts, `tp:0,1` | `1797294554`, `1797295425` / `1797294843`, `1797295134` | 60.250 / 60.406 against 61.484 / 61.433 ms | **-1.130 ms (-1.84%)** |
| 56-token prefill, one card (`TT_GEN_PREFILLS=10`) | `1797296250`, `1797296841` / `1797296452`, `1797296647` | 1,988.6 / 1,988.6 against 1,983.9 / 1,984.0 ms | +4.6 ms (+0.23%) |

Spreads apart; within the prediction (-1.0 to -1.2 / -1.1 to -1.2 ms; two cards at its low edge). The prefill's
products read narrow weights in blocks a tile at a time, now from `cols` channels rather than 8: +0.23%, under the
0.5% line. The decode in the prefill ABBA: -1.177 ms (-2.10%). Qwen4's four layers pass with the slice
(`1797297568`). Qwen3.5-4B not run (owner, 2026-12-15: Qwen4 and Inkling 2 Mini are the priorities).

The full gate set on `f0f1881`: all passed (`perfloop gates full`, 2026-12-15): `step278_inkling` 12/12 (`1797297999`), `silicon_tp_inkling` 2/2 (`1797301638`), `silicon_serve::inkling_serves_on_two_cards` (`1797302762`), `step12_mnist` 8/8 (`1797303867`), Qwen4's four layers (`1797303883`), Burn conformance (no unexpected result).
