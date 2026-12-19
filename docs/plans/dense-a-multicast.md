# Dense products at prefill shapes: `A` read once and multicast to the column owners (R3 option 2)

**Status:** spec, not built (2026-12-19). Part of R3 in [operand-reuse.md](operand-reuse.md) ("dense `B` once a
chunk"), found from Qwen4's side. The census showed the excess is `A`'s, not `B`'s.

**Contract:** the same bits. Only where `A` comes from changes; the products, their `K` order and their roundings do
not. The reference contract may use it.

## 1. The excess, by census

The census covers every dense product of a chunk trace, in both models. Tables and scripts are in
`target/session-2026-12-18/census/` (`census.py`, `bsm2.py`, `census-c1024.md`). The model reproduces the planned reads
at 256 rows exactly once GDDR tile slots are counted (F32 4,160 B, BFP8 1,152, BF16 2,112). All `A` operands are F32
today (block questions `Fp32 x Bfp8`). Times below are bytes at 487 GB/s, estimates; on Inkling the card ran 2.4× its
estimates, so bytes are the firmer figure.

| | Qwen4, 256 rows (plan) | Qwen4, 1,024 rows (model) | Inkling, 128 rows (plan) | Inkling, 1,024 rows (model) |
|---|--:|--:|--:|--:|
| Dense products' reads, a chunk | 26.8 GB | 62–70 GB | 15.1 GB | ~51 GB |
| Each operand once (ideal) | 4.5 GB | 10.6 GB | 3.5 GB | 7.8 GB |
| `A` term (`A` × column groups) | ~16 GB | 39–47 GB | | 34–36 GB |
| `B` term (`B` × row groups) | ~6 GB | 12 GB | | 8–9 GB |
| Excess a row | 82 MB | 50–58 MB | 97 MB | ~43 MB |
| Excess, an 8k prefill | ~0.7 TB, ~1.5 s | 0.41–0.48 TB, 0.85–0.98 s | ~0.74 TB, ~1.5 s | ~0.35 TB, ~0.7 s (~44 GB a chunk) |

**Why it doesn't amortize.** A unit's share of a dense product is a block of output columns over the chunk's rows.
Every column group re-reads the same rows of `A`, so `A` is read once per column group: deltanet in_proj 65×, qkv 58×,
out/o_proj 22× at 256 rows. At 1,024 rows the column groups fall only partway (65 → 43–56, 22 → 8–11). The row groups
rise because `BLOCK_SIDE_MAX` = 16 caps a block at 16 tiles a side, so `B` goes from 1–2 reads to 4–11. A 4× larger
chunk cuts the excess a row by only 30–40%. No chunk size removes it.

## 2. The idea

Wherever a product's units own output columns over the same rows, **every unit wants the same `A`, in the same `K`
order**. So `A` is read from GDDR once and written by NoC multicast into every column owner's L1, strip by strip
(`[rows, kq]` at a time). Each unit still reads only its own `B` columns. One dimension only: `A` is multicast, `B`
is not.

- **Senders are spare units, not compute units.** A dense product runs on 44–65 of 120 units at these shapes.
  `S` otherwise idle units gather `A`'s `K` strips in turn (strip `c` from sender `c mod S`) and multicast each to the
  rectangle of column owners. They run no kernel.
- **Receivers** take `A`'s strips into the input half that their own `A` gather fills today. They wait for the
  strip's ready word, run their `B` gather and kernel unchanged, and free the half with a credit to its sender.

## 3. How it differs from what failed

- **W2's 2-D multicast** (failed-approaches, rows "W2 multicast: …", 2026-11-13/14) cut reads 10× but ran slower.
  - Every `A` sender was also a compute unit gathering its own `B`. So a sender's strip waited on its own kernel and
    gather, gathering and multicasting in series.
  - The measured limit was the sender's gather (B's ~215 cycles a tile entry), not the multicast. Two senders a row,
    by parity or by half rows, also lost, because the senders were in lockstep with compute.
  - **Here** senders are dedicated idle units, and there are `S` of them, rotating by strip. A sender's gather is
    then the only thing on its critical path, and `S` is sized to the rate in §4.
- **D5, `B` pulled from holders:** the holder's L1 fan-out to ~7 readers bound it. **Here** there is no pull and no
  fan-out of reads: one NoC multicast write lands in every receiver.
- **Static FP32 pull** (ResNet-18 −9.7%) and pull in batched attention (<3%): both are pulls, read by each reader from
  a holder. **Here** the receivers read nothing for `A`. The rule "never pull unmeasured" is met by §6's kill line,
  measured on the card before any default.
- **`A` laid by row** (`TT_ACT_ROWS`): `A`'s bytes fell 1.8×, but the product ran +2% on the 1.7B at 256 rows,
  because `A`'s request cost was not what bound it. That is the warning for this spec: **bytes alone are not the
  test.** §6's kill line is on the product's time.
- **Short-chunk products spread over the grid** (row 146) lost because narrower row blocks re-read the weight. Its
  retry condition, "only once `A` and `B` reach the units without per-unit reads", is half met here, for `A`.

## 4. The rate the senders need

Take deltanet in_proj at 256 rows, `[256, 2048] × [2048, 12352]` on 65 units:
- Each unit gathers its `B` (26.9 MB / 65 = 0.41 MB) at the measured ~6.5 GB/s a unit, so ~63 µs.
- `A` must reach all 65 within that: 2.1 MB F32, or 1.05 MB BF16 with option (1), in ≤63 µs. That is 17 GB/s
  (BF16) or 33 GB/s (F32) of multicast.
- A row multicast was measured at 19.1 GB/s a receiver and a column at 38.4 (G1, 2026-11-26), so one rectangle at
  BF16 is close to the edge, and F32 needs two.
- Each sender's own GDDR gather runs at ~6.5 GB/s, so **`S` ≥ 3 senders at BF16, ≥ 6 at F32**. With 55 idle units
  that is affordable.

At 1,024 rows the strips are 4× taller and each unit's `B` share falls (more column owners), so `S` scales with the
rows. Sizing rule: `S = ceil(A_rate_needed / 6.5 GB/s)`, capped by the idle units. Where it can't be met, the product
keeps today's gather, and that is reported by op name.

## 5. Program bytes and traces

- **Programs:** receivers run today's kernel, because `A` arrives in the same input half, so they add no program
  bytes. Senders run no kernel, so none there either. This matters: units hold 234–245 KB of 240 KiB in a capture,
  and a schedule that adds programs would be refused (§6).
- **Mover entries:**
  - A sender's stream gains, per strip, a `GATHER` of `A`'s strip, a multicast `WRITE` to the rectangle and a ready
    word.
  - A receiver loses its `A` gather entries and gains one wait per strip and one free credit.
  - Entries a row fall for receivers and rise a little for senders. That is net positive for trace size (trace-records
    T-S/T2).
- **Replay:**
  - Ready words and credits are per strip, relative to the capture, as W2's were. A replay's bases (generation,
    barrier) apply unchanged.
  - The words live in each unit's credit region (`CREDIT_WAIT` words 0–5, as the pulled products use). Whether a
    replay resets them at its start, or the stream leaves them as it found them, is **to be checked** against the
    pulled products' handling (`tile_op/reuse.rs`) before building; the step174/step244 replay gates cover it.
  - Senders' streams are ordinary unit streams, so T-S pieces apply.
- **Linked op:** this is a linked op, because receivers wait on senders' ready words. #115's reservation (all its
  lists' programs resident before any is queued) covers it. Senders have no programs.

## 6. Bound and kill line

**Best case** (`A` read once, `B` as today), against the census, estimates:

| | Saved a chunk (F32 `A` / BF16 `A`) | ms a chunk at 487 GB/s | an 8k prefill |
|---|--:|--:|--:|
| Qwen4, 256 rows | ~13.5 / ~6.8 GB | ~28 / ~14 ms | ~0.89 / ~0.45 s |
| Qwen4, 1,024 rows | ~35–43 / ~18–22 GB | ~72–88 / ~36–44 ms | ~0.57–0.70 / ~0.29–0.35 s |
| Inkling, 1,024 rows | ~28–31 / ~14–16 GB | ~58–64 / ~29–32 ms | ~0.46–0.51 / ~0.23–0.26 s |

The BF16 column assumes option (1) first. (1) and (2) overlap: (1) halves `A`, and (2) removes `A`'s repeats.
Together they leave `A` read once, in BF16.

**Kill line, on time, measured before anything else is built:**
1. A card-0 probe of deltanet in_proj's shape at 256 rows (BF16 `A`, 65 receivers and `S` = 3 senders) against its
   measured choice. Continue only if the product is **≥ 25% faster**: `A`-by-row showed that bytes can fall 1.8× with
   the time flat.
2. If it is, run one sectioned dummy plan with the rule on every dense product at 256 and 1,024 rows. Kill if the
   chunk's estimate falls under 5% together with option (1), or if any product's measured time is slower than its
   measured choice (that product keeps its choice and is named).

## 7. Split-`K` for `down` (option 3)

Is it still worth over 1% after (2)? No.
- At 256 rows, with `A` multicast, `down`'s `B` is read 8× (KBlocks today; the 1,024-row model picks BlockStream
  `[3,·,2]`, `B` 11×). That is 2.2 MB × 7 × 81 ≈ 1.25 GB a chunk, ~2.6 ms of 303.6 (0.85%).
- At 1,024 rows: 2.2 MB × 10 × 81 ≈ 1.8 GB, ~3.7 ms of a ~1 s chunk (~0.4%).

It is left out. **`B`'s own growth with rows** is a different matter: `BLOCK_SIDE_MAX` = 16 caps row blocks at 512
rows, ~5 GB of excess a 1,024-row chunk over all products. Raising the cap, or multicasting `B` too (2-D, W2's
retry once senders keep up), is the next item if (2) holds.

## 8. The routers' `row_products`: parked

The census first assumed the routers' `row_products` read linearly in rows, which made Inkling's ~29 GB of a 1,024-row
chunk. Checked against the planner (`census/router-row-products.md`), it is not:
- It is an SFPU sum of products (`burn_tt::row_products` → `Session::sum_products_lanes`, tensor.rs ~10828), not a
  Matrix Unit product. A job is (an `xᵀ` tile column, an output tile column, a lane subset); `lanes` starts at 16 and
  halves until every unit has work. So `W` is read `groups·32/lanes` times and `xᵀ` `ct·32/lanes` times, and the output
  is written 32× (31 of every 32 rows zero).
- Reads, modelled exactly against both plans: Inkling 76.7 MB at 128 and 256 rows, 153 MB at 1,024; Qwen4 68.2 MB at
  256, 273 MB at 1,024. Inkling's router is **~7 GB of a 1,024-row chunk**, worth ~0.1 s an 8k prefill by bytes.

Three fixes, **parked** (roofline, 2026-12-19), none built:
1. **As an ordinary F32 × F32 product:** 3–8× fewer bytes, no transpose and no 32× output. But it changes the sum
   order that top-k sees, so it needs a routing-agreement gate (ADR 0008). The callers decide (qwen4/model.rs ~555,
   moe.rs ~87).
2. **32 lanes a job:** this halves both repeats, but it presses on the op that already has the largest programs
   (35–37 KB at the busiest unit).
3. **`W` held in L1 across a unit's jobs** (1.2–2.1 MB): the one to revisit if the routers show up in a card
   profile.

## 8. Sharing with Inkling

The switch is shared: the rule is a schedule property chosen from shapes and the idle units, not per model. Option
(1)'s `operand` field (`Qwen4::operand`, perf/qwen4-bf16-operand) is meant to be the same field for Inkling. Nothing
in Inkling changes until its own agreement run.
