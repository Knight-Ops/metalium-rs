# Inkling 2 Mini: the co-design loop (loop 2)

The second Inkling loop. The greedy loop ([inkling-loop.md](inkling-loop.md)) stopped on 2026-12-10 with the step at
**64.11 ms one card (BFP4) / 69.29 ms two cards (BFP8)**, from 79.69 / 90.58. Its stall dossier (inkling-loop.md 1.7)
found that 84% / 80% of the step is not the weight stream, and that host syncs, exchanges and unit imbalance together
cost under 2 ms. The rest is the op count: ~3,100 ops a step at ~18 us each. This loop alternates co-design slices
(`codesign-optimization`, Regime 3) with short greedy sweeps (`optimization`, Regime 1). Every slice needs the owner's
sign-off on its L0-L3 Contract Spec before code is written.

Numbers are in the performance contract (ADR 0006): BFP4 experts on one card, BFP8 on two over `tp:0,1`, with
bit-equivalent schedules only (ADR 0005). Anything that changes arithmetic order is a contract lever, outside the loop.

## Tracking: the files and the tool

| What | Where | Who writes it |
|---|---|---|
| State, ceiling queue, slices, cards, approvals | this file, sections 1-5 | the loop session, at every step |
| Every silicon run (bench, ABBA arm, probe, profile, gate) | [runs.tsv](inkling-codesign-loop/runs.tsv) | `perfloop.py`, automatically |
| One row per configuration per stall dossier | [dossiers.tsv](inkling-codesign-loop/dossiers.tsv) | `perfloop.py dossier`, automatically |
| Workload: bench, configurations, floors, probes, op classes, gate sets | [loop.toml](inkling-codesign-loop/loop.toml) | edit when the workload changes |
| Pinned block choices (`TT_BLOCK_CHOICES`) | [blocks.tsv](inkling-codesign-loop/blocks.tsv) | copied from the greedy loop's pin; do not change mid-comparison |
| Run logs, dossier markdown | `target/perfloop/<label>/` | `perfloop.py` (not committed) |
| Scoreboard, run history, failures, roadmap | `docs/learnings/performance-scoreboard.md`, `performance-log.md`, `failed-approaches.md`, `docs/plans/roadmap.md` | the loop session, at landings and kills (AGENTS.md) |

The tool is `.agents/skills/optimization/scripts/perfloop.py`. It uses only the standard library and is generic: the
workload lives in `loop.toml`. Run it from the root of the checkout or worktree under test:

```bash
L="python3 -I .agents/skills/optimization/scripts/perfloop.py --loop docs/plans/inkling-codesign-loop"
$L status                                   # the last runs and dossiers
$L run <label> [--config one|two] [--env K=V] [--profile]
$L abba <label> --a "TT_X=0" --b "TT_X=1"    # B A A B on each configuration, verdict against the 1% kill line
$L dossier <label>                          # the probe bundle, both configurations; writes dossier.md and dossiers.tsv
$L reduce-profile <profile>/chip0           # class table and counters of one profile, no cards
$L gates light|full [--only NAME]           # the gate sets in loop.toml
$L fw-size                                  # least room per set against the 128 / 512 B bars
$L whatif <barriers-N.tsv> <profile>/skew.tsv  # S5's barrier what-if from a barrier dump and a profile, no cards
```

Every command that touches a card holds `/mnt/nvme/tt-cards.lock` for its whole duration. It resets both cards first
and after any failed run, and drives silicon only through `cargo xtask bench` or `cargo xtask silicon --release`.
Every run is appended to `runs.tsv` with its git SHA, plus `+dirty` if the tree had uncommitted changes. **Bucket C**
in this loop is defined so it can be computed: barrier% plus control% of the stamped spans of the profiled `Step(64)`
trace. The exit rule uses it.

## 1. State

Update this block at every step. It is the first thing a resumed session reads.

- **Now (2026-12-17):** slice 9 ([slice-9-grouped-experts.md](inkling-codesign-loop/slice-9-grouped-experts.md),
  approved 2026-12-16) measured at 32-row chunks: prefill **-7.1%** (1,016 tokens 28.56 s against 30.74 s,
  `1797473792` / `1797480906`), decode unchanged, agreement held; the grouped build's barrier analysis fixed
  (`627d925`). Chunks of 128-512 rows do not fit: a trace's entries grow with rows (5.76 GB a card at 32 rows), most
  of them attention's piecewise layout work. **Slice 10 approved 2026-12-17**
  ([slice-10-trace-entries.md](inkling-codesign-loop/slice-10-trace-entries.md)): the position bias as a band, the
  flash combine over the blocks as they lie, the block attention residual without per-position products; a looped
  copy record (D1) deferred. **Slice 9 landed on inkling-loop 2026-12-17** at 32-row chunks (`2bc8c960`, its
  knob and probe removed; the full gate set passed: step278 12/12 `1797525096`, silicon_tp_inkling `1797528557`, serve
  `1797529667`, step12_mnist 8/8 `1797530737`, Qwen4's four layers `1797530753`, conformance 0 unexpected).
  **Slice 10 landed on inkling-loop 2026-12-17** (`9a641627`, S10.1-S10.3; D1 deferred): prefill **-33.4%** at
  1,016 tokens (28.56 s -> **19.03 s**; 504 tokens -33.9%), decode +0.04%, build 1,372 s -> 534 s (`1797531599` /
  `1797532343`); dummy entries a row 655k -> 111k at 32 rows. Slice gates passed (step278 12/12 `1797533995`,
  silicon_tp_inkling 2/2 `1797537287`, Qwen4's four layers `1797538344`). Next: inkling-loop goes to the Qwen4
  session's `qwen4-combined` for one full gate set before main (pushed on the owner's OK); then the trace work
  (D1's copies, 31.5% of entries; 128-row chunks; a trace that does not grow with rows).
- **Now:** cycle 2, Phase A, step 13: slice 7 (batched: N6, N4c, DSpark's chunk path;
  [slice-7-batch.md](inkling-codesign-loop/slice-7-batch.md); sign-off waived by the owner) **landed in part,
  2026-12-15**: the **fresh start kept** (`bbe91e8`, `tt-models`): a prompt starts in its own traced pass and
  Inkling's chunks no longer zero 192 states each; the 56-token prefill **-5.48%** two cards (2,203.5 -> 2,082.8 ms,
  `1797317561`-`1797318451`), decode unchanged, tokens identical. **Killed:** N6 with its second piece a tile on
  (-0.87% decode, under the line) and the prefill chunk's plan re-split (the planned chunk +1.8% slower). N4c not
  built (no cheap mechanism). Gates: see the slice doc. Next: re-rank (section 2) for DSpark: the verify trace
  (every row's argmax, taps, rollback) and the draft on the card.
- **Before slice 7:** cycle 2, Phase A, step 12: slice 6 (`narrow-columns`,
  [slice-6-narrow-columns.md](inkling-codesign-loop/slice-6-narrow-columns.md), approved 2026-12-14) **kept,
  2026-12-15**: a weight of fewer columns than channels laid by column on a channel a column, its bytes once
  (`tt-kernels` only, landed `f0f1881`, no knob). Performance contract, B A A B: one card **55.00 ms, -2.09%**
  (`1797293679`-`1797294220`), two cards **60.33, -1.84%** (`1797294554`-`1797295425`); tokens identical; the
  56-token prefill +0.23%; Qwen4's four layers pass. `z D` 288 read entries an op -> 24, its span 32.7 -> 19.25 us.
  Full gate set on `f0f1881`: see the kept-changes line. **Next (owner, 2026-12-15): slice 7 batches N6, N4c and
  DSpark's chunk-path priorities** (an 8-row target pass near a step's cost: its planned capture, no mid-sequence
  convolution resets; [inkling-dspark.md](inkling-dspark.md) Phase B) in one spec, each item with its own knob and
  structural gate, verified together (one ABBA a configuration, leave-one-out only on a miss).
  Groundwork (2026-12-15, host):
  - *The chunk's refused plan:* `Session::apply_plan` (`session.rs:14422`) refuses a planned capture when the plan's
    rewrite of a `TransferBatch` side passes `TRANSFER_SIDE_MAX` (240): producers split batches before the rewrite and
    nothing re-splits after it. The plain chunk trace holds 40.7 M entries against the planned one's 14.5 M
    (`inkling-loop.md`). Fix: re-split the rewritten sides into paired batches in `apply_plan` (`tt-kernels`).
  - *The 192 resets* (48 slot visits x 4 states, `Inkling::fixed`, `inkling.rs:2855`): a masked zero by the chunk's
    `start`, in the one chunk trace, so every chunk pays them (445 entries, 18.9 ms a chunk, 5.2%). Mid-sequence
    chunks are already correct; zero the states once at a prompt's start, outside the chunk trace.
  - *Composed multi-row paths* (no `t == 1` fast form): `attention_sinks`, `short_conv::residual`/`silu`,
    `KvConv`'s dynamic taps, the relative-bias table, `attention_residual`'s expand.
  - *Measurement:* the bench reports the 56-token prefill only (7 chunks); one chunk's time needs a timer per
    `run_outputs` in `prefill`, through `profile_mode`.
  - *N6:* `z = cat[ux, rms(m)]`, `ux = rms(x)` shared by an `x`'s gates; `rms(m)` begins at packed row 72,
    mid-tile. A joint row means the norm writes at that offset (the seam moves to its writer); padding the
    seam to a tile would change the in-tile dot product's grouping (check on the specification model first).
- **Fixed bug (2026-12-15, found by the Qwen4 session; fix `e39ac43`, its `f0e0237`):** C2′'s kept zero row (`Session::zero_row`, a row gather's
  padding) is wrong after traces are captured and dropped. In a capture that cannot pause (planned), the row is made
  by a device op *inside* the trace (`metadata` executes work) yet kept session-wide in `zero_rows`; the trace's
  residency or release then leaves it non-zero (ttsim repro: `step325_delta_rule`'s
  `the_composition_is_right_after_dropped_traces`, on `qwen4-dev`; 2,123 of 18,432 values wrong; correct with
  `set_gather_pad_zero(false)`). `softmax_mask` has the same pattern. The Qwen4 session is fixing it (a capture-local
  list for rows and masks made in a capture). Checked here: step316 5/5 (ttsim); step278 12/12 (`1797307317`);
  decode 55.02 ms one card (`1797304838`), 60.37 two (`1797305012`) against slice 6's 55.00 / 60.33, tokens identical.
- **Before slice 6:** cycle 2, Phase A, step 11: row N4b bounded and its mechanism measured on `e6f4935` (`probe/n4b`, never
  merged; performance contract). N4's whole products free: -3.77 ms (-6.69%) one card, where slices 4 and 5 left it.
  Only their `B` reads free: **-2.23 ms (-3.97%) one card, -2.09 (-3.39%) two**; the mixes' scores alone -1.11
  (-1.96%), the message gates' `z D` about -1.13. Cause: a unit pays ~0.33 us a read entry and both read small ones;
  `z D` 288 entries of one BFP8 tile, because `D` (`[144, 2]` tiles) is narrower than the 8 channels and so stays
  interleaved. The mechanism as a probe (narrow weights laid by column, at 4x their bytes): **-1.155 ms (-2.06%) one
  card, -1.204 (-1.96%) two, bit for bit**. **Slice 6 spec drafted, waiting for the owner's approval:**
  [slice-6-narrow-columns.md](inkling-codesign-loop/slice-6-narrow-columns.md) (a narrow weight laid by column on its
  own `cols` channels, its bytes once; `tt-kernels` only; predicted -1.0 to -1.2 ms one card, -1.1 to -1.2 two).
  **Approved 2026-12-14**; the remote `inkling-loop` (PR #68, DSpark) merged in first (`3867187`).
- **Before N4b's bound:** cycle 2, Phase A, step 10: slice 5 (`slot-gap`, [slice-5-slot-gap.md](inkling-codesign-loop/slice-5-slot-gap.md),
  approved 2026-12-14) **kept, 2026-12-14**: residency's repair pass moves a class off the bytes of any class whose
  lifetimes come within 2 ops of its own, where the region has room (`tt-kernels` only, landed `964b759`, no knob).
  Performance contract, B A A B: one card **56.15 ms, -2.07%** (`1797268809`-`1797269381`), two cards **61.47,
  -2.06%** (`1797269615`-`1797270475`); tokens identical; the 56-token prefill -0.02%; Qwen3.5-4B decode -0.28% /
  -0.11%, its prefill -1.3% / -1.2%. Kept barriers in the decode trace 2,816 -> 2,429, reuse-held 477 -> 90; program
  cache unchanged. Full gate set on `964b759`: see the kept-changes line.
- **Before slice 5:** cycle 2, Phase A, step 9: row N3 located and bounded on `f5429a6` (`probe/n3-space`, never
  merged). The decode trace's 477 reuse-held barriers are 463 in L1: residency's first fit gives classes with adjacent
  lifetimes the same bytes (1,322 such pairs in the applied plan). A repair pass after the fit measured -1.18 ms
  (-2.06%) one card (`1797202140`-`1797202657`) and -1.27 ms (-2.03%) two (`1797202829`-`1797203700`): slice 5.
- **Slice 4:** cycle 2, Phase A, step 8: slice 4 (`mix-softmax`, [slice-4-mix-softmax.md](inkling-codesign-loop/slice-4-mix-softmax.md),
  approved 2026-12-12) **kept, 2026-12-13**: the short softmax's element-wise programs over one 4-row group's live rows
  and attention's scale in L1 (`SCALED_SOFTMAX`, the product's `mul_scalar` joined), `tt-kernels` and `burn-tt`.
  Performance contract, B A A B against `a35d244`: one card **57.329 ms, -1.32%** (`1797185967`-`1797186687`), two
  cards **62.734, -1.25%** (`1797186922`-`1797187923`), the 56-token prefill -0.12%; tokens identical. Under the
  prediction's middle (-0.9 to -1.4 ms): the scores op's span 46.0 -> 38.7 us, not <= 35. `TT_MIX_SOFTMAX` deleted;
  step321's footprint gate restated as no program a shape (the per-unit check is the model's space report: 217,504 of
  245,760 B). The full gate set on `6150933` passes (`1797188511`-`1797194328`, conformance). Next: N3's split of the
  468 reuse-held barriers by space, then the slice 5 spec for the owner.
- **Before slice 4:** cycle 2, Phase A, step 7: section 2 re-ranked (2026-12-12) with two measured bounds on `probe/n4-tail` (never
  merged, from `fb8c9f4`): the mixes' short softmax left out **-2.10 ms (-3.61%)** one card (`1797095262`-`1797095795`;
  row N4a), and the barriers held only by a reused slot pruned **-1.34 ms (-2.31%)** (`1797096369`-`1797096904`; 468 of a
  decode step's 2,807 kept barriers, counted by a read-after-write-only analysis, `1797096019`; row N3).
- **Slice 3:** cycle 2, Phase A, slice 3 (`gate-cat`, [slice-3-gate-cat.md](inkling-codesign-loop/slice-3-gate-cat.md),
  approved 2026-12-12) **killed, 2026-12-12**: -0.31% one card (`1797046482`-`1797047007`), -0.30% two
  (`1797047183`-`1797048068`), performance contract. The structural gate on ops a step was met (2,808 -> 2,720), but the
  product reading its `A` from the pieces' twins is 6.8 us slower a gate (face-row runs at a mid-tile seam), which
  takes back half the 1.14 ms of cats removed. Code unmerged on `opt/slice-gate-cat` (`7783a99`). The `probe-n456`
  worktree removed; the branch `probe/n456` (never merged) kept, as rows N4 and N5 still need its hooks. Kept from the slice's work: step285's pre-existing failure fixed (`33ffc0d`, the DAG fuser passes
  over a softmax's leading `max_dim`); the light set on it passes: step278_inkling 12/12 (`1797048454`), step12_mnist
  8/8 (`1797052006`). Next: re-rank section 2 (N6 out unless re-specced as producers writing one
  joint packed row), then the next slice's spec for the owner.
- **Before slice 3:** cycle 2, Phase A, step 6: slice 2 (`norm-rows`, [slice-2-norm-rows.md](inkling-codesign-loop/slice-2-norm-rows.md))
  **kept, 2026-12-11**: the gates' `unit(h)` made once a visit (`tt-models`), one row of a multi-row result moved as a
  row (`burn-tt`, `View::row_split`), and the move writing the row's packed twin (`tt-kernels`, the approved L1
  amendment). Performance contract, tokens identical: one card **58.089 ms, -0.98%** (6 runs a side,
  `1797012436`-`1797017506`), two cards **63.463, -1.06%** (`1797015455`-`1797016463`), the 56-token prefill -0.77%,
  Qwen3.5-4B -0.04% / +0.02%. Kept by the spec's line (killed only under 1% on both). Under the prediction (-1.5 to
  -2.9 ms): the row moves stay behind full barriers, their slots reused by the next op's output after the norm
  (write-after-read, section 2 row N3). `TT_ROW_ONE_SPLIT` deleted. The full gate set on `6b3650f` passes (2026-12-11): step278_inkling 12/12
  (`1797018725`), silicon_tp_inkling 2/2 (`1797022271`), silicon_serve on two cards (`1797023425`), step12_mnist 8/8
  (`1797024561`), Qwen4's four layers (`1797024576`), Burn conformance (no unexpected result). **Phase B after slice 2:** card B6 (a message gate's gain half first)
  **killed, +1.15% one card and two** (§4). **Phase B stopped after B6**: no card predicts 1% within a card's scope; the
  items at 1% and above (N3-N6, section 2) are new mechanisms. The stall dossier `dossier-2026-12-11b` (section 6): one card
  58.064 ms, two 63.518, gap ratio 6.58x / 6.57x, bucket C 32.8% / 28.9%: **not converged**. Rows N4-N6 bounded
  (`probe/n456`, `TT_PROBE_CACHE`, timing only): N6 the gates' cats **-2.03 ms (-3.49%) one card, -2.00 (-3.14%) two**;
  N4 the one-tile long-K products as if free -3.95 ms (-6.8%, an upper bound); N5 the router's column -0.87 (-1.49%).
  **Slice 3 spec drafted, waiting for the owner's approval:** [slice-3-gate-cat.md](inkling-codesign-loop/slice-3-gate-cat.md)
  (a one-row product reads its packed `A` from the cat's pieces' twins; `burn-tt` fuser and `tt-kernels`; predicted
  -1.6 to -2.0 ms on each configuration).
- **Cycle 2 before the slice:** the stall dossier after slice 1 and its Phase B (`dossier-2026-12-11`, section 6):
  one card **58.659 ms**, two **64.013** (-8.5% / -7.6% since the last dossier); gap ratio 6.64x / 6.62x, bucket C
  32.4% / 28.9%: **not converged**. Section 2 re-ranked: norms joined into their neighbours first, the short
  convolutions' windows without their `cat` second. N1 bounded: every norm free **-7.74 ms (-13.2%)** one card
  (`1796989983`, timing only).
- **Cycle 1 (slice 1, then Phase B):** Phase A, step 6: slice 1 (`router`, [slice-1-router.md](inkling-codesign-loop/slice-1-router.md)) **kept,
  2026-12-11**, after the early stop (2026-12-10) and the owner's go-ahead for a debugging pass: the scores op chunked
  (24 tile rows, double-buffered), four blocks a transpose, its tiles read as channel spans (`span_reads`); the tail's
  pick one `INDEX_PICK` entry a group of 8 tiles (firmware: k index columns over up to 32 source tiles). ABBA
  `TT_ROUTE_JOINED` (retired at landing): one card **-0.99 ms (-1.56%)**, 62.49 ms (`1796948158`-`1796948694`); two
  cards **-0.80 ms (-1.16%)**, 67.95 (`1796948963`-`1796949830`); the 56-token prefill -36 ms (-1.77%,
  `1796950219`-`1796950797`). Both arms carry the new `INDEX_PICK`. The full gate set on `5c404aa` passes (2026-12-11):
  step278_inkling 12/12 (`1796951278`), silicon_tp_inkling 2/2 (`1796954852`), silicon_serve on two cards (`1796955975`), step12_mnist 8/8 (`1796957115`), Qwen4's four layers on two cards (`1796957131`) and Burn conformance (no unexpected result). Merged into `inkling-loop` (fast-forward). **Secondary-cliff audit** (`1796957923`, one card,
  profiled, `TT_SPACE_REPORT=1`): the fullest unit's program cache holds 174.7 of 240 KiB in the decode traces (72.8%,
  was 68%) and 212.6 in the prefill chunks (88.6%, was 83%): 27 KiB left, the watch item for the next joined ops;
  fw-size: dm_b's profile image 80 bytes under its slot. Traced, the joined tail is 35.2 us a visit (24 a step,
  0.85 ms, 2.8%), the scores op 20.0. **Phase B, card B1 killed** (-0.28% one card, -0.16% two; §4). **Card B2** (E3a
  retried) **kept: -4.28% one card (59.8 ms), -4.16% two (65.2)**, prefill -0.66%; landed with the owner's go-ahead,
  `TT_SPLIT_ROW` retired. The full gate set on `d1fe60c` passes (2026-12-11): step278_inkling 12/12 (`1796966281`),
  silicon_tp_inkling 2/2 (`1796969889`), silicon_serve on two cards (`1796971064`), step12_mnist 8/8 (`1796972189`),
  Qwen4's four layers on two cards (`1796972205`), Burn conformance (no unexpected result); merged into `inkling-loop`
  (fast-forward). **Card B3** (the message mixes' queries made at load, the previous pass's states stacked once a pass)
  **killed: -0.39% one card, -0.35% two** (§4). **Card B4** (a one-query step's position bias from its keys' gathered
  profile rows, not the table and its two transposes) **kept: -2.09% one card (58.6 ms), -1.73% two (64.1)**, prefill
  +0.06%. **Card B5** (a one-query step's sinks reshaped from the projection's row, not a swapped view) **killed:
  +0.04% one card, +0.07% two**: the sinks' copy stayed (a native repack in place of a block copy) and one join was lost
  (§4). Phase B done (5 cards: 2 kept, 3 killed). Next: the stall dossier.
- **Baseline:** 64.087 ms one card (`1796920567`), 69.276 ms two cards (`1796919699`). Code at `20d5481`.
- **Last dossier:** `2026-12-11b` (section 6; dossiers.tsv rows 5-6): one card 58.064 ms, two 63.518; gap ratio 6.58x /
  6.57x, bucket C 32.8% / 28.9%, not converged. **Before it:** `2026-12-11` (rows 3-4): gap ratio 6.64x / 6.62x, bucket C
  32.4% / 28.9%, not converged. **Before it:** `2026-12-10` (inkling-loop.md 1.7; dossiers.tsv rows 1-2). Gap ratio 7.3x / 7.2x; bucket C
  29.7% / 27.8%. Not converged.
- **Tool check:** `perfloop.py run` on card 0 with `TT_SPACE_REPORT=1`: 64.110 ms (`1796929004`), the baseline unchanged.
  Fixed 2026-12-10: the tool's own ledger appends marked every later run `+dirty` (the calibration's seven rows
  corrected by hand, no code had changed); `whatif` added (decode-small-ops S5's barrier what-if, no cards).
- **Per-op calibration (row 0, done):** a kept barrier costs **~1.5 us** (`1796931234`-`1796932776`).
- **Open approval:** none (the next slice's spec is not drafted yet).
- **Kept changes since the last full gate set:** 0. **Slice 6's full set (2026-12-15, on `f0f1881`):** all passed (`perfloop gates full`, 2026-12-15): `step278_inkling` 12/12 (`1797297999`), `silicon_tp_inkling` 2/2 (`1797301638`), `silicon_serve::inkling_serves_on_two_cards` (`1797302762`), `step12_mnist` 8/8 (`1797303867`), Qwen4's four layers (`1797303883`), Burn conformance (no unexpected result). **Slice 5's full set (2026-12-14, on `964b759`):** passes: `step278_inkling` 12/12 (`1797277099`), `silicon_tp_inkling` 2/2 (`1797280635`), serve on two cards 1/1 (`1797281777`), `step12_mnist` 8/8 (`1797282910`), Qwen4's four layers (`1797282926`), conformance (no unexpected failures or passes). **Slice 4's full set (2026-12-13, on `6150933`):** passes. **Slice 2's full set (2026-12-11, on `6b3650f`):** passes. **B2's full set (2026-12-11, on `d1fe60c`):** passes. **Slice 1's full set (2026-12-11, on `5c404aa`):** passes. **C2u's full set (2026-12-10, on `03f4a22`):** passes but for
  `step278_inkling` (`1796936370`), whose failure was its test's, not C2u's: the toy model's weights were unseeded, a
  new model each run, and a draw whose top-1 margin (0.0002) fell under the card's rounding difference from Flex
  (1.6e-2) failed the eager toy test by chance. Seeded (7), the traced toy test met a tie of its own, at `30b06fe`
  (its last pass) as at `03f4a22`: margin 0.0179 under 3.1e-2 measured, traced and fixed-shape runs bit for bit.
  `ladder_support::compare` now accepts a differing top-1 only under that measured rule (the host's margin under
  the largest difference at the agreeing positions before it; a free-running generation is compared up to where it
  parts). Re-run on card 0: the toy tests 4 / 4 (`1796942608`), `trace_footprint` (`1796942681`), which the failed
  set had not reached. `silicon_tp_inkling` `1796939387`, `silicon_serve` `1796940508`, `step12_mnist`
  `1796941613`, Qwen4's four layers `1796941629`, conformance: pass.

## 2. Ceiling queue (Phase A candidates, ranked)

Each row needs a bound from measurements before a spec is drafted. Re-rank after every dossier.

**Ranking of 2026-12-15, after slice 7** (fresh start kept; N6 and the chunk plan killed):

1. **DSpark's verify on the card** (inkling-dspark.md Phase B): a verify trace key (every row's argmax and the 4 tap
   rows, no mid-sequence reset: now free), convolution-state rollback, then the draft traced (folded `[vocab, 256]`
   head). The 8-row chunk is ~297 ms host-timed (2,082.8 / 7) against a ~147 ms budget at k = 7: its composed multi-row
   paths (attention sinks, short convolutions, the dynamic taps, the relative-bias table) are the next chunk lever.
2. N1's rest, N5 (the router's `x` as a row, -1.49%), N2; N3's last 90.
3. N4c only with a new mechanism (the scores already read by column runs).

**Ranking of 2026-12-15** (after slice 6 kept, -2.09% / -1.84%):

1. **N6** the gates' cats as one joint packed row written by the producers (bound -3.49%; a new spec, three crates).
2. **N4c** the scores' reads (bound -1.96% one card, `probe/n4b`): the mixes' stacked states (an activation, the
   `cat`'s result) read in ~5 KB entries; laid for their one reader. Needs its mechanism measured.
3. N1's rest (norms joined into producers), N5 (-1.49%; the router's weight is read by the sum-products path, which
   slice 6 did not reach), N2; N3's last 90.

**Ranking of 2026-12-14, after N4b's bound** (`probe/n4b`):

1. **N4b, `z D` part:** narrow weights laid by column on their own channels (mechanism measured -2.06% / -1.96%, bit
   for bit; `tt-kernels` only): **slice 6, drafted**.
2. **N6** the gates' cats as one joint packed row written by the producers (bound -3.49%; a new spec, three crates).
3. **N4c** the scores' reads (bound -1.96% one card): the mixes' stacked states laid for their one reader (an
   activation, the `cat`'s result; read in ~5 KB entries). Then N1's rest, N5, N2, N3's last 90.

**Ranking of 2026-12-14** (after slice 5 kept, -2.07% / -2.06%):

1. **N4b** the one-tile products' reads (the larger part of the scores op's 38.7 us; needs a bound first).
2. **N6** the gates' cats as one joint packed row written by the producers (bound -3.49%; a new spec, three crates).
3. N1's rest (norms joined into producers), N5 (-1.49%), N2; N3's last 90 reuse-held barriers (classes without room;
   the bound's rest about -0.15 ms).

**Ranking of 2026-12-13** (after slice 4 kept, -1.32% / -1.25%; N4a's rest, the scores op's 38.7 us against the
bound's free op, is N4b's reads and the five softmax batches' handshakes):

1. **N3** slots reused by the next op: located 2026-12-13 in residency's first fit (463 of 477 in L1); the repair
   pass measured -2.06% / -2.03% (`tt-kernels` residency only): **slice 5, drafted**.
2. **N4b** the one-tile products' reads (now the larger part of the scores op's 38.7 us; needs a bound).
3. **N6** as one joint packed row; N1's rest, N5, N2.

**Ranking of 2026-12-12** (after slice 3's kill; by reachable gain over the mechanism's size, rows below):

1. **N4a** the mixes' scaled short softmax over live rows (bound -3.61%, predicted -1.6 to -2.4%; `tt-kernels` +
   `burn-tt`): slice 4, **kept 2026-12-13** (-1.32% / -1.25%).
2. **N3** slots reused by the next op (bound -2.31%; `tt-kernels` capture allocation only): next, after a split of the
   468 barriers by space (GDDR, where a fresh slot is free, or L1, where it is not).
3. **N4b** the one-tile products' reads (from stamps ~-1.5 to -2.5 ms, not measured; read helpers or a K chain, a
   new mechanism).
4. **N6** the gates' cats as one joint packed row written by the producers (bound -3.49%; three crates).
5. N1's rest (norms joined into producers), N5 (-1.49%), N2 (0.8-1.6%).

**Ranking after `dossier-2026-12-11`** (classes of one card's profiled spans, ms (ops a step); the rows below keep
their history):

| # | Ceiling | Evidence | Bound now | Status |
|---|---|---|---|---|
| N1 | **Norms joined into their neighbours** (row 4's fusion flushes at norms; generic: any decoder) | norms 8.64 ms (475 ops, ~18 us each), the largest class on one card (8.85 / 492 on two). B2: removing the repack before each head's norm (its last boundary) gave ~19 us an op removed | **every norm free: 50.916 against 58.659 ms, -7.74 ms (-13.2%)** (`1796989983` against `1796986690`; `TT_PROBE_FREE_OPS=rms_norm` through a hook on `probe/n1-norms`, never merged). The barrier dump: all 225 kept barriers between adjacent norm ops are real dependencies; 88 follow a per-element repack of the norm's input row (`attention_residual`'s per-query `narrow`), 33 a packed row, 48 the head norms' split, 44 a norm of a norm | slice 2 ([spec](inkling-codesign-loop/slice-2-norm-rows.md)): the repacks as row moves and the gates' duplicate norms, -1.5 to -2.9 ms; the rest (norms joined into producers with an in-op fan-in) a later slice | slice 2 drafted, waiting for approval |
| N3 | **A trace's freed slots not reused by the next op** (`tt-kernels` capture allocation; generic: every traced model) | Slice 2's barrier dump (`1797014266`): each split row of a mix's rows 1 and up waits on a **full** barrier behind the previous row's `rms divide gather`, a write-after-read hazard only: the norm frees the materialised row and its twin, and the next op's output is allocated in the same slots. The repacks before them were held the same way. Not yet counted trace-wide | **counted and bounded 2026-12-12** (`probe/n4-tail`, never merged): a second analysis with read-after-write dependencies only (`TT_PROBE_BARRIERS_RAW`) finds **468 of the decode step's 2,807 kept barriers held only by a reused slot** (359 sparse, 109 full; `1797096019`): `rms_norm -> rms_norm` 104 full, `float_mul -> float_add` 92, `conv/state shift -> float_add` 67, `float_scatter_nd -> float_matmul`, `float_mul -> tt_l2_clip` and `attention/sinks -> float_matmul` 48 each; the prefill chunk's planned trace none. Pruned as if no slot were reused (timing only, results wrong): one card **56.738 / 56.768 against 58.076 / 58.109 ms, -1.34 ms (-2.31%)** (`1797096369`-`1797096904`), an upper bound | **located 2026-12-13** (`probe/n3-space`): 463 of 477 in L1, residency classes one op apart in the same bytes; a repair pass after the fit -1.18 ms (-2.06%) one card, -1.27 (-2.03%) two, bit for bit (`1797202140`-`1797203700`): slice 5 ([spec](inkling-codesign-loop/slice-5-slot-gap.md)), **kept 2026-12-14**: -2.07% / -2.06%, reuse-held 477 -> 90 |
| N4 | **One-tile products with a long K on one or two units** (generic: any one-row product with few output tiles, routers, low-rank downs, Qwen4's hyper-connections) | Slice 2's profile (`1797025339`): the residual mixes' scores with their scale and softmax, `[nq, h] x [h, n <= 32]` in F32 (K 72 tiles, one output tile), **one unit, 42-48 us**, 106 stamped (5.1 ms of spans), push-bound (24 us of pushing); a message gate's `z D` (`[1, 4,608] x [4,608, 64]`, two output tiles) **two units, ~33 us**, 92 stamped (3.0 ms). Bit for bit only as a K chain (the accumulator handed on in order: the retired `TT_STREAM_HANDOFF`, killed for large products where GDDR bound it; here latency binds), not split-K (another order, failed-approaches) | products as if free (`TT_PROBE_CACHE=smallmm`): **-3.95 ms (-6.8%)** one card (`1797033743` against `1797033090`), an upper bound: the scores op is push-bound, which a K chain does not spread; the reachable part needs its own bound | split 2026-12-12 into N4a and N4b |
| N4a | **The mixes' scaled short softmax over a tile's live rows** (generic: any short-row softmax of a few rows, scaled or not) | Slice 3's profile (`1797045386`), the scores op's critical unit, mean of 106: product reads 16.0 us, math 4.0, then **25.3 us of scale and softmax** in six batches: the scale's GDDR round trip (~4.5 us) and `softmax_short_rows`' five kernels over all 32 rows (`SUB_EXP` 2.5 us, `DIV` 2.8) where `nq` 1-3 rows hold data | the short softmax left out (`TT_PROBE_CACHE=shortsm`, `probe/n4-tail`): one card **56.008 / 56.023 against 58.106 / 58.121 ms, -2.10 ms (-3.61%)** (`1797095262`-`1797095795`) | **slice 4 kept 2026-12-13** ([spec](inkling-codesign-loop/slice-4-mix-softmax.md)): -1.32% / -1.25%, the span 46.0 -> 38.7 us |
| N4b | **One-tile products' reads on one or two units** (generic: any one-row product with few output tiles) | Profile `1797284812` (after slice 5): `z D` 288 read entries of one 1,152 B BFP8 tile an op (`D` `[144, 2]` tiles stays interleaved: by column on 8 channels would take 4x its bytes), all read ahead by idle units; the scores 62 entries of ~5 KB (F32 states), 18.0 us on one unit. A unit pays ~0.33 us an entry | reads free (`TT_PROBE_THIN_B`): **-2.233 ms (-3.97%) one card, -2.086 (-3.39%) two** (`1797285921`-`1797287674`); scores alone -1.105 (-1.96%); mechanism for `z D` (narrow weights by column, `TT_PROBE_NARROW_COLUMNS`): **-1.155 (-2.06%) / -1.204 (-1.96%), bit for bit** (`1797290416`-`1797292058`) | `z D` part: **slice 6, kept 2026-12-15** (-2.09% / -1.84%); the scores' part: N4c |
| N5 | **The router's `x` as a row** (`sum_products_native`'s `plain_dram(x)` materialises the transposed row as a `[2304, 1]` column) | a `block copy list` of 64 units, 18-24 us, before each MoE visit's scores op (41 stamped, ~48 a step) | the copy left out (`TT_PROBE_CACHE=column`): **-0.87 ms (-1.49%)** one card (`1797033308`); needs `sum_products_rows` to read the row's tiles (an SFPU row-to-column step: the unpacker's transpose is undefined unpacking to `Dst`) | candidate, ranked 4 |
| N6 | **A message gate's `cat` read by its product** (`z = [rms(x); rms(m)]`, a `float_cat` of two one-row results on the last dimension: a per-element `native repack`) | 92 stamped, 10-15 us, between the gate's norms and its `z D` | the cats left out (`TT_PROBE_CACHE=lastcat`): **-2.03 ms (-3.49%)** one card (`1797033526` against `1797033090`), **-2.00 (-3.14%)** two (`1797034338` against `1797034000`). Slice 3 (the product's `A` read from the pieces' twins) reached -0.31% / -0.30%: the seam's face-row reads cost the product +6.8 us a gate | **slice 3 killed 2026-12-12**; reachable only with the pieces written into one joint packed row (a new spec) |
| N2 | **The short convolutions' windows without their `cat`** (burn-tt's state shift and the conv's chain reading `[state, x]` as two sources) | cats/conv 5.61 ms (426 ops); each conv a `float_cat` row gather list (~9.5 us) before its chain; B5's search (section 4): two crates | ~96 cats a step at 5-10 us: 0.5-1.0 ms (0.8-1.6%) | candidate |
| 3 | Sparse barriers as local waits (row 3 below) | what-if -0.74 / -1.24 ms (2026-12-10) | unchanged | blocked (edge credits killed for decode) |
| - | Program cache (gate) | fullest unit 217.7 of 240 KB (88.6%), 13,177 ops | 28 KB left | a gate: slice 2 must not grow it past the cache |
| - | Firmware headroom (gate) | `fw-size` profile 84 B least room (dm_b), release 1,904 B | - | a gate |

**History (ranked 2026-12-10):**

| # | Ceiling | Evidence | Bound now | Status |
|---|---|---|---|---|
| 0 | ~~**Calibrate the per-op cost**~~ | ABBA `barrier-prune-calibration`, B `TT_BARRIER_PRUNE=0` (`1796931234`-`1796932776`): one card 66.678 / 66.712 against 64.073 / 64.130 ms, **+2.59 ms (+4.05%)** for 1,701-1,821 barriers put back a decode trace; two cards 72.456 / 72.327 against 69.229 / 69.398, **+3.08 ms (+4.44%)** for 1,989-2,123. **~1.5 us a kept barrier** (1.42-1.55), the release meter's median latency (1.42 us, P0b), against the census's ~7 us an entry. Unpruned traces were not refused | a run boundary 1.5 us; the ~18 us an op is the op's own work | **done 2026-12-10** |
| 1 | **Slice 1: the MoE visit's router as one joined op with an in-op fan-in** ([spec](inkling-codesign-loop/slice-1-router.md)) | A visit is 8 runs, ~340 us (16.3 ms a step profiled, 29% of spans). Its router (x's broadcast, `x W` in F32, the column sum + sigmoid + bias on 4 units, top-k + pick on 1 unit) is **138 / 147 us a visit, 6.6 / 7.1 ms a step**, against ~3 us of bytes; the pick's data lands 24 us after its reserve (GDDR round trips). Second workload: Qwen4's softmax router | **-2.0 to -3.6 ms one card (3.1-5.6%), -2.0 to -3.8 two (2.9-5.5%)**; 0.22 ms of it barriers, the rest work removed | **kept 2026-12-11**: -1.56% one card, -1.16% two |
| 1a | ~~The rest of the visit (`down`, the halves' sum) as joined parts~~ | Every kept barrier in a visit holds a cross-unit dependency (`gate`/`up` read one unit's ids, `down` every unit's `h`; the exchange an agent op): the join rule forbids them as parts. Joinable: the glue (killed alone, -0.31%) and the remap, ~1 run a visit | ~1 run x 48 x 1.5 us = 0.07 ms, plus the glue's ~0.3 | under the line; the router (row 1) is the part of (a) with headroom |
| 2 | **Dispatch density by join, trace-wide** (generic: any decoder) | ~3,050 kept barriers a step; each holds a cross-unit dependency (pruning took the rest) | all barriers at 1.5 us: 4.6 ms, reachable only where a fused op removes the dependency, not by joining | re-bound: only fused work (row 1's mechanism: fan-in / fan-out inside one op) moves it; norms (8.0 ms) the next candidate |
| 3 | **Sparse barriers as local waits** (A2 of decode-small-ops; S5's what-if, `perfloop.py whatif`, profile time) | 1,556 sparse + 1,492 / 1,588 full kept barriers. What-if one card **-0.74 ms** (no wait latency) / -1.24 (1.4 us a wait); two cards -0.63 / -1.12; every barrier as waits -0.91 to -1.69 / -0.82 to -1.61. The mechanism is H4/X6 edge credits, **killed for decode** (failed-approaches; retry only for a prefill-only rule): its retry condition does not hold | ~1.0-1.9% before the credits' own cost, which exceeded the barriers' at batch 32 | not proposed; the fan-in in row 1 uses it once, inside an op |
| 4 | **L0 fusion flushes** (`burn-tt::fusion` cutting clusters at norms, views, custom ops) | `tt_chain` and `rms_norm` cannot be freed by the probe; chains plus products with small ops ~6-8 ms of spans | the free-op bound, -14.0% / -11.9% (all small ops); removing barriers alone is worth 1.5 us a run | open, after slice 1 (its L0 router pattern is the first) |
| - | ~~Barriers with no data dependency~~ | Already pruned by default (`TT_BARRIER_PRUNE`, decode-small-ops A1, 2026-10-26). The probe's "unneeded" 1,700-1,800 are the ones pruning merges away (5,134 lowered ops become ~3,100) | 0 | done before this loop |
| - | Program cache | Space report (`1796929004`, one card): the fullest unit holds 166 KB of its 240 KB program cache in the decode traces (68%) and 204 KB in the prefill chunks (83%). The greedy loop's C2r first refused at capture with a full cache | - | a gate: a slice must not compile shapes into programs |
| - | Firmware headroom | `fw-size`: profile set 252 B least room (role_t1), release 1,904 B. Only a gate: needed only when a spec's L3 grows firmware | - | a gate, not a ceiling |

## 3. Slices (Phase A)

One row per slice. Each slice links its spec, its approval and its structural-gate results.

| Slice | Spec | Approved | Branch | Structural gates (target / measured) | Secondary-cliff audit | E2E one / two | State |
|---|---|---|---|---|---|---|---|
| 6 `narrow-columns` | [slice-6-narrow-columns.md](inkling-codesign-loop/slice-6-narrow-columns.md) | **2026-12-14** | `opt/slice-narrow-columns` | `z D` entries 288 -> <= 40 an op, span 32.7 -> <= 20 us; stored weight bytes unchanged; bit for bit; program cache unchanged / **24, 19.25 us**; bytes once by test; bit for bit; cache not measured | prefill +0.23%; the router not reached | **-2.09% / -1.84%** | **kept** (`f0f1881`) |
| 7 `batch` (N6, N4c, chunk path) | [slice-7-batch.md](inkling-codesign-loop/slice-7-batch.md) | waived 2026-12-15 | `opt/slice-7` | prefill chunk plan not refused; N6 cats 95 -> 0; resets out of the chunk / refusal gone; cats 95 -> 4; resets gone | the planned chunk +1.8%; N6 -0.87% decode | **prefill -5.48%** (decode 0) | fresh start **kept** (`bbe91e8`); N6, re-split killed |
| 5 `slot-gap` | [slice-5-slot-gap.md](inkling-codesign-loop/slice-5-slot-gap.md) | **2026-12-14** | `opt/slice-slot-gap` | reuse-held barriers 477 -> <= 100; kept 2,816 -> <= 2,450; region at most the budget, resident bytes equal; bit for bit; program cache under 230 KB / **90**, **2,429** (met, `1797268310`); 95,680 of 98,304 B, none left out (met); bit for bit (met); unchanged, 217,504 B (met, `1797268577`) | no firmware change; the `Rows` stage 1.285 s against 1.258 | predicted -1.1 to -1.2 / -1.2 to -1.3 ms; measured **-1.19 / -1.29 ms** (-2.07% / -2.06%) | **kept 2026-12-14** (`964b759`) |
| 4 `mix-softmax` | [slice-4-mix-softmax.md](inkling-codesign-loop/slice-4-mix-softmax.md) | **2026-12-12** | `opt/slice-mix-softmax` | scores op batches 7 -> 6; its span 47.5 -> <= 35 us; lone scale before a short softmax 0; bit for bit; program cache under 230 KB / **6** (met); **46.0 -> 38.7 us** (missed); **0** (met); bit for bit (met); 237,820 B with the row limit for every group count, **217,504** with it for one group only (met, `dfac10e`) | fullest unit 217,504 of 245,760 B (`1797188255`); no firmware change | predicted -0.9 to -1.4 / -0.9 to -1.4 ms; measured **-0.76 / -0.79 ms** (-1.32% / -1.25%) | **kept 2026-12-13** (`6150933`) |
| 3 `gate-cat` | [slice-3-gate-cat.md](inkling-codesign-loop/slice-3-gate-cat.md) | **2026-12-12** | `opt/slice-gate-cat` (`7783a99`, unmerged) | lone `float_cat` repacks 92 -> 0; ops a step 2,808 -> <= 2,720; bit for bit / 92 -> 6 stamped (not met: gates sharing `unit(h)` start their block at a norm); **2,720** (met); bit for bit (met) | not run (killed) | predicted -1.6 to -2.0 / -1.6 to -2.0 ms; measured **-0.18 / -0.19 ms** | **killed 2026-12-12** |
| 2 `norm-rows` | [slice-2-norm-rows.md](inkling-codesign-loop/slice-2-norm-rows.md) | **2026-12-11** (L1 amendment the same day) | `opt/slice-norm-rows` | `rms_norm` repacks 75 -> <= 10; norm ops 515 -> <= 420; ops a step 2,784 -> <= 2,680; bit for bit / **75 -> 0** (met); norm-labelled 580 -> 564, the statistic's gathers 392 -> 367 (not met: each repack is now a split row charged to the norm); 2,784 -> 2,808 profiled (not met; this profile's windows hold ~2.5% more of every fixed class, routed 82 against 80); lowered decode trace 4,557 -> 4,517; bit for bit (met) | fullest unit 217,716 of 245,760 bytes, unchanged (`1797025881`) | predicted -1.5 to -2.9 / -1.4 to -2.8 ms; measured -0.57 / -0.68 ms | kept 2026-12-11 |
| 1 `router` | [slice-1-router.md](inkling-codesign-loop/slice-1-router.md) | **2026-12-10** | `opt/slice-router` | router runs 4 -> 1 a visit (-144 a step); router span <= 75 / 80 us a visit; router GDDR <= 1.25 MB a visit; host syncs 0; bit for bit / - | - | predicted -2.0 to -3.6 / -2.0 to -3.8 ms; measured -0.99 / -0.80 ms | kept 2026-12-11 (`5c404aa`) |

## 4. Cards (Phase B)

At most 3-5 cards after each landed slice. Stop Phase B after 2 consecutive kills.

| Card | After slice | Prediction | ABBA one / two (runs) | Gates | Keep / kill |
|---|---|---|---|---|---|
| B1: the pick's normalisation (sum, `+eps`, divide, `x scale`) as one one-tile kernel (an `sfpu::chain`: a `SUM_COLS` link, staged `DIV` linkable; `opt/card-b1`, `5c643ae`, unmerged) | 1 | ~12 us a visit of handshakes; 24 visits a step (the audit), so ~-0.3 ms (~0.5%) | one **-0.18 ms (-0.28%)**, 62.343 / 62.358 against 62.539 / 62.515 (`1796958539`-`1796959203`); two -0.11 ms (-0.16%), 67.801 / 67.917 against 67.868 / 68.063 (`1796959421`-`1796960443`) | ttsim step323, step324, chain unit tests (mutation-checked); card 0 step324 (`1796958472`) | **killed 2026-12-11**: under 1% (~7 us a visit, the handshakes overlap more than predicted) |
| B2: E3a retried after C4 and E2' (the head split as a spread row move, the vocab narrow as a read view; `98c91f8` cherry-picked, `opt/card-b2` `f9ab616`, `TT_SPLIT_ROW`) | 1 | E3a's -0.70 ms (2026-12-09, 79 ms) as ~-1.1% of today's step | one **-2.68 ms (-4.28%)**, 59.864 / 59.823 against 62.517 / 62.527 (`1796961297`-`1796961821`); two **-2.83 ms (-4.16%)**, 65.271 / 65.171 against 68.030 / 68.073 (`1796961995`-`1796962883`). Profiles (`1796963263` on, `1796963696` off): the trace 2,977 to 2,832 ops, the replay -3.03 ms; the per-element repacks before each head's L2 clip and norm (99 ops, 20-35 us) gone, the split rows joined into their producers' ops (since E2', the repack was the last op between the projection and its norm). Prefill (56 tokens) 2,000.6 / 2,000.8 against 2,014.0 / 2,013.9 ms, -0.66% (`1796964156`-`1796964741`) | ttsim step312, step192, step313, step323; the commit hooks; full set on `d1fe60c` passes (`1796966281`-`1796972205`, conformance) | **kept 2026-12-11** (owner's go-ahead: two crates); `TT_SPLIT_ROW` retired |
| B3: what a pass's message mixes read made once (each looped layer's four message queries a `Param` at `prepared()`, not 24 `cat`s a step; the previous pass's states stacked once a pass, not in each of its 12 visits; `opt/card-b3`, `fbe8bc0`, unmerged) | 1 | ~46 standalone `cat`s a step; at B2's ~19 us an op removed, ~-0.9 ms (~1.5%) | one **-0.23 ms (-0.39%)**, 59.601 / 59.579 against 59.819 / 59.823 (`1796973382`-`1796974043`); two -0.23 ms (-0.35%), 65.003 / 65.066 against 65.237 / 65.295 (`1796974262`-`1796975277`) | tt-models' Inkling tests (8); card 0 step278's toy tests (`1796973264`) | **killed 2026-12-11**: under 1% (~5 us a `cat`: small copies off the critical path, not boundaries before a norm as B2's repacks were) |
| B4: a one-query step's position bias from gathered profile rows (`RelProj::rows`, the `[d_rel, extent]` profiles as `[extent, d_rel]` F32 rows made at `prepared()`; a decode step gathers its keys' rows and takes one `[heads, d_rel] x [d_rel, len]` product, the gathered rows read as a transposed view; the table's `[heads, extent]` product, transpose, row select and permute stay for prefill; `opt/card-b4`, `d0fcde3`) | 1 | the profile: the table's product + transpose 24 us, the select + permute + mask 35 us, the next mask + product 12 us, ~70 us an attention layer; ~40 us saved x 24 = ~-1 ms (~1.6%) | one **-1.25 ms (-2.09%)**, 58.637 / 58.610 against 59.870 / 59.875 (`1796976200`-`1796976851`); two **-1.13 ms (-1.73%)**, 64.029 / 64.144 against 65.213 / 65.217 (`1796977068`-`1796978082`); the 32 tokens identical in every run of a configuration. Prefill (56 tokens, the table's path) 2,002.1 / 2,002.1 against 2,000.9 / 2,000.8 ms, +0.06% (`1796978440`-`1796979152`) | tt-models' Inkling tests (8, a prompt at once against its tokens one at a time: the table against the rows); card 0 step278's toy tests (`1796976085`); light set on `d0fcde3`: step278_inkling 12/12 (`1796979388`), step12_mnist 8/8 (`1796982949`) | **kept 2026-12-11** (one crate; Phase B without stops) |
| B5: a one-query step's sink logits reshaped from the projection's `[1, heads]` row (the same order), not swapped into a transposed view the op copies to a column before the scores (`opt/card-b5`, `557beb1`, unmerged) | 1 | the profile after B4 (`1796983086`): the copy 13.3 us before each attention, 24 a step: ~-0.3 ms (~0.5-0.8%), under the 1% line (run as a two-line check; the loop's rule stops Phase B when no card predicts 1%) | one +0.03 ms (+0.04%), 58.675 / 58.726 against 58.667 / 58.682 (`1796983958`-`1796984607`); two +0.04 ms (+0.07%), 64.162 / 64.035 against 64.087 / 64.026 (`1796984825`-`1796985838`); tokens identical. Profile (`1796986226`): the copy stays, a `native repack` (9.8 us) in place of the block copy (13.3): the fold to `[b, kv, groups, 1]` repacks the reshaped row; the trace 2,784 to 2,832 ops (the bias's mask and the next product no longer joined) | tt-models' Inkling tests; card 0 step278's toy tests (`1796983838`) | **killed 2026-12-11**: no gain; a sink row the op reads needs the fold kept a view in burn-tt (two crates) |
| B6: a message gate's gain half first (`tanh(z G) m` before `(1 - tanh(z F)) x`: each element-wise graph behind its own product, the sum reading three operands, one chain; `opt/card-b6`, `4bfc51b`, unmerged) | 2 | slice 2's profile (`1797025339`): a lone `float_add` (9.9 us) after each gate's joined op, before a norm, 89 a step; at B2's ~19 us an op removed, -1.1 to -1.7 ms (1.9-2.9%) | one **+0.67 ms (+1.15%)**, 58.768 / 58.781 against 58.080 / 58.131 (`1797026591`-`1797027244`); two **+0.73 ms (+1.15%)**, 64.305 / 64.117 against 63.440 / 63.532 (`1797027462`-`1797028475`); tokens identical. Profile (`1797028860`): the gain half one chain, the forget half four SFPU parts (its chain lost), the joined op 37.4 -> 49.9 us; the lone add stayed | Inkling host tests (8); card 0 step278's toy tests (`1797026473`) | **killed 2026-12-11**: the fuser finds no graph behind a product, whichever half comes first (failed-approaches) |

## 5. Approvals and decisions

| Date | What | Decision (owner) |
|---|---|---|
| 2026-12-09 | Kill line | 1% end to end, rank cards by ROI (not the skill's 3%) |
| 2026-12-11 | Card B1 (the pick's normalisation as one kernel) | Killed by the 1% line (-0.28% / -0.16%); code unmerged on `opt/card-b1` |
| 2026-12-11 | Card B2 (E3a retried: head splits as a row move), two crates | Land it ("go ahead, land B2") |
| 2026-12-11 | Phase B cards from B3 on | Run them without stopping for approval ("keep going with B3 after the gates pass"); slice specs still need sign-off |
| 2026-12-11 | Card B3 (the message mixes' inputs made once) | Killed by the 1% line (-0.39% / -0.35%); code unmerged on `opt/card-b3` |
| 2026-12-11 | Card B4 (a one-query step's position bias from gathered profile rows), one crate | Kept (-2.09% / -1.73%), landed under "Phase B without stops" |
| 2026-12-11 | Card B5 (the one-query sinks as the projection's row) | Killed (+0.04% / +0.07%); code unmerged on `opt/card-b5`. Phase B ends at 5 cards |
| 2026-12-11 | Slice 2 (`norm-rows`), two crates | Approved ("go ahead with slice 2") |
| 2026-12-11 | Slice 2's L1 amendment (a one-row split writes its packed twin, `tt-kernels`) | Approved ("feel free to operate in tt-kernels as well, as long as tests pass afterwards") |
| 2026-12-11 | `tt-kernels` in the loop's scope | Cards and approved slices may edit `tt-kernels` with its tests, no separate stop; written into `PROMPT.md` section 2 and both skills (`metalium-probes-and-gates.md`) |
| 2026-12-11 | Slice 2 (`norm-rows`) | Kept by the spec's line (killed only under 1% on both): -0.98% one card, -1.06% two; landed under the approved spec, `TT_ROW_ONE_SPLIT` deleted |
| 2026-12-11 | Card B6 (a message gate's gain half first) | Killed (+1.15% / +1.15%); code unmerged on `opt/card-b6` |
| 2026-12-12 | Slice 3 (`gate-cat`), `burn-tt` and `tt-kernels` | Approved ("go ahead with slice 3") |
| 2026-12-12 | Slice 4 (`mix-softmax`), `tt-kernels` and `burn-tt` | Approved ("go ahead with slice 4") |
| 2026-12-15 | Slice 7 (N6, N4c, DSpark's chunk path) | No spec sign-off needed: measure, and implement what clears the gates (any crates). Result: the fresh start kept (prefill -5.48%), N6 and the chunk plan re-split killed, N4c not built |
| 2026-12-16 | Slice 9 (`grouped-experts`): prefill experts grouped by expert, big chunks; D1 (A) | Approved ("I approve the spec"); bit for bit dropped for the performance contract (ADR 0008) |
| 2026-12-17 | Slice 10 (`trace-entries`): the bias as a band, the flash combine, the block residual | Approved ("Go ahead, defer D1 for now, prefill chunks at tile size is fine (which is 32) we can always pad if needed"): no new mover record; the band for chunks at multiples of 32, padding otherwise |
| 2026-12-18 | Screen on one card, confirm on two | Approved ("check the BFP4 one-card fit first, additionally I like your process of checking, lets add that to the loop documentation"): items screened on card 1 with BFP4 experts beside the Qwen4 session's card-0 runs; kept screens confirmed on two cards with BFP8 in batches; anything touching experts, weight formats, the exchange or memory fit, and any screen near a line, goes to two cards. Written into `PROMPT.md` section 2; `loop.toml` gains the `screen` configuration and per-card locks, `perfloop.py` holds and resets only a run's own card |
| 2026-12-15 | Verification protocol | Two cards decide (one card keeps `step278` for correctness, no timing ABBA); `abba` stops after B A when the delta is 0.3 ms from both lines; prefill in the same runs; at most one probe an item; gate set `slice` (`step278`, `silicon_tp_inkling`, Qwen4's four layers) per landed slice, conformance / MNIST / serving only when their area changes, `full` daily and before a merge. In `PROMPT.md`, `loop.toml` and `perfloop.py` |
| 2026-12-15 | Batching | Verification takes far longer than implementation: batch improvements a slice. Slice 7 = N6 + N4c + DSpark's priorities (the 8-row chunk/verify path); one combined ABBA a configuration, leave-one-out only for an item whose structural gate fails or when the batch misses its summed prediction |
| 2026-12-15 | Second workloads | Qwen3.5-4B dropped from the loop's checks ("Qwen 4 and Inkling 2 mini are the priorities at this point"); Qwen4's four layers stay |
| 2026-12-14 | Slice 6 (`narrow-columns`), `tt-kernels` | Approved ("looks good"), after merging the remote `inkling-loop` (PR #68, DSpark speculative decoding) into the loop's branch first (`3867187`); kept by the spec's line (-2.09% / -1.84%), landed under it, `TT_NARROW_COLUMNS` deleted |
| 2026-12-14 | Slice 5 (`slot-gap`), `tt-kernels` | Approved ("go ahead with slice 5"); kept by the spec's line (-2.07% / -2.06%), landed under it, `TT_SLOT_GAP` deleted |
| 2026-12-12 | Slice 3 (`gate-cat`) | Killed by the spec's line (-0.31% / -0.30%); code unmerged on `opt/slice-gate-cat`. `probe/n456` kept (never merged) for N4/N5's bounds, its worktree removed. The step285 fix found on the way kept (`33ffc0d`) |
| 2026-12-10 | Slice 1's early stop | A focused debugging pass, more units than 8 and the firmware read worth testing |
| 2026-12-09 | Gates | Light per card (the op's own gate, the ABBA on both configurations, toy tests); full set every 3 kept changes, daily, and before merging. Qwen3.5-4B and SmolLM2-1.7B are not must-run |
| 2026-12-10 | Loop 2 | Two-tier loop (Phase A slices with spec sign-off, Phase B sweeps); this file and perfloop.py track it |
| 2026-12-10 | Slice 1 spec (the router as one joined op with an in-op fan-in) | Approved ("go ahead"). L0 left to the spec's preference: the `burn-tt::fusion` pattern, a `burn_tt::route` entry point only if the fuser cannot see across `top_k_ids` |

## 6. Dossiers

### Stall dossier `dossier-2026-12-11b` (2026-12-11 23:46, `07fc561e009e`)

| | one (performance contract, BFP4 experts, card 0) | two (performance contract, BFP8 experts, tp:0,1) |
|---|--:|--:|
| Step (ms) | 58.064 | 63.518 |
| Weights free (ms) | 48.333 | 49.779 |
| Small ops free (ms) | 52.635 | 58.611 |
| Small ops free, delta | -9.4% | -7.7% |
| Floor (ms) | 8.83 | 9.67 |
| Roofline gap ratio | 6.58x | 6.57x |
| Not the weight stream | 83.2% | 78.4% |
| Ops a step (stamped) | 2808 | 2912 |
| Bucket C: barrier + control of spans | 32.8% | 28.9% |
| Spans in ops under 20 us | 33.7% | 33.1% |
| Median op (us) | 15.5 | 15.5 |
| Profiled time in no stamped span (ms) | 9.63 | 10.43 |
| Unit imbalance, all classes (ms) | 1.33 | 1.27 |
| Host edges a step (ms) | 0.23 | 0.40 |
| Exchanges a step a card (us) | - | 171.8 |
| Barriers (decode traces) | t0: 4517 ops, pruned 1710, sparse 958, full 1848; t1: 4517 ops, pruned 1709, sparse 1311, full 1496 | t0: 4853 ops, pruned 1960, sparse 955, full 1937; t0: 4901 ops, pruned 2001, sparse 951, full 1948; t1: 4853 ops, pruned 1941, sparse 1319, full 1592; t1: 4901 ops, pruned 1977, sparse 1331, full 1592 |
| Program cache, fullest unit | 217716/245760 B (13057 ops) | 218488/245760 B (13441 ops) |
| fw-size least room, profile / release (B) | 112 | 112 |

fw-size least room: profile 112 B, release 1904 B (by image: {"safe": {"dm_b": 6536, "dm_nc": 3360, "role_t0": 1904, "role_t1": 1928, "role_t2": 1916}, "profile": {"dm_b": 112, "dm_nc": 200, "role_t0": 536, "role_t1": 252, "role_t2": 512}})

Classes, one (ms of spans, profiled): norms 8.31 (516), lone products 6.74 (323), routed 6.60 (82), cats/conv 5.75 (438), other eltwise/layout 5.20 (291), residual mix 5.15 (106), l2 clip 4.76 (246), tanh gate 3.45 (92), attention sinks 2.99 (82), kv write 2.21 (82), chains 1.48 (82), router 1.47 (41), products+small 1.21 (85)

Classes, two (ms of spans, profiled): routed 10.76 (141), norms 8.17 (519), lone products 6.74 (320), other eltwise/layout 5.45 (309), residual mix 5.15 (106), cats/conv 5.07 (400), l2 clip 4.73 (246), tanh gate 3.54 (92), attention sinks 2.99 (82), kv write 2.23 (82), router 1.89 (41), chains 1.36 (82), products+small 1.32 (88), exchange 0.77 (41)

Runs: one: 1797029788 1797030020 1797030180 1797031326; two: 1797030355 1797030729 1797030995 1797031827

Exit rule: not converged: gap ratio or bucket C over the bar

After slice 2 (kept) and card B6 (killed): one card -1.0%, two -0.8% since `dossier-2026-12-11`. The lowered decode
trace has 40 ops fewer (4,557 -> 4,517), the stamped ops 24 more (slice 2's row moves stamped where the repacks were
partly not), bucket C unchanged. The low-unit ops stand out once norms shrink: the residual mixes' scores on one unit
(5.15 ms, 106), the gates' `z D` on two, the router's column copy and the gates' cats (rows N4-N6, bounded below).

### Stall dossier `dossier-2026-12-11` (2026-12-11 11:47, `f4df2a982f6c`)

| | one (performance contract, BFP4 experts, card 0) | two (performance contract, BFP8 experts, tp:0,1) |
|---|--:|--:|
| Step (ms) | 58.659 | 64.013 |
| Weights free (ms) | 48.942 | 50.384 |
| Small ops free (ms) | 53.203 | 59.118 |
| Small ops free, delta | -9.3% | -7.6% |
| Floor (ms) | 8.83 | 9.67 |
| Roofline gap ratio | 6.64x | 6.62x |
| Not the weight stream | 83.4% | 78.7% |
| Ops a step (stamped) | 2784 | 2892 |
| Bucket C: barrier + control of spans | 32.4% | 28.9% |
| Spans in ops under 20 us | 31.5% | 31.2% |
| Median op (us) | 15.7 | 15.6 |
| Profiled time in no stamped span (ms) | 11.16 | 10.56 |
| Unit imbalance, all classes (ms) | 1.26 | 1.29 |
| Host edges a step (ms) | 0.23 | 0.40 |
| Exchanges a step a card (us) | - | 171.3 |
| Barriers (decode traces) | t0: 4557 ops, pruned 1754, sparse 955, full 1847; t1: 4557 ops, pruned 1773, sparse 1311, full 1472 | t0: 4893 ops, pruned 2001, sparse 955, full 1936; t0: 4941 ops, pruned 2046, sparse 947, full 1947; t1: 4893 ops, pruned 2001, sparse 1319, full 1572; t1: 4941 ops, pruned 2041, sparse 1331, full 1568 |
| Program cache, fullest unit | 217716/245760 B (13177 ops) | 218488/245760 B (13561 ops) |
| fw-size least room, profile / release (B) | 84 | 84 |

fw-size least room: profile 84 B, release 1904 B (by image: {"safe": {"dm_b": 6508, "dm_nc": 3336, "role_t0": 1904, "role_t1": 1928, "role_t2": 1916}, "profile": {"dm_b": 84, "dm_nc": 176, "role_t0": 536, "role_t1": 252, "role_t2": 512}})

Classes, one (ms of spans, profiled): norms 8.64 (475), routed 6.45 (80), lone products 6.43 (310), cats/conv 5.61 (426), other eltwise/layout 5.10 (283), residual mix 5.00 (103), l2 clip 4.67 (240), tanh gate 3.32 (88), attention sinks 2.92 (80), kv write 2.17 (80), chains 1.44 (80), router 1.43 (40), products+small 1.30 (86)

Classes, two (ms of spans, profiled): routed 10.76 (141), norms 8.85 (492), lone products 6.74 (320), other eltwise/layout 5.46 (309), residual mix 5.11 (105), cats/conv 5.05 (400), l2 clip 4.77 (246), tanh gate 3.55 (92), attention sinks 2.99 (82), kv write 2.24 (82), router 1.89 (41), chains 1.35 (82), products+small 1.33 (88), exchange 0.69 (41)

Runs: one: 1796986690 1796986920 1796987080 1796988171; two: 1796987250 1796987619 1796987882 1796988674

Exit rule: not converged: gap ratio or bucket C over the bar
