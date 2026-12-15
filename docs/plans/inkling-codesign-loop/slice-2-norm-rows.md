# Slice 2: norms read their rows as moved rows, each distinct norm made once (L0-L3 Contract Spec)

Status: **kept 2026-12-11** (approved 2026-12-11; amendment (L1, `tt-kernels`: a one-row split writes its packed twin)
approved the same day). One card -0.98%, two cards -1.06%: the kill line (under 1% on both) not met. Results at the end.
Plan: [inkling-codesign-loop.md](../inkling-codesign-loop.md) sections 2 (row N1) and 3. Branch when approved:
`opt/slice-norm-rows`.

### L0-L3 Contract Spec: `norm-rows`

- **Dossier reference:** `dossier-2026-12-11` (section 6; profile `1796988171` one card, its barrier dump
  `target/perfloop/dossier-2026-12-11/barriers-one/barriers-0.tsv`, the 4,557-op decode trace). The bound: every norm
  free (`TT_PROBE_FREE_OPS=rms_norm`, a measurement-only hook on `probe/n1-norms`, never merged) one card **50.916 ms
  against 58.659, -7.74 ms (-13.2%)** (`1796989983` against `1796986690`, timing only).
- **General mechanism (ADRs 0001/0003/0004):**
  1. **A row of a multi-row result moved as a row** (`burn-tt`, `views.rs`): where `burn_tt` materialises a view that
     is one source row (`narrow` of one row of `[m, n]`, `m > 1`, any row), `View::row_split` takes it as a
     `RowSplit` of one row at `[r, c0]` (`Session::split_row`, which already accepts one row), not a per-element
     `native repack`. Today `row_split` refuses an output of one row (`rows < 2`, written for head splits) and
     `row_prefix` takes only leading rows, so rows 1.. of a mix go to the repack. No model name, shape or format:
     every `narrow` of one row of a computed matrix (attention's per-query outputs, a batch's rows, Qwen's gates).
  2. **Each distinct norm made once** (`tt-models`, Inkling): a looped visit's three gates (`Gate::forward` for
     attention, key, value) each take `unit(h)` of the same `h`; made once a visit and passed to the three. Model
     code, the same op on the same input (common-subexpression removal by hand: the trace holds all three today).
- **Numeric contract (ADRs 0005/0006):** performance contract, **bit for bit**: a row move copies the same F32
  words the repack writes (no arithmetic), and one `unit(h)` is the value three identical ones computed. Oracle:
  the composition's values on ttsim (step312-style, the moved row against the repack's, word for word), the model's
  32 greedy tokens unchanged on both configurations.

#### Why these two (the evidence)

The dossier's classes put norms first (8.64 ms of one card's spans, 475 ops). The barrier dump shows why norms do
not join their neighbours: **every** kept barrier between two adjacent norm ops guards a real dependency (225 of
225; none is a reused buffer's false one). What stands between a norm and its producer:

| Kept barrier before a norm's statistic, after | Pairs a step | What it is |
|---|--:|---|
| `native repack` (charged to `rms_norm`) | 88 | the norm's input is a row view (`attention_residual`'s `mixed.narrow(2, q, 1)`), repacked element by element first |
| `packed row` | 33 | the same view's first row, or an `A` twin, packed first |
| `split row` (to `rms apply gather`) | 48 | the head norms' statistic and apply (E2'), not this slice |
| `rms divide gather` | 44 | a norm of a norm's result (`attn_norm` of a one-state mix), a true chain, not this slice |
| (a statistic, then the next norm's repack or packed row) | 12 | the same views, seen from the other side |

Profiled: 75 lone `native repack`s at 9.2 us (0.69 ms), each also a full barrier; this slice removes those. The
`packed row`s (~30 ops a step that hold one) stay: a product's `A` twin or the first row's read view, E1's ground. B2 removed the same kind of repack in front of each head's norm: 99 ops, -2.7 ms (~27 us an op
removed, more than their spans, because the repack was the norm's last boundary). The three gates' `unit(h)`: 48
norm ops a step (passes 2 and 3, 12 layers, two of three redundant).

#### Layer changes

- **L0 (`tt-models`):** `Inkling::visit`: `let uh = unit(h, ...)` once where gates run; `Gate::forward` takes the
  normed `x` (or an `Option` of it) beside `x`. No change to the eager reference path's values.
- **L0 (`burn-tt`):** `View::row_split` accepts `rows == 1` (the stride then `w`, no second row to read it from)
  where `r0 > 0` or the source has more than one row; `row_prefix` keeps the leading-row read view. The temporary
  knob for the A/B: `TT_ROW_ONE_SPLIT` (deleted at landing or kill, ADR 0002).
- **L1-L3 (`tt-kernels`, `tt-isa`, firmware):** none expected. `tensor::split_row` refuses only `rows == 0`; its
  one-row path is to be checked on ttsim (gate below). If it needs a change, the slice stops and comes back here.

#### Vertical-slice scope and structural gates

- **Micro-harness:** step312 (`split_row`, ttsim): one row `r` of `[m, n]` (m 2-32, r 0..m, n 64-2,304, F32,
  ragged last tile) moved as a row, word for word the repack; the repack's path kept by the knob as the negative
  control. Toys traced on `Tt` (step278's toy tests) bit for bit.
- **Second workload:** Qwen3.5-4B decode (`qwen35_traced_generation`, one card): any one-row narrow it materialises
  takes the move; its step not worse than 0.5%. SmolLM2-1.7B is not must-run (owner, 2026-12-09).
- **Structural gates (before the model ABBA):**
  1. Decode trace (Step(64)), one card: lone `native repack` ops charged to `rms_norm` **75 -> <= 10**; norm ops a
     step (`rms_norm`-labelled) **515 -> <= 420** (the repacks plus the 48 duplicate norms).
  2. Ops a step (stamped) **2,784 -> <= 2,680**.
  3. Bit for bit: step312 word for word; the bench's 32 tokens unchanged on both configurations; two cards bit for
     bit one card's halves oracle (`silicon_tp_inkling`).
  4. Program cache: the fullest unit stays under 230 of 240 KB (217.7 today); a row move's program is the
     existing split's.
  5. `fw-size`: unchanged (no firmware change).
- **Predicted end-to-end gain:** the repacks' 0.69 ms of spans plus their ~100 full barriers (~0.15 ms at 1.5 us)
  is the floor of the first change; B2's measured rate (~27 us an op removed in front of a norm) its ceiling, ~2.0
  ms for 75. The duplicate norms: 48 at ~15-18 us, ~0.7-0.9 ms. **-1.5 to -2.9 ms one card (2.6-4.9% of 58.66);
  -1.4 to -2.8 ms two cards (2.2-4.4% of 64.01).** The bound (every norm free) is -7.74 ms; what stays after this
  slice is mostly the norm's own statistic and the norm-of-a-norm chains (row N1's larger part: norms joined into
  their producers with an in-op fan-in, slice 1's mechanism, a later slice).
- **Kill line:** under 1% end to end on both configurations (or the 56-token prefill, Qwen4's four layers or
  Qwen3.5-4B over 0.5% worse): `SLICE_KILLED`, a failed-approaches row, the knob and its code deleted.

#### Order of work on `opt/slice-norm-rows`

1. `tt-models`: `unit(h)` once a visit; the Inkling host tests; toy step278 on card 0. (Measurable alone: an A/B
   against `inkling-loop`.)
2. `burn-tt`: the one-row split behind `TT_ROW_ONE_SPLIT`; step312's new cases and negative control on ttsim;
   Burn conformance (a materialisation rule changes).
3. Structural gates 1-4 from a profile and the barrier dump; then `$L abba` on both configurations, the 56-token
   prefill, Qwen4's four layers, Qwen3.5-4B.
4. Land (knob deleted) or kill; the full gate set.

#### Rollback and isolation

One branch, one worktree; one temporary knob (`TT_ROW_ONE_SPLIT`) for the second change's A/B; the first is timed
by two worktrees (no knob). The probe hook (`probe/n1-norms`) is never merged and is deleted with the slice.

#### Results so far (2026-12-11) and the L1 checkpoint

Built on `opt/slice-norm-rows`: part 1 (`22531e5`, gates share `unit(h)`) and part 2 (`8613989`, `View::row_split`
of one row behind `TT_ROW_ONE_SPLIT`). Inkling host tests, step278's toy tests on card 0 and step312 on ttsim (5 of
5; the one-row cases word for word the repack, the halves-swapped control caught; with `TT_ROW_ONE_SPLIT=0` the
mix gate fails, so the knob switches the path) pass.

One card, A B C C B A, performance contract, tokens identical in all six (`a9821fbb`):

| Arm | Runs | Step ms | Against the base |
|---|---|--:|--:|
| A base (`inkling-loop`, `4532163`) | `1797005051`, `1797006159` | 58.638 / 58.695 | |
| B part 1 (`TT_ROW_ONE_SPLIT=0`) | `1797005298`, `1797005943` | 58.194 / 58.201 | -0.47 ms (-0.80%) |
| C parts 1 and 2 | `1797005514`, `1797005729` | 58.368 / 58.394 | -0.29 ms (-0.49%) |

Part 2 as specified is **+0.18 ms worse** than part 1 alone. Profile (`1797004537` against B4's `1796983086`, the
same profile settings): the 27 lone `native repack`s in front of norms are gone, but each came back as two ops, a
`split row` and a `packed row` (25 lone `packed row`s, 10 lone split rows, 12 split-plus-pack pairs). The repack
wrote the one-row result's **packed twin** as it went (`Session::repack_many`, E1's row twins); the norm's
statistic reads it (`Session::rms`). `Session::split_row` makes no twin, so the norm packs the row itself.

**Proposed amendment (L1, `tt-kernels`, needs approval):** `Session::split_row` of one output row makes the row's
packed twin in the same op, as `repack_many` does (`new_twin`, `keep_twin`). The twin is the same source row laid
`[K / 32, 32]`, which a split of `w = 32` already writes bit for bit (step312: `pack_row`'s layout). The twin's
writes go in the split's own jobs, beside each face row's write to the row. The gates: step312's one-row cases
check the twin word for word against `pack_row`, with the twin's row-shift probe (`PROBE_TWIN_ROW_SHIFT`) as the
negative control. step172/173 apply if the mover's lists change. Prediction: the ~37 added `packed row`s go,
and a one-row move (~5.4 us lone) replaces a repack (~8.7 us): **-0.2 to -0.4 ms beyond part 1**, so the
slice **-0.7 to -0.9 ms (1.2-1.5%)** one card, near the kill line. Without the amendment, part 1 alone (-0.80%)
is under the 1% line: the slice is killed, and part 2's row rule goes to failed-approaches ("a row move without
its twin costs a pack").

#### Results with the amendment (2026-12-11): kept

Part 2b (`c8e4668` after the rebase, `tt-kernels`): `tensor::split_row` takes an optional twin and writes each face
row's second copy to it in the same jobs (`face_row_jobs`' `also`, 32 tiles a job with it, 64 without);
`Session::split_row` makes the twin as `repack_many` does (F32, one row, `w % 32 == 0`, `new_twin` / `keep_twin`).
step312 (5 of 5 on ttsim): the twin is `pack_row` of the result word for word, made exactly when one row's `w / 32`
reaches `PACKED_A_K_TILES`, the twin row-shift probe caught, BF16 without a twin; `a_row_of_a_mix_is_a_moved_row`
traces a mix's rows bit for bit the repack's path, with `nq - 1` split rows and no native repack. `tt-kernels`' unit
tests (421) and step204 (packed rows, ttsim) pass. The knob is deleted (`6b3650f`).

Profile (`1797013815`, the same settings as B4's `1796983086`): the norms' `packed row`s back to 12, the 28 native
repacks in front of norms gone, 31 lone split rows (221 us) in place of 27 lone repacks (236 us); entries a step
1,259 -> 1,266, norm-labelled ops 264 -> 252. **Why the gain is under the prediction:** the barrier dump
(`1797014266`, `TT_PROBE_BARRIERS`) shows every split row of a mix's rows 1 and up behind a **full** barrier on the
previous row's `rms divide gather`: the materialised row and its twin are freed after their norm, and the next op's
output takes the same slots, a write-after-read hazard. The repacks it replaced were held the same way. The fix is
the capture's allocator delaying reuse (`tt-kernels`, every op), section 2's new row N3, not this slice.

Timing, performance contract, B = the slice (`6eb59de`), A = `inkling-loop` (`4532163`, two worktrees); tokens identical
in every run of a configuration (`a9821fbb` one card, `aff9739b` two):

| Configuration | Runs (B / A) | Slice / base | Change |
|---|---|--:|--:|
| one card, BFP4 (A C C A and B A A B) | `1797012909`, `1797013124`, `1797014591`, `1797015240`, `1797016798`, `1797017506` / `1797012436`, `1797013556`, `1797014808`, `1797015024`, `1797017034`, `1797017270` | 58.089 / 58.663 ms (means of 6) | **-0.57 ms (-0.98%)** |
| two cards, BFP8 | `1797015455`, `1797016463` / `1797015790`, `1797016126` | 63.463 / 64.144 ms | **-0.68 ms (-1.06%)** |
| 56-token prefill, one card (`TT_GEN_PREFILLS=10`) | `1797016798`, `1797017506` / `1797017034`, `1797017270` | 1,986.8 / 2,002.1 ms | -15.3 ms (-0.77%) |
| Qwen3.5-4B decode, 32 / 256-token prompt (card 0) | `1797017699`, `1797018372` / `1797017923`, `1797018139` | 29.243 / 29.688 against 29.255 / 29.683 ms | -0.04% / +0.02%; Step(64) 922 ops both |

Part 1 alone (gates share `unit(h)`, `TT_ROW_ONE_SPLIT=0` in the A B C): 58.207 / 58.240 ms, -0.78%. The one-row split
with its twin added -0.12 ms beyond it (the predicted -0.2 to -0.4).

The full gate set on `6b3650f` passes: step278_inkling 12/12 (`1797018725`), silicon_tp_inkling 2/2 (`1797022271`, two
cards bit for bit one card's halves oracle), silicon_serve on two cards (`1797023425`), step12_mnist 8/8
(`1797024561`), Qwen4's four layers (`1797024576`), Burn conformance (no unexpected result).

Structural gates, against the dossier's profile (`1796988171`, the same settings: `TT_GEN_SAMPLES=12
TT_PROFILE_DETAIL=pipeline`), the slice's `1797025339` and space report `1797025881`:

| Gate | Target | Measured | |
|---|---|---|---|
| 1. lone `native repack`s charged to `rms_norm` | 75 -> <= 10 | **0** | met |
| 1. norm-labelled ops a step | 515 -> <= 420 | 580 -> 564 by the same count (the statistic's gathers 392 -> 367; split rows 40 -> 124) | not met: each repack became a split row charged to the norm, and the moves did not join their neighbours (full barriers, row N3) |
| 2. ops a step (stamped profile) | 2,784 -> <= 2,680 | 2,808 (the window holds ~2.5% more of every fixed class: routed 82 against 80, kv write 82 against 80); the lowered decode trace 4,557 -> 4,517, prefill chunk 13,177 -> 13,057 | not met |
| 3. bit for bit | step312, tokens, two cards' halves oracle | step312 5/5, tokens identical, silicon_tp_inkling 2/2 | met |
| 4. program cache | fullest unit < 230 KB | 217,716 of 245,760 bytes, unchanged | met |
| 5. `fw-size` | unchanged | no firmware change | met |

Norms' spans 8.64 -> 8.31 ms (475 -> 516 class ops) and bucket C 32.4% -> 32.8% of spans: the work left the norms,
but the step's op count and barriers did not fall. Kept on the end-to-end line; the structural misses point at N3.
