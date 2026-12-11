# Slice 2: norms read their rows as moved rows, each distinct norm made once (L0-L3 Contract Spec)

Status: **approved by the owner 2026-12-11, in progress** on `opt/slice-norm-rows` (two crates: `tt-models`, `burn-tt`).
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
