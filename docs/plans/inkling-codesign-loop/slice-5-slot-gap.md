# Slice 5: residency classes one op apart in separate bytes (L0-L3 Contract Spec)

Status: **drafted 2026-12-13, waiting for the owner's approval.** Plan: [inkling-codesign-loop.md](../inkling-codesign-loop.md)
sections 2 (row N3) and 3. Branch (once approved): `opt/slice-slot-gap`.

### L0-L3 Contract Spec: `slot-gap`

- **Dossier reference:** `dossier-2026-12-11b` (section 6) and row N3's count (`1797096019`, `probe/n4-tail`): 468 of a
  decode step's 2,807 kept barriers were held only by a reused slot (a write-after-read or write-after-write
  dependency; with read-after-write dependencies only they are unneeded).
- **Where they are (measured 2026-12-13 on `f5429a6`, `probe/n3-space`, never merged; one card, counting only):**
  - The replayed decode trace (planned residency, 4,397 ops): **477 reuse-held barriers (367 sparse, 110 full) of
    2,816 kept; 463 of them in L1, 14 in GDDR** (`1797195384` every space, `1797195643` GDDR only).
  - Each held barrier's dropped dependency (`1797197648`): a write-after-read in L1, all of them. The unit writing at
    op `k` writes bytes in the residency region that another unit read at op `k - 1`. A typical case is barrier 50:
    unit 98 writes the product's output row into unit 2's L1 at `0x11e010`, where unit 2 read the cast row at op 49.
  - The applied plan (`1797200797`): the cast row `t57` lives at ops 48..49, at `0x11e000..0x11e840`; the product's
    row `t58` lives at ops 50..51, at `0x11e000..0x11f040`. Two classes whose lifetimes are adjacent, at the same
    offset. `residency::first_fit` lets them share bytes: two lifetimes "meet" only if they overlap, and
    `[48, 49]` and `[50, 51]` do not.
  - The plan the session applies is an unpinned candidate (3,594 classes; region 95,680 of a 98,304-byte budget).
    It has **1,322 class pairs one op apart sharing bytes**; no class is written again after a read (`1797200512`).
  - Not the mechanism:
    - The GDDR pool (`TT_CAPTURE_REUSE`, off for Inkling). The unplanned pass's 462 are GDDR, but that trace is not
      replayed.
    - A gap on every class in the fit itself (W = 1, 2, 4: `1797196022`-`1797196544`). It needs 137 KB, over the
      budget, so the plan fell back to the plain fit. The same held with the gap limited to held rows
      (`1797198083`, `1797198412`), with the period's pinning off (`1797197225`, `1797198797`), and with a soft gap
      in the fit (`1797199771`, `1797200098`). Every count stayed 367 / 110.
- **Bound (measured):** the barriers pruned as if no slot were reused, -1.34 ms (-2.31%) one card on `fb8c9f4`
  (`1797096369`-`1797096904`, timing only).
- **Reachable (measured, the mechanism itself as a probe, bit for bit):** the fit followed by a repair pass
  (`TT_PROBE_L1_REPAIR=W`, below), ABBA on one build (`probe/n3-space`, `f5429a6` plus probes), performance contract:

  | Configuration | Runs | Repair W = 2 / off | Change |
  |---|---|--:|--:|
  | one card, BFP4 experts, card 0 | `1797202140`-`1797202657` | 56.164 / 56.147 against 57.358 / 57.311 ms | **-1.179 ms (-2.06%)** |
  | two cards, BFP8 experts, `tp:0,1` | `1797202829`-`1797203700` | 61.543 / 61.487 against 62.777 / 62.801 ms | **-1.274 ms (-2.03%)** |

  Spreads apart; tokens identical in all 8 runs (`a9821fbb` one card, `aff9739b` two). Counts, one card:

  | Fit | Reuse-held | Kept barriers | Classes moved, the region |
  |---|--:|--:|---|
  | plain (today) | 477 | 2,816 | - |
  | repair W = 1, held rows only (`1797201454`) | 295 | 2,634 | 583 of 3,594, 95,680 B unchanged |
  | repair W = 1 (`1797201123`) | 132 | 2,471 | 1,211, 95,680 B |
  | repair W = 2 (`1797201801`) | **90** | **2,429** | 1,862, 95,680 B |

- **General mechanism (ADRs 0001/0003/0004):** residency's first fit keeps a class off the bytes of any class whose
  lifetime ends or starts within `W` ops of its own, **where the region has room**. A slot one op from its last read
  makes the next op's writers wait on a barrier for its readers on other units: a write-after-read the GDDR round
  trip used to hide (planned-l1-residency.md, "a new hazard class"). The rule knows no model, op or shape: any traced
  model with planned residency (Qwen3.5-4B, the 1.7B and Qwen4 included).
  1. **`tt-kernels` (`residency`):** after `first_fit` places the kept classes (unchanged), a **repair pass** visits
     them in start order. A class that shares bytes with another class within `W` ops of its lifetimes moves to the
     lowest place that meets no class it overlaps in time and no class within `W` ops of it, **only if that place
     ends within the budget**. Every other class stays where it is. So the region never grows past the budget, no
     class leaves L1, and every placement the plain fit makes still obeys the overlap rule that `Plan::check` checks.
     `W = 2`, a constant (W = 1 measured -0.1 ms short of W = 2 on one card: 56.30 against 56.19, single runs). The
     pass runs once on the fit that is kept, in `make_inner`, the same function in the planner and in its reference
     (`make_rows_reference`, `make_rows_certified`), so the planner stays the reference field by field.
  2. **`burn-tt`, `tt-models`:** none.
- **Numeric contract (ADRs 0005/0006):** performance contract, **bit for bit**: only L1 addresses change; the same
  programs run on the same words in the same order. Oracle: the model's 32 greedy tokens unchanged on both
  configurations; residency's own gates (`Plan::check` on every applied plan; step-level planned/unplanned
  equality tests).

#### Layer changes

- **L0, L1:** none.
- **L2 (`tt-kernels::residency`):** the repair pass and its constant; nothing else in the session or the capture.
  No knob: the slice lands on by default or is killed. The probe's `TT_PROBE_L1_REPAIR` is the A/B for the ABBA on
  the slice's branch (a temporary knob, deleted at landing or kill, ADR 0002).
- **L3 (`tt-isa`, firmware):** none.

#### Vertical-slice scope and structural gates

- **Unit tests (`tt-kernels`, no cards):**
  - The pass on a hand-built graph: two classes one op apart are separated when there is room, and stay together
    when there is not.
  - The region never exceeds the budget.
  - Every repaired plan passes `Plan::check`.
  - The random-graph equivalence with the reference still holds.
  - Negative control: a repair that ignores the budget is refused by the region bound.
- **Model:** step278's toy tests on card 0 (planned traces bit for bit against unplanned); the bench's 32 tokens on
  both configurations.
- **Second workloads:** Qwen3.5-4B decode (planned residency; likely a gain, not worse than 0.5%); Qwen4's four
  layers (correctness); the 56-token Inkling prefill (its planned chunk trace counted no reuse-held barrier:
  unchanged, not worse than 0.5%).
- **Structural gates (before the model ABBA):**
  1. Decode trace, one card: reuse-held barriers **477 -> <= 100**; kept barriers **2,816 -> <= 2,450**
     (`TT_PROBE_BARRIERS` count; the read-after-write-only analysis stays a probe, never merged).
  2. The applied plan's region: unchanged or smaller, at most the budget (98,304 B); no class leaves L1 that the plain
     fit keeps (the plan's resident bytes equal).
  3. Bit for bit: tokens on both configurations; two cards against one card's halves oracle
     (`silicon_tp_inkling`).
  4. Planning time: the decode plan's `Stage::Rows` time reported, no limit (build time is not a target). The pass
     uses `first_fit`'s op buckets, so it is not quadratic in classes (the probe's is; Qwen4's prefill graphs have
     12,937 ops).
  5. Program cache: the fullest unit under 230 KB (217,504 B at `1797188255`; programs name addresses, so the
     traces' programs may change but not their count).
- **Predicted end-to-end gain:** the probe's ABBA, **-1.1 to -1.2 ms one card (1.9-2.1% of 57.3); -1.2 to -1.3 ms
  two cards (1.9-2.0% of 62.7)**. The remaining 90 reuse-held barriers are classes for which the region has no room;
  the bound's rest (-0.15 ms) is out of scope.
- **Kill line:** under 1% end to end on both configurations (or the prefill, Qwen4's four layers or Qwen3.5-4B over
  0.5% worse): `SLICE_KILLED`, a failed-approaches row, the knob and its code deleted.

#### Order of work on `opt/slice-slot-gap`

1. `tt-kernels`: the repair pass with buckets, in the planner and its reference; the unit tests and negative control;
   `cargo test -p tt-kernels --lib`.
2. Structural gates 1, 2, 4 and 5 (a count run, a space report); the ABBA on both configurations, the prefill,
   Qwen3.5-4B, Qwen4's four layers.
3. Land (knob deleted) or kill; the light set, then the full gate set (slice landed).

#### Rollback and isolation

One branch, one worktree, one temporary knob. The probes (`probe/n3-space`: the barrier and residency counters, the
gap and repair hooks) are never merged and are not on the slice's branch.

#### Risks

- **The region's headroom:** the pass uses only free bytes under the budget. A model whose region is full gains
  nothing, and loses nothing.
- **A moved class lands where the residency's write-after-read check (`Plan::check`) would refuse it:** the pass
  places by the same overlap rule, and `check` runs on every applied plan. A bug is refused at plan time, never
  replayed.
- **Other traced models:** the pass changes their addresses too. The second workloads and the full gate set are the
  check; the gain there is not predicted.
