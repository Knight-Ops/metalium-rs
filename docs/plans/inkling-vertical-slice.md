# Inkling 2 Mini: the vertical slice (one MoE visit as one joined op domain)

Status: **in progress** (2026-12-09, on `inkling-loop`). L2 is built and gated on ttsim. The first L3 proof (a visit's
routed `gate` and `up` as one joined op) is **kept and on by default**: -1.67% one card, -1.79% two (section 7), the
`TT_MOE_JOINED` knob deleted (`moe::probe_moe_joined` stays for the gates' comparisons). This doc is section 4 of [inkling-loop.md](inkling-loop.md) made
concrete.

**Contract.** The slice changes no arithmetic. Every number below is the performance contract of inkling-loop.md (BFP4
experts on one card, BFP8 on two). Every schedule it adds is bit for bit the schedule it replaces (ADR 0005).

## 1. Why, and what is already known

- A decode step is ~3,700 entries. The median entry is 15-18 us, and most of that is barrier, control and credits
  (inkling-loop.md 1.4). The MoE visit runs 48 times a step and is the largest repeated run of entries.
- This lever was tried once before, as gate and up joined into one op. The result is the failed-approaches row
  "Inkling 2 Mini: its routed experts' `gate` and `up` as one op".
  - Decode improved by -1.03 ms on an older baseline, 122.50 to 121.47 ms.
  - The attempt was blocked, not killed: under planned residency the toy model's trace read stale data.
  - Its retry condition: residency and barrier pruning must treat an op's products as one, or keep them apart.
  - L2 below is that condition.
- **Not reproduced on ttsim.** The stale read does not reproduce at the `Session` level when gate and up write separate
  result tensors (section 3). The old probe wrote one whole tensor through `cols_view` results. That is the suspected
  difference, but it is unverified. Silicon decides (section 7).

## 2. What a joined op is

A **joined op** is one `OpRecord` whose `OpDesc` carries ordered `parts`. A part is one product's name, reads and
writes (`graph::Part`, `OpDesc::ordered`; `OpDesc::join` keeps parts).

- **Order on each unit.** The op's jobs are its parts' jobs in part order. Job `g` runs on unit `g % units`. So on
  every unit, part `i`'s jobs come before part `i + 1`'s in the unit's stream.
- **No order across units.** The units of one op run concurrently. Nothing orders unit 3's part 1 after unit 0's
  part 0.
- **The rule.** Parts may depend on each other only on the same unit, where the stream order holds them. Barrier
  pruning already relies on that order between ops. A dependency across units needs a barrier, so those parts must be
  separate ops.
- **Two checks enforce the rule.** Each check has its own refusal; a probe turns each off for the negative control.

  | Check | What it does | Refusal | Probe |
  |---|---|---|---|
  | Declarations at submission (`graph::submitted_conflict`, in `Session::submit_jobs_on`) | Fails if a later part reads an earlier part's write, or writes what an earlier part reads or writes (by `TensorId`) | `TensorError::Shape`, naming the two parts and the tensor | `graph::probe_parts_undeclared` |
  | Moves at the capture's end (`barriers::check_parts`, in `Session::end_trace`) | Sweeps each joined op's lowered GDDR moves, per channel, for bytes one unit writes and another unit reads or writes. A move the check cannot place also refuses. | `TraceError::UnorderedParts`, naming the op, units, channel, bytes and parts. The trace is released and no plan is kept. | `barriers::probe_unchecked_parts` |

- **Agent ops are never parts.** An agent op (`OpDesc::moved_by`, the mesh exchange) orders against every unit both
  ways. Neither check takes it.
- **Where the check stops.** The moves check covers GDDR only. A planned capture's resident tensors are in L1, and
  their moves are rewritten (`READ_L1` / `WRITE_L1`). G0b's open L1 half applies there as it does to every op.
  - Today the declaration check is the guard for resident tensors.
  - A dependency between parts that only L1 would show is caught at submission (by `TensorId`), not at the end.

## 3. L2: what it needed (built)

- **The joined op is expressed generically.** `Session::matmul_routed_many(a, &[b0, b1, ..], ids, ..)` packs `a` once
  and builds one product's jobs for each `b`. `tensor::matmul_routed_joined` does this through `routed_row_jobs`, with
  `first` continuing the units' halves. The products are submitted as one op with one part each.
  - One `b` and one row is the old path (`tensor::matmul_routed`), so its trace digests are unchanged.
  - Several rows take C3's path, including its "routed rows' break" between rows on a unit.
- **Residency needed no change.**
  - The parts write separate result tensors.
  - Lifetimes are counted in ops, so a joined op's outputs are born at the same op.
  - `Reason::ReadAndWritten` keeps in GDDR any tensor that one op both reads and writes. So an aliasing part cannot
    become resident by accident: it is refused at submission or stays in GDDR, where the moves check sees it.
- **Barrier pruning needed no change.** It treats the joined op as one op, which is what the joined op is.
  - **The new checks** (section 2) are what make "one op" safe.
  - Before them, a joined op with dependent parts on different units was kept silently, and its result was wrong.
    The negative control shows this.
- **Gate: `step310_joined_ops` (ttsim).**
  - **Each part alone, bit for bit:** 20 cases. `gate` and `up` are Columns, and two `down`s are Rows, for FP32, BF16,
    BFP8 and BFP4 weights, one row and five, with `K` short and streamed (1,024). Each part is bit for bit its product
    run alone.
  - **A toy MoE layer traced plain and planned:** rows 1 and 8, with gate and up joined. It is bit for bit the unjoined
    layer run fresh, and its traces hold fewer ops and runs between kept barriers (the table in section 6).
  - **The negative control** (`tensor::probe_joined_parts_aliased`): every part after the first writes the first
    part's result, so the parts depend across units with no barrier. There are three outcomes:
    - submission refuses it ("part 1 writes TensorId(9), which part 0 reads or writes");
    - with that check off, the capture's end refuses it ("unit 0 writes channel 0 bytes ..., which unit 3 also writes
      in the same op (written by parts [0, 1])");
    - with both checks off, the trace is kept and its result is wrong.
  - The test file also passes under `TT_PROBE_L2_GRAPH=1`.
  - Unit tests in `barriers`:
    - `a_joined_op_whose_parts_depend_across_units_is_refused`: RAW, WAR and WAW across units are refused. Same unit,
      disjoint bytes and read-only parts are allowed. A one-part op and an agent op are not checked. Unknown moves are
      refused.
    - `a_joined_op_s_declared_parts_name_their_dependency`.

## 4. What a visit's joined op contains

A visit today (one card, P1 `1796754853`) is **11 entries**, from the router's scores to `down`: the router's scores,
the top-k with the router's gather and normalisation and the first routed product, the second routed product, the five
glue entries between `up` and `down` (inkling-loop.md C4: 77.6 us a visit), `down`'s packed row, and `down` with its row
cat. Two cards add the exchange (`tp gather`), and the id remap rides in the router's entry (+0.7 ms a step).

The rule in section 2 decides where the barriers must stay. Every routed job reads its row's ids tile, and every `down`
job reads the whole packed row of `h`. So:

| Step | Depends on, across units | Barrier before it |
|---|---|---|
| Router scores (`x . W`, then the F32 column sum in Flex's order) | `x` (the norm) | yes |
| Top-k, the weights' normalisation, card-local ids (two cards), `x` packed | the scores, a reduction over every expert | yes |
| **Joined op:** routed `gate` and `up` (`Session::matmul_routed_many`), then the activation and each block's weight scale as a unit-local epilogue on the same output tiles | the ids and packed `x`, from all units | yes |
| `h` packed as `down`'s `A` row | every unit's `h` tiles | yes, unless the epilogue writes the packed row itself |
| Routed `down` (Rows: the halves' partial on two cards) | the whole packed `h` | yes |
| The halves' exchange (two cards; an agent op, never a part) | each card's partial | yes, both sides |
| The residual add | the sum | yes |

- **Inside the joined op.** Gate and up are independent parts: both read `packed x` and the ids, they read different
  `B`s, and they write different results. The epilogue reads only tiles the same unit wrote. That is a same-unit
  dependency, so it is allowed by the rule, and on its first use it needs L1's proof (section 8).
- **What it does not depend on.** C4's glue change, the weight scale as a chain operand, is in flight. The slice's
  first proof joins only gate and up and leaves the glue as it is. When C4 lands, its chain op is the epilogue's
  candidate.
- **The two cards' halves.**
  - Each card runs the visit's joined op over its own experts. The ids are remapped once a visit (`TpEngine::local_ids`,
    cached), so both products on a card read the same local ids.
  - `down`'s Rows partials become the halves of one sum (`partials_as_halves`), and they cross as **one exchange** of
    `[t, hidden]` a visit (C3).
  - The exchange stays its own op. It is moved by E1 and orders against every unit on both sides. A visit on two cards
    is therefore the one-card chain plus that one entry.

## 5. Entries and milliseconds: predicted

These use ~7 us an entry, the fixed part of an entry (barrier wait, control, launch). The data an entry moves is
counted separately, and only where its bytes go away.

| Form | Entries a visit (one card / two) | A step (48 visits) | Fixed cost saved a step | Data saved a step | Predicted |
|---|--:|--:|--:|--:|--:|
| Today | 11 / 12 | 528 / 576 | | | |
| Gate and up joined (this proof) | 9-10 / 11 | 432-480 / 528 | 48-96 entries, 0.3-0.7 ms | `x` packed once a visit | **-0.4 to -1.0 ms** (0.5-1.3% one card) |
| The slice's chain: scores, top-k, joined `gate`+`up`+epilogue, pack, `down`, (exchange), residual | 5-6 / 6-7 | 240-288 / 288-336 | 240-288 entries, 1.7-2.0 ms | the glue's bytes and repacks, up to 77.6 us a visit (3.7 ms) | **-2.5 to -4.3 ms** (3-5.4% one card) |

- **Gate and up alone sit at the 1% kill line.** The earlier measurement (-1.03 ms) agrees, so the proof is mostly an
  enabler.
- **The slice's prediction is mostly the epilogue.** The glue's entries are both entries and bytes, so the epilogue is
  the layer worth building next (section 8).
- Two cards' visits carry the exchange in both forms, so they save the same entries a visit.

## 6. L3: the first proof (built, ttsim)

- `burn_tt::matmul_routed_pair(a, b0, b1, ids, [row, k], block, mode)` is `burn_tt::matmul_routed` of two matrices of
  one shape, as one joined op.
  - On `Tt` it is a fusion custom op with four inputs and two outputs (`"burn-tt:matmul_routed_pair"`).
  - On `TtBackend` it calls `server::matmul_routed_many`, which goes to `Engine::matmul_routed_many`. That method is
    implemented on the card, mesh, tensor-parallel and simulator engines, and other engines refuse it.
  - On two cards with the experts dealt by expert, each card runs both products as one op over its local ids
    (`TpEngine::routed_by_expert_many`). Matrices not dealt by expert run as separate products.
- `tt_models::moe::routed_experts` calls it for each half's gate and up when `TT_MOE_JOINED=1` is set. The default is
  off: a **temporary A/B knob**, removed after the silicon ABBA either way. A process-wide probe, `moe::probe_moe_joined`,
  serves gates that compare both forms in one process.
- **Gate:** `step310_joined_ops::the_models_moe_layer_with_gate_and_up_joined_is_the_unjoined_layer_bit_for_bit`
  (ttsim).
  - The model's own MoE layer (`moe_experts`, toy `InklingConfig`: 8 experts, top-2, the halves' layout).
  - One token and five; eager, and traced through `SharedStateTraces`, planned for residency. The test asserts two
    captures per step: the plan pass, and the planned capture applied.
  - On one card, and on ttsim's two chips with the experts dealt by expert.
  - Joined, unjoined and traced results are bit for bit the same, and the two cards' result equals one card's.
  - Routed calls a visit: 4 against 6 on one card (two halves), 2 against 3 on two cards.
- **Gate:** `step310_joined_ops::in_the_fusion_stream_the_joined_layer_is_the_unjoined_layer_bit_for_bit` (ttsim).
  On `burn_tt::Tt`, the backend the benches run, the pair is a two-output custom op in the fusion stream. The layer is
  bit for bit the same as `TtBackend`'s unjoined layer, one token and five, at 4 routed calls a visit. The count
  shows the joined route ran; the dense form would make the same bits with no routed calls.
- All five `step310` tests also pass under `TT_PROBE_L2_GRAPH=1`.

  Toy entry counts (runs between kept barriers, which are the profile's entries; units' stream entries in brackets):

  | Toy | Tokens | Unjoined | Joined |
  |---|--:|--:|--:|
  | One card, planned | 1 | 21 runs (273) | **18** (269) |
  | One card, planned | 5 | 22 (607) | **18** (593) |
  | Two cards, planned | 1 | 13 (191) | **12** (191) |
  | Two cards, planned | 5 | 14 (425) | **12** (431) |
  | `step310` toy layer, plain / planned | 1 | 5 / 7 | **4 / 5** |
  | `step310` toy layer, plain / planned | 8 | 7 / 8 | **6 / 6** |

- **Two cards, five tokens: stream entries rise by 6.** The joined op adds routed rows' breaks (empty list steps)
  where a unit's next job belongs to another row. Breaks cost no barrier, so the runs still fall by 2.
- **The cards' plans.** Each card keeps its own residency plan per form. The joined and unjoined graphs differ, so a
  plan made for one is refused for the other by name ("op 3 is laid out unlike the plan pass's"). This is the session's
  check working as intended, and the gate gives each form its own plan scope.

## 7. Silicon next

1. **The ABBA** on card 0, one card: `silicon_bench_models::inkling_traced_generation`, with `TT_MOE_JOINED=1` against
   unset, in the conditions of inkling-loop.md 1.1 (pinned block choices, `TT_PROBE_TRACE_DIGEST=1`, release).
   - Decode-step medians, and a prefill chunk.
   - Planned residency on, which is the condition the old attempt failed in.
   - Then the same on two cards (cards 0 and 1, `TT_TOPOLOGY=tp:0,1 TT_INKLING_EXPERTS=bfp8`).
2. **Correctness on the card:**
   - `step278_inkling` (silicon tier), with the knob, against the eager schedule;
   - `step280_routed_matmul` and `step310_joined_ops` on card 0;
   - `step283_l2_graph` under `TT_PROBE_L2_GRAPH=1`.
3. **Keep or kill.**
   - Keep if the step falls by at least the kill line with the bits unchanged. Then the knob goes and the joined form
     becomes the default.
   - Otherwise the code goes, a failed-approaches row records the result, and the slice moves on to the epilogue
     (section 8), which carries most of the prediction.

## 8. What comes after the proof

- [x] L2: joined ops checked by declaration and by moves; ttsim gate with a negative control (`step310`).
- [x] L3 (proof): gate and up as one joined op behind `TT_MOE_JOINED=1`; one and two cards on ttsim, bit for bit.
- [x] Silicon ABBA of the proof (section 7): one card BFP4 -1.67%; two cards BFP8 -1.53 ms (-1.79%, 83.89 against
  85.42 ms, `1796786996`-`1796787937`), prefill -0.33%. Kept, on by default.
- [ ] L1: the routed tile op's epilogue, the activation and the block's weight scale on the tiles the unit just wrote.
  - This is the first part that depends on an earlier part, so it comes first in this layer.
  - It needs a unit-local proof that a part's reader waits for the same unit's earlier writer within one op. An op
    boundary inside a run gives that ordering today; inside one op it is unexercised.
  - Build on C4's chain operand once it lands.
- [ ] The packed `h` written by the epilogue, so `down` reads it with no pack entry.
- [x] ~~L1: the routed tile op's epilogue (the MoE glue on the tiles the unit wrote)~~: **built and killed 2026-12-09**,
  one card -0.31%, two cards +0.06% (failed-approaches; branch `worktree-agent-a14b0b7768a5aa8a6`, never merged). One
  entry a visit, as predicted; worth retrying only inside a whole visit as one joined op.
- [ ] The router: top-k and the id remap (two cards) in one op; the scores stay a separate reduction.
- [ ] The model ABBA of the whole chain against the prediction in section 5. The second workload is Qwen4's MoE visit,
  which uses the same `routed_experts`.

## 9. Risks

- **Silicon may still read stale data.** The old failure was never explained at the `Session` level. If
  `TT_MOE_JOINED=1` with planned residency reads stale data on silicon, then the failure is outside the parts' rule
  (the L1 half of G0b, or the old probe's `cols_view` result). The checks above would not catch that.
- **Same-unit dependent parts are unproven** (section 8, L1). The gate-and-up proof has none, and the rule allows
  them. If the first epilogue shows a unit's reader overtaking its writer inside one op, the rule must narrow to
  independent parts until the routed op fences them.
- **The proof alone may come in under the kill line** (predicted -0.4 to -1.0 ms). Its value is that the slice's later
  layers stand on it.
- **More stream entries with several rows.** The routed rows' breaks grow with rows in a joined op, as seen on the
  two-card toy. On prefill, where the bytes dominate (C3), this should not matter. The prefill chunk in the ABBA
  checks it.
