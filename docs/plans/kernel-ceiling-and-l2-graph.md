# The kernel's ceiling, decode's levers and the L2 graph (the external review of 2026-11-26)

**Status:** opened 2026-11-26 (owner: now, ahead of the roadmap's order). Phase 0 done the same day.

An external audit named 12 bottlenecks and an order:
1. the GEMM inner kernel first (#2);
2. then the decode levers (#3, #4);
3. then one architectural step: a pre-lowering tile-dataflow graph, for epilogue fusion and cross-op sharding and
   multicast (#1, #6).

**Scope (owner, 2026-11-26):** #2, #3/#4, #1/#6. Deferred: #7 (flash prefill attention) and #9 (chunked DeltaNet),
see "Not in this plan".

**Rules (owner, 2026-11-26): the repo's rules hold.** Each item states its contract, a predicted end-to-end gain and a
kill line before it is built. Under 3% goes to the backlog unless it unblocks a W item. A default slower by more than
0.5% does not land. A kill goes to [failed-approaches.md](../learnings/failed-approaches.md) with its code deleted.
The new hypotheses are H19-H21 in [dataflow-compiler.md](../learnings/dataflow-compiler.md) §13.

Where an item is on the roadmap it says so. Items marked **off-roadmap** were not open work before this review.

## The review checked against the repo

Read before acting on the review's text: several of its claims are dated, or describe work already shipped.

| Claim | Verdict | Evidence |
|---|---|---|
| The kernel's ceiling is 112-144 TFLOPS | True: the no-gathers ceiling (H1, HiFi2 112-130, LoFi 141-144). Today's default is gather-bound at 70.2 / 99.2 | [scoreboard](../learnings/performance-scoreboard.md) |
| FP32 double-buffered partials take 599 KB of 817 KB | 599,040 B is exact for `[8,4,9]` BF16 x BFP8 (two sets of 72 4,160-byte slots). 817 KB is that block's whole footprint; `DATA` is 896 KiB. The second set also guards the previous job's final scatter, so one set is not free | `tile_op/matmul.rs` (`block_stream_requirements`, `block_stream_bytes`, `BlockStreamLayout`) |
| Packer L1 accumulation was bounded at <= 2.5% | That bound skipped the reload (`probe_skip_reload`) with the gathers on. It kept both FP32 sets, so the L1 it would free, and the larger blocks that L1 admits, were never measured | [failed-approaches](../learnings/failed-approaches.md) "Packer L1 accumulation as a default" |
| T0 and T2 are fed word by word | True, by a scope decision (the fused-push work targeted T1's push-bound SFPU kernels), not a hardware limit. No T0/T2 push measurement exists at prefill blocks | `tt-firmware/src/corpus.rs` (`push_body`, `run_stream` refuse `Thread::INDEX != 1`); `Session::fuse_programs` |
| The MOP is off | True: off in every matmul (`allow_mop = false` in `Session::matmul_dram`; the block kernels lower with `false`). Judged only on `tt-mnist` under HiFi4 | [ttsim-divergence](../learnings/ttsim-divergence.md) rows 68, AE |
| A three-role `retire_batch` and a coprocessor drain every batch | True. Never priced alone. Relaxing it needs a proof of who owns the backend's state | `tt-firmware/src/dataflow.rs` (`retire_batch`); `corpus.rs` |
| Decode reads 245-262 GB/s | The quoted figure is the F32 era's (2026-10-19). **D0 (2026-11-26):** the step reads 265 GB/s on average, but the products read **402 GB/s in their own spans** (~80%), bound by their reads, within 0.044 ms of their ideal deal; the gap is 2.7 ms of small ops and 1.67 ms of barriers | [performance-log](../learnings/performance-log.md#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0) |
| Streamed `K` and prefetch are off at `m` > 1 (`down` 71 -> 136 us) | True, at batched decode only (`A` is packed only at one row). The deferred W3 lever, up to ~2.4 ms of the batch-32 step | [batched-decode.md](batched-decode.md) P0 |
| Read the next op's weights during a product's tail | Already the default (F4a.2's read-ahead before the barrier, busy-unit prefetch) | `TT_READ_AHEAD_EARLY`, `TT_BUSY_PREFETCH` |
| `fast-reads` takes an entry 359 -> 91-175 cycles | True a plain read. It does not reach a `GATHER` or a record, and was never measured on today's contract | roadmap W9 |
| Barrier pruning | Shipped (`barriers::prune`, default since 2026-10-26). Edge credits were killed at batch 1, marked to revisit for batched decode and prefill | failed-approaches H4 |
| A new pre-lowering graph | Not new: ADR 0003's L2, the cross-op pass of [dataflow-compiler.md](../learnings/dataflow-compiler.md) §5, and two open W2 boxes | [tt-metal-parity.md](tt-metal-parity.md) §3 |
| Pass A (matmul epilogues) | Designed as F6.1-F6.3 and killed on the 1.7B only (H10), to be re-bounded a model family. It likely **adds** program-cache pressure: epilogue variants multiply the largest programs | [completed dataflow-compiler plan](../completed-plans/dataflow-compiler.md) F6 |
| Residency from `TRACE_ARENA` instead of a fixed 96 KiB | The premise does not hold: 96 KiB is a ceiling below the block-narrowing cap (`residency::cap`); `TT_TRACE_ARENA` gained nothing and is on the delete list; one arena end for every trace is deliberate. Not planned: K1's freed L1 raises the cap instead | [planned-l1-residency.md](../completed-plans/planned-l1-residency.md) |
| `DisTriscCache` must be set while loading looped `REPLAY` code through `.ttinsn` | Unsourced here: the vendored CSR page says only that, clear, adjacent `.ttinsn` instructions may macro-fuse (`BabyRISCV/CSRs.md`). Find the source before code relies on it | K2 |

## Phase K: the GEMM kernel's ceiling (#2)

**Workload:** H1's shapes `[2048,2048]@[2048,16384]` and `[2048,8192]@[8192,2048]`, BF16 x BF16 HiFi2 and BF16 x BFP8
LoFi, and the 1.7B's 512-row prefill chunk, under the performance contract. Today: ceiling 112-130 / 141-144 TFLOPS,
default 70.2 / 99.2.

### K0. Meter before any fix (roadmap W2: "stamp T0's pop", "a GEMM TFLOPS gate")
**Done 2026-11-26** (meter `ddcc09e`; runs `1795707047`, `1795707431`, `1795707799`;
[log](../learnings/performance-log.md#review-k0-the-gemm-kernels-roles-metered-its-feed-binds-2026-11-26-card-0)).
**Verdict:** with the gathers skipped (H1 111.0 / 138.2 TFLOPS) the kernel is bound by its **instruction feed**: T0
pushes ~15 words a K-tile pair (HiFi2; ~11 LoFi) at 5.5-5.9 cycles a word, unchanged by fidelity, and T2 ~11 at
7.7-9.4; each pushes ~90% of the pipe. Retiring batches is 2-4%, drains ~1%, the reload 0-2%. **Order: K2 (T0 and T2
together), then K1; K3 is under its line.**
- [x] Each role's run totals in `Detail::Pipeline` (`profile` images only, ADR 0002): push, drain, words, stream wait
  (T0's input wait, T2's reserve) and the `retire_batch` spin, carried in B's batch log record
  (`profile_mode::RoleTotals`). Totals a run, not stamps a batch: six stamps a batch for three roles would overflow a
  window on a 61-batch product, and back-to-back stamps through the timestamper are lost (`mailbox::trace::BATCH_BASE`).
  The reload's stall sits inside T1's push (a Tensix semaphore wait), not apart.
- [x] **Feed against backpressure:** cycles a word with the words counted. In place of an uncontended push of the
  same program (no such probe yet; K2's census adds one), fidelity told them apart: a stall behind the FPU grows from
  LoFi to HiFi2, and T0's cycles a word did not move (5.50 / 5.88 on H1). T1's waits on T0 and T2 are not separable
  from its fused push.
- [x] The per-role table at the ceiling and by default (the 512-row chunk's `gate|up` and `down` too).
- [x] **Why LoFi multicast loses** (91.6 against 98.0; HiFi2 wins 76.0 against 71.1): the kernel outruns the senders'
  strips. The mean reader waits 987 of 1,546 us on credits; the senders gather 377-472 us and their NC waits 553-765 us
  on its own B. Without any sender's reads multicast reaches 84.2 / 99.4. G1 must raise that supply first.
- [x] The GEMM TFLOPS rows beside tt-metal's: the scoreboard's H1 table and the probe's `BENCH` lines.
- **Gates:** the firmware lints (plain, `encoded-guard`, `profile`, `profile` + `fast-reads`);
  `step266::each_roles_totals_agree_with_its_batch_table` (ttsim and card 0); a `profile_mode` unit test.

### K1. Packer L1 accumulation: the performance contract's partials (roadmap W1's box; H19)
**Bounded below its line 2026-11-26** (step 1, [log](../learnings/performance-log.md#review-k1-bounded-a-deeper-kq-lifts-the-kernels-ceiling-the-accumulation-does-not-2026-11-26-card-0)):
a deeper `kq` with today's reload and both FP32 sets lifts the ceiling 111 -> **184 / 210 TFLOPS** (`[4,16,4]`, bit for
bit); there the reload is ~7%, and an accumulating pack over ~1.35x a plain one loses net. Not built; the isolated
pack bench is its retry condition (failed-approaches). What it found instead: the deep-`kq` kernel needs its operands
shared (G1), and T0's per-`B`-tile base rewrite binds it next (H23).

### H23. T0's per-`B`-tile base rewrite (off-roadmap; opened by K1)
- [x] **Census** (`block_kernel_census`, `[4,16,4]`): T0 8.8 words a K-tile pair on a first chunk, ~4.5 of them each
  further `B` tile's base rewrite; the step's body overflows the replay buffer, so every `K` step is pushed whole.
- [x] **Bound** (`probe_one_b_column`, runs `1795712980`-`1795713091`,
  [log](../learnings/performance-log.md#h23-bounded-the-per-b-tile-base-rewrite-2026-11-26-card-0)): the ceiling
  183.9 / 209.7 -> **219.9 / 256.4 TFLOPS** at `[4,16,4]` (+20% / +22%), +11% at `[8,4,9]`. Clears its line.
- **Parked 2026-11-26 (owner), before its bring-up.** Read against the spec, the context route can only cut the
  waits to one a `K` step: unpacker 0 has four bases (`Base_address`, `Base_cntx1..3`), so a subblock's <= 4 columns
  use them all and the next step's bases cannot be written ahead (no second set); the address counters step whole
  planes of datums, which our slots (a 64-byte header a tile; BFP8's exponents a tile) are not; and the spec's
  `UNPACR` model marks multi-context use "no known usage, confidence weak" (the per-context fields then own the
  destination, the `SrcA`/`Dst` choice and `XDim`, so the reload would run through context 0's). Estimated ~+10-15% at
  the ceiling against the bound's +20-24%, after a multi-day bring-up, and a model's gain waits on the senders (G1).
  The owner chose the `A` senders' gather first. The design below stands for a retry.
- [ ] **The build, by unpacker configuration contexts** (owner's review, 2026-11-26): what costs is not the rewrite's
  words but its wait for the unpacker to idle before each `WRCFG`, which serializes the `B` unpacks. `UNPACR`'s
  multi-context mode picks a context a `UNPACR` (a context counter, or a number), each with its own base
  (`THCON_SEC0_REG3_Base_address`, `Base_cntx1..` for unpacker 0, which takes `B` into `SrcA`; unpacker 1 has two;
  `WormholeB0/.../UNPACR_Regular.md`, the page Blackhole shares). A subblock's <= 4 `B` columns each in a context,
  written once a subblock, the counter stepping them, an address counter adding the `K` step's slot: no write and no
  idle wait a tile, `A` kept in `SrcB` (no transpose; LoFi's `SrcB` keeps its 7 mantissa bits), and BFP8 tiles each
  their own base (their exponents lead each tile, which a counter stepping across tiles may not span). In order:
  ttsim's model of multi-context mode checked; an isolated silicon gate that unpacks four tiles from four contexts
  with the counter and checks each (and a negative control with a context's base wrong); then the kernel. Bit for
  bit; gates `step229`, `step246` on ttsim and card 0. Its model-level gain waits on G1.
  The gate's cases (owner's review):
  - **The counter at the reload:** the context counter back at 0 (or the reload's own context named) before a
    continuing chunk's `UnpackToDst`, so the reload never reads the last column's base.
  - **The `K` step's update:** all of a subblock's contexts rewritten at a `K` step behind one idle wait already cuts
    the waits `w`-fold; if that leaves a gap below the bound (220 / 256), double-buffer contexts (unpacker 0 has more
    than four) so the next step's bases are written while this step's unpack.
  - **Widths over the contexts:** the first form only for `w` <= the contexts it uses (every subblock today: `w` <= 4);
    a wider block (`[8,8,6]`, `[2,16,8]`) is several subblocks, each within it.
  - **Negative controls:** each `B` column's slot holding distinct values; withholding the counter's increment, and
    withholding its reset at the subblock's end, must each fail deterministically.
- [x] **The deep-`kq` blocks in the measured choice** (`MEASURED_BLOCKS` + `[8,8,6]`, `[6,8,8]`, `[7,8,7]`,
  `[8,8,5]`, A pulled; default 2026-11-26): `[2048,8192]@[8192,2048]` LoFi -9-11%; the 1.7B's prefill -1.2% / -1.3% at
  256 / 1,000 tokens (~0.6-0.8% net of restores), decode unchanged
  ([log](../learnings/performance-log.md#deep-kq-blocks-in-the-measured-choice-an-unresolved-time-no-longer-wins-2026-11-26-card-0)).
  On the way: a candidate whose time did not resolve no longer wins (`Session::time_candidate`).

*Before the bound* (kept as the reasoning that ordered it): The reload binds the kernel at its ceiling (skipped: 1.28-1.53x) and T2's FP32 packs bind
after it (~1 / `kq` a pair), so the gain is the reload's removal *and* the deeper `kq` the freed second set allows. It
pays end to end once the reads are cheaper (the default is read-bound: 0-2%), so its prediction is stated at the
ceiling and on the multicast product, whose reads are ~10x fewer.

**The read-modify-write can sink it (owner's review, 2026-11-26).** A 128-bit near-memory accumulate takes 5 cycles
atomic, 2 non-atomic, against 1 for a plain write (`WormholeB0/TensixTile/L1.md`, which Blackhole's page shares,
"similar, not identical"); Blackhole has one packer with four `Dst` read interfaces (`PACR.md`), and the pack loop
already enables all four (`ReadIntfSel` 0b1111, four rows a `PACR`). Today an FP32 tile packs in ~170 cycles; at 2-5x
and `kq` 3 an accumulating pack costs more a pair than the reload it removes, and the freed set buys only ~`kq` + 4 at
H1's block (~72 KB a `kq` step). So the order is:
1. [x] **What a deeper `kq` buys with today's reload and two sets** (no new numerics): `[4,8,9]`, `[6,8,6]`, `[4,16,4]`,
   `[2,16,8]` fit beside both FP32 sets and pack and reload once every 8-16 `K` tiles, at ~1.5x the operand bytes a
   pair. At the ceiling, with and without the reload (`TT_MATMUL_BLOCK`). If they reach the reload-free ceiling, K1's
   accumulation has little left to win.
2. **The accumulating pack's cost in isolation** (an FP32 tile packed with `Pack_L1_Acc` against plainly, alone and
   beside unpacks and gathers), before any kernel: it decides whether the accumulation can beat the reload at the
   `kq` the freed set allows.
3. Then the bound with one set (the scatter wait kept), and the numerics.

**The decision, split (owner's review):** at the ceiling K1 must pass the reload-free 177.5 TFLOPS decisively; with the
gathers on, it is judged on the blocks its room allows (fewer `A`/`B` bytes a pair), and on the multicast product once
G1's senders keep up, not killed on the read-bound default alone.
- [ ] **Bound before building.** A probe, wrong results by design: `probe_skip_reload` and one output set, with the
  candidates the freed ~300 KB admits (`[8,8,9]`, `[12,4,9]`, `[8,6,9]`, deeper `kq`). At the ceiling and with gathers.
  - **The probe keeps the one set's serialization:** T2's first pack of job `N + 1` waits for job `N`'s final scatter
    (`Written`). Without it the probe takes the freed L1 at no cost and overstates the gain, most on the 512-row chunk's
    shorter `K` loops.
  - *Prediction:* >= 10% at the ceiling and >= 3% of the 512-row chunk's products.
  - *Kill:* under 3% of the chunk's products, net of the read-modify-write's cost below.
- [ ] **The read-modify-write's cost.** An isolated silicon bench: packs with `Pack_L1_Acc` against plain packs, alone
  and beside T0's unpacks and B / NC gathers on the same L1 banks. The probe packs plainly and cannot see a bank stall;
  this is subtracted from its bound.
- [ ] **Numerics.** A specification model of `Pack_L1_Acc` into an FP32 slot (the packer's adder and its rounding).
  ttsim's support checked (`THCON_SEC{0,1}_REG{1,8}_Pack_L1_Acc`; the simulator logs `pack_l1_acc: pack_dst_format`);
  if it refuses, an isolated silicon gate and a divergence row. Signed zeros, subnormals, NaNs, infinities and extremes.
  The partial format stated, FP32 (ADR 0006). The performance contract only: the reference keeps the reload.
- [ ] **The one-set hazard, modelled before code** (as `multicast.rs`'s interleaving tests): one set accumulated in
  place, T2's output reserve waiting on the previous job's final scatter. The model must reproduce the hazard of two
  sets removed naively (`BlockStreamLayout`'s note) before it passes the new order.
  - The wait is in T2's reserve before job `N + 1`'s first pack, not at the job's top, so T0 and T1 start the job
    while job `N` scatters.
  - Under half-sync T1 runs at most one `Dst` half (<= 4 tiles) ahead of T2: the kernel hides about a subblock of the
    scatter, not a `K` block. The probe models exactly that.
- [ ] **The kernel:** a `block_stream_kernel_subblocked` variant whose first chunk packs plainly and whose later
  chunks pack accumulating: no `UnpackToDst`, no reload switch, no `cleared` / `loaded` stall; one set declared in
  `block_stream_requirements`; chosen through `burn_tt::Numerics`. `probe_skip_reload` is deleted when it lands or is
  killed.
- **Gates:** a ttsim block-product gate against the specification model, with a negative control (a first chunk
  accumulating double-counts); `step229` (the reference unchanged, bit for bit); `step269` (228 of 232); `step12_mnist`
  on card 0.

### K2. The instruction feed: the MOP, and fused `.ttinsn` for T0 and T2 (off-roadmap; H20)
**Killed 2026-11-26** ([log](../learnings/performance-log.md#review-k2-the-instruction-census-the-reload-and-the-packs-bind-not-the-feed-2026-11-26-card-0),
failed-approaches): the words were the reload's (T0) and the packs' (T2). Without the reload the ceiling is 1.28-1.53x
and T0 waits; the pack's loops under the `MOP` cut T2's words 38% for no time. **K1 goes next, reframed** (below).
- [x] **A census before code (host-side; `matmul::tests::block_kernel_census`, 2026-11-26):** the subblocked kernel's
  words pushed a K-tile pair, by mnemonic. H1 HiFi2 `[8,3,9]`, a continuing chunk (20 of its 21): **T0 14.7** (the
  first chunk 4.9: the other ~9.8 are the reload, `SETDMAREG` 3.8, `WRCFG` 2.9 and `STALLWAIT`s switching unpacker 0's
  configuration to `Dst` and back, the `UnpackToDst` itself ~0.3); **T2 10.4**, half of it `REPLAY` (5.0): each tile's
  pack is 15 `PACR`s as a one-instruction loop, replayed a word each; T1 6.3-8.5. K0's ~15 / ~11 words a pair.
- [x] **The reload removed at the ceiling** (`probe_skip_reload` with every gather skipped, run `1795709731`): H1
  111.0 / 138.2 -> **170.3 / 177.5 TFLOPS** (1.53x / 1.28x), `[2048,8192]` 101.3 -> 123.7 HiFi2, the 512-row chunk's
  `gate|up` 125 -> 163-171 and `down` 48.5 / 61.9 -> 54.7 / 64.8. T0 then pushes 75k words, not 270k, and waits (12
  cycles a word); T2's pack is the bound (~6.8 cycles a word over the pipe). With the gathers on, 0-2%: the default is
  read-bound until the reads get cheaper (G1), so K1's gain lands with them.
- [x] **The pack's loops under the `MOP`** (run `1795709960`; probe and plumbing deleted): two words a tile's row loop
  where the replay took fifteen, the same backend stream (checked with `loops::frontend_stream`; a ttsim gate passed
  bit for bit and failed without the MOP configuration). T2 10.4 -> 6.4 words a pair, the time unchanged: killed.
- [ ] **H22, the reload's switch by configuration bank** (open): `Config` has two banks, each thread reading the one
  its `CFG_STATE_ID` names (`BackendConfiguration.md`); `UNPACR` reads `Config[StateID]` of the issuing thread
  (`UNPACR_Regular.md`, the page Blackhole shares, conditioned by architecture inline). With the `Dst` path's unpacker
  words in bank 1, a reload could switch with one `SETC16` where it now rewrites ~7 words a pair, bit for bit, under
  either contract: the reference contract keeps the reload (ADR 0006), so H22 is its lever, and the fallback if the
  accumulating pack is slow. It still holds the second set and caps `kq` and the block: at best the reload-free
  ceiling. Gate on ttsim, then an isolated silicon gate that flips T0's bank right after an `UNPACR` and checks the
  unpack is the first bank's (an in-flight read of the new bank was reported for Wormhole's Matrix Unit); if a
  `STALLWAIT` on the unpacker is needed first, its cost is the hypothesis's.
- [x] ~~**Fused code for T0 and T2**~~: not built; the words it would push faster are the reload's and the packs'.

### K3. `retire_batch` a job, not a batch (off-roadmap; H21)
**Under its line (K0):** the lockstep spin is 2-4% of the pipe (T1's, the longest) and partly a symptom of the roles'
feed skew. Not built; priced again after K2.
- [ ] With K1 a continuing chunk no longer switches configuration, so a job's configuration is batch-invariant. Prove
  that ownership, retire once a job, and keep a batch's `wait_for_coprocessor` only where the kernel needs it.
- [ ] Interleaving model first; then a ttsim gate whose negative control (a role running ahead over a configuration
  rewrite) is caught.

## Phase D: decode's levers (#3, #4)

### D0. Batch-1 decode at BFP8: what binds now (off-roadmap; the owner's 90-95% target)
**Done 2026-11-26** (run `1795706103`, [log](../learnings/performance-log.md#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0)):
Step(64) is 7.66 ms on the card. The products read 2,044 MB at 402 GB/s in their spans (T0 starved 63-75%, no role's
feed binding), every class within 0.044 ms a step of its ideal deal; the 152 other ops take 2.73 ms for 26 MB, the
barriers 1.67 ms. **Verdict:** the batch-1 gap to 90-95% is the small ops' fixed cost and barriers (D3, G2), not the
products' reads; no product-read hypothesis is opened.
- [x] The product meter (`Detail::Pipeline`, the method of [decode-bytes-in-flight.md](decode-bytes-in-flight.md))
  on today's 1.7B batch-1 step, performance contract. A product: effective GB/s, bytes in flight a unit, T0's starve,
  reads issued against completed, the slowest unit against the mean, and the gaps between consecutive products (drain
  bubbles at layer boundaries). Also B against NC on a unit sharing channels.
- [x] **The question:** BFP8 halved the bytes but the step moved only 9.83 -> 7.51 ms. Are products still bound by
  reads in flight, or now by a request's or an entry's cost, the unpack, or the gaps between ops?
- Each fix it suggests is a hypothesis checked first against failed-approaches' decode rows (more tile-sized requests,
  rate-sized deals, bank-affine placement, the read-ahead cap: all killed). *Kill:* 3% of the 7.84 ms step (0.24 ms).
- Phase D does not close for batch 1 until D0's verdict is recorded.

### D1. Streamed `K` and prefetch for a multi-row `A` (roadmap W3; batched-decode.md's deferred lever)
- [ ] `A` packed at `m` <= 32 (one tile row): the conditions in `Session::matmul_dram` (`packs`), the packed-`A`
  refusal past one row and `stream_k` / prefetch in `tensor.rs`, the idle and busy prefetch in `session.rs`. Each
  sequence stays bit for bit its batch-1 product.
- [ ] **Bound first:** `down` at `m` = 32 forced onto the streamed path, eager. *Prediction:* 136.7 -> ~75 us, up to
  ~2.4 ms of the 18.96 ms batch-32 step. *Kill:* under 3% of that step (0.57 ms), or batch 1 slower by 0.5%.
- **Gates:** a ttsim gate of the packed multi-row record; `step277_batched_decode`; `step269`.

### D2. The shipped read mode (roadmap W9)
- [x] ABBA on card 0 under today's contract: safe, `fast-reads`, `fast-reads` + `encoded-guard`; the 1.7B at batch 1
  and 32, Qwen3.5-4B decode, a 256-token prefill. Each workload judged on its own (the 1.7B's traces are mostly
  records and may show ~0; Qwen3.5's 945 small ops may gain), and the default decided on both.
  - *Run* (2026-11-26, owner's go): order safe, `fast-reads`, guard, guard, `fast-reads`, safe on card 0, each pass
    `traced_generation_stream_ceiling` (`TT_GEN_PROMPTS=32,256`, 512 positions: batch-1 prefill and decode),
    `traced_batched_generation` (`TT_GEN_BATCH=32 TT_GEN_PROMPTS=32`) and `qwen35_traced_generation` (defaults).
  - *Prediction, before the run:* the host encodes only plain single-request `READ`s it uploads
    (`DataMover::upload_form`); a trace's lists and every `GATHER`/record are not encoded, so the images differ on
    the model paths only in B's own gather path (a gathered tile 181.6 against 214.8 cycles since `c8ec5e5`).
    Decode at batch 1 and 32 within 0.5% (weight reads are per-column requests and records, not `A` rows); Qwen3.5-4B
    decode within 1%; the 256-token prefill 1-3% faster under `fast-reads`, since its products are gather-bound. The
    guard costs ~0 on these paths (it runs per encoded entry). If so, `fast-reads` does not clear the 3% line on any
    workload, and the default stays safe: the security trade buys too little.
  - **Verdict (2026-11-27,
    [log](../learnings/performance-log.md#d2-the-shipped-read-mode-safe-against-fast-reads-against-the-guard-2026-11-27-card-0)):
    no workload clears 3%. `fast-reads` -1.4% on a 32-token 1.7B prefill, -1.3% on the batch-32 step, -0.8% on
    Qwen's prefill, ~0 on Qwen's decode, +0.3% on the 1.7B's batch-1 step; the guard costs nothing measurable. **The
    default stays safe.** `fast-reads` stays an opt-in image (failed-approaches row "`fast-reads` as the shipped
    default"); whether to delete it is the owner's call, after the encoded-records bound below.
- [ ] *Open, a bound before any build:* gather records as per-tile encoded reads (a gathered tile 181.6 cycles, an
  encoded read 99), prefill only. A `profile` probe runs H1 and the 512-row `gate|up` with `A`'s gathers sent as
  eager per-tile encoded lists. Costs counted: an entry a tile (32 bytes a 2 KiB tile, list room), and a trace-scoped
  key in place of today's deliberate trace domain. Built only if it predicts 3% of a 1.7B prefill. Also a code read:
  whether `encoded::guard` covers every check the safe image's decode makes (the NoC0 port rule, SYS-1419,
  included); if it does, the guard image trusts the host no more than the safe one.
- [ ] If B's record decoding is a material share of either step, P4 (sealed static records) becomes a box with its own
  prediction.
- `fast-reads` and P4 cut B's read entries. The ~3.5 us of control in the per-op floor is D3's.
- **Gates:** `step172_encoded_reads` and `step173_mover_differential` in both modes.

### D3. The per-op floor (roadmap W9, F16) and edge credits again (H4's revisit)
- [ ] The profile mode splits a traced op's ~3.5 us of control: descriptor pokes, the `PAIR_CALL` launch, credits,
  the finish.
- [ ] `TT_EDGE_CREDITS` (`barriers::credit`) at batch 32 and on Qwen3.5-4B decode (945 non-product ops, 22.3 ms), a new
  hypothesis with its prediction. If it loses, the knob goes.

## Phase G: the L2 graph (#1, #6)

G0 can start after K0; G1 waits for K1 and K2.

### G0. The L2 graph from the plan capture (off-roadmap scaffolding for W2's L2 boxes; performance-neutral)
- [ ] `tt_kernels::graph`: nodes are op indices with their `TileOp` description (domain, maps, edge formats, deal);
  edges from tensor identity by allocation serial. Built from an enriched `OpRecord` during burn-tt's plan pass
  (`burn_tt::trace`'s two-pass capture).
- [ ] Decisions applied in the planned capture at `TileOp::jobs_from`, keyed by op index and checked by the op's
  layout hash. Not patches to words: the capture is also the first run, and blocks are measured live.
- **Gates:** the graph from a 1.7B decode capture agrees with `residency::Graph::from_capture` (the oracle); the job
  goldens (`tile_op::golden`) unchanged word for word.

### G1. Pass B: multicast channels and L1-sharded activations between products (roadmap W2's L2 boxes)
- [x] **Step 0, today's single-sender multicast at deep-`kq` blocks** (2026-11-26,
  [log](../learnings/performance-log.md#g1-step-0-single-sender-multicast-at-deep-kq-blocks-2026-11-26-card-0)):
  `[4,16,4]` 48.6 / 52.6 TFLOPS against `[7,4,9]`'s 76.0 / 91.6. A unit receives twice the strip bytes a FLOP at
  `mb = nb = 4`; a sender's gather (~8 us a strip) and multicast (~6.6 us, ~20 GB/s) run in series against ~9 us of
  its row's kernel; the kernel runs 26% of the pipe. The sender's delivery rate is G1's bound.
- [x] **The multicast's own rate** (`silicon_probe_multicast_rate`, 2026-11-26): ~0.47 us a request of at most 16 KiB
  (one stream ~34 GB/s); a column's multicast 25 GB/s a receiver, a row's 13.7 (two rectangles around the non-Tensix
  columns); settling a strip once ~40% better than a request at a time.
- [x] **Deep `kq` at large blocks under multicast:** `[7,8,7]` **80.5 / 85.1 TFLOPS** (H1, 10x12), the best HiFi2
  product (unicast 71.1); LoFi still loses (98.0).
  ([log](../learnings/performance-log.md#g1-the-multicasts-own-rate-and-deep-kq-blocks-at-large-sides-2026-11-26-card-0))
- [x] **The sender's levers, in the owner's order** (2026-11-26,
  [log](../learnings/performance-log.md#g1-levers-1-3-one-entry-a-strip-rows-and-the-gather-ahead-bounded-out-2026-11-26-card-0)):
  (1) a strip a rectangle in one NC entry, built: the multicast 38.4 / 19.1 GB/s a receiver (column / row), products
  +0-1%; (2) rows off the gap and (3) W2's (2) bounded under 1% and not built (failed-approaches).
- [ ] **What binds:** the `A` senders' gathers (~12 us a strip, ~260 cycles a tile read); without them `[7,8,7]`
  +9% / +17%. The default products' `A` gathers too (H1 LoFi 98.0 against 126.1 without).
  - [x] **Sealed gather records, bounded out** (2026-11-26, owner's choice; `dm::PROBE_GATHER`,
    [log](../learnings/performance-log.md#a-gathers-tile-read-taken-apart-the-expansion-not-the-checks-2026-11-26-card-0)):
    a tile read is 246 cycles, its checks ~17, its issue ~76, the record's expansion ~149; a host-encoded per-tile
    read 99. The expansion is the lever.
  - [x] **The expansion tightened: a gather row in one small loop** (2026-11-26, owner's choice, `c8ec5e5`,
    [log](../learnings/performance-log.md#a-gather-row-in-one-small-loop-2026-11-26-card-0)): a tile read 265.9 ->
    214.8 cycles (safe), 246.1 -> 181.6 (`fast-reads`); H1 LoFi 100.0, the 512-row `gate|up` 88.7, `[7,8,7]`
    multicast 82.7 / 89.4; the 1.7B prefill -1.1-1.4%, decode flat. Landed. ~100 cycles of loop, request and checks
    remain beside the ~76 of the issue.
- [ ] One sender a rectangle (`tile_op::multicast::push`); an L1-sharded edge where a producer's output layout is its
  consumer's `A` strip. The short-chunk products first (`A` re-read 23-59x).
- Prerequisites: the senders' supply raised (K0: LoFi multicast loses because the kernel outruns the senders' strips;
  roadmap W2's (2), the gather ahead of the strip wait, and cheaper sender reads); multicast re-measured after K1/K2.
  Every unit of a row gathering a 1/N slice and multicasting it (the owner's review) has a prior against it: two `A`
  senders a row, by chunk parity or by row halves, lost (57.3 against 61.9 TFLOPS; failed-approaches), since a
  sender's read rate was not the bound but its serial list (its gather, then its wait for the other operand's strip).
  A wider split must show that list shortening, by the K0 meter, before it is built.
- *Bound:* P0's -5.8 / -6.0 ms a 128 / 256-token chunk. *Kill:* under 3% of the chunk, or ViT-Tiny or ResNet-18 0.5%
  slower.
- **Gates:** `step274`, `step275`, `step229`, the prefill model gates.

### G2. Pass A: epilogues, bounded a model family first (H10's revisit; roadmap W8)
- [ ] The F6.0 bound on Qwen3.5-4B decode and prefill, ViT-Tiny and the `tt-mnist` transformer's backward pass,
  counting the program cache's bytes.
- [ ] **A shared body and a small epilogue tail,** not a program a combination, so the cache grows with the number of
  epilogue kinds, not with shapes times kinds. The epilogue runs a `Dst` subblock *inside* the last chunk's loop
  (between `MVMUL` and the pack), so the tail is a call from T1's loop (a recorded `REPLAY` or a fused call), not an
  append; only the last chunk's programs vary. First: can T1's runner call a second cached program inside a loop? If
  not, that firmware change is part of G2's cost. The bound counts the cache's bytes for both forms.
- [ ] Built (F6.1-F6.3 on the graph's product -> element-wise edges) only where the bound clears 3%; otherwise a kill
  row a family. If built: `cargo xtask conformance --release`.

## Not in this plan
- **#7, flash multi-query prefill attention:** roadmap box "Prefill attention" (Models). A fresh 2K/8K prefill profile
  under the performance contract comes first; the profile that put attention at half a long chunk is from 2026-10-26.
- **#9, chunked (WY) DeltaNet:** the roadmap's Qwen3.5-4B box. It needs Qwen3.5-4B's model gate (W1) first.
- **Residency out of `TRACE_ARENA`:** its premise does not hold (the table above).

## Verification, every phase
- `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D warnings` (and with `tt-tests/silicon`);
  the affected crates' tests.
- Firmware: the lints plain, with `encoded-guard` and with `profile`; the encoded-read and differential gates in both
  read modes when the mover changes.
- ttsim gates first, each negative control watched failing; then card 0 through `cargo xtask silicon`.
- Arithmetic or routing: `step12_mnist` and `step269` on card 0.
- Performance: `cargo xtask bench`, ABBA, medians, warmups, the contract stated; the scoreboard, the log, and a kill
  in failed-approaches with its code deleted in the same commit.
