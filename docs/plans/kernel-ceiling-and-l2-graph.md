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
**Re-read 2026-11-27, before building.** Packing cannot carry past one row: `matmul::packed_a_pairs` points each
pair at a packed row, so only `SrcB`'s row 0 is real, and at 17-32 rows `A`'s tile row is already whole tiles (`down`:
512 KB a unit, over 1 MiB as a packed ring). What D1 needs exists already: `Schedule::BlockStream`, `[mb, kq, nb]`
blocks, `K` streamed in chunks with its partials in L1 halves and `A` read a chunk at a time, refused only below two
tile rows (`tensor::block_stream_plan`). With `mb` = 1 it is the tile-row stream. So D1 is that schedule at one tile
row, chosen by measurement beside today's `Blocks` / `KBlocks` and the pull, and every option is bit for bit.
- **What the ~2.4 ms is:** P0's products at `m` = 1 against `m` = 32 (6.93 against 9.34 ms), which includes `A` at 32x
  the bytes. `down` (64 units, unshared) is 140 us, 96 with `A`'s reads skipped, 71.5 at `m` = 1: the structure
  (partials through GDDR, no prefetch) is at most ~25 us a layer (~0.6 ms a step), and `A`'s reads are ~44 us.
- [x] **The schedule at one tile row, as a probe** (`BlockStream::Fixed` only; `Auto`'s model was fitted to
  several rows): `step244`'s `a_thin_product_in_streamed_blocks_keeps_each_row_its_one_row_product` and its ragged
  twin on ttsim. At 32, 17, 8 and 2 rows, BF16 x BFP8 and FP32 x BF16, `K` whole and blocked, each product is today's
  bit for bit and each row its one-row (packed, streamed) product bit for bit; a trace replays it. The negative
  control (chunks accumulated last first) changes it, which also shows the blocked path ran.
- [x] **Bound first** (`decode_products`, `TT_CONTRACT_ROWS=32`, BF16 x BFP8 HiFi4, `TT_MATMUL_BLOCK=1,kq,nb` over
  `kq` 16 / 32 / 64 and `nb` 1 / 2 / 4, with and without `A` skipped, and with `A` pulled from 8 holders).
  - *Prediction, written before the run:* `down` 140 -> 85-100 us: no partials through GDDR, and `nb` = 2 halves
    `A`'s reads (32 jobs, 16 MB against 34.6). The other products within +-5% (their `K` is whole today; a blocked
    stream only adds chunk reloads). The step -0.9 to -1.3 ms (5-7% of 18.96).
  - *Kill:* the bound (the best block per product, summed over a step) under 3% of the step (0.57 ms).
  - **Result (2026-11-27, card 0, safe image, runs `1795801332`-`1795801564`): clears, 2.28 ms a step (12%).**
    Each product at 32 rows, today's choice against its best block (us; `A`'s GDDR MB in brackets):

    | product | today | `[1,32,1]` | `[1,32,2]` | `[1,32,4]` | `[1,16,2]` | `[1,64,2]` | best | saved |
    |---|--:|--:|--:|--:|--:|--:|---|--:|
    | `qkv` | 69.2 (4.3, pulled) | 92.8 | 61.5 | **49.2** (6.5) | 62.4 | 64.1 | `[1,32,4]`, 48 units | 20.0 |
    | `o` | 34.4 (8.7) | 29.2 | **23.8** (4.3) | 29.1 | 28.6 | 23.9 | `[1,32,2]`, 32 units | 10.6 |
    | `gate\|up` | 134.2 (4.3, pulled) | 249.6 | 166.6 | **127.7** (17.3) | 168.6 | 177.7 | `[1,32,4]` | 6.5 |
    | `down` | 140.8 (34.6) | 121.8 | **83.0** (17.3) | 91.9 | 103.7 | 84.9 | `[1,32,2]`, 32 units | 57.8 |
    | `head` | **312.9** (13.0, pulled) | 745.4 | 495.7 | 373.4 | 503.6 | 529.3 | today's | 0 |

    94.9 us a layer, 2.28 ms over 24 layers. The prediction had the mechanism half right: `down` 140.8 -> 83.0 is
    inside 85-100's reach, but the other products were not flat. `nb` >= 2 is what wins: one `A` chunk read serves
    `nb` columns, which halves or quarters `A`'s bytes **and** the units reading it, and `qkv` at `[1,32,4]` beats
    today's pull. `nb` = 1 (the partials kept in L1, `A` unshared) loses everywhere but `down` and `o`, so the
    partials' GDDR round trip was not the loss. Pulling `A` into a block (`pull:8`) gains nothing (`down` 133 us):
    the pull is a separate choice. Isolated products, `A`'s reads in the span: the step will keep less, since a
    replay already overlaps some of `A`'s reads.
- [x] If it clears (it did): the one-tile-row blocks join the measured choice (`Session::measure_thin` and `BlockQuestion`
  at `mt` = 1), weighed against the pull; prefetch of a streamed block's first `B` chunks is a second step, bounded
  apart. Batch 1 is untouched (a packed `A` never reaches the blocked path); the 0.5% rule is checked anyway.
  - *Built:* `tensor::ThinChoice` (`Pull(holders)` or `Block([1, kq, nb])`) is a `ThinQuestion`'s measured choice;
    `measure_thin` times unshared, pull:8/16/32 and each of `THIN_BLOCKS` (`kq` 16/32/64 x `nb` 2/4) that fits; a
    product measured to a block plans `BlockStream::Fixed` with `A` unshared. Only in a capture, as today's measured
    choices; eager products and ttsim unchanged.
  - *Prediction, written before the ABBA (A today, B with the blocks; batch 8 and 32, 32-token prompts, card 0):* the
    batch-32 step 18.96 -> 17.2-17.9 ms (-1.0 to -1.8 ms, 5-9%): the bound's 2.28 ms less what a replay already
    overlaps of `A`'s reads. Batch 8 -0.3 to -0.8 ms (`A`'s live rows are a quarter of the bytes). Batch 1 within
    0.5% (no `ThinQuestion` at one row). Every sequence bit for bit its batch-1 run's, as the bench checks.
  - *Keep:* batch 32 at least 3% faster, nothing slower by more than 0.5%. *Kill:* otherwise; `ThinChoice::Block`,
    `THIN_BLOCKS` and the `Fixed` one-row opening go, with a failed-approaches row.
  - *Gates* (card 0, the worktree build, 2026-11-27): `step244` 20 of 20 (the two streamed-block cases among
    them), `step229` 8 of 8, `step277` 6 of 6 (the two wide cases, `K` = 1,024 and `ff` = 2,816, among them),
    `step269` 2 of 2, `step12_mnist`'s single-card tests 7 of 7; `cargo xtask conformance --release` 3,025 run, 0
    unexpected (the choice is a capture's, so eager Burn products never reach it).
  - *ABBA* (2026-11-27/28, card 0, performance contract, safe image, 32-token prompts, 64 tokens; A `1795808642`,
    B `1795812723`, B `1795816873`, A `1795820987`; batch 1 A `1795825169`, B `1795825572`, B `1795841171`, A
    `1795841561`), decode step, ms:

    | | A1 | B1 | B2 | A2 | B against A |
    |---|--:|--:|--:|--:|--:|
    | batch 32 | 19.021 | 17.373 | 17.196 | 18.995 | **-1.72 ms (-9.1%)** |
    | batch 8 | 15.858 | 14.322 | 13.718 | 15.472 | **-1.65 ms (-10.5%)** |
    | batch 1 | 7.819 | 7.861 | 7.804 | 7.780 | +0.4% |

    Batch 32 lands in the prediction (17.2-17.9). Batch 8 beat its prediction by 2x. The prediction scaled the gain
    by `A`'s live rows, but `A` is a whole tile row at 8 rows too, so each product's block saves at batch 8 what it
    saves at 32. The measured choices are the same at both batches: `o` and `down` `[1, 32, 2]`, `qkv` and `gate|up`
    `[1, 32, 4]`, the head the pull at batch 32 and unshared at batch 8. End to end, batch 32 went
    1,465 / 1,473 -> 1,583 / 1,596 tokens/s and batch 8 486 / 497 -> 535 / 557. Prefill one at a time is unchanged.
    Batch 32's prefill together reads 199.4 / 199.4 / 199.6 / 193.8 (A1 B1 B2 A2). Its products have more than one
    tile row, so they never reach the new choice, and the A build alone spans 3%. Batch 1 cannot change: a
    `ThinQuestion` needs `m` > 1, and its B runs logged no measurement; +0.4% is inside the 0.5% line. D3b's two
    off arms, on the B build, agree: batch 32 17.16 / 17.13 ms, prefill together 199.4 / 199.6. **Kept: landed
    2026-11-28.** Prefetch of a streamed block's first `B` chunks is not built (a second step, unbounded).
- **Gates:** the ttsim gates above, on card 0 too; `step277_batched_decode` with a `K` >= 1,024 case;
  `step229`; `step269`; `step12_mnist`; `cargo xtask conformance --release`.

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
- [x] ~~*Open, a bound before any build:* gather records as per-tile encoded reads~~ (closed 2026-11-28: `fast-reads`
  deleted by the owner, the bound not run; failed-approaches holds the retry condition) (a gathered tile 181.6 cycles, an
  encoded read 99), prefill only. A `profile` probe runs H1 and the 512-row `gate|up` with `A`'s gathers sent as
  eager per-tile encoded lists. Costs counted: an entry a tile (32 bytes a 2 KiB tile, list room), and a trace-scoped
  key in place of today's deliberate trace domain. Built only if it predicts 3% of a 1.7B prefill. Also a code read:
  whether `encoded::guard` covers every check the safe image's decode makes (the NoC0 port rule, SYS-1419,
  included); if it does, the guard image trusts the host no more than the safe one.
- [x] ~~If B's record decoding is a material share of either step, P4 (sealed static records) becomes a box with its own
  prediction.~~ Closed with `fast-reads` (2026-11-28).
- `fast-reads` and P4 cut B's read entries. The ~3.5 us of control in the per-op floor is D3's.
- **Gates:** `step172_encoded_reads` and `step173_mover_differential` (one mode since 2026-11-28).

### D3. The per-op floor (roadmap W9, F16) and edge credits again (H4's revisit)
- [x] The profile mode splits a traced op's control (2026-11-27, card 0, performance contract, safe image, Pipeline
  detail; 1.7B batch 1 Step(64) `1795805153`, Qwen3.5-4B Step(512) `1795806049`, 685 of its 1,080 ops covered).
  The firmware stamps the pair start, the chunk patch and the read-ahead issue (`profile` images only), `POKE_RUN`
  is stamped, and `summary.md` has a "per-op floor" table. The timestamper repeats or loses stamps written back to back.
  The host now replaces a begin of a kind still open and counts what it drops: 755 stamps a batch-1 replay and 2,016
  a Qwen replay. So each control phase below is a lower bound; a dropped stamp's time falls into `data`. One replay,
  unit 0's clock, products and other ops together, ms:

  | phase | 1.7B batch 1 | % of 7.86 | Qwen Step(512) | % of 21.38 | the median other op, batch 1, us |
  |---|--:|--:|--:|--:|--:|
  | descriptors (`POKE`, `POKE_RUN`) | 0.05 | 0.6 | 0.07 | 0.3 | 0.00 |
  | launch (`LAUNCH`, `KERNEL`) | 0.15 | 1.9 | 0.31 | 1.5 | 0.34 |
  | pair start | 0.06 | 0.7 | 0.16 | 0.8 | 0.15 |
  | chunk patch | 0.09 | 1.1 | 0.30 | 1.4 | 0.22 |
  | trace fetch | 0.10 | 1.2 | 0.24 | 1.1 | 0.15 |
  | **the mover's control, these five** | **0.43** | **5.5** | **1.09** | **5.1** | **0.86** |
  | read ahead issued | 0.26 | 3.3 | 0.86 | 4.0 | 0.75 |
  | writer wait | 0.39 | 5.0 | 1.01 | 4.7 | 2.18 |
  | stream credits (`CB`) | 1.23 | 15.6 | 2.38 | 11.1 | 1.92 |
  | kernels' wait | 0.73 | 9.3 | 1.57 | 7.4 | 1.82 |
  | barrier | 1.68 | 21.4 | 3.61 | 16.9 | 2.35 |
  | data | 3.06 | 38.9 | 10.71 | 50.1 | 6.94 |

  **Verdict:** the "~3.5 us of control" a small op is 0.86 us of the mover's control plus 0.75 of read-ahead issue.
  The rest of a median op's 17.5 us is waiting: on the writer, the kernels and the barrier. The mover's control is
  5% of either step, spread over five phases of 0.6-1.9% each. No one lever reaches 3%. The floor is the barriers
  (17-21%: D3b below, G2) and the kernels' wait (7-9%: fusion, roadmap W2). The hypotheses, none built:
  - **F1, the mover's control in one pass** (pair start folded into the previous op's finish, chunks patched at
    capture as P4's sealed records, one launch an op). *Prediction:* at most half of the five: batch 1 -0.2 ms
    (2.7%), Qwen decode ~-0.85 ms of 34.1 (2.5%, the five scaled from 685 to 1,080 ops). *Under 3% on both:
    backlog* (roadmap W9/F16). Retry if a profile shows the five over 6% of a step.
  - **F2, read ahead issued in slices** between the op's own reads, not before them. *Ceiling:* the whole phase,
    3.3% / 4.0%, and only if the reads it issues cost nothing. They do not: they are the prefetch that hides the
    next products' weights. *Prediction:* under 1.5%: *backlog.*
  - **F3, the writer's drain off the critical path** (an op finishes when its reader and kernels are done; the
    next op's barrier waits for the writes only where it reads them). *Ceiling:* the writer wait of ops whose next op
    on that unit reads none of their output. That needs a bound from `skew.tsv` and the residency graph before any
    prediction. The whole phase is 5.0% / 4.7% (batch 32: 1.13 ms of other ops, 5.9%, `1795795856`).
    *Box:* [x] the bound (2026-11-28): **killed for decode**, under 3% on all three; not built.
    - *The meter* (2026-11-28, the profile mode): the capture's barrier analysis says, per op and unit, whether
      the next op touches (reads or overwrites, on any unit, its own too) none of what that unit wrote
      (`barriers::Analysis::unread`, `OpRecord::writes_unread`, summed over the ops a run merges). `skew.tsv` gains
      each unit's `writer_us` and `unread_ops` / `ops`; `summary.md`'s per-op floor gains F3's ceiling on unit 0
      and on each op's last unit to arrive (the barrier's tail), as an upper bound (an op's whole writer wait where
      any op merged into it leaves its writes alone) and pro rata.
    - *Prediction, written before the runs:* a decode step is a chain (norm, `qkv`, rope, attention, `o`, add,
      ...) whose one-row activations every unit of the next op reads whole, so almost every op's writes are read
      by the next. The upper bound under 1% of the step at batch 1 and on Qwen3.5-4B decode, under 1.5% at
      batch 32. *Kill:* under 3% on all three; F3 then goes to failed-approaches, bounded and not built.
    - *Runs* (2026-11-28, card 0, performance contract, safe image, `TT_PROFILE_DETAIL=pipeline`, `cargo xtask
      bench --profile`): `traced_generation_stream_ceiling` (`TT_GEN_PROMPTS=32`) `1795884839`,
      `traced_batched_generation` (`TT_GEN_BATCH=32 TT_GEN_PROMPTS=32`) `1795885871`, `qwen35_traced_generation`
      `1795887300`. Every covered op's footprint known. F3's ceiling, % of the covered span, upper bound / pro rata:

      | trace | ops | unit 0 | last to arrive |
      |---|--:|--:|--:|
      | 1.7B batch 1, `Step(64)` | 273 | 0.8% / 0.6% | 1.1% / 0.9% |
      | 1.7B batched run, `Step(64)` / `Step(128)` | 405 / 407 | 1.2% / 0.7%, 1.2% / 0.8% | 1.6% / 1.1%, 1.5% / 1.0% |
      | Qwen3.5-4B decode, `Step(64)` / `Step(512)` | 1,082 / 1,080 | 1.9% / 0.9% | 2.2% / 1.1% |
      | 1.7B prefill, `Chunk { c: 64 }` | 64 | 2.6% / 1.9% | 3.4% / 2.6% |
      | Qwen3.5-4B prefill, `Chunk { c: 16, len: 512 }` | 1,080 | 4.7% / 3.5% | 5.3% / 2.9% |

    - **Verdict: killed for decode.** The prediction held at batch 1 and in direction elsewhere (batch 32 and Qwen
      decode over the predicted 1.5% / 1% as an upper bound, under it pro rata). Only 9-27% of decode ops
      precede a next op that leaves any of their writes alone. Qwen's 16-token prefill chunk clears 3% as an upper bound:
      the same thousands of tiny per-token products a chunk where edge credits won 3.3% (D3b). Its retry condition
      is the chunked WY prefill's, which removes most of those products (failed-approaches row "F3").
      [log](../learnings/performance-log.md#f3-the-writers-drain-bounded-2026-11-28-card-0)
- [x] `TT_EDGE_CREDITS` (`barriers::credit`) at batch 32 and on Qwen3.5-4B decode (945 non-product ops, 22.3 ms), a new
  hypothesis with its prediction. If it loses, the knob goes.
  - *Count first* (`TT_EDGE_CREDITS_COUNT=1,2,4,8`: `barriers::lowered_at`, the choice alone, the capture unchanged;
    runs `1795801609`, `1795802385`, card 0). Barriers a fan would lower, of those kept, a decode step's capture:

    | capture | kept | fan 1 | fan 2 | fan 4 | fan 8 |
    |---|--:|--:|--:|--:|--:|
    | 1.7B batch 32, `Step` (380 ops) | 272 | 25-48 | 25-48 | 26-49 | 51-122 |
    | Qwen3.5-4B decode, `Step` (1,805 ops) | 1,081 | 57-81 | 112-136 | 402-449 | 548-595 |

    At batch 32 up to fan 4 lowers what batch 1 lowered (48 of 272, which measured +0.03/+0.06 ms): a batched step's
    products have the same producers a consumer, so the extra rows do not thin the graph. Fan 8 lowers up to 45%.
  - *Prediction, written before the ABBA:* the ceiling is the lowered share of the step's barrier time, taken whole
    (an upper bound: a credit still waits for its own producers, and batch 1's lowered barriers saved nothing).
    Batch 32: 45% of 1.46 ms = 0.66 ms (profile `1795795856`), just over the 0.57 ms line. Qwen decode: 53% of ~5.7 ms
    (3.64 ms over 685 of 1,080 ops covered, `1795800039`) = ~3.0 ms, over the 1.0 ms line. Neither is killed by its
    ceiling, so both get an ABBA at fan 8. Expected: batch 32 within +-0.3 ms (the same barriers as batch 1 up to fan
    4; fan 8's extra ones sit between products whose waits are their own producers'); Qwen decode 0 to -1.0 ms (fan 4
    measured unchanged on 2026-10-31; fan 8 lowers a third more). Under 3% on both -> the knob goes (plan D3b step 5).
  - *ABBA* (2026-11-28, card 0, the D1 build, performance contract, safe image; off, fan 8, fan 8, off).
    `qwen35_traced_generation` (defaults) `1795825995`, `1795826751`, `1795827649`, `1795828536`;
    `traced_batched_generation` (batch 32, 32-token prompts) `1795829296`, `1795832205`, `1795835296`, `1795838252`.
    Medians of each run, ms:

    | | off | fan 8 | fan 8 | off | fan 8 against off |
    |---|--:|--:|--:|--:|--:|
    | 1.7B batch 32, decode step (the mean from decode tokens/s) | 17.16 | 18.92 | 18.84 | 17.13 | **+1.72 ms (+10%)** |
    | Qwen3.5-4B decode step after 32 / 256 | 33.68 / 34.16 | 33.84 / 34.31 | 33.90 / 34.33 | 33.70 / 34.14 | **+0.5% / +0.5%** |
    | Qwen3.5-4B prefill, 32 / 256 tokens | 395.6 / 3,165 | 382.9 / 3,062 | 382.9 / 3,062 | 396.5 / 3,168 | -3.3% / -3.3% |
    | 1.7B batch 32 prefill together | 199.4 | 210.1 | 197.2 | 199.6 | noise |

    At batch 32 the step's median sits where its two traces' steps meet (p10 ~17.1, p90 ~18.9 in every arm). The
    median moved from one to the other, so the row is the mean, 32 / decode tokens/s (1,864 / 1,868 off,
    1,691 / 1,698 at fan 8). Fan 8 lowered 122 of 272 kept barriers in a Step trace: 20,900 credits and 7,700
    waits a replay.
  - **Verdict: killed** on its targets. Both predictions missed on the bad side: batch 32 was expected within
    +-0.3 ms and Qwen decode at 0 to -1.0 ms. The ceiling counted the barrier time saved and not the credits' own
    cost. At batch 32 a consumer's waits for up to eight producers' credits cost more than the barrier did. Qwen's
    prefill gained 3.3%: thousands of tiny per-token products a chunk, where a barrier's skew is most of an op. The
    owner chose deletion over a prefill-only rule (2026-11-28). Deleted: `TT_EDGE_CREDITS`, `set_edge_credits` /
    `last_edge_credits`, `barriers::credit`, `Credited`, `EDGE_WORDS`, `lowered_at`, the two mutation probes,
    `lowered_barriers`, `Capture::insert_entries`, `step265` and its SMOKE entry. `channel::Graph::check` stays
    (`tile_op::channels` checks every op's channels with it). So do the firmware's `CREDIT` and `WAIT_CREDIT`
    (multicast strips). Failed-approaches' H4 row holds the retry condition.

## Phase G: the L2 graph (#1, #6)

G0 can start after K0; G1 waits for K1 and K2.

### G0. The L2 graph from the plan capture (off-roadmap scaffolding for W2's L2 boxes; performance-neutral)
- [x] `tt_kernels::graph` (2026-11-28): nodes are op indices with their `graph::OpDesc` (a name, every tensor the op
  reads and writes, and the `TileDesc` of each tile op it was built from: domain, maps, edge formats, deal); edges
  from tensor identity by allocation serial (`TensorId`, a placement's serial, shared by its views; the capture's
  allocation log numbers its own tensors). Every op's record carries its description, **mandatory**: `Work::desc`
  and `Session::submit_jobs(jobs, desc, ..)` take one, so an op without one does not compile. Opaque ops (not yet
  TileOps) declare their tensors at the builder; one updated in place is in both lists; persistent buffers (caches,
  tables, scratch, partials) are declared too. A tile op that combines its partials through its results in GDDR
  reads them back (`TileDesc::reloads_results`). Built as every unplanned capture ends where wanted: a plan pass's
  kept (`Session::last_graph`), `graph::probe` for gates, `TT_PROBE_L2_GRAPH=1` to check a whole suite's captures.
- [x] Decisions (`graph::Decisions`), keyed by (op index, tile op within it) and held to the tile op's
  `TileDesc::layout_hash` from the plan pass, travel with the plan (`residency::Applied::decisions`) and are looked
  up as a planned capture lowers each tile op (`TileOp::jobs_described`, which `jobs_from` goes through); a moved
  layout refuses the planned capture (`TraceError::Planned`), as a refused plan does today. G0 makes none: the first
  kind comes with G1. Not patches to words: the capture is also the first run, and blocks are measured live.
- **Gates:** `step283_l2_graph`: on ttsim an element-wise chain over reused slots (its edges the dataflow) and a
  decoder layer's op families agree with the oracle, a plan pass keeps its graph, and the negative controls (a read
  or a write dropped) disagree naming the op; on silicon every capture of the 1.7B's traced generator (performance
  contract; 226 captures, 4,807 ops) and of Qwen3.5-4B's first four layers (481 captures, 5,598 ops) agrees (card 0,
  `1795889299`, with `step172`, `step173` and `step12_mnist`'s single-card gates). The oracle is the residency graph with each list read
  ahead charged to its own op (`residency::Graph::from_capture_by_owner`), as the profile mode counts it: positional,
  a moved `PREFETCH` list's weights are the holder's. Under `TT_PROBE_L2_GRAPH=1` all 86 ttsim test files that
  capture pass. The job goldens (`tile_op::golden`) pass unchanged, word for word.

### G0b. Barrier pruning checked against the declarations (off-roadmap; correctness, performance-neutral by design)

Why: barrier pruning (`tt_kernels::barriers`, decode-small-ops S5) finds each op's dependencies from its lowered mover
entries, and is only as right as its model of each entry. Twice an op's effect was not an address it moved: the mesh
exchange's `CREDIT` of `BELL` and `WAIT_CREDIT` of `ARRIVED` were read as unit 0's own L1, so traced gathers read and
sent too early (`e3cfef1`, run `1795981347`); and the exchange's `OpDesc` declared no tensors, so G0's check, whose
oracle reads the same movers, agreed with it. tt-metal never prunes, so it has no such class.

- [x] **The credit words, owned** (2026-12-01, branch `barrier-declared-effects`): `barriers::credit_word_owner` classes
  each of the tile's fixed op-level credit words (`tt_isa::dm::CREDITS`) as `Session` (operand reuse's and multicast's
  counts) or `Agent` (the mesh's `BELL` and `ARRIVED`); a `CREDIT` or `WAIT_CREDIT` of an agent's word orders against
  every unit both ways. A word left unclassed does not compile. Replaces the mesh-only `crosses_cards`.
- [x] **Declared tensors carry their GDDR, and are checked against the moves** (same branch): `graph::Declared` is a
  tensor's identity plus its allocation's `(channel, base, bytes)` extents, in `OpDesc` and `TileOp`'s `reads` /
  `writes`. An op that declares a tensor none of its moves reaches is an `Unknown` access on all its units (both
  barriers kept; `Analysis::unseen`, in the `TT_PROBE_BARRIERS` line). The mesh exchange now declares what it sends
  and receives, marked `OpDesc::moved_by("E1")`; `graph::check_against` expects the oracle to see none of such an op's
  tensors. Under `TT_PROBE_L2_GRAPH=1` an op with no agent whose declared tensor no move reaches panics (a wrong
  declaration or footprint: safe, but it costs a replay the barriers pruning saved).
  - Gates: `barriers` unit tests (`a_mesh_exchange_keeps_the_barriers_on_both_sides`: either rule alone keeps both
    barriers, neither drops them; `a_declared_tensor_no_move_reaches_orders_against_everything`;
    `every_credit_word_is_owned`); `step296`'s negative control now turns off both rules
    (`probe_mesh_words_local`, `probe_ignore_declared`).
  - A refused planned capture is not checked: its plan stopped applying partway (`Capture::plan_mismatch`), so the ops
    before that moved its tensors into L1 with nothing naming them, and the capture is discarded (`step199`,
    `step219`'s refusal gates tripped the probe until then).
  - ttsim: the 103 test files that capture traces, under `TT_PROBE_L2_GRAPH=1`, pass (2026-12-01).
  - [x] Silicon: `step283_l2_graph` under `TT_PROBE_L2_GRAPH=1`, 6/6, the 1.7B's and Qwen3.5-4B's captures included
    (card 1, run `1796138484`). The 1.7B decode against `main`, ABBA on card 0 (`traced_generation_stream_ceiling`,
    performance contract): 32-token step 7.563 / 7.503 ms on `main` (`1796136756`, `1796138030`), 7.506 / 7.523 ms here
    (`1796137190`, `1796137608`); 256-token 8.409 / 8.445 against 8.418 / 8.429; prefill unchanged. Flat: no barrier
    the 1.7B pruned before is kept now.
- [ ] **The L1 half: planned captures' resident tensors.** A planned capture rewrites its resident tensors' moves into
  L1 (`READ_L1` / `WRITE_L1` on the holders, `residency::Applied::rewrite`), so their GDDR extents say nothing: today
  `Session::end_trace` passes the plan's resident and dropped tensors to `barriers::analyse` as `in_l1` and they are
  not checked. To do:
  - map each resident tensor to its L1 ranges per holder from the plan (`Plan::place`'s `Place::Resident` offset above
    `Applied::region_base`, `Applied`'s per-unit `holds`), and check a declared resident tensor against `Space::L1`
    moves as the GDDR half checks `Space::Gddr`; a dropped tensor's writes go nowhere, so only its reads are checked;
  - confirm the residency plan never makes a tensor an outside agent moves resident (an E1 writes GDDR, so a resident
    received tensor would be read from L1 nobody wrote): refuse an `OpDesc::moved_by` op's tensors in the plan, with
    a gate;
  - gate: a planned capture whose op declares a resident tensor it does not move keeps its barriers (ttsim), and the
    1.7B's planned captures under `TT_PROBE_L2_GRAPH=1` trip nothing (card 0).
- Not covered by either half: ordering *inside* one op. `OpDesc::join` merges ops submitted as one (Inkling's routed
  `gate` + `up`, failed-approaches "blocked, not killed"), and both residency and pruning assume an op boundary orders;
  that needs joined parts kept as ordered sub-ops or a barrier between them.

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

### G2.0. Fusion bounded a family at a time, epilogues and small-op chains (owner, 2026-11-29: before G1)
Phase D left decode's non-product time as barriers (21.4% / 16.9%) and kernel waits (9.3% / 7.4%) over 152 / 945
small ops. Matmul epilogues are one fusion family among several, so G2 bounds every family by one meter before
building any.
- **The meter:** `burn_tt::probe_free` / `TT_PROBE_FREE_OPS=<labels>` (`silicon_bench_models`' three decode
  benches). This is F6.0's free-consumer bound made generic: any model, keyed by the profile's Burn op labels.
  - An element-wise op (`ops::device_op_as`) or a cast charged to a named label is not run. Its result is the last
    operand of its shape and dtype (`x + y` gives `y`), else a zero stand-in made once a process.
  - Index-making labels are refused by name.
  - Timing only.
- **Cross-check:** `TT_PROBE_FREE_OPS=float_add` against F6.0's model hook `TT_PROBE_FREE=adds` on the 1.7B
  (the same 48 adds). They must agree within noise, then the hook goes.
- **The census it starts from** (2026-11-28 profiles):
  - the 1.7B batch 1, `Step(64)` (`1795884839`, 7,861 us of spans):
    - `float_add`: 48 ops, 430.8 us, 9.0 us each, 25% barrier;
    - `tt_silu_mul`: 24 ops, 327.5 us, 32% barrier;
    - `rms_norm`: 49 ops, 919.4 us;
    - RoPE + cast + scatters: one pruned op a layer, 822.6 us;
    - the products' own barriers: 1,155 us.
  - Qwen3.5-4B `Step(512)` (`1795887300`): the DeltaNet chains already run as pruned ops of up to 11 labels (24 x
    90 us). Freeing their labels bounds the kernels and control inside an op, not barriers. Its lone ops include
    `float_add` (64, 571 us), `float_mul` (32, 656 us) and `tt_silu_mul` (32, 433 us).
- **Prediction, written before the runs** (card 0, performance contract, safe image, ABBA, host-timed decode step;
  3% = 0.24 ms on the 1.7B, ~1.0 ms on Qwen):
  - 1.7B batch 1:
    - `float_add` 0.13-0.30 ms: F6.0 kept ~31% of the adds' spans, now under half the prefetch bytes; the spans'
      0.43 ms is the ceiling.
    - `tt_silu_mul` 0.02-0.15 ms.
    - Both 0.15-0.40 ms.

    So adds alone are at most borderline, and the pair may clear 3%.
  - Qwen3.5-4B decode: `float_add,float_mul,float_sub,tt_silu_mul` 0.6-1.5 ms (1.7-4%).
  - 1.7B batch 32 (17.20 ms, 3% = 0.52 ms), added before its runs: `float_add` 0.15-0.35 ms and
    `float_add,tt_silu_mul` 0.25-0.55 ms. The adds are one tile row each at batch 32, so they cost about what
    they cost at batch 1, while the step is 2.2x longer. Under 3% likely.
- **Results so far** (card 0, `TT_GEN_PROMPTS=32`, `traced_generation_stream_ceiling`, host-timed decode step
  medians):

  | arm | runs | step (ms) | vs off |
  |---|---|--:|--:|
  | performance, off | `1795911762` / `1795913847` | 7.774 / 7.812 | |
  | performance, `float_add` freed | `1795912242` / `1795913450` / `1795914744` | 7.508 / 7.531 / 7.459 | −0.27 to −0.33 ms (−3.5 to −4.2%) |
  | performance, F6.0's hook `TT_PROBE_FREE=adds` | `1795914349` | 7.489 | −0.30 ms |
  | performance, `float_add,tt_silu_mul` freed | `1795912681` / `1795913066` | 7.426 / 7.439 | −0.36 ms (−4.6%) |
  | reference, off | `1795915145` / `1795917236` | 9.781 / 9.807 | |
  | reference, `TT_ADD_RMS_NORM=1` (built add+norm) | `1795915555` / `1795916767` | 9.855 / 9.857 | +0.06 ms (+0.6%) |
  | reference, `float_add` freed | `1795915966` / `1795916363` | 9.618 / 9.656 | −0.16 ms (−1.6%) |

  - Every number falls inside its prediction. The generic probe reproduces the hook within noise, leaving out 3,120
    adds a run (65 passes of 48). So the hook is deleted (`tt_models::llama::probe_free_consumers`).
  - The adds' bound clears 3% on the performance contract, but only just (0.27-0.33 ms against 0.24).
  - **The one built form keeps nothing.** On the reference contract (the only one where `TT_ADD_RMS_NORM`'s
    `ADD_RMS_NORM_SCALED` pattern matches: it sees `burn_tt::rms_norm`, not `rms_norm_as`), freeing the adds
    bounds the gain at 0.16 ms, and building add+norm as one op costs 0.06 ms.
  - A built add fusion therefore has to beat the 1-of-2-floors rule by more than the fused op's own slowdown.
    G2.1's prediction for an add family starts from "keeps under half the bound", which is under 3%.
- **What Qwen3.5-4B taught the probe (2026-11-29):**
  - **It frees only an op Burn called.** The first Qwen runs also freed the `float_add` inside `rope` (Qwen's
    64-of-256 rotary half takes `rope_composed`, not the one-op form). A fusion family is a set of the graph's
    ops, and an inner op's result is laid out for its caller's consumer.
    - Fix: `report::outermost`.
    - Gate: `step284`'s RoPE case, with a 32-wide head. Its negative control, the innermost label, fails.
    - The 1.7B's numbers above stand: its RoPE is the one-op form, and its count is exactly the 48 residual adds
      a pass.
  - **With `tt_silu_mul` or the top-level `float_add` freed, Qwen's planned-residency capture breaks.** The
    capture fails at its first full-attention layer: `attention rows ... descriptor refused before submission
    (code 5)`, `dm::error::LENGTH`, a zero-byte entry.
    - This happens with every freed result an operand (no stand-ins: `1795926274`), and it passes with
      `TT_RESIDENCY=0` (`1795926426`).
    - `float_mul` and `float_sub` freed pass with residency on (`1795924288`, `1795924539`).
    - So a graph where a product reads another op's operand directly (here `down` reading `up`'s view of the
      `gate|up` split) gets a plan that writes a zero-length entry for a later op.
    - Not chased here. It is G1.2's territory (teaching the planned-capture checks about changed op lists). Its
      first step is a toy capture of that shape on ttsim.
  - **So Qwen's bound runs with `TT_RESIDENCY=0` in every arm,** off included. That makes it a bound for a step
    without planned residency.
- **Results, Qwen3.5-4B and the 1.7B at batch 32** (card 0, performance contract, ABBA, host-timed decode step
  medians):

  | arm | runs | step (ms) | vs off |
  |---|---|--:|--:|
  | Qwen3.5-4B (`qwen35_traced_generation`, `TT_RESIDENCY=0`), off | `1795926781` / `1795927780` | 34.921 / 34.935 | |
  | Qwen, `float_add,float_mul,float_sub,tt_silu_mul` freed (10,482 ops a run) | `1795926991` / `1795927587` | 29.825 / 29.887 | **−5.07 ms (−14.5%)** |
  | Qwen, `float_mul` freed (4,626 ops a run) | `1795927184` / `1795927385` | 33.096 / 33.098 | −1.83 ms (−5.2%) |
  | 1.7B batch 32 (`traced_batched_generation`, 32-token prompts), off | `1795927989` / `1795937070` | 17.126 / 17.087 | |
  | 1.7B batch 32, `float_add` freed (3,456 ops a run) | `1795929937` / `1795935245` | 16.723 / 16.740 | −0.38 ms (−2.2%) |
  | 1.7B batch 32, `float_add,tt_silu_mul` freed (5,184 ops a run) | `1795931771` / `1795933508` | 16.041 / 15.999 | **−1.09 ms (−6.4%)** |

  - **Qwen missed its prediction 3-8x high** (0.6-1.5 ms predicted). `float_mul`'s count is more than its 32 lone
    muls a pass can account for, so the bound includes the muls Burn calls inside the DeltaNet chains (the ones the
    profile shows as pruned ops). Adds, subs and `silu_mul` together are the other 3.2 ms. Their split is the next
    Qwen run.
  - **At batch 32 the adds stay under 3%, and `silu_mul` clears on its own:** by difference it is 0.71 ms (4.1%),
    against the 0.10-0.20 ms the prediction implied. The prediction treated it as one tile row, like an add. But
    its operand is the `[32, 2 x 8192]` `gate|up` result, four times an add's bytes. At batch 32, small
    element-wise ops cost their bytes, not their floor.
  - **Build time:** the batch-32 build took 1,617-1,838 s, with the arms that free more ops building faster (off
    1,827 / 1,838 s, adds 1,714 / 1,706 s, adds + `silu_mul` 1,618 / 1,617 s). That is a host cost a recorded op,
    not the planner (residency-scaling.md). The bench needs `--timeout-secs` above its 900 s default at batch 32.
  - **Where the families stand:**
    - `tt_silu_mul` clears at batch 32 and is inside Qwen's 3.2 ms. It goes to G2.1.
    - `float_add` clears only at the 1.7B batch 1 (3.5-4.2%) and is under 3% at batch 32. Its built form keeps
      under half the bound (`TT_ADD_RMS_NORM`). So it is not built alone, only as a link in a chain that clears.
    - Qwen's element-wise families clear together; its split decides G2.1's first chain there.
  - **Qwen's split, predicted before its runs** (the same conditions, each label freed alone; the 3.24 ms of adds,
    subs and `silu_mul` together need not add up): `tt_silu_mul` 0.4-0.8 ms (32 lone ops, 433 us of spans);
    `float_add` 0.6-1.2 ms (64 lone ops, 571 us, plus the adds inside the DeltaNet chains); `float_sub` 0.8-1.8 ms
    (the remainder, all inside the chains). Each over 3% (1.0 ms) only at its top.
  - **Qwen's split, measured** (off `1795963082` / `1795964627`, 34.911 / 34.898 ms):

    | freed | runs | step (ms) | vs off |
    |---|---|--:|--:|
    | `float_add` (3,296 ops a run) | `1795963288` / `1795964403` | 33.809 / 33.792 | −1.10 ms (−3.2%) |
    | `float_sub` (1,776) | `1795963492` / `1795964125` | 33.986 / 34.008 | −0.91 ms (−2.6%) |
    | `tt_silu_mul` (784: the 32 lone ops a pass) | `1795963701` / `1795963912` | 33.840 / 33.961 | −0.95 to −1.07 ms (−2.9%) |

    - The three add up to 3.01 ms, against 3.24 ms freed together: the families are nearly independent.
    - The adds and subs fall inside their predictions. `silu_mul` misses high: 1.0 ms for 32 ops whose spans are
      433 us. Freeing one also frees `down`'s wait on it, so a fused `silu_mul` keeps at most its own span plus
      that wait.
    - **No single family is a clear 3% on Qwen.** Each sits at the line. `tt_silu_mul` clears on the 1.7B at batch
      32 (−4.1%) and sits just under on Qwen (−2.9%), so it is G2.1's first chain. Its built gain still has to be
      predicted before it is built, and a built fusion keeps less than freeing. The adds and subs pay only as links
      of the DeltaNet chains they sit in.
- **Prefill's `norm_tail`** (`burn_tt::probe_free(&["norm_tail"])`, `tt_kernels::session::probe_norm_tail`; gate
  `step284`, its negative control the decode row's norm left out too): an RMSNorm of more than one row keeps its
  statistic, and its column `DIV` and gamma `MUL` are left out, the result storage no op writes.
  - Prediction, before the runs (the 1.7B, `traced_generation_stream_ceiling`, host-timed prefill of one prompt;
    the 2026-11-16 profile put the norm's three ops at 3.1 ms of a 29.6 ms 128-token chunk): the 128-token prefill
    1.5-2.5 ms faster (5-8%), the 256-token one 2.5-4.5 ms. Clears 3% at both.
  - **Measured** (card 0, performance contract, ABBA, host-timed prefill medians; 2,205 tails a run, 49 a pass):

    | prompt | off | `norm_tail` freed | vs off |
    |---|---|---|--:|
    | 128 tokens | `1795968457` / `1795969685`: 26.104 / 25.888 | `1795968870` / `1795969278`: 23.987 / 23.960 | **−2.02 ms (−7.8%)** |
    | 256 tokens | `1795970099` / `1795971314`: 43.222 / 43.242 | `1795970506` / `1795970911`: 40.811 / 41.041 | **−2.31 ms (−5.3%)** |

    - 128 tokens falls inside its prediction; 256 falls just under (2.31 against 2.5-4.5 ms).
    - **The tail costs its ops' floors, not its bytes:** 41 us a norm at 128 rows and 47 at 256, for twice the
      rows. So a built form keeps what it removes in ops. The two-op form G2.1 plans (the statistic, then one chain
      op for `DIV` + gamma `MUL`) removes one of the tail's two ops, so about half: ~1.0 ms at 128 tokens (3.9%),
      ~1.2 ms at 256 (2.7%). Borderline at 128, under at 256. One op (W7's `sfpu_rms` port, with the tail inside)
      would keep most of it.
    - The decode step is unchanged in every arm (8.19-8.74 ms): the probe frees only norms of more than one row.
    - **Verdict:** the bound clears 3% at both lengths. Its two-op build is borderline, so it goes to G2.1 behind
      `silu_mul`, with its gain predicted before it is built.
- **Inkling 2 Mini** (`silicon_bench_models::inkling_traced_generation`, new: `step278`'s timing without its
  agreement asserts; `Tt`, BFP4 experts, card 0; 85.2 ms on card 1, 3% = 2.6 ms). Its chains share labels (the
  experts' `softcap(g, 4) sigmoid(g) softcap(u, 25)` and the message gates' `(1 - tanh(zF)) x + tanh(zG) m` both use
  `float_tanh` and `float_mul`), so they are bounded together and by their common op, not one family at a time.
  - Prediction, before the runs: every element-wise label of the chains freed (`float_add, float_sub, float_mul,
    float_tanh, float_neg, float_mul_scalar, float_div_scalar, float_add_scalar, float_sub_scalar, tt_sigmoid`)
    6-12 ms (7-14%), against 12.3 ms of the chains' entries (3.1 + 4.4 + 4.8, inkling-speed.md 4e; the convolutions'
    `cat` and `sum_dim` stay). `float_tanh` alone 1.5-3 ms. Both clear 3%; G2.1's chain fuser would keep about
    half of the first (Inkling's `n - 1` floors).
  - **Measured** (card 0, ABBA, host-timed decode-step medians, 3 x 31 steps a run):

    | arm | runs | step (ms) | vs off |
    |---|---|--:|--:|
    | off | `1795972929` / `1795975365` | 85.429 / 85.335 | |
    | the ten labels freed (34,397 ops a run) | `1795973483` / `1795974948` | 66.561 / 66.519 | **−18.84 ms (−22.1%)** |
    | `float_tanh` freed (4,711) | `1795973920` / `1795974432` | 83.400 / 83.391 | −1.99 ms (−2.3%) |

    - The step with nothing freed is the lane's own 85.2 ms (card 1), here on card 0.
    - **The ten labels miss high** (6-12 ms predicted): the labels reach past the three chains. `float_mul` and
      `float_add` are also the model's other lone element-wise ops (the residual adds, the routing weights'
      scaling, the convolutions' `mul` and `add`). So 18.8 ms bounds Inkling's whole element-wise traffic, not
      the three chains alone: 22% of the step, in line with the 52.2 ms its 3,046 entries under 40 us take.
    - `float_tanh` alone is inside its prediction and under 3%: no op is worth fusing alone.
    - The build is faster in the freed arm (161-162 against 273-285 s), as at the 1.7B's batch 32: a host cost a
      recorded op.
    - **Verdict:** Inkling is G2.1's largest target. A chain fuser over its element-wise ops keeps at most what
      it removes in floors. Its prediction starts from the `n - 1` rule over the chains' measured op counts.
- **Decision:**
  - a family whose free bound is under 3% on every workload gets a failed-approaches row (H10's revisit, per family);
  - one that clears gets a built-gain prediction (a built fusion keeps less than freeing: `TT_ADD_RMS_NORM`), then
    `tile_op::chain` emitted by a burn-fusion DAG fuser (the owner's choice).

### G2.1. Element-wise chains: one SFPU op where it pays, found by a burn-fusion fuser
- **`silu_mul` is not a chain:** `tt_silu_mul` is already one op (`kind_sfpu::SILU_MUL`, reading `gate|up`'s halves in
  place), so a chain fuser has nothing left to fuse in it. Its bound (−4.1% at batch 32, −2.9% on Qwen) is the price of
  the op itself, which only an epilogue on `gate|up` removes: Pass A below, with the products' packer L1
  accumulation (the performance contract) in the way of a `Dst` epilogue. G2.0's "`silu_mul` first" is corrected to:
  the chain fuser first (Inkling's chains, then Qwen's), `silu_mul` with Pass A.
- **Built on burn-fusion, the SFPU only where it pays** (owner, 2026-11-29: "leverage burn's fusers where we can; the
  SFPU fusion instructions only when it makes sense"):
  - Burn's own element-wise fuser (`burn-cubecl-fusion`'s `ElemwiseFuser`) generates CubeCL kernels; its trace
    builder is crate-private and tied to a CubeCL runtime, so it cannot run on `Tt`. What is reused is burn-fusion's
    framework: the stream's block search (a block is the graph-connected ops, reordered past unrelated ones), the
    fusers' scores (the fixed patterns `SILU_MUL`, `MUL_ADD`, `L2_CLIP`, `RMS_NORM` and the sigmoid outscore a
    generic chain where they match, so their native ops keep running), `TensorStatus` for which intermediates stay
    live, and `run_unfused` when a chain is refused at execution.
  - The fuser (`fusion::chain`'s DAG form) proposes a chain only of element-wise ops with an SFPU kind, at least two
    of them, at most three distinct operands, of one shape (or the broadcasts the kernel takes), whose program fits
    `PROGRAM_MAX` at the rows it runs (`row_limited_at`; cut where it would not).
  - At execution it runs as one op only on plain F32 storage in `ElementwiseMode::Sfpu` (where the separate ops are
    SFPU ops on F32: the same instructions, so the same bits); elsewhere the ops run as themselves.
- **The device op:** `tensor::Eltwise` takes a chain, a list of links each a kind and its scalars over `Dst` slots.
  Each link is its kind's own program; links hand over in `Dst` as F32 (the store and load the separate ops' pack and
  unpack of F32 preserve), so the chain is bit for bit the separate ops (ADR 0005). Oracle: the kinds' reference
  models composed. ttsim gate: chains against the separate ops on special values (signed zeros, subnormals, NaN,
  inf), with a negative control (a link's operands swapped, which must disagree).
- **Prediction, before any code** (Inkling 2 Mini decode, `Tt`, card 0, ABBA, 85.3 ms; from profile `1795850562`,
  whose entries already merge each chain's ops behind one barrier, so a chain saves the absorbed ops' control,
  writer and data, not barriers):
  - the experts' activation (`div_scalar tanh mul_scalar sigmoid mul div_scalar tanh mul_scalar`, 48 x 63.7 us:
    kernels 30%, data 36%, control 13%): one op of ~34 us, −1.2 to −1.5 ms;
  - the message gates (6 element-wise ops around two products, 96 entries): two chains of at most three operands
    (`(1 - tanh(zF)) x`, then `tanh(zG) m + that`), −1.0 to −1.7 ms;
  - the convolutions' `add + div_scalar` after `sum_dim` (151 entries) −0.5 to −0.8 ms; the router's
    `sigmoid + add`, `sigmoid + mul` and `mul + mul` pairs (48 each) −0.5 to −0.8 ms;
  - **together −2.5 to −4.5 ms (−3 to −5%)**, against the 18.8 ms the ten labels' free bound allows. Qwen3.5-4B
    −0.3 to −1.0 ms (its DeltaNet chains). The 1.7B unchanged (its only element-wise chains are fixed patterns).
  - **Kill:** Inkling under 2.6 ms (3%) faster, or the 1.7B or Qwen more than 0.5% slower. A kill deletes the fuser
    and the chain op (failed-approaches).
- **Built (2026-11-29, no cards: ttsim and the specification's model):**
  - [x] `tt_kernels::sfpu::chain`: `Chain` (links over at most three operands), interned as kinds from
    `chain::FIRST` that `ops::elems` / `operands` / `code_for` / `row_limited_at` / `accuracy` answer for; the
    program's copies move raw words, results held across links in `Dst` rows 320, 384 and 448 (`chain::HOLDS`);
    `plan` cuts a graph into runs (three operands, a result read outside, `fits`: each role as its slot stores it,
    block repeats within the runner's table, which a first version that counted words alone missed on ttsim:
    the activation's 4,580-word block at five rows).
  - [x] Unit gate (`sfpu::chain::tests`): the activation, the gate's two chains and a shuffled chain against their
    links run one by one, whole tiles and built for 1, 3, 8 and 17 rows, bit for bit over special values; controls:
    a link's operands swapped differs; every linkable kind leaves the hold rows and operand rows alone; malformed
    chains refused. A mutation (the allocator's save skipped) fails it.
  - [x] `burn_tt::fusion::dag::DagFuser` beside the fixed patterns; `TtOptimization::Dag` runs the plan's runs
    through `ops::float::float_eltwise_f32` (plain F32, `ElementwiseMode::Sfpu`, else the block's ops);
    `fused_count("tt_chain")` and `"tt_chain_ops"` (the ops it ran as).
  - [x] ttsim gate `step285_element_wise_chains` (smoke entry): the activation (one op at a decode row, at most two
    at more rows) and the gate (two ops, `tt_mul_add` not taken) bit for bit `TtBackend`'s ops at `[1, 1, 512]`,
    `[1, 5, 37]`, `[1, 70, 96]` over special values; near misses (a lone `tanh` unfused, a broadcast weight, a
    softcap read again) correct; another association differs. A mutation (`mul_scalar`'s scalar negated) fails it.
    Unchanged: `step194`, `step195`, `step196`, `step282`, `step284`; `tt-kernels` 391/391. Burn conformance on
    ttsim, plain and `--fusion`: 3,025 run each, 0 unexpected failures, 0 unexpected passes.
  - [x] Silicon (card 0, 2026-11-29): `step285` 4/4 (`1795988723`), `step282` 2/2, `step278`'s
    `the_model_traced_on_fusion_agrees_with_transformers`, `step12_mnist` 8/8 and `step269`'s 1.7B smoke pass.
    `step278`'s `the_toy_model_traces_on_fusion_as_on_tt_backend` **failed** (`1795988740`): no wrong bits, but a
    panic. The fused generator's chain programs are its own (the plain generator's, beside it, no longer shared
    them), so a capture's programs lay scattered in a unit's cache (4,736-byte largest run, 6,128 bytes asked).
    That refusal is meant to be taken again (`TracedInference::capture_pass_packed`), but the step's in-place cache
    write read the recorded failure first and panicked (`scatter_nd`) before the capture ended. Fixed in this change:
    `server::scatter_rows_into` skips its write once its capture has failed (`Session::capture_failed`; the
    capture is refused at its end anyway), and the retry matches a scattered refusal under a later op's error too
    (`TtError::root`). Rerun on card 0 with the fix: passes (`1795997340`), the capture refused once for
    scattered programs and taken again, no panic.
  - [x] Inkling 2 Mini decode ABBA (card 0, performance contract, BFP4 experts, `inkling_traced_generation`, A =
    `TT_CHAIN_FUSION=0`): A `1795990550` 85.096, B `1795991094` 80.782, B `1795991571` 80.768, A `1795992031`
    85.107 ms. **85.10 → 80.78 ms, −4.33 ms (−5.1%)**, at the top of the prediction (−2.5 to −4.5), past the
    kill line. Tokens the same in all four. At build: 4,279 `tt_chain` ops, which took all 672 `tt_mul_add` and 1,680
    of the 2,352 `tt_sigmoid`. Build 208 s against 276-339 s.
  - [x] Qwen3.5-4B decode ABBA (`qwen35_traced_generation`, 32-token prompt): A `1795994329` 32.995, B `1795994635`
    32.897, B `1795994939` 32.845, A `1795995243` 32.964 ms. 32.98 → 32.87 ms, −0.11 ms (−0.3%), under the
    prediction (−0.3 to −1.0) but not slower; 360 chains. The 1.7B (`traced_generation_stream_ceiling`,
    `TT_GEN_PROMPTS=32`, on `Tt`): A `1795992667` 7.599, B `1795993091` 7.564, B `1795993506` 7.514, A
    `1795993916` 7.551 ms. 7.575 → 7.539 ms, not slower, and the fuser fired nowhere (unchanged, as predicted).
    Lands (≥3% on its target, no default 0.5% slower), once the toy gate passes.
  - [x] Profiled (card 0, 2026-11-30, `step278_inkling::decode_timed_fusion`, `Step(64)`, same tree, chains on
    `1795998239` against `TT_CHAIN_FUSION=0` `1795999107`): a replay on the card **92.71 → 87.76 ms (−4.95)**.
    Per entry: the experts' activation 48 × 64.2 us → one chain op 49 × 23.1 us (−2.0 ms); the message gates
    96 × 54.1 → 96 × 37.2 us (−1.6 ms), with half of each gate still `float_tanh + float_mul` beside one chain;
    the convolutions' entries 8.2 → 7.5 ms (−0.7, their `add + div_scalar` tail a chain); standalone
    `float_mul` 287 → 239 entries (−0.6 ms). **Where G2.0's 18.8 ms bound still lies,** with chains:
    - the short convolutions, `cat + mul + sum_dim + chain`: 152 × 29.3 us = 4.4 ms, 7.5 ms with the groups it shares
      with a routed product or a repack. `cat` and `sum_dim` are not element-wise; this is a convolution op, not a longer chain.
    - element-wise ops the fuser leaves, by entry: lone `float_mul` 2.6 ms (239) plus 0.9 ms as block copies
      (48); `float_mul + float_mul` as two native repacks 0.8 ms; `sigmoid + float_mul` 0.7 ms; `float_add`
      0.9 ms (104); the router's `sum_dim + sigmoid + add` 2.6 ms (kernels 44%); casts 0.5 ms. Not yet
      split by cause: a broadcast operand, a view (the repacks), and lone ops between products would each end
      a chain.
    - the gates' unfused second half: up to ~0.5 ms, cause not yet found (`step285` fuses the same gate in two
      ops on ttsim; in the model the products sit between).

### G2.2. Chains reach the rest: a row sum as a link (the convolutions), broadcasts, a lead
Owner (2026-11-30): "go ahead with 1 and 2", a convolution op and chains that accept broadcast operands.
- **Why the fuser left what it left** (card 0, `1796049848`, `step278`'s toy on `Tt` with a temporary log of each
  block's ops, fusers' closes and optimizations; not committed). In one decode layer pass:
  - **The convolutions** `cat + mul + sum_dim + chain(add, div_scalar)`: `sum_dim` is not element-wise. At a decode row
    the sum is over the window's 4 rows of one tile row (`[1, 4, c]` -> `[1, 1, c]`), the SFPU's in-order column fold
    (`sfpu::reduce::accumulate_in_order`), which is a per-tile program like a link's. So the convolution is a
    chain `mul, sum_rows, add, div_scalar` over `(padded, taps, x)` (Qwen3.5's: `mul, sum_rows, silu`); the `cat`
    stays (its result is also the next state). Not a new conv op: a link kind, so any model's `(a b).sum_dim(-2)`
    over at most 32 rows chains.
  - **The message gates' second half** (`tanh(zG) m + first`): its block starts with the product `zG`.
    burn-fusion's block search hands every fuser the block from its first op, and a block where none is ready
    runs op by op (`Block::optimize`, `NotFound`); the first half was found only because its block began at its
    `tanh`. So the fuser was to take a **lead**: up to three ops that are not element-wise before its first link,
    run as themselves first (as `ChainFuser`'s `lead`). Killed below.
  - **The router's normalisation** (`(picked / (sum + 1e-20)) route_scale`, `[1, k]` by `[1, 1]`) and **the
    attention residuals' softmaxes** (`x - max`, `[.., n]` by `[.., 1]`): a column broadcast and a lead
    (`sum_dim`, `max_dim`). A two-operand chain takes its second operand as a column (`Broadcast::Col`: the
    element-wise kernel's own `broadcast_col0` of `B` before the chain's program, as a separate op does it).
  - **The attention output gate** `o sigmoid(g)`: the fixed `sigmoid` pattern (score 10 an op) outscored the graph
    over `sigmoid` and the product (10 an op removed, minus 5). The graph now scores 10 an op it removes plus 5: it
    still loses a tie (the same ops) and wins where it removes more.
- **Contract:** bit for bit the separate ops (ADR 0005): `sum_rows` is the separate sum's own program, a column's
  broadcast the separate op's, a lead's ops run as themselves.
- **Prediction, before any code** (Inkling 2 Mini decode, `Tt`, card 0, performance contract, BFP4 experts, ABBA
  against `TT_CHAIN_REACH=0`, from 80.78 ms; ~4.5 us an op removed, what G2.1's chains kept a removed op):
  - the convolutions, 192 a step, `mul` and `sum_dim` absorbed: −1.4 to −2.0 ms;
  - the gates' second halves, 96 a step, two ops each: −0.6 to −1.0 ms;
  - the router (48, two ops) and the residual softmaxes (120, one op): −0.6 to −1.0 ms;
  - the attention output gate (48, one op): −0.1 to −0.3 ms;
  - **together −2.7 to −4.3 ms (−3.3 to −5.3%).** Qwen3.5-4B −0.1 to −0.5 ms (its convolutions); the 1.7B
    unchanged.
  - **Kill:** Inkling under 2.4 ms (3%) faster, or the 1.7B or Qwen more than 0.5% slower. A kill deletes the
    `sum_rows` link, the column broadcast and the lead (failed-approaches), keeping G2.1 as it is.
- [x] `tt_kernels::sfpu::chain::SUM_ROWS`, a link of chains alone (scalar: the rows), its program the separate
  sum's (`reduce::accumulate_in_order(true, rows)`); `Chain::reduces` (one sum, its operands before it the
  window's rows, after it one row, no link reading across it); the element-wise op checks the operands' rows
  (`tensor::reduction_rows`) and makes a one-row result (`Pad::Undefined`). A two-operand chain without a sum takes
  `Broadcast::Col` and `Block` (`chain::broadcasts`), not `Row`. Unit gate: the convolution chains (Inkling's and
  Qwen3.5's) against their ops one by one (the product's program, `reduce::reference`, the tail's) at 1, 3, 4, 8,
  17 and 32 rows over special values; a column chain against `SUB` with `Col` then `EXP`. Controls: a window one
  row short differs, a column left unbroadcast differs, the sum is Flex's fold on ordinary values. Mutation (a
  window one row short) fails it and `step285`'s convolution; one row long does not (the extra row is padding).
- [x] The fuser (`burn_tt::fusion::dag`): forms from burn-fusion's relative shapes (id 0 a dimension of 1); a
  `sum_dim` over the second-to-last dimension with every earlier one 1; a column for `ADD`/`SUB`/`MUL`; real shapes
  read at execution, a run that does not hold run as its links' separate ops (a sum as `sum_dim`, a broadcast as
  the backend's op); a column first swaps the chain's operands. Score 10 an op removed plus 5: `up * silu(gate)` is
  now one chain (`step194`'s near miss updated), `silu(gate) * up` still the native `silu_mul`. A chain's slot
  check (`chain::fits_as`) is memoised: unmemoised at each row count and the column form, it stretched
  `step278`'s model gate past its 1,500 s.
- [x] **Killed: the lead** (failed-approaches). Taking a block's first ops it cannot link, the fuser stays open
  past them and changes burn-fusion's search: a block no fuser is ready for runs op by op (`step194`'s `sigmoid`
  ran as seven ops), and a block taken in part has its other ops searched again only as one batch of holes (the
  model's L2 clips ran as nine ops). Inkling with it: 80.76 -> 88.01 ms (`1796056201` / `1796056689`). Deleted;
  the gates' second halves stay as they were (−0.6 to −1.0 ms of the prediction gone).
- [x] **Not built: the router's normalisation.** Its `picked / sum` is `kind_sfpu::DIV`, staged at whole tiles (not
  a link): −0.3 to −0.5 ms of the prediction gone. What was built predicted −2.0 to −2.9 ms.
- [x] `step285` (ttsim): a convolution at `[1, 4, 512]` and `[1, 4, 37]`, Inkling's and Qwen3.5's, the `cat` then
  one op; `exp(x - max)`, one op; a gate's second half after its product (alone), one op; `o sigmoid(g)`, one op; a
  sum over 40 rows and a row broadcast correct as their ops; with `TT_CHAIN_REACH=0` bit for bit, counts not
  asserted. `step194`, `step195`, `step196`, `step282`, `step283`, `step284` pass; `tt-kernels` 397/397, `burn-tt`
  58/58. A bug found by Burn's suite on the way: a transposed view's copy freed before the chain read it (the
  ids taken, the copies dropped); held until the op is queued.
- [x] Burn conformance (ttsim): plain 2,973 passed, 52 expected failures; `--fusion` 2,970 passed, 55 expected
  failures; no unexpected failure or pass.
- [x] Silicon (card 0, the final build): `step285` 7/7 (`1796060838`), `step194` 4/4, `step282` 2/2, `step278`'s
  toy on `Tt` (`1796060853`) and its model on fusion against `transformers` (top-1 92.19%, top-5 99.22%, PCC
  0.99969; 961 s, `1796062181`), `step12_mnist` 8/8, `step269`'s 1.7B smoke, `step263` Qwen3.5 traced 2/2.
- [x] **ABBA** (card 0, performance contract, A = `TT_CHAIN_REACH=0`):
  - Inkling 2 Mini decode (BFP4 experts): A `1796057695` 80.768, B `1796058165` 78.940, B `1796059569` 78.891, A
    `1796060036` 80.811 ms. **80.79 -> 78.92 ms, −1.87 ms (−2.3%)**, tokens the same in all four. Profiled
    (`1796058687`, `Step(64)`, against G2.1's `1795998239`): a replay 87.76 -> 85.53 ms on the card; the
    convolutions' entries 5.59 -> 3.70 ms (`cat` then one chain op, −1.9 ms); the attention residuals' softmaxes
    9.24 -> 8.70 ms (`sub + exp` one op, −0.5 ms); the router unchanged (its `sum_dim` over 2,048 rows runs as
    itself).
  - Qwen3.5-4B decode: A `1796064842` 32.870, B `1796065144` 32.629, B `1796065445` 32.644, A `1796065748` 32.850
    ms. 32.86 -> 32.64 ms, −0.22 ms (−0.7%); 848 chains against 360 (its convolutions, 336 `tt_silu` taken).
  - The 1.7B (`traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32`): A `1796063142` 7.556, B `1796063568` 7.557,
    B `1796063996` 7.559, A `1796064421` 7.558 ms. Unchanged; no graph found.
  - **Under the kill line** (Inkling 2.4 ms, 3%). **The owner landed it anyway** (2026-11-30): bit for bit, no
    default slower, −2.3% on Inkling and −0.7% on Qwen.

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
