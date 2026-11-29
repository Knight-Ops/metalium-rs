# The replay's start (roadmap W9)

**Status:** opened and closed 2026-11-29 (lane `w9-replay-start`). Phase 0 (the meter) kept. **The sync's read is the
win** (MNIST training -13%, 784-128-10 -16%, DP MNIST 2.26 -> 1.74-1.80 ms, the 1.7B batch-1 decode -3.2%; also on `w9-sync-read` `9f816f9` to land
alone). **Phase 2 (the card's go) killed and deleted:** flat on one card, +15% / +26% on the DP pair
([failed-approaches](../learnings/failed-approaches.md), "Firmware"). Phase 1 has no consumer (backlog). Phase 2's
design and as-built notes below are kept as the record of what was tried.

## What a replay's start costs today

`Session::replay(id)` does, for every unit the trace runs on:
1. a check that the unit's mover runs, and that the trace's programs are still in its cache (`restore_programs`
   returns at once when nothing has left the cache since);
2. a **catch-up**: a wait-only `BARRIER` list of its own, enqueued when the unit sat out barriers since its last list
   (`Session::catch_up`). A unit replaying the same trace back to back needs none; a unit that sat out another trace's
   barriers does;
3. the **`CALL`**: one 8-word entry `[CALL, channel, offset, count, generation_base, barrier_base, 0, 0]` written to
   the unit's ring, its queue slot and the queue head (`DataMover::enqueue`). A `CALL` must be a list of its own
   (`run_list_at`), which is why the catch-up is a second enqueue.

Over this host's PCIe every store to the card costs ~210 ns whatever its width (the BAR is effectively uncached,
[ttsim-divergence.md](../learnings/ttsim-divergence.md) row M): an enqueue is three stores (the 32-byte entry, the
slot, the head), a catch-up three more. The data-parallel lane inferred **~1.8 us a unit** from `Mesh::replay`'s issue
time (dp-training `16ecfd1`, `docs/plans/data-parallel-training.md` on that branch, "After the TP list fix"): a traced MNIST step runs on up to
120 units, ~0.22 ms of its 1.29 ms on one card, twice on two cards; the transformer's on ~16, ~0.03 ms. Three stores
are ~0.63 us, so either the stores cost more than the bulk-write measurement says or a third to two thirds of that is
host software. **Phase 0 tells which**; the design below differs by the answer.

## Phase 0: the meter (run 2026-11-29, card 0)

- `HostStage::{Replay, ReplayCheck, ReplayCatchUp, ReplayCall}` (`Session::host_times`): the whole issue, the checks,
  the catch-ups and the start, each with its PCIe writes. Every replay is timed by them, so the profile mode and every
  bench see the split.
- `silicon_probe_trace_replay::replay_start`: a one-`relu` trace on every unit of a session of 1, 16, 64 and every tile
  (`SWEEP_TILES`), a tile a unit; back to back, and right after an unsynced trace on two units (catch-ups); each by the
  card's go and by `CALL`s (`Session::set_replay_go`). With `--feature profile`, each unit's first `CALL` stamp on the
  host's time line: the start's skew on the card.

**Measured** (`1795976190`, `1795976201`; [log](../learnings/performance-log.md#w9-a-replays-start-and-its-sync-metered-2026-11-29-card-0)):
at 1 / 16 / 64 / 120 units the issue is 1.1 / 12.8 / 54.1 / **107.3 us** (0.80-0.90 us a unit), **97% the `CALL`
stores** (3 a unit, ~0.29 us each); the checks 2.5 us at 120 units. **The card starts the units serially as their
stores land**: skew 0 / 20.0 / 88.0 / **180.7 us** (profile build), the last unit at the issue's end. The predicted
1.8 us a unit was half right: the stores are the cost, at 0.9 us. Decision line "build the card's start" (>= 70% and
>= 100 us at 120 units): **cleared.**

### The sync, a second lever (bounded 2026-11-29)

The same runs' sync after the replay: 13.3 / 52.9 / 183.7 / **341.0 us**, **2.8 us a unit**. Not the serial start
(the last unit starts as the issue ends, before the sync begins) nor the end barrier (13.3 us on one unit, the op
included): **the host's completion poll**. A drained queue cost five uncached reads (~0.56 us each): `refresh` read
`QUEUE_ERROR` then `QUEUE_DONE`, and `wait_for` read `TRACE_PROGRESS` and refreshed again before its first test. Built:
`refresh` reads `QUEUE_DONE` first and the error word only while a list is left (a queue counts a list done only once
it succeeded and stops at one that fails, so a drained queue has nothing to report), and `wait_for` returns on its
first refresh. **Predicted:** a read a unit, the sync at 120 units ~341 -> ~80 us. Every sync and every drain on every
workload pays this, eager too; the further step (unit 0 counting the units done, one read a sync) is left until the
read is measured.

### Phase 1 judged: deferred

Catch-ups were 0.3 us at 120 units, but the bench synced between the traces (a sync marks every unit caught up), so it
measured none; the case now runs unsynced. Phase 1 halves only a catching-up unit's stores and leaves the start serial,
so it is not built ahead of Phase 2; the record keeps word 6 for the catch-up target if the corrected case shows the
catch-ups matter.

## Phase 1: one enqueue a unit, the catch-up in the `CALL` (small; deferred)

`CALL` word 6 becomes a catch-up target: when non-zero, B runs a wait-only `BARRIER` for it before the trace's first
chunk (the same code a catch-up list runs). `Session::replay` passes the target instead of enqueueing a catch-up, so a
unit-start is one enqueue in every case. Halves the stores of a replay after other work (alternating traces, a decode
step's several traces, eager ops between replays); nothing back to back.

## Phase 2: the card starts the units (built 2026-11-29; killed and deleted the same day)

**Contract.** A replay costs the host one enqueue on unit 0 and memory writes to pinned host memory, whatever its
units; each unit runs its trace exactly where its queue order puts it, as today, with the same entries, patches and
barriers (bit for bit the same results). A unit that misses its start is reported by the host's sync with the unit
named, never left waiting.

**Mechanism** (B only; NC, the roles and the traces' streams unchanged):
- **A start record a unit**, in a pinned host buffer the session keeps (`START_RECORDS` slots a unit, 64-byte stride):
  `[number, channel, offset, count, generation_base, barrier_base, catch_up, seq]`. `number` is the list number the
  start takes in that unit's queue (the host's `DataMover` reserves it without writing the ring; it holds no ring
  entries), `seq` the session's start sequence (never 0, monotone). The host writes them with plain stores to memory.
- **One `START_GO` list on unit 0's B** (`[START_GO, seq, 0, ...]`): `seq` reaches every other session tile's
  `dm::START_GO`, over the rectangles the barrier release already uses
  (`dm::BARRIER_RECTS`; the release's code: response-marked, path-reserved, acknowledgements counted on NoC #0). No new
  multicast shape: the release's, on silicon since 2026-10-19 with 120 units and ~1,000 releases a step.
- **Each B's queue loop**, between lists: when `START_GO` moved past what it last saw, B reads its next record from host
  memory (`HOST_READ`, 32 bytes, its table's address set when the mover starts) and holds it if `seq` is newer than the
  last it ran and no newer than `START_GO`; it runs the held record when its queue reaches `number` (the catch-up, then
  the `CALL`) and counts it done like a list. A unit not in the trace reads a stale record and drops it.
- **Ordering with direct lists.** A list the host enqueues on a unit after a start (an eager op after a replay) writes
  the start's queue slot as `dm::START_SLOT` with its own, in the same bulk write. B reaching `START_SLOT` waits for the
  record (the go may still be behind unit 0's queue); the wait polls the streams' abort word, as a credit wait does, so
  the host's deadline cancels it. A record whose `number` is not the queue's next is refused (`error::OP`), never run.
- **When the old path stays:** a trace on one unit (5.4 us today), a session without release rectangles
  (`release_rects` past `BARRIER_RECTS_MAX`), no pinned memory: per-unit `CALL`s (with Phase 1's catch-up).

**As built** (differences from the design above):
- **Unit 0 starts by its own `CALL`, queued behind the go:** a record for unit 0 would be a list its own go comes after
  (a deadlock), so the go multicasts to the other units only and unit 0's issue is six stores (go and `CALL`).
- **`QUEUE_DONE` runs ahead of the head the host wrote** by the starts reserved since its last list, so B tests for a
  queued list as a later head (`(head - done) as i32 > 0`), not another one. The first gate run found it: B read a
  stale slot as a list.
- **The go rides the barrier release.** `dm::START_GO` is the word beside `BARRIER_RELEASE`, and a release now
  multicasts 16 bytes (the target and the go) where it multicast 4: `START_GO` writes `seq` beside the release's stage
  and releases the last target again (idempotent). No multicast code of its own, and `release` and `exec` stay
  byte for byte the same size, so the hot path's layout (`sections.x`) does not move (a shared multicast function
  first shrank `exec` by 132 bytes: the C1 layout lesson). A go may ride an earlier release than its own; its records
  are in host memory before the host queues it, so early is harmless. The host zeroes the 16-byte stage when unit 0's
  mover starts.
- **`START_GO` is a list of its own, outside `Entry::decode`** (as `CALL`): anywhere else it is an unknown op; the
  host's check and B's are `dm::start::go_valid`.
- **Word 6 (the catch-up) stays 0:** catch-ups are still lists of their own (Phase 1 deferred).
- **Not in a `fast-reads` image** (B's room: `dm::caps::STARTS` says which images run starts; the host starts by
  `CALL`s otherwise). B's room (`cargo xtask fw-size`): safe 7,880 -> 6,804 bytes, **profile 1,180 -> 140**;
  `encoded-guard` unchanged (6,180). Every function that was in B is the same size; added: `start_step` 568 bytes,
  `start_go_list` 204, `firmware_main` +288. `profile+fast-reads` and `profile+encoded-guard` already overflowed B at
  `main` (204 and 504 bytes) and are unchanged by this.
- **Fallback to `CALL`s:** fewer than two units besides unit 0, no release rectangles, no pinned memory, an image
  without starts, or `TT_REPLAY_GO=0` / `Session::set_replay_go(false)` (the ABBA's other arm; deleted with the loser).

**Costs on the card:** the go is one multicast set after unit 0 reaches the entry; then each unit's 32-byte host read,
in parallel (~1-2 us). With the host ahead of the card (decode), the next trace's units start ~2-4 us after unit 0
finishes the last; today they start at once. B's code grows by the loop's check and the record path: measured against
B's room (`cargo xtask fw-size`) before it lands; the trace's hot loop (`call_chunks`, `run_entries`) is untouched.

**Rejected:** unit 0 pushing each unit's `CALL` into its ring (N NoC writes from one mover, ~0.5 us an entry at NC's
measured entry rate, and the ring's head racing the host's own enqueues); a TLB multicast window from the host (not
modelled on ttsim, harvested tiles inside a rectangle); records the host writes over the BAR (one store a unit: ~3x
fewer stores, not N-fold).

## Predicted gains (the parity workloads)

| Workload (card 0) | Today | Unit-starts a step | Predicted |
|---|---|---|---|
| Traced MNIST training, one card | 1.29 ms/step | up to 120 | start ~-0.1 ms (**-7%**, measured 107 us at 120 units, the card's skew with it) |
| Data-parallel MNIST, two cards | 2.58 ms / 128 images | 2 x 120 | start ~-0.2 ms (**-8%**) |
| Traced transformer training | 3.75 ms/step | ~16 | ~-0.01 ms (-0.3%) |
| SmolLM2-1.7B decode, batch 1 | 7.84 ms/step | the decode trace's units | up to -0.1 ms if the issue is serial with the card (-1.3%), ~0 if the host runs ahead |
| SmolLM2-1.7B decode, batch 32 | 17.2 ms/step | as batch 1 | up to -0.1 ms (-0.6%) |

(Revised 2026-11-29 from the meter: 0.9 us a unit-start, not 1.8.)

The decode rows are only an issue serial with the card; the meter's skew and the 1.7B profile's replay host time say
which.

**With the sync's read** (all workloads, every sync): ~2.2 us a unit a sync; on a traced MNIST step that syncs its 120
units once, ~0.26 ms more (-20%), if the step's sync is one. Both are host time serial with the card on the training
steps; the decode rows gain the sync's share only where a step syncs every unit.

**Kill lines.** Phase 2 is killed (failed-approaches row, code deleted) if the traced MNIST step gains < 3% (< 0.04 ms)
on card 0, or any default (1.7B decode at batch 1 or 32, the transformer step) is slower by > 0.5% in an ABBA.

## Gates

- ttsim, `step283_replay_go` (4 units; in `SMOKE`): replays by the go bit for bit the fresh ops' and the `CALL`s'
  results, the go's issue 6 PCIe writes against 12; queued unsynced: back to back, alternating with a 2-unit trace
  (catch-ups before the starts), and an eager op behind a replay (`START_SLOT`).
- Negative controls on ttsim: a go dropped (`probe_drop_next_go`): the units wait having run and refused nothing, the
  sync (or the op behind) fails on the host's deadline rather than hanging, and the session recovers (ops and a new
  capture's replay bit for bit); a record naming a list already run (`probe_wrong_start_number`): every started unit
  refuses it (`error::OP`, `QUEUE_DONE` unchanged), the sync fails, the session recovers.
- `step172_encoded_reads`, `step173_mover_differential` (a `mover.rs` change); firmware clippy with and without
  `profile`.
- Silicon, card 0: the meter, then `step12_mnist`'s single-card tests, a traced decode gate, the smoke; then the timings
  (MNIST and transformer training benches, the 1.7B decode at batch 1 and 32, ABBA).

## Silicon results and decisions (2026-11-29, card 0; [log](../learnings/performance-log.md#w9-the-cards-go-and-the-syncs-read-on-silicon-2026-11-29-card-0))

- **Correct:** `step283_replay_go`, `step208`, `step39`, `step172`, `step173` (17 of 17), `step12_mnist` single-card
  (7 of 7), `step188` traced against eager, smoke 840 of 841 (`step168 f16_weights` at the default limit, given 240 s).
- **The go:** issue 100.4 -> 10.0 us at 120 units (6 PCIe writes); replay and sync together 222.0 -> 140.4 us. Its
  sync is ~9 us longer than the `CALL`s' because the issue no longer hides the card's run (with `CALL`s the early
  units finish while the host writes the late ones) and the go has its own latency (unit 0's list, the release, each
  unit's read of its record). Unsynced after another trace its catch-ups cost 4 stores a unit against 3 (the
  `START_SLOT` the first list after a start writes): 124.3 against 95.9 us.
- **`bench_training`:** `main` against W9, MNIST 1.31-1.34 -> 1.14-1.15 ms (-13%), 784-128-10 1.11-1.12 -> 0.91-0.96
  (-16%), the transformer flat; the go against `TT_REPLAY_GO=0` in the same build, flat on all three.
- **Decision 1, the sync's read lands alone:** branch `w9-sync-read` (`9f816f9`, from `main` `2051b59`; worktree
  `/mnt/nvme/metalium-rs-w9-sync`), `dm.rs` only, no firmware. Its 0.5% rule on the 1.7B decode, `main` against it,
  is staged below.
- **Decision 2 taken, the go killed** (owner's DP ABBA, cards 0+1, `--ethernet`, `w9-dp-measure` `6c3a58b`): MNIST
  1.74 / 1.80 -> 2.04 / 2.03 ms (+15%, issue 0.265 / 0.240 -> 0.383 / 0.356), the transformer 4.23 / 4.20 -> 5.33 /
  5.33 (+26%, issue 0.076 / 0.072 -> 1.159 / 1.138; the growth not isolated). Its code, knob and gate deleted; B's
  profile room back to 1,180 bytes. The A arm is the sync's read on the pair: DP MNIST 2.26 (`3215cf9`) -> 1.74-1.80.
- **Decision 2 as staged, the go on trial on the DP pair:** below the kill line on one card (MNIST < 3%). Its case is the
  two-card DP step, where each card's issue is serial on the critical path (DP MNIST issue 0.259 of 2.26 ms at
  dp-training `3215cf9`). Branch `w9-dp-measure` (`6c3a58b`, worktree `/mnt/nvme/metalium-rs-w9-dp`) merges
  `62970fd` into `3215cf9` (code merged cleanly; the performance log's conflict kept both sides), for an ABBA of the
  DP step with `TT_REPLAY_GO=0` against the default. Kill if the DP MNIST step gains < 3%: a failed-approaches row,
  and the go's code deleted (it also takes B's profile image from 1,180 to 140 bytes free).
- **Decision 3, Phase 1 bounded: no consumer.** Every burn-tt traced run syncs before writing its inputs and after
  its replay (`burn_tt::server::run_trace`, `run_generic_trace`): MNIST, the transformer, the decode and prefill
  traces all start with every unit caught up, so a catch-up at a replay is 0 there. Only raw `Session` callers that
  replay different traces unsynced pay them (the meter's case). Backlog until a workload does.

## Silicon, staged (not run by this lane)

1. **Done:** the sync's read against `main`, the 0.5% rule on the 1.7B decode at batch 1 (card 0, ABBA, A `main`
   `1795982118` / `1795983278`, B `w9-sync-read` `9f816f9` `1795982513` / `1795982895`): decode step 7.809 / 7.823 ->
   **7.578 / 7.542 ms (-3.2%)**, 32-token prefill 18.236 / 18.222 -> 18.008 / 17.985 ms (-1.3%). Clears the rule and
   gains.
