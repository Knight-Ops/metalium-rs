# Plan: stabilize `main` and cut startup time

**Goal.** Land the ready PR backlog, eliminate the `#266` card-0 NoC #1 hang (unblocking `#268` and Glimmer drafting),
reclaim `profile` firmware headroom (`dm_nc` has **184 B** free), and cut 5-25 minute warm server startups down to
**60 s or less** via verified on-disk trace snapshots.

This covers Phases 0 and 1. It runs **before** [configurable-multi-card.md](configurable-multi-card.md) and
[blackhole-native-ptq.md](blackhole-native-ptq.md), so architectural work lands on a stable two-card baseline with
firmware room to spare.

## Where it stands

### Startup times and firmware headroom

| Workload | Startup now | Breakdown / ceiling |
|---|---|---|
| Qwen4-35B-A3B, two cards, 131,072 positions | 288 s warm, 416 s after a kernel change, 547 s cold | trace build 204 s, load 68 s ([scoreboard](../learnings/performance-scoreboard.md)) |
| Muse Glimmer 1.5, two cards, 262,144 positions | ~25 min | trace captures dominate ([tt-serve](../../crates/tt-serve/README.md)) |
| `safe` firmware (`cargo xtask fw-size`) | `dm_b` 48,260 / 58,368 (10,108 B free), `dm_nc` 19,872 / 24,576 (4,704 B free), `role_t0..t2` ~1,200 B free | healthy |
| `profile` firmware (`cargo xtask fw-size`) | `dm_b` 57,476 / 58,368 (**892 B** free), `dm_nc` 24,392 / 24,576 (**184 B** free), `role_t0..t2` **284-296 B** free | near link overflow |

### Open and draft PR triage

PR `#279` (`serve/status`: `/health` while loading and cached prompt token counts in usage) is **already merged** on
`main`. The remaining queue, ordered by action:

| PR / branch | State | Action | Impact / notes |
|---|---|---|---|
| `#264` `serve/soak` | Open | Merge now | Adds `tt-serve-soak` mixed-traffic soak harness; zero runtime blast radius |
| `#280` `serve/glimmer-calls` | Open | Merge now | Valid/required tool calls and JSON replies for Muse Glimmer (silicon run `1798219439`) |
| `#281` `perf/keep-program-places` | Open | Merge now | Clears only the refusing core on `ProgramsScattered`; Qwen4 128k reloads 10.6 -> 0.28 MB, greedy decode 58.31 -> 48.76 ms (`1798221236`) |
| `#142` `profile/who-reads-whom` | Draft | Rebase and merge | Producer-to-consumer GDDR traffic attribution in `profile` and `cargo xtask plan` |
| `#89`-`#94` | 1 Open, 5 Draft | Batch-rebase and merge | Type-safety cleanups: `VcMode`, `CaptureFailure`, `CatchUp`, `Grown`, `PlainTranspose`, profiler `Mailbox` |
| `#262` `perf/startup-card-threads` | Draft | Silicon-validate, then merge | Per-card server threads in `mesh_pair.rs`; cuts dummy Qwen4 warm trace build 173 s -> 89-104 s |
| `#194` `fix/e1-receiver-hardening` | Draft | Silicon-validate, then merge | Random session starts, strict sequence checks, 10 ms anomaly abort on E1 (+380 B of 61,440 B) |
| `#266` `glimmer/weight-stream` | Draft (on hold) | Root-cause hang, fix, soak, merge | Multicast weight streaming: Glimmer 960-row chunk 497 -> 403 ms (-19%), +0.96 GB GDDR/card |
| `#268` `glimmer/attention-merge` | Draft (on hold) | Merge right after `#266` | Stacked on `#266`: drafted global attention 5.25 -> 1.20 ms (4.4x), +0.86 GB GDDR/card (3.03 GB free at 256k) |
| `glimmer/drafting` (local branch) | Un-PR'd | Keep behind `#266`/`#268` | Assistant-model speculative drafting for Glimmer (3 users at 256k, rounds of 8) |
| `#104` `perrun/chain` | Draft | Park / close | Persistent 8-matmul decode chain experiment (124.9 vs 171.0 us); keep summary in learnings |
| `#67` `nvme-kv-staging` | Open | Defer | Wait for paged KV cache in [serving-and-models.md](serving-and-models.md); host RAM prefix cache covers immediate need |

## Implementation steps

### Step 1: Merge the ready PRs (`#264`, `#280`, `#281`, `#142`, `#89`-`#94`)

1. Merge `#264`, `#280`, and `#281` in order. Note that `#280` shares test code with Qwen4's `silicon_serve` gate;
   re-run `qwen4_serves_on_two_cards` once after merging if anything changed in shared helpers.
2. Rebase `#142` (`profile/who-reads-whom`) onto `main`, confirm `cargo test -p tt-kernels` and unit tests of `xtask`
   pass, and merge.
3. Rebase `#89`-`#94` onto `main` as a single maintenance pass (or merge individually), verifying:
   ```bash
   cargo fmt --all --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   cargo clippy --workspace --all-targets --features tt-tests/silicon -- -D warnings
   ```
   Close `#104` only after confirming its key result (design 2: 124.9 vs 171.0 us; design 1 killed) is recorded in
   [failed-approaches.md](../learnings/failed-approaches.md). Leave `#67` open with a note deferring it until paged KV
   lands.

### Step 2: Silicon-validate and merge `#262` and `#194`

#### `#262` (`perf/startup-card-threads`)
Per-card server threads in [mesh_pair.rs](../../crates/burn-tt/src/mesh_pair.rs) are the direct precursor to the N-card
thread pool in [configurable-multi-card.md](configurable-multi-card.md). It has only run on dummy cards so far.

1. Run the paired-card gates under the full-card lock:
   ```bash
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step296_dp_ethernet
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step398_glimmer::four_sequences
   ```
2. Time one real Qwen4 128k warm `tt-serve` start before and after `#262` (with pinned `TT_BLOCK_CHOICES`). Record the
   before/after startup times in [performance-log.md](../learnings/performance-log.md) and update
   [performance-scoreboard.md](../learnings/performance-scoreboard.md).
3. Merge once all gates and the server start pass with matching logits/tokens.

#### `#194` (`fix/e1-receiver-hardening`)
Hardens `eth_e1` before we add ring forwarding in [configurable-multi-card.md](configurable-multi-card.md).

1. Run the full Ethernet and mesh silicon gates under `/mnt/nvme/tt-lock.sh all`:
   ```bash
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_link_bringup
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_eth_link
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step296_dp_ethernet
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_tp_gather
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_mesh_stream
   cargo xtask silicon --release --device 0 --filter step12_mnist
   ```
2. Run a 3-pair A/B/B/A benchmark of `silicon_bench_mesh_exchange` (`main` vs `#194`) to confirm exchange latency
   stays within noise (<= 0.5% regression on models).
3. Confirm `step402_e1_receiver_hardening` negative controls still pass on `ttsim` after any rebase, then merge.

### Step 3: Root-cause and fix the `#266` multicast hang

**Observed failure.** On 2026-12-25, a Muse Glimmer 1.5 server running `#266` (weight streaming) with `#268` and
drafting hung card 0 after 5.5 minutes of mixed traffic. The 14 stuck cores formed one of `#266`'s multicast rectangles
**without its sender**, and NoC #1 stayed jammed until both cards were reset.

1. **Build a tight reproducer.** Add a stress test to `crates/tt-tests/tests/step445_weight_stream.rs` that replays a
   streamed-weight trace back-to-back interleaved with a non-streamed trace (matching drafting's alternation) on card 0
   with `TT_STALL_DUMP=1`. Goal: reproduce the wedge in seconds instead of 5.5 minutes.
2. **Isolate the three concrete hypotheses in order:**
   - **H1 — Sender-included multicast NIU hazard:** `#266` changed the mover's multicast write record so a rectangle
     may contain its own sender. Check whether NC's NoC #1 completion counter (`TXN` vs `RELEASE_TXN` in
     [mover.rs](../../crates/tt-firmware/src/mover.rs)) or Blackhole loopback acknowledgements miscount or wedge when
     the sender is inside the destination rectangle. Test excluding the sender from the multicast write (copying the
     sender's own slice locally in L1 instead, or splitting the rectangle) against the reproducer.
   - **H2 — Overlapping multicast or credit race:** Verify two consecutive streamed ops, or a streamed op followed by a
     barrier release, cannot issue overlapping multicasts to the same rectangle without draining prior acknowledgements
     ([dataflow-compiler.md](../learnings/dataflow-compiler.md) T7: overlapping multicasts serialize and require one
     sender per rectangle). Inspect `barriers::prune` to confirm pruned barriers still separate senders on the same
     rectangle.
   - **H3 — Program-segment / shared-scratch interaction:** Test the reproducer with `TT_SCRATCH_SHARING=0`, then with
     `TT_MOVER_RESTORE=0`, to rule out a race between streamed weight ops and `ProgramCache::restore_queued` or scratch
     reuse across alternating traces.
3. **Fix, add regression coverage, and soak:**
   - Fix the root cause in [mover.rs](../../crates/tt-firmware/src/mover.rs) and/or the host builder in `tt-kernels`.
   - Keep the silicon stress test (at least 10,000 alternating replays) plus a negative control (misplaced multicast or
     missing drain refused or caught).
   - Run `step445_weight_stream`, `step172_encoded_reads`, `step173_mover_differential`, and
     `step398_glimmer::four_sequences`.
   - Run a **30-minute** `tt-serve-soak` against Muse Glimmer 1.5 with `#266` and `#268` enabled.
   - Merge `#266`, then rebase and merge `#268`. After merging, rebase `glimmer/drafting` onto `main` for Phase 4.

### Step 4: Reclaim `profile` firmware headroom

Files: [mover.rs](../../crates/tt-firmware/src/mover.rs), `crates/tt-isa/src/dm.rs`.

1. Inspect the largest `profile`-only symbols with `cargo xtask fw-size` and `nm`/objdump on the built ELF in
   `crates/tt-firmware/target/riscv32im-unknown-none-elf/release/`.
2. Outline cold `#[cfg(feature = "profile")]` timestamping blocks out of `dm_b::run_record` and `dm_nc`'s hot switch
   into `#[inline(never)]` helpers so duplicated inline stamp sequences compile once.
3. Reclaim mailbox bytes left behind by retired encoded reads (`dm::RESERVED_ENDPOINTS` in `crates/tt-isa/src/dm.rs`),
   verifying `tt_isa::l1::REGIONS` remains ordered and disjoint at compile time.
4. **Verification:**
   - `cargo xtask fw-size` reports **>= 4 KiB** free in `profile dm_b` and **>= 2 KiB** free in `profile dm_nc`.
   - Firmware clippy passes with and without `--features profile`.
   - `cargo test -p tt-tests --test step172_encoded_reads --test step173_mover_differential` passes.
   - A/B/B/A on `safe` firmware confirms <= 0.5% regression on `step12_mnist` or a Qwen4 4-layer bench.

### Step 5: Verified on-disk trace snapshots

New file: `crates/tt-kernels/src/trace_snapshot.rs`. Modified: [trace.rs](../../crates/tt-kernels/src/trace.rs),
`crates/tt-kernels/src/cache.rs`, `crates/burn-tt/src/trace.rs`.

Traces embed absolute GDDR and L1 addresses, so a snapshot is safe **only** when every allocation before capture
matches byte for byte ([traced-execution.md](../guide/traced-execution.md#kept-on-disk)).

1. **Record an allocation digest (`AllocLog`).** In `tt_kernels::tensor::DramAlloc`, append `(channel, offset, bytes,
   kind)` for every live allocation made before trace capture begins (weights, KV caches, state, scratch). Expose
   `Session::alloc_log_digest() -> [u8; 32]` (SHA-256).
2. **Define the snapshot key and layout.** Store under `$TT_CACHE_DIR/snapshots/<key>/`:
   - `key` = SHA-256 of:
     - embedded firmware image hashes (`dm_b`, `dm_nc`, `role_t0..t2`, `eth_e1`),
     - the chip's harvested `tensix_grid` mask,
     - `model_id` and `layout_spec` (from [configurable-multi-card.md](configurable-multi-card.md), defaulting to
       today's topology string),
     - `Numerics`, `Fidelity`, and `TT_BLOCK_CHOICES` digest (plus every knob in `cache.rs` not in `NOT_KNOBS`),
     - `alloc_log_digest`.
   - Payload: `manifest.bin` (trace IDs, deferred-free ranges, L1 arena bounds, program-cache keys/hashes, input/output
     buffer refs, version tag), `streams/*.bin` (per-unit trace pieces), and `programs/*.bin` (program store blobs).
3. **Load path with strict refusal.**
   - Caller loads weights and allocates state/caches identically (once [blackhole-native-ptq.md](blackhole-native-ptq.md)
     adds `.ttq` files, this step drops from 68 s toward a few seconds too).
   - Compute `alloc_log_digest` and check `manifest.bin`. On **any** mismatch (missing file, version mismatch, firmware
     hash, grid mask, knob, or digest), log one line explaining why and fall back cleanly to normal capture. Never fail
     startup because of a stale snapshot.
   - On a match, DMA `streams/*.bin` and `programs/*.bin` straight into GDDR (using the same pinned staging ring as
     `step307_trace_store_dma`), register deferred frees and program holds, and mark the trace ready without running
     the plan pass or capture pass.
4. **Cache eviction.** Add simple age/size pruning to `crates/tt-kernels/src/cache.rs` (e.g. keep snapshots/plans up to
   a configurable byte cap, default 16 GiB, evicting least-recently-used entries) so `$TT_CACHE_DIR` does not grow
   without bound.
5. **Gates and negative controls (`crates/tt-tests/tests/step45x_trace_snapshot.rs`):**
   - **Round-trip correctness:** Capture SmolLM2 (or synthetic decoder) fresh, record `TT_PROBE_TRACE_DIGEST=1` and
     outputs; load from snapshot in a second process and verify bit-identical digests and outputs.
   - **Perturbed placement control:** Allocate one extra dummy tile before calling snapshot load; verify the snapshot
     is refused by name (`alloc_log_digest mismatch`) and never replays stale GDDR addresses.
   - **Invalidation controls:** Flip a knob and fake a firmware hash mismatch; both must refuse cleanly and fall back
     to fresh capture.
   - **Silicon check:** Measure Qwen4 128k warm start before and after snapshots (target: <= 60 s total, or recorded
     floor bound by weight load time if `.ttq` has not landed yet).

## Done when

- [ ] `#264`, `#280`, `#281`, `#142`, `#89`-`#94`, `#262`, and `#194` are merged on `main` (alongside already-merged
  `#279`).
- [ ] The `#266` card-0 NoC #1 hang is root-caused and fixed with a stress gate; `#266` and `#268` are merged after a
  30-minute `tt-serve-soak` pass on Muse Glimmer 1.5.
- [ ] `cargo xtask fw-size` shows >= 4 KiB free in `profile dm_b` and >= 2 KiB free in `profile dm_nc`.
- [ ] Verified on-disk trace snapshots pass perturbed-placement negative controls on `ttsim` and silicon, and cut
  Qwen4 128k warm trace-build time from 204 s to **< 15 s** (whole warm start dominated by weight load until
  [blackhole-native-ptq.md](blackhole-native-ptq.md) lands `.ttq`).
- [ ] [performance-scoreboard.md](../learnings/performance-scoreboard.md) and
  [performance-log.md](../learnings/performance-log.md) record the new startup, `#262`, `#281`, `#266`, and `#268`
  numbers, and completed items leave [roadmap.md](roadmap.md).
