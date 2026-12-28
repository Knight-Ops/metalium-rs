# Plan: workspace-wide Rust code quality remediation

**Goal.** Eliminate concrete soundness and hardware-safety defects, install mechanical lint/CI/ratchet enforcement,
decompose every god file (starting with `session.rs`, `tensor.rs`, `server.rs`, `ops.rs`, `mover.rs`, and the largest
model files), converge duplicated abstractions onto clean traits, replace primitive obsession and scattered `env::var`
switches with typed enums/configs, and consolidate `tt-tests`' 459 standalone integration binaries — executed by parallel
agents with strictly disjoint file ownership.

Standards enforced by every workstream live in
[`.agents/skills/rust-code-quality/SKILL.md`](../../.agents/skills/rust-code-quality/SKILL.md).

## Policy decisions

- **Mechanical enforcement:** Add `[workspace.lints]`, `clippy.toml`, `rustfmt.toml`, CI/`prek.toml` parity, and an
  automated `cargo xtask check-quality` ratchet (`xtask/quality-ratchet.toml`) covering max file LOC,
  `#[allow(clippy::...)]`, non-test `unwrap`, `expect`/`panic!` where outside input is read, raw `env::var`, undocumented `unsafe`, and dep-free
  boundaries.
- **Judgement stays judgement.** The items below name many `too_many_arguments`, caches, panics and `String` errors. Each
  is a place to look, not a count to clear:
  - group arguments that belong together. Most of the functions over Clippy's 7 do repeat the same groups (below, `W1.D`):
    those go into shared types. One whose arguments have nothing in common keeps its `allow`, with the reason;
  - bound a cache only where its keys were seen to grow without end, with a measurement of what eviction costs;
  - remove an `expect` or `panic!` where a request, a file or the hardware can cause it; one that states an invariant stays;
  - a typed error where a caller acts on it, one a subject; text where it is only printed.
- **Full workspace scope:** Cover all runtime/library crates (`tt-isa`, `tt-firmware`, `tt-firmware-images`,
  `tt-device`, `tt-kmd`, `tt-layout`, `tt-kernels`, `burn-tt`, `tt-models`, `tt-serve`, `tt-quant`, `tt-mnist`,
  `tt-dummy`), plus `xtask` and `tt-tests` binary consolidation.
- **Dependency policy:** Keep `tt-isa` and `tt-firmware` strictly dependency-free (`no_std`). Lightweight standard
  helper crates (`thiserror`, `bitflags`) are permitted in host crates where they cleanly eliminate boilerplate. Keep
  shared versions centralized in `[workspace.dependencies]` and preserve `check-no-sim-in-ship` and
  `check-no-flex-in-backend`.
- **Plan integration:** This plan supersedes Step 5 of [serving-and-models.md](serving-and-models.md).

## Where it stands

Baseline measured across **591,276 LOC** (18 workspace crates + excluded `tt-firmware`):

| Category | Current state |
|---|---|
| **God files (`> 2,500` LOC)** | [session.rs](../../crates/tt-kernels/src/session.rs) (22,243; 118 struct fields, 17,095-LOC impl), [tensor.rs](../../crates/tt-kernels/src/tensor.rs) (19,352), [server.rs](../../crates/burn-tt/src/server.rs) (10,903), [ops.rs](../../crates/burn-tt/src/ops.rs) (10,445), [profile_mode.rs](../../crates/tt-kernels/src/profile_mode.rs) (8,919), [sfpu/ops.rs](../../crates/tt-kernels/src/sfpu/ops.rs) (6,763), [residency.rs](../../crates/tt-kernels/src/residency.rs) (6,291), [tp.rs](../../crates/burn-tt/src/tp.rs) (5,998), [matmul.rs](../../crates/tt-kernels/src/matmul.rs) (5,778), [dm/record.rs](../../crates/tt-isa/src/dm/record.rs) (4,878), [barriers.rs](../../crates/tt-kernels/src/barriers.rs) (4,288), [dm.rs](../../crates/tt-isa/src/dm.rs) (4,193), [inkling.rs](../../crates/tt-models/src/inkling.rs) (4,146), [generate.rs](../../crates/tt-models/src/generate.rs) (3,857), [mover.rs](../../crates/tt-firmware/src/mover.rs) (3,809 via `include!`), [qwen35.rs](../../crates/tt-models/src/qwen35.rs) (3,411), [mesh.rs](../../crates/tt-kernels/src/mesh.rs) (3,107), [pipeline.rs](../../crates/tt-models/src/pipeline.rs) (2,950). |
| **Soundness & safety (P0)** | 6 concrete defects (`tt-kmd/src/mapping.rs` unchecked `offset + dst.len()`, `tt-kmd/src/ioctl.rs` align-1 `Vec<u8>` for `u64` ioctl, `tt-kmd/src/host.rs` safe DMA slice borrows, `tt-firmware/src/lib.rs:1147` safe `noc::register() -> &'static mut u32` + 43 `static mut`s, `burn-tt/src/mesh_group.rs:405` safe unbounded `&'b mut` via `mut_from_ref`, `tt-device/src/dram.rs` unfenced `<4`-byte GDDR writes + `trace.rs` missing `% 16` check + `tt-firmware-images/build.rs` missing `ebreak`/`ecall`/`unimp` bans), plus **78 undocumented `unsafe` blocks** (53 of them in `tt-firmware`). |
| **Structural perf debt** | `Session::replay_inner` clones ~120 `Vec`s (~123 heap allocs/replay) to fight borrow-checker conflicts on the 118-field struct; `burn-tt/src/server.rs::submit` allocates 2 `Box<dyn FnOnce>` closures, locks 5–6 global `Mutex`es, and calls `Instant::now()` 3× per op; `tt-device/src/device.rs::plan()` allocates `Vec<Chunk>` on every MMIO read/write (`write32_fenced` pays 3 allocs for 4 bytes). |
| **Trait deficit & duplication** | `tt-kernels` has **2 traits in 157.5k LOC** (`OpPadding`, `Microkernel`); `burn-tt` repeats 6× per-op `Engine` boilerplate and **35× `fn cast` (`Box<dyn Any>`)**; `tt-models` has 4 parallel traced runners (~8.6k LOC) with no shared trait, 6–7× duplicated `Mlp`/`RmsNorm`/`ToF32`/mmap-loader/KV-cache blocks, and two 400+ LOC copies of `ExpertBank`; `tt-serve` has 13+ `enum Model` switch tables. |
| **Lints & CI gaps** | Three lints of `[workspace.lints]` still at `allow`, by sites on the host and in the firmware: `elided_lifetimes_in_paths` (90 and 1), `undocumented_unsafe_blocks` (25 and 51), `unsafe_op_in_unsafe_fn` (24, all in `tt-kmd/src/mapping.rs`, and 39); **330 allowed Clippy lints** (252 `too_many_arguments` up to 18 params, which the ratchet counts by themselves outside tests; 37 `type_complexity`); 245 functions over the 120 lines of `clippy.toml` (`too_many_lines`, off). |
| **Panics, config & globals** | 1,208 non-test `.unwrap()`s, 25 non-test `.expect()`s and 5 `panic!()`s and their kin where outside input is read (`cargo xtask check-quality --list`); **163 non-test `env::var` reads** (67 `tt-kernels`, 36 `burn-tt`, 16 `xtask`, 44 in the other crates that have any); ~240+ non-test statics/thread-locals across `tt-kernels` (~185) and `burn-tt` (~57+); 132 unconditional `pub fn probe_*` hooks in `tt-kernels`. |
| **Tests & tooling drag** | `tt-tests` builds **459 standalone integration test binaries** (208k LOC; 41–107 GB `target/debug`, forcing CI to delete ~20 GB of runner SDKs) with **169 copy-pasted `with_session` helpers**; `xtask` (19.9k LOC) has 8 manual CLI parsers, 3 JSON parsers (one with a UTF-8 slice panic), 27 `Command::new` sites, and missing card lock in `conformance --silicon`. |

## Multi-agent parallel execution protocol

Work runs in **6 Waves** separated by **Wave Barriers**. Every workstream inside a Wave declares **strictly disjoint
Owned Files**, so agents work concurrently in isolated workspaces (`workspace: "share"` or git worktrees) without merge
conflicts.

```mermaid
flowchart TD
    W0["Wave 0 (3 agents): W0.1 Soundness, W0.2 Lints/CI, W0.3 Ratchet"] --> B0{"Barrier 0: fmt, clippy, fw-size, check-quality, sim + card 0"}
    B0 --> W1["Wave 1 (5 agents): W1.A tt-isa, W1.B tt-firmware, W1.C device/kmd/layout, W1.D tt-kernels primitives, W1.E xtask"]
    W1 --> B1{"Barrier 1: wire Shims + gen-isa/cfg + fw-size + card 0"}
    B1 --> W2["Wave 2 (7 agents): W2.A session, W2.B tensor, W2.C sfpu, W2.D matmul/tile_op, W2.E attention/fused, W2.F compiler/cache, W2.G profile/mesh"]
    W2 --> B2{"Barrier 2: tighten tt-kernels lib.rs + trace digest + smoke bench"}
    B2 --> W3["Wave 3 (5 agents): W3.A server, W3.B ops, W3.C tp, W3.D trace/mesh_group, W3.E fusion/tensor/gen_burn"]
    W3 --> B3{"Barrier 3: gen-burn-ops + conformance + smoke"}
    B3 --> W4["Wave 4 (5 agents): W4.A tt-models nn/ExpertBank, W4.B TracedDecoder, W4.C tt-quant, W4.D tt-mnist, W4.E tt-dummy"]
    W4 --> B4{"Barrier 4: workspace clippy + unit tests + check-quality"}
    B4 --> W5["Wave 5 (7 agents): W5.A inkling/llama/gemma4/moss, W5.B qwen35/qwen4, W5.C glimmer, W5.D tt-serve, W5.E1-E3 tt-tests"]
    W5 --> B5{"Final Barrier: full CI + conformance + silicon smoke + ratchet lock"}
```

### Agent rules (apply to every workstream)

1. Load [`.agents/skills/rust-code-quality/SKILL.md`](../../.agents/skills/rust-code-quality/SKILL.md) before editing.
2. Edit **only** your workstream's **Owned Files** (plus lowering your crate's ceiling in `xtask/quality-ratchet.toml`).
   If you need a cross-workstream signature change, add a minimal compatibility shim or defer it to the Wave Barrier —
   never edit a sibling workstream's files.
3. Preserve behavior on structural splits:
   - Byte-identical `TT_PROBE_TRACE_DIGEST=1` on `tt-kernels` and `burn-tt` moves.
   - Non-regression on `cargo xtask fw-size` (default and `--features profile`).
   - `<= 0.5%` regression on release silicon benches.
4. Respect all 9 accepted ADRs ([0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)–[0009](../adr/0009-sparse-attention-gathers-its-chosen-keys.md)) and `AGENTS.md` contracts.
5. **Active-plan coordination:** Land or rebase PRs `#90`–`#94` before launching the workstreams that touch their files, or rebase
   those workstreams immediately after they merge.

---

## Wave 0 — Soundness, workspace lints & mechanical ratchets (3 parallel agents)

### `W0.1` — Soundness & hardware-safety hotfixes
- **Owned files:** `crates/tt-kmd/src/{mapping.rs,ioctl.rs,host.rs}`, `crates/tt-device/src/{dram.rs,trace.rs,ethernet.rs,core_control.rs,device/fence.rs}`, `crates/tt-firmware/src/lib.rs`, `crates/tt-firmware-images/build.rs`, `crates/burn-tt/src/{mesh_group.rs,resident.rs}`.
- **Issues & fixes:**
  - `tt-kmd/src/mapping.rs:60,79,108,142`: replace wrapping `offset + dst.len() <= self.len` with `checked_add`; replace unchecked `offset as libc::off_t` (`L36`) with `try_from`.
  - `tt-kmd/src/ioctl.rs:88–118`: replace align-1 `Vec<u8>` buffer written with `u64` `abi::Mapping` fields with `Vec<u64>` / `#[repr(C, align(8))]`, and replace hardcoded slice offsets `(0,4)`, `(8,8)`, `(16,8)` with `std::mem::offset_of!`.
  - `tt-kmd/src/host.rs:116–136`: mark DMA-pinned `as_slice`/`as_mut_slice` `unsafe` (documenting no concurrent card DMA) and stop silently discarding `ioctl::unpin_pages` errors in `Drop`.
  - `tt-firmware/src/lib.rs:1147,684–690`: introduce zero-cost `LocalCell<T>` (`UnsafeCell` with safe `get`/`set` and an `unsafe` `with`, whose closure must not re-enter the cell), eliminate safe `pub fn noc::register(txn) -> &'static mut u32` aliasing UB, and stop holding `&'static mut Stalls` across `st.clock` in `make_room`.
  - `tt-device/src/dram.rs:76`: fence `<4`-byte GDDR writes (do not skip the multi-port readback fence).
  - `tt-device/src/trace.rs:43,94`: enforce `bytes % ts::EVENT_BYTES == 0` and `buffer + bytes <= L1_SIZE`; add timeout / `tick()` to `wall_clock`.
  - `tt-device/src/ethernet.rs:248`: stop passing TXQ `STATUS` as `panic_code_addr`.
  - `tt-device/src/core_control.rs:206,261` & `device/fence.rs:46`: checked add/sub (guard `len == 0`).
  - `tt-firmware-images/build.rs:446–486`: explicitly forbid `ebreak`, `ecall`, and `unimp` in the build-time instruction gate.
  - `crates/burn-tt/src/mesh_group.rs:405–411`: remove `#[allow(clippy::mut_from_ref)]` and unbounded `&'b mut DramBuffers` return from safe `&self` `Group::buffers`.
  - `crates/burn-tt/src/resident.rs:111`: fix `TtError::OutOfMemory` passing `bytes` into `slots: u64`.
- **Gate:** `cargo test -p tt-kmd -p tt-device -p tt-firmware-images -p burn-tt`, firmware clippy (default + `--features profile`), `cargo xtask fw-size`, `step172_encoded_reads`, `step173_mover_differential`.

### `W0.2` — Workspace lints, `clippy.toml`, `rustfmt.toml`, dependencies & CI/prek parity
- **Owned files:** `Cargo.toml`, `crates/tt-firmware/Cargo.toml`, `crates/*/Cargo.toml`, `clippy.toml` (new), `rustfmt.toml` (new), `rust-toolchain.toml`, `prek.toml`, `.github/workflows/ci.yml`, `xtask/src/ship.rs`.
- **Issues & fixes:**
  - Add `[workspace.lints]` (`unsafe_op_in_unsafe_fn` and `elided_lifetimes_in_paths` at `allow` until their sites are fixed, since CI passes `-D warnings`; `rust_2018_idioms`' other two members that are not on by default at `warn`; `clippy::mut_from_ref = "deny"`, `clippy::large_enum_variant = "warn"`, `clippy::dbg_macro = "deny"`, `clippy::todo = "warn"`, `clippy::unimplemented = "warn"`, `clippy::undocumented_unsafe_blocks` at `allow` until every block is documented) and `[lints] workspace = true` across workspace crates; mirror in `crates/tt-firmware/Cargo.toml` (separate workspace).
  - Add `clippy.toml` (`too-many-arguments-threshold = 7`, `too-many-lines-threshold = 120`, `enum-variant-size-threshold = 200`) and `rustfmt.toml`.
  - Pin `rust-toolchain.toml` to a concrete stable version instead of floating `channel = "stable"`.
  - Centralize `thiserror`, `bitflags`, `burn-autodiff`, `serde_json`, `rayon`, `safetensors`, `memmap2`, and internal crate paths in `[workspace.dependencies]`; remove duplicate `serde_json` in `crates/tt-tests/Cargo.toml:66,84` and raw `libc` in `crates/tt-ttsim/Cargo.toml:13`.
  - Dependency boundaries: `tt-models` depends on `burn-flex` only in its tests and under the feature `oracle` (`glimmer-acceptance`); `check-no-sim-in-ship` refuses `ttinsn-experiment` and `burn-flex` in shipped crates. Open, for the owner: `tt-mnist` is `SHIPPABLE` and uses `burn-flex` outside its tests (`--host`, and the transformer's first weights), so `MAY_USE_FLEX` in `xtask/src/ship.rs` exempts it.
  - Add `tt-firmware --features profile` clippy and `cargo xtask fw-size` to both `.github/workflows/ci.yml` and `prek.toml`; add `check-no-sim-in-ship` and `burn-tt-conformance` clippy to `prek.toml`.
- **Gate:** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo xtask check-no-sim-in-ship`, `cargo xtask check-no-flex-in-backend`.

### `W0.3` — Automated quality ratchet (`cargo xtask check-quality`)
- **Owned files:** `xtask/src/quality/`, `xtask/quality-ratchet.toml`, `xtask/src/main.rs` (wire subcommand only).
- **Issues & fixes:**
  - Implement a fast, pure-Rust ratchet checking per-crate ceilings against `xtask/quality-ratchet.toml`:
    - Hand-written prod `.rs` files over `2,500` LOC, test-only items not counted: each is listed with its ceiling and a reason. From `1,000` LOC a file is noted and never fails.
    - `#[allow(clippy::...)]` count per crate.
    - Non-test `.unwrap()` counts per crate; non-test `.expect()` and `panic!()` in `tt-serve`, `tt-device`, `tt-kmd` and the loaders.
    - Raw `std::env::var` call counts outside designated `config.rs` modules.
    - Undocumented `unsafe` block / `unsafe impl` count.
    - Zero external dependencies in `crates/tt-isa/Cargo.toml` and `crates/tt-firmware/Cargo.toml`.
    - Dead links, anchors and file names in the tracked Markdown (ceiling zero).
  - Print exact offending paths/counts on failure; never silently raise caps.
- **Gate:** `cargo xtask check-quality` passes against the initial recorded baseline.

### Wave 0 Barrier
Merge `W0.1`–`W0.3`, wire `cargo xtask check-quality` into `prek.toml` and `.github/workflows/ci.yml`, and run:
`fmt`, `clippy` (host + silicon + firmware default & `--features profile`), `fw-size`, `check-quality`,
`check-no-sim-in-ship`, `check-no-flex-in-backend`, `cargo test --workspace`, `step172`/`step173`, and
`step12_mnist` on card 0.

---

## Wave 1 — Low-level foundations, `tt-kernels` primitives & `xtask` (5 parallel agents)

### `W1.A` — `tt-isa` typed protocols, enums, `core::error::Error` & module splits
- **Owned files:** `crates/tt-isa/src/**` (excluding generated `isa/generated.rs` and `cfg/generated.rs`; retain additive compatibility aliases for symbols consumed by `tt-firmware` until Barrier 1).
- **Scope:**
  - Implement `core::error::Error` (stable in `no_std` since 1.81; MSRV 1.85) on all 20 error enums; unify duplicate `EncodeError` (`isa`, `sfpu`, `backend`) and `RequestError` (`noc::niu`, `noc::atomic`).
  - Introduce zero-cost `#[repr(u32)] DmError` & `EthMoverError` (eliminating `Result<(), u32>` smuggling like `IS_CALL`), `#[repr(transparent)] L1Addr(u32)` with `From<L1Addr> for u64`, `MoverEntry([u32; 8])`, typed `dm::Op`/`mailbox::Status`/`eth::mover::Event`, and named flag newtypes for `dm/record.rs` (`GATHER`, `READ_RUN`, `WRITE_RUN`, `FILL_PAD` — naming missing bits `0..4`).
  - Wire existing `sfpu::LReg` and mode enums into `sfpu.rs` encoders (`loadi`, `mul`, `mad`, `store`, `load`, `add`, `sub`, `load_f32`).
  - Split `dm.rs` (4,193L) → `dm/{mod,mailbox,op,error,entry,read_plan,loops,telemetry}.rs` (convert 471-LOC `Entry::decode` `if`-chain to `match` and check `w[6] == 0 && w[7] == 0` on `READ | WRITE`).
  - Split `dm/record.rs` (4,878L) → `dm/record/{mod,tensor_ref,gather,scatter,rows,run,pad}.rs` (preserve hot/cold `#[inline]` placement for RV32 `fw-size`).
  - Split `noc.rs` (1,690L) → `noc/{mod,niu,grid}.rs`, `eth.rs` (1,175L) → `eth/{mod,mover}.rs`, and `tile.rs` (1,373L) → `tile/{mod,float}.rs`.
  - Remove 4 `too_many_arguments`, duplicated doc comment at `dm.rs:1666–1669`, and unused empty `profile` feature if dead.
- **Gate:** `cargo test -p tt-isa`, `cargo clippy -p tt-isa --all-targets -- -D warnings`, `cargo xtask gen-isa --check`, `cargo xtask gen-cfg --check`.

### `W1.B` — `tt-firmware` & `tt-firmware-images` modularization, `LocalCell` & `SAFETY:` hygiene
- **Owned files:** `crates/tt-firmware/src/**`, `crates/tt-firmware-images/src/**`, `crates/tt-firmware-images/build.rs`.
- **Scope:**
  - Convert `include!("../mover.rs")` (3,809L) into a proper generic/`const`-generic library module `mover/{mod,prefetch,barrier,exec,loop_op,telemetry,nc}.rs` (new); call `Mover::permits` inside `exec` (removing duplicated 24/5-op `matches!` tables) and unify `run_loop` with `run_entries_based`.
  - Split `bin/eth_e1.rs` (1,884L) → `bin/eth_e1/{main,link,legacy,ring,window}.rs`; unify `txq_*` helpers and duplicate quiesce loops (`L1203`, `L1824`); replace raw `(u8, u8, u32)` with `Endpoint` (removing `type_complexity` allow); eliminate both runtime `unreachable!()` calls (`L84`, `L591`).
  - Split `corpus.rs` (1,313L) → `corpus/{mod,guard,stream}.rs` and extract `lib.rs` inline `tensix`, `cfg`, and `noc` modules into files (unifying 5 NIU request writers and 5 `rd`/`wr` copies).
  - Migrate the remaining 39 `static mut` globals (31 in `mover.rs`, 5 in `lib.rs`, 3 in `corpus.rs`) to `LocalCell<T>` (`lib.rs`), one cell a field where fields are set apart (silicon-operating-notes, "RISCV B's image budget").
  - Add `// SAFETY:` comments to all ~65 undocumented `unsafe` blocks, fix `fused.rs:43` `asm!("nop")` options, and flip `undocumented_unsafe_blocks = "deny"` in firmware.
  - Add `TxnId::from_const<const N: u8>()` to remove all 9 `const` panics; remove stale `too_many_arguments` on `issue_host` (`lib.rs:952`) and the remaining 8.
  - Deduplicate `tt-firmware-images` `BINARIES`/`ENTRIES` lists and gate ~15 dev/probe images behind a feature so shipped builds do not embed them.
- **Gate:** Firmware clippy (default + `--features profile`), `cargo xtask fw-size` (**>= 4 KiB** free `profile dm_b`, **>= 2 KiB** free `profile dm_nc`), `step172_encoded_reads`, `step173_mover_differential`, `step12_mnist`.

### `W1.C` — `tt-device`, `tt-kmd` & `tt-layout` zero-alloc MMIO, error ergonomics & deduplication
- **Owned files:** `crates/tt-device/src/**`, `crates/tt-kmd/src/**`, `crates/tt-layout/src/**`.
- **Scope:**
  - `tt-device`: replace `Device::plan() -> Result<Vec<Chunk>>` with zero-alloc `ChunkIter`; replace `FencedWrite`'s `Vec<(u64, Vec<u8>)>` with stack/slice backing (cutting 3 allocs per `write32_fenced`); unify `read_memory`/`read_unchecked` into `transfer()`; fold `TransportError` into `WaitError::Transport` (eliminating 5 nested `Result<Result<_, _>, _>`); add typed `TransportError` variants replacing `io::Error::other(format!(...))`; adopt typed `TelemetryTag`/`ArcMsg`/`ts::CNTL`; yield in `arc_message` spin loop; split off `device/window.rs` (new); remove stale Phase/date comments.
  - `tt-kmd`: introduce typed enums for `mapping_id`, `lock`, `pin`, `Niu`, and `Ordering`; unify `bar_read`/`bar_write` onto `check_bounds()`; eliminate remaining `.unwrap()` via `chunks_exact`/`first_chunk`; add typed `TransportError` variants; remove 1 `too_many_arguments` and stale Phase 9 comment.
  - `tt-layout`: implement `core::error::Error` for `LayoutError`; factor `to_fp32`/`from_fp32` in `convert.rs` (unifying `host_to_l1`/`l1_to_host`); unify checked strided indexing in `view.rs` (returning `Result` instead of silently dropping OOB writes in `set_element`); unify the two BFP encoders in `bfp.rs` and return `Result<_, LayoutError>` instead of panicking; clean stale Phase comments.
- **Gate:** `cargo test -p tt-device -p tt-kmd -p tt-layout`, clippy clean, zero heap allocs on `read32`/`write32`/`write32_fenced`.

### `W1.D` — `tt-kernels` additive primitives (config, errors, `SfpuOp`, `MemoCache`, `IntervalFreeList`)
- **Owned files:** NEW `crates/tt-kernels/src/{config.rs,memo.rs,free_list.rs,error.rs,parallel.rs,sfpu/op_kind.rs}` plus standalone `crates/tt-kernels/src/{kind.rs,prng.rs,scratch.rs,l1.rs}` (`lib.rs` exports wired at Barrier 1).
- **Scope:**
  - `KernelConfig`: parse and validate all 49 `TT_*` env vars once at startup without panicking (replacing inconsistent `!= "0"` / `== "1"` / panicking parsers).
  - `MemoCache<K, V>`: one type for the 25+ `OnceLock<Mutex<HashMap<K, V>>>` caches, which counts its entries and is unbounded unless given a bound. Log the counts of a long serving run first: only a cache that keeps growing gets one.
  - `IntervalFreeList`: coalescing `BTreeMap<u64, u64>` allocator replacing 3 copies (`tensor.rs`, `program_cache.rs`, `scratch.rs`).
  - Errors: a common `KernelError` only for what several modules return alike. An enum of one subject stays with its module; of the 26+ `Result<_, String>`, type those a caller matches on.
  - `parallel::par_map`: shared scoped thread mapper replacing 4 ad-hoc `thread::scope` helpers.
  - `sfpu/op_kind.rs`: closed `enum SfpuOp` with temporary `TryFrom<u32>` bridge for incremental migration in Wave 2.
  - Shared argument types, used by every workstream that shortens a signature: how a product runs (`route`, `fidelity`,
    `budget` or `units`, `block`), an operand with its transpose flag (`a` with `a_transposed`), and attention's operands
    (`q`, `k`, `v`, `mask`). 34 functions take two or more `bool`s and 40 three or more numbers of one type, which a caller
    can swap unseen: do those first.
  - `prng.rs`: `PrngMode` enum replacing 7 raw `u32` constants.
  - `scratch.rs`: delegate to `IntervalFreeList`.
  - `l1.rs`: document/audit `thread_local!` state, retire or gate unused `Requirements::fuse`, and replace library `panic!` calls (`L411,423,811`) with `Result`.
- **Gate:** Unit tests for `KernelConfig`, `MemoCache` counting and its optional bound, `IntervalFreeList` coalescing, `SfpuOp` round-trip, and `l1`.

### `W1.E` — `xtask` structural refactoring & unified CLI/JSON/subprocess core
- **Owned files:** `xtask/src/**` (excluding `quality/` and `ship.rs`).
- **Scope:**
  - Promote `profile/mod.rs`'s declarative `Command`/`Args` parser to `xtask/src/cli.rs` and migrate all 8 manual CLI parsers (making `--help` exit `0` consistently).
  - Add `cmd.rs` (new) unifying all 27 `Command::new` sites onto `env!("CARGO")`.
  - Consolidate 3 JSON parsers (fixing the UTF-8 slice panic at `json.rs:195`) onto `serde_json`.
  - Split `silicon.rs` (1,955L) → `silicon/{mod,tables,lock,bench,reset,runner}.rs` and `plan.rs` (1,869L) → `plan/{mod,budget,nnls,align,report}.rs`.
  - Add card lock guard to `conformance --silicon` (`roadmap.md` item).
  - Deduplicate `PEAK_GBPS = 512.0` (3 copies); replace `Results`/`OpKey`/`Cell` raw tuples with named structs.
  - In `gen_isa/render.rs`, emit `pub const` instead of `pub static` for `InstructionDef` where compatible with `ALL` (avoids RV32 L1 static bloat).
- **Gate:** `cargo test -p xtask`, `cargo xtask gen-isa --check`, `cargo xtask gen-cfg --check`, `cargo xtask gen-burn-ops --check`, `cargo xtask burn-coverage --check`.

### Wave 1 Barrier
Merge `W1.A`–`W1.E`, wire `W1.D` module declarations in `tt-kernels/src/lib.rs`, remove `W1.A` compatibility shims
once `tt-firmware` adopts `DmError`/`L1Addr`, update `xtask/quality-ratchet.toml`, and run `fmt`, `clippy`
(host + silicon + firmware default & `--features profile`), `fw-size`, `gen-* --check`, `check-quality`,
`cargo test --workspace`, `step172`/`step173`, and `step12_mnist` on card 0.

---

## Wave 2 — `tt-kernels` god-file decomposition, borrow splitting & trait convergence (7 parallel agents)

### `W2.A` — `session.rs` (22.2k LOC) split + `replay_inner` borrow-split alloc fix
- **Owned files:** `crates/tt-kernels/src/session.rs` → `crates/tt-kernels/src/session/{mod,config,probes,bringup,packetize,host_io,scheduler,trace,residency_plan,twins,autotune,profile,ops/{mod,eltwise,movement,reduce,matmul,attention,moe_hyper}}.rs`.
- **Scope:**
  - Split 118-field `Session<T>` into owned sub-structs: `SessionConfig`, `TraceStore`, `HostIo`, `ResidencyState`, `TwinCache`, `AutotuneState`, `ProfileState`, `Units`.
  - **Perf fix:** refactor `replay_inner` (`L10690–10700`) to borrow `&self.traces` disjointly from `&mut self.units`/`&mut self.dev`, eliminating **~123 heap allocations per token replay** (`ut.calls.clone()` loop); direct-index `HostTimes::add` by `stage as usize`.
  - Introduce active-unit typestate replacing ~100+ `resident`/`mover`/`capture`/`staging` `.unwrap()`/`.expect()` calls; replace nested `Result<Result<f64, String>, TensorError>` with `MeasurementOutcome`; fix poison-panicking `PROGRAM_METER`/`OP_PROGRAMS` locks.
  - Move stranded `PowExponent<'a>` (`L22172`) out of `mod tests`.
  - Migrate 24 `env::var` reads to `KernelConfig`; gate 52 `probe_*` fault injectors behind `#[cfg(any(test, feature = "test-probes"))]`.
  - Replace 43 `too_many_arguments` with `*Params` structs; break up `matmul_dram_holding` (548L), `store_trace` (358L), `end_trace_inner` (354L), `enqueue_work_inner` (335L), and `Session::open` (314L).
- **Gate:** Byte-identical `TT_PROBE_TRACE_DIGEST=1`, `cargo test -p tt-kernels`, silicon decode bench confirming reduced replay host time.

### `W2.B` — `tensor.rs` (19.3k LOC) split, `DramTensor` encapsulation & cache cleanup
- **Owned files:** `crates/tt-kernels/src/tensor.rs` → `crates/tt-kernels/src/tensor/{mod,error,layout,alloc,padding,dma,matmul_work,block_cache,eltwise_work,reduce_work,movement_work,tests}.rs`.
- **Scope:**
  - Encapsulate `DramTensor` fields (`rows`, `cols`, `elem`, `placement`) behind accessors + validated constructors and add RAII `ScopedDramTensor` guard.
  - Adopt `free_list::IntervalFreeList`, `memo::MemoCache` (replacing 5 unbounded caches), and `KernelConfig` (removing panics on `TT_OPERAND_REUSE`/`TT_MATMUL_BLOCK`).
  - Introduce `MatmulPrefetchSpec`/`RowStatSpec` removing 22 `too_many_arguments` (including 18-param `matmul_dram_prefetching_into` and its 4-`bool` soup).
  - Split `softmax_short_rows` (376L), `row_statistic_apply_from` (374L), and `gather_rows` (338L).
  - Gate 18 `PROBE_*` statics behind `test-probes`; wrap global `MEASURED`/`DISK` condvar state in `BlockChoiceStore`.
- **Gate:** `cargo test -p tt-kernels` + byte-identical `TT_PROBE_TRACE_DIGEST=1`.

### `W2.C` — `sfpu/` (`sfpu/ops.rs` 6.8k LOC + `SfpuOp` exhaustiveness)
- **Owned files:** `crates/tt-kernels/src/sfpu/**` (consuming `sfpu/op_kind.rs` from `W1.D`).
- **Scope:**
  - Replace ~110 raw `u32` `kind_sfpu` constants and 16+ wildcard `match kind` blocks with exhaustive `SfpuOp`.
  - Split `sfpu/ops.rs` (6,763L) → `sfpu/ops/{mod,unary_math,transcendental,dispatch,reference,tests}.rs`, breaking up 506-LOC `code2`.
  - Replace boolean pair flags (`inverse`, `cosh`, `acosh`, `cos`, `acos`) with 2-variant enums.
  - Adopt `MemoCache` in `chain.rs` and `sort.rs`; remove `#[allow(unused_mut)]`.
  - Replace `thread_local!` builder state in `sfpu/{mod,ops,reduce,solve}.rs` with explicit builder context; replace library `panic!` in `sfpu/{softmax,kernel,reduce}.rs` with `KernelError`.
- **Gate:** `cargo test -p tt-kernels` + SFPU simulator gates.

### `W2.D` — `matmul.rs` (5.8k LOC) + `tile_op/` convergence + encoder hygiene
- **Owned files:** `crates/tt-kernels/src/{matmul.rs,matmul/**,tile_op/**,datapath.rs,fpu.rs,source_banks.rs}`.
- **Scope:**
  - Split `matmul.rs` (5,778L) → `matmul/{mod,prelude,kernels,block_stream,pair_order,host_tilize,cache,tests}.rs`, breaking up `block_stream_kernel_subblocked` (469L) and `whole_pair_code` (283L); deduplicate host tilize/detilize onto `tt-layout`.
  - Adopt `MemoCache` (5 caches) and `KernelConfig` (removing `TT_PAIR_ORDER` panic and raw `u8` `PairOrder`/`DstMutation`/`DST_SUBBLOCKS`).
  - Remove 13 `too_many_arguments` + `type_complexity` allows; replace `tile_op/reuse.rs` raw `u32` credit indices with `CreditSlot` enum.
  - Replace ~330 repetitive encoder `.unwrap()` chains in `datapath.rs`/`fpu.rs`/`source_banks.rs` with a single infallible internal emit helper.
  - Converge matmul entry onto `TileOp`/`Microkernel` (retiring `matmul_on`'s host-staged path per `roadmap.md`).
- **Gate:** `cargo test -p tt-kernels` + matmul simulator/silicon gates.

### `W2.E` — Attention & fused-op family
- **Owned files:** `crates/tt-kernels/src/{attention.rs,attention_bounded.rs,chosen_attention.rs,moe_fused.rs,hyper_fused.rs,delta_rule.rs,delta_blocks.rs,causal_conv.rs,softmax.rs,index.rs,sandwich.rs,block_cache.rs,matrix_eltwise.rs}`.
- **Scope:**
  - Extract `attention/common.rs` unifying duplicated `Slots`/`plan_slots`/`fits`/`deal`/`kv_route`/6× `shape_error` across the 3 attention modules.
  - Split `attention.rs` (2,923L) → `attention/{mod,common,rows,partials,online}.rs`.
  - Decompose `moe_grouped_fused` (704L, 18 params), `build_kernels` (613L), `block_roles` (461L), `attention_rows_into` (456L, 16 params), `attention_partials` (393L, 14 params), `stream_norm` (334L), `hyper_read_mix` (328L), `attention_bounded` (286L, 14 params), `attention_online` (284L), and `delta_blocks_split` (261L).
  - Replace all `too_many_arguments`/`type_complexity` allows and 3-`bool` `mix_accum_roles` with typed `*Spec` structs; replace raw `u8`/`u32` probe bitmasks and 6 global caches with typed probes and `MemoCache`.
- **Gate:** `cargo test -p tt-kernels` + attention/MoE/delta simulator gates.

### `W2.F` — Compiler, graph, residency, barriers & program cache
- **Owned files:** `crates/tt-kernels/src/{residency.rs,barriers.rs,program_cache.rs,graph.rs,plan_store.rs,trace.rs,trace_snapshot.rs,startup.rs}`.
- **Scope:**
  - Split `residency.rs` (6,291L) → `residency/{mod,graph,period,index,plan,verify,reference_tests}.rs`; replace `mod access` raw `u16` + `NAMES` with `bitflags!`.
  - Split `barriers.rs` (4,288L) → `barriers/{mod,access,analysis,prune,reference_tests}.rs`; replace `NONE = u32::MAX` sentinel, 6 `BTreeMap::get_mut().unwrap()`, thread `join().expect()`, and `Box::leak` interner (also in `plan_store.rs`).
  - Split `program_cache.rs` (2,888L) → `program_cache/{mod,allocator,transitions,log}.rs`, adopting `IntervalFreeList`.
  - Unify parallel mappers onto `parallel::par_map`; migrate 20 `env::var` reads to `KernelConfig`; replace `Result<_, String>` with `KernelError`.
- **Gate:** `cargo test -p tt-kernels` + residency/barrier/trace-snapshot simulator gates.

### `W2.G` — `profile_mode.rs` (8.9k LOC), `mesh.rs` (3.1k LOC) & `dm`/`link`/`shard`/`runtime`
- **Owned files:** `crates/tt-kernels/src/{profile_mode.rs,profile_mode/**,mesh.rs,mesh/**,mesh_trace.rs,dm.rs,link.rs,shard.rs,channel.rs,runtime.rs}`.
- **Scope:**
  - Move `CounterTable`, `OpBytes`/`Touched`, stamp attribution, NC/pipe splicing (`unit_pipes` 298L), `Profiler`, and 2,374-LOC `impl ProfileReport` into `profile_mode/` submodules; encapsulate ~90 raw `pub` fields on `ProfileReport`/`TraceSamples`/`OpInfo`; replace stringly `CounterTable::named(&str)` with an enum.
  - Split `mesh.rs` (3,107L) → `mesh/{mod,card,links,workers,collectives,trace,ranges}.rs`; fix `len_without_is_empty` and `mesh/meter.rs` `#![allow(clippy::needless_range_loop)]`.
  - Box `Session<T>` inside `shard::Owner<T>` to eliminate `#[allow(clippy::large_enum_variant)]`.
  - Remove 14 `too_many_arguments` (`link.rs` 11, `shard.rs` 3); migrate `dm.rs`/`mesh.rs` `env::var` reads to `KernelConfig`; replace `channel.rs`/`shard.rs` library `panic!` with `KernelError`.
- **Gate:** `cargo test -p tt-kernels`, `cargo xtask profile` smoke test on existing profile capture.

### Wave 2 Barrier
Merge `W2.A`–`W2.G`; tighten `crates/tt-kernels/src/lib.rs` (cut 55/57 `pub mod` down to minimal public surface +
`pub(crate)`); update `xtask/quality-ratchet.toml`; verify byte-identical `TT_PROBE_TRACE_DIGEST=1`, `clippy`
(host + silicon), `check-quality`, `cargo test --workspace`, `cargo xtask silicon --smoke --release --device 0`, and
release silicon bench non-regression.

---

## Wave 3 — `burn-tt` architecture, dispatch perf & trait consolidation (5 parallel agents)

### `W3.A` — `server.rs` (10.9k LOC) split, `SessionBacked` trait, fast-path dispatch & `BurnTtConfig`
- **Owned files:** `crates/burn-tt/src/{config.rs (new),error.rs,numerics.rs,matmul_mode.rs,registry.rs,topology.rs,report.rs,traffic.rs,profile.rs,probe.rs}` and `crates/burn-tt/src/server.rs` → `server/{mod,engine,session_engine,buffers,runtime,client,card,mesh,donation}.rs`.
- **Scope:**
  - Introduce newtypes `BufferId(u64)`, `TraceId(u64)`, `AttachSerial(u64)`, `WriteGen(u64)`.
  - Create `BurnTtConfig` consolidating all 31 `env::var` reads (and unifying `TT_PROFILE` directory naming across `server`, `tp`, and `mesh_group`).
  - Fix `with_numerics` and `with_matmul_mode` so settings propagate across `Fusion<TtBackend>`'s worker thread (closes `roadmap.md` item).
  - Split ~160-method `Engine` into focused sub-traits + `trait SessionBacked` collapsing `CardEngine` (1,330L) and `MeshEngine` (1,018L, differing on only ~5 ops) forwarding boilerplate.
  - **Perf fix:** collapse double-boxed `Box<dyn FnOnce>` in `server::submit` to a single allocation / compact `Command` enum and guard `report`/`traffic` global `Mutex` locks + 3× `Instant::now()` behind a relaxed `AtomicBool` fast path.
  - Replace 31 `too_many_arguments` and `bf16`/`store`/`mean` `bool` soup with `*Params`/enums; encapsulate `CardEngine`/`MeshEngine` fields; remove `Box::leak` interner in `profile.rs`, `u64::MAX` sentinel in `HOST_INPUTS_NS`, and `DramBuffers::matrix_eltwise` unwraps.
- **Gate:** `cargo test -p burn-tt` + `cargo xtask conformance --release` + host dispatch overhead micro-check.

### `W3.B` — `ops.rs` (10.4k LOC) split, `TtBackendExt` (killing 35× `Box<dyn Any>` `cast`) & `ops/*` cleanup
- **Owned files:** `crates/burn-tt/src/ops.rs` → `ops/{mod,storage_cast,eltwise,views,matmul,reduce,attention,moe,float,int,bool,activation,module}.rs` and `crates/burn-tt/src/ops/{norm,index,conv,pool,block_cache,delta_rule,rope,short_conv,chosen,sigmoid,rounded,nhwc,sandwich,accurate_matmul,exact_matmul}.rs`.
- **Scope:**
  - Introduce internal `trait TtBackendExt` (implemented for `TtBackend` & `Fusion<TtBackend>`) deleting all **35 copy-pasted `fn cast<F, T>` (`Box<dyn Any>`)** helpers (~1,000 LOC removed, zero heap allocs).
  - Split `ops.rs` into 12 cohesive submodules; deduplicate `float`/`int`/`bool` view/slice/swap/reshape/cat/index and `int_*` ops via generics/macros.
  - Unify `ops/norm.rs` onto `fusion/custom.rs::register`; split `float_cross` and `int_matmul` out of `ops/index.rs`.
  - Replace 14 bare `.unwrap()` in `ops/conv.rs` and `ops.rs:940` with `unsupported::fail`/`Result`; adopt `SfpuOp` instead of `kind: u32`; remove 3× `.shape().to_vec()` allocs in `matrix_float_op`.
  - Clear `ops/nhwc.rs::GEOMETRY` on `detach()`; remove `#![allow(clippy::manual_async_fn)]` and all `too_many_arguments`/`type_complexity` allows.
- **Gate:** `cargo test -p burn-tt` + `cargo xtask conformance --release`.

### `W3.C` — `tp.rs` (6.0k LOC) split, compact `Placed` enum & feature-gated probes
- **Owned files:** `crates/burn-tt/src/tp.rs` → `tp/{mod,probes,layout,reserve,engine,engine_impl,placement}.rs`.
- **Scope:**
  - Split `tp.rs` into 6 submodules (breaking up 184-LOC `row_product`).
  - Leverage `W3.A` `Engine` sub-traits/delegation to shrink 2,210-LOC `impl Engine for TpEngine<T>`.
  - Box cold variants of `tp::Placed` (shrinking 95%-case `Rep` from ~80B to 24B).
  - Gate 15+ fault-injection `probe_*` hooks/statics behind `#[cfg(any(test, feature = "test-probes"))]`.
  - Replace `ROW_PARALLEL: AtomicU8`, `dim: usize`, `PartDims` tuple, 4× `try_into().map_err(|_| unreachable!()).unwrap()`, `Box::leak` interner, `#![allow(clippy::needless_range_loop)]`, and 5 `too_many_arguments`.
- **Gate:** `cargo test -p burn-tt` + `step292_tp_engine` (sim).

### `W3.D` — `trace.rs` (1.8k LOC) + `mesh_group.rs` (1.9k LOC) unified trace orchestration
- **Owned files:** `crates/burn-tt/src/trace.rs` → `trace/{mod,capture,inference,shared_state,training,probes}.rs`, `crates/burn-tt/src/mesh_group.rs` → `mesh_group/{mod,ops,runtime,collectives,trace}.rs`, `crates/burn-tt/src/snapshot.rs`.
- **Scope:**
  - Split both files; extract a shared capture/retry orchestrator unifying `TracedInference`/`SharedStateTraces` with `GroupTrace`/`GroupStateTraces`.
  - Replace raw `EngineSend` tuple, `out: bool`/`write: bool`, and 5 `type_complexity` allows; move `TT_SCRATCH_SHARING` to `BurnTtConfig`.
- **Gate:** `cargo test -p burn-tt` + trace/mesh-group sim tests.

### `W3.E` — `fusion/`, `tensor.rs`, `views.rs`, `storage.rs` & `generated/ops.rs` cleanup
- **Owned files:** `crates/burn-tt/src/{fusion/**,tensor.rs,views.rs,storage.rs,random.rs,unsupported.rs,lib.rs}`, `xtask/src/gen_burn.rs`, `crates/burn-tt/src/generated/ops.rs` (regenerated via `cargo xtask gen-burn-ops`).
- **Scope:**
  - Box `Dag(Box<DagMatch>)` and `Chain(Box<ChainMatch>)` in `TtOptimization`/`TtOptimizationState`; break up `execute_dag` (206L), `execute_chain` (171L), and `ChainFuser::step` (201L); adopt `SfpuOp` in `DagLink`.
  - Deduplicate 2× `fn transposed<T>` in `tensor.rs`; replace stringly `Cell::derived` `String` keys with `enum DerivedKey`; remove unused `_v` param and `#[allow(dead_code)]` on `Buffer::_parent`; move `TT_TRACE_FALLBACK` to `BurnTtConfig`.
  - Replace `storage.rs` bare `assert!` with `unsupported::fail`.
  - Update `xtask/src/gen_burn.rs` to eliminate all 30 `#[allow(unused_imports)]` in `generated/ops.rs`.
- **Gate:** `cargo xtask gen-burn-ops --check`, `cargo xtask burn-coverage --check`, `cargo test -p burn-tt`.

### Wave 3 Barrier
Merge `W3.A`–`W3.E`; update `xtask/quality-ratchet.toml`; run `gen-burn-ops --check`, `burn-coverage --check`,
`check-no-flex-in-backend`, `cargo xtask conformance --release`, `check-quality`, and
`cargo xtask silicon --smoke --release --device 0`.

---

## Wave 4 — `tt-models` shared abstractions & independent upper crates (5 parallel agents)

### `W4.A` — `tt-models` shared `nn/` primitives, generic `ExpertBank<F>` & unified loader
- **Owned files:** NEW `crates/tt-models/src/{nn/{mod,mlp,norm,mapper,kv}.rs,expert_bank.rs,config.rs}` and `crates/tt-models/src/{load.rs,moe.rs,kv_cache.rs,attention_sinks.rs,delta_bound.rs,fp8.rs,parallel.rs}`.
- **Scope:**
  - Extract shared `ToF32` (replacing 7 copies), gated `Mlp<B>` + projection `fuse`/`split` (replacing 6 copies), `RmsNorm` variants (`Plain`/`Centered`/`Scaled`, replacing 6+ copies), `EagerKvCache<B>` (replacing 6 copies), and `copied_to`/`section`.
  - Extract generic `ExpertBank<F>` + `Projection<B>` with `enum ExpertProj { Gate, Up, Down }` (replacing two 400+ LOC copies and `which: 0|1|2`).
  - Extend `load.rs::load_mapped_shards` with cooperative cancellation (`burn_tt::may_build()`).
  - Fix 2 misattached doc comments in `moe.rs` (`L652–670`, `L830–835`); replace 5 global atomics in `moe.rs` with `MoeConfig`; eliminate 10 `too_many_arguments` (`attention_sinks.rs` 5, `delta_bound.rs` 4, `fp8.rs` 1) and `parallel.rs` `single_range_in_vec_init`.
- **Gate:** `cargo test -p tt-models --lib`.

### `W4.B` — `tt-models` unified `TracedDecoder` trait + `generate/` & `pipeline/` split
- **Owned files:** `crates/tt-models/src/generate.rs` → `generate/{mod,sampler,traits,shapes,cache,runner,tests}.rs`, `crates/tt-models/src/pipeline.rs` → `pipeline/{mod,schedule,traits,stage,runner,tests}.rs`, `crates/tt-models/src/batched.rs`.
- **Scope:**
  - Define `pub trait TracedDecoder` + shared snapshot `Point`/`SampledChoices`/`Shapes`/prefix-recall helpers unifying `TracedGenerator`, `TracedPipeline`, and (in `W5.C`) `glimmer::traced::Traced`.
  - Split `generate.rs` (3,857L) and `pipeline.rs` (2,950L), breaking up `Stage::build` (276L) and `TracedGenerator::build_under` (220L).
  - Replace `SamplerTraces` `(usize, bool, bool)` tuple key with `SamplerKey` struct; replace 56 prod `unwrap`/`expect`/`unreachable` with `GenerateError`; fix misattached doc comment at `generate.rs:3356–3361`; centralize `TT_MODELS_TRACE`/`TT_CHUNK_REUSE` in `ModelsConfig`.
- **Gate:** `cargo test -p tt-models --lib`.

### `W4.C` — `tt-quant` typed errors & generic model CLI
- **Owned files:** `crates/tt-quant/src/**`.
- **Scope:** Replace all 33 `Result<_, String>` functions with `QuantError` (`thiserror`); eliminate 22 prod `unwrap`/`expect`/`panic!`; replace hardcoded SmolLM2-1.7B constants in `main.rs` with model-spec selection; reuse shared mmap safetensors helpers from `tt-models::load`.
- **Gate:** `cargo test -p tt-quant` + `cargo clippy -p tt-quant --all-targets -- -D warnings`.

### `W4.D` — `tt-mnist` decomposition, typed CLI & doc fixes
- **Owned files:** `crates/tt-mnist/src/**`.
- **Scope:** Split `main.rs` (1,899L) → `{main,cli,dataset,model,train_eager,train_traced,train_dp}.rs` (breaking up `main` 240L, `train_dp_traced` 194L, `train_traced` 168L, `args` 155L); replace `Args`'s 10 booleans and `usize::MAX` sentinel with typed enums + `Option<usize>`; eliminate 4 `too_many_arguments` and prod panics; fix 2 misattached doc comments (`main.rs:743–747`, `transformer.rs:98–101`).
- **Gate:** `cargo test -p tt-mnist` + `cargo clippy -p tt-mnist --all-targets -- -D warnings`.

### `W4.E` — `tt-dummy` typed errors & config hygiene
- **Owned files:** `crates/tt-dummy/src/**`.
- **Scope:** Replace 8 `Result<_, String>` with `DummyError` (`thiserror`), eliminate 4 prod `.unwrap()`, centralize `DUMMY_ENV`/`FIXTURE_ENV`.
- **Gate:** `cargo test -p tt-dummy` + `cargo clippy -p tt-dummy --all-targets -- -D warnings`.

### Wave 4 Barrier
Merge `W4.A`–`W4.E`; update `xtask/quality-ratchet.toml`; verify workspace build, clippy, `check-quality`, and
`cargo test -p tt-models -p tt-quant -p tt-mnist -p tt-dummy`.

---

## Wave 5 — Model implementations, `tt-serve` & `tt-tests` consolidation (7 parallel agents)

> **Prep commit before `W5.E1`–`W5.E3`:** Generalize `crates/tt-tests/src/backend.rs::with_session` (covering all 99
> duplicating files) and move shared `*_support` helpers cleanly so the three test-domain shards edit strictly disjoint
> files.

### `W5.A` — `tt-models` (`inkling`, `llama`, `gemma4`, `moss_image`, `vit`)
- **Owned files:** `crates/tt-models/src/inkling.rs` → `inkling/{mod,config,layers,attention,moe,loader,cache,tests}.rs`, `inkling_dspark.rs`, `llama.rs` → `llama/{mod,config,layers,cache}.rs`, `gemma4.rs`, `moss_image/**`, `vit.rs`.
- **Scope:** Split `inkling.rs` (4,146L) and `llama.rs` (1,505L); adopt `nn::{Mlp, RmsNorm, ToF32, EagerKvCache}`, `ExpertBank`, and `load.rs`; replace `File::open().expect()`/`Mmap::map().expect()`/`Mutex::lock().unwrap()`/`Option`-field `.expect()` with `LoadError`/`GenerateError`; fix 3 misattached doc comments in `inkling.rs` (`L1301–1310`, `L2460–2468`, `L3965–3977`); remove `static ROUTED` global and 6 `too_many_arguments`/`type_complexity`.
- **Gate:** `cargo test -p tt-models --lib` + model unit checks.

### `W5.B` — `tt-models` (`qwen35`, `qwen4`)
- **Owned files:** `crates/tt-models/src/qwen35.rs` → `qwen35/{mod,config,attention,delta_net,cache,loader}.rs`, `crates/tt-models/src/qwen4/**`.
- **Scope:** Split `qwen35.rs` (3,411L) and `qwen4/model.rs` (2,754L → `qwen4/{model,moe,cache,mtp,staged}.rs`, breaking up `layers_pass` 359L and `GatedDeltaNet::pass` 193L); adopt `nn` primitives and `ExpertBank`; replace 35 `expect()`/`panic!()` on `Option`-field stage state with stage typestate enum (`FirstStage`/`MiddleStage`/`LastStage`); fix misattached doc comment at `qwen4/model.rs:2049–2060`; remove `static SAID` and 4 `too_many_arguments`.
- **Gate:** `cargo test -p tt-models --lib` + Qwen3.5/Qwen4 unit checks.

### `W5.C` — `tt-models` (`glimmer`)
- **Owned files:** `crates/tt-models/src/glimmer.rs`, `crates/tt-models/src/glimmer/**`, `crates/tt-models/src/bin/glimmer_acceptance.rs`.
- **Scope:** Split `glimmer/sharded.rs` (1,810L → `glimmer/sharded/{mod,weights,layers,cache,masks,draft}.rs`); adopt `nn` primitives, `load.rs` (interruptible shard reads), and `W4.B` `TracedDecoder` (deduplicating snapshot/prefix/sampling logic in `glimmer/traced.rs`); replace 17 prod `unwrap()`/`expect()` in `glimmer.rs` and 6 `too_many_arguments`/`type_complexity`.
- **Gate:** `cargo test -p tt-models --lib` + Glimmer unit checks.

### `W5.D` — `tt-serve` `ModelSpec` trait, typed errors & unified protocol envelopes
- **Owned files:** `crates/tt-serve/src/**`.
- **Scope:**
  - Replace 13+ `enum Model` switch sites and 4 `unreachable!()` in `models.rs` with a cohesive `ModelSpec` descriptor/trait; consume `W4.B` `TracedDecoder`, collapsing `engine.rs`'s duplicate `Decoder` wrappers.
  - Replace 49 `Result<_, String>` functions with `ServeError` (`thiserror`, mapping cleanly to `ApiError` and removing `why.contains("contiguous bytes left on channel")` string matching).
  - Replace raw stringly error codes and finish reasons (`"invalid_request_error"`, `"stop"`, etc.) with typed enums and unify OpenAI/Anthropic/Responses JSON + SSE envelopes across `api.rs`, `api/messages.rs`, `api/responses.rs`, `switch.rs`, and `service.rs`.
  - Replace untyped `serde_json::Value` indexing/cloning with typed serde structs; replace `Settings::given: [bool; 3]` with `Option<f32>`/`SamplingOverrides`.
  - Split `api.rs` (1,349L) and `text.rs` (1,342L); remove remaining `expect()`/`unreachable!()` in `slots.rs`/`switch.rs` and `dead_code`/`type_complexity` allows.
- **Gate:** `cargo test -p tt-serve` + switch/API integration tests.

### `W5.E1` — `tt-tests` ISA, firmware, NoC & SFPU simulator gates
- **Owned files:** `crates/tt-tests/tests/{isa_fw,sfpu,noc_dm}/**` + migrated `step*`/`probe_*` files in that domain.
- **Which binaries merge (for `W5.E1`–`W5.E3`):** tests of one binary share a process, and `tt-kernels` and `burn-tt` keep
  some 115 process-wide switches, probes and caches. Merge only files whose tests run in `fork_scope` children or touch no
  such state. One that sets an environment variable, a switch or a probe keeps its own binary. There is no target number:
  prove each merge by the same tests passing in either order, and measure `target/debug` and link time after the first
  domain before doing the rest.
- **Scope:** Consolidate standalone binaries into `tests/{isa_fw,sfpu,noc_dm}/main.rs` submodules and replace local `with_session` copies with `tt_tests::backend::with_session`.

### `W5.E2` — `tt-tests` kernels, Burn ops & TP/mesh simulator gates
- **Owned files:** `crates/tt-tests/tests/{kernels,burn_ops,tp_mesh}/**` + migrated `step*` files in that domain.
- **Scope:** Consolidate standalone binaries into `tests/{kernels,burn_ops,tp_mesh}/main.rs` submodules and replace local `with_session` copies with `tt_tests::backend::with_session`.

### `W5.E3` — `tt-tests` silicon ops/models/bench gates & runner provenance sync
- **Owned files:** `crates/tt-tests/tests/{silicon_ops,silicon_models,silicon_bench}/**`, `xtask/src/silicon/**`, `xtask/src/gen_isa/measured.rs`.
- **Scope:** Consolidate silicon binaries into `tests/{silicon_ops,silicon_models,silicon_bench}/main.rs`; update `SMOKE`, `LONG`, `TWO_CARD_BINARIES`, `targets()`, and **measured ISA gate provenance in `xtask/src/gen_isa/measured.rs`** (`cargo xtask gen-isa --check` enforces this); retire CI's ~20 GB runner-SDK deletion workaround if `target/debug` shrinks enough.

### Wave 5 Final Barrier
Merge `W5.A`–`W5.E3`; tighten `xtask/quality-ratchet.toml` to final steady-state caps; run full suite:
`cargo fmt --all --check`, `cargo clippy` (host + silicon + firmware default & `--features profile`),
`cargo xtask fw-size`, `gen-isa --check`, `gen-cfg --check`, `gen-burn-ops --check`, `burn-coverage --check`,
`check-no-sim-in-ship`, `check-no-flex-in-backend`, `check-quality`, `cargo test --workspace`,
`cargo xtask conformance --release`, `cargo xtask silicon --smoke --release --device 0`, and `cargo test -p tt-serve`.

---

## Wave summary

| Wave | Max parallel agents | Workstreams | Barrier verification |
|---|---:|---|---|
| **0** | 3 | `W0.1`–`W0.3` | `fmt`, `clippy` (all), `fw-size`, `check-quality`, `check-no-*`, workspace tests, `step172`/`173`, `step12_mnist` |
| **1** | 5 | `W1.A`–`W1.E` | Shim cleanup, `gen-isa/cfg --check`, `fw-size`, `check-quality`, workspace tests, `step172`/`173`, `step12_mnist` |
| **2** | 7 | `W2.A`–`W2.G` | Tighten `tt-kernels/src/lib.rs`, `TT_PROBE_TRACE_DIGEST=1`, `clippy`, `check-quality`, silicon smoke + bench |
| **3** | 5 | `W3.A`–`W3.E` | `gen-burn-ops/coverage --check`, `conformance --release`, `check-quality`, silicon smoke |
| **4** | 5 | `W4.A`–`W4.E` | Workspace build, `clippy`, `check-quality`, upper-crate tests |
| **5** | 7 | `W5.A`–`W5.E3` | Full CI + `gen-isa --check` + `conformance --release` + silicon smoke + ratchet lock |

## Done when

- [ ] **0** P0 soundness or hardware-safety defects; **0** undocumented `unsafe` blocks across the workspace.
- [ ] Every hand-written prod `.rs` file does one job. None is over **`2,500` LOC** without a reason in `xtask/quality-ratchet.toml`, and each over `1,000` LOC was looked at and is whole on purpose (no `session.rs`, `tensor.rs`, `server.rs`, `ops.rs`, `mover.rs`, or model god files).
- [ ] Every `#[allow(clippy::...)]` that is left says why; the functions that pass the shared groups of arguments one by one (`many_arguments`) are gone.
- [ ] No request, file or hardware error can panic: **0** counted `.expect()` and `panic!()`, and no bare `.unwrap()` in `tt-serve`, `tt-kmd` and `tt-device`; a typed `core::error::Error` wherever a caller acts on the error (`thiserror` in host crates, dep-free in `tt-isa`/`tt-firmware`/`tt-layout`).
- [ ] One validated `Config` struct per layer (`KernelConfig`, `BurnTtConfig`, `ModelsConfig`) with zero hot-loop `std::env::var` reads; `with_numerics`/`with_matmul_mode` reach `Fusion<TtBackend>` worker threads.
- [ ] `Session::replay_inner` eliminates ~123 per-replay `Vec` clones; `burn-tt/src/server.rs::submit` avoids double-boxed closures and unconditional telemetry locks/syscalls; `tt-device` MMIO is zero-allocation.
- [ ] Shared abstractions in place: `SessionBacked`, `TtBackendExt` (0 `Box<dyn Any>` `cast` helpers), `TracedDecoder`, `ModelSpec`, `nn::{Mlp, RmsNorm, ToF32, EagerKvCache}`, generic `ExpertBank<F>`, unified `load.rs`, `SfpuOp`, `MemoCache`, `IntervalFreeList`, and `LocalCell`.
- [ ] `tt-tests` binaries merged where that is safe (see `W5.E1`), with every test still run and `gen-isa --check` provenance green.
- [ ] `cargo xtask check-quality`, `tt-firmware --features profile` clippy, and `cargo xtask fw-size` enforced in both `prek.toml` and `.github/workflows/ci.yml`.
- [ ] All conformance and silicon smoke gates pass with **`<= 0.5%`** regression on release silicon benchmarks.
