# xtask

Build tooling, run as `cargo xtask <task>` (alias in `.cargo/config.toml`). Dev-only
and dependency-free: it shells out to `curl`, `sha256sum`, `rustfmt` and `cargo`.
`cargo xtask` with no task prints the list.

## Tasks

| Task | What it does |
|---|---|
| `fetch-ttsim [--force]` | This host's pinned `libttsim_bh*.so`, `_x2*.so`, `_x4*.so` into `vendor/`, SHA-256 verified: x86-64 by name, aarch64 with the release's `_aarch64` suffix. |
| `fetch-spec [--force]` | Pinned tt-isa-documentation tree into `vendor/`, verified by content digest. |
| `fetch-kmd [--force]` | Pinned tt-kmd `ioctl.h` into `vendor/` (the driver ABI `tt-kmd` binds). |
| `fetch-mnist [--force]` | MNIST into `vendor/mnist/`, decompressed and hash-verified. |
| `fetch-weights [--model <name>] [--force]` | The model ladder's pretrained weights (`resnet18`, `vit-tiny`, `smollm2-135m`, `smollm2-1.7b-instruct`; `qwen3.5-4b`, `nemotron-3.5-bolt-e4b` and `moss-image-base` only when named; for the served models also `tokenizer.json`, `tokenizer_config.json` or `chat_template.jinja` and `generation_config.json`, which `crates/tt-serve` reads) and test images (`images`) into `vendor/weights/<name>/`, checked against the pinned length and SHA-256; `tt-models` reads them. |
| `fetch-burn-tests [--force]` | Burn's own backend tests (`crates/burn-backend-tests/tests/` at the pinned tag) into `vendor/burn-backend-tests/`, verified by content digest. |
| `gen-cfg [--check]` | `tt-isa/src/cfg/generated.rs` from the pinned `cfg_defines.h` (fetched if absent). |
| `gen-isa [--check]` | `tt-isa/src/isa/generated.rs` from `Bits32.lua`, cross-checked against the spec's syntax blocks, plus the measured Blackhole layouts in `src/gen_isa/Bits32_BH.lua`. |
| `gen-burn-ops [--check]` | `burn-tt/src/generated/ops.rs`: native dispatch for `OVERRIDDEN` in `src/gen_burn.rs`, explicit unsupported methods, and inherited composing Burn defaults. |
| `burn-coverage [--check]` | `docs/plans/burn-op-coverage.md`: every Burn trait method as native, composed or unsupported, with a `[-]` reason for each unsupported one. `--check` fails on a missing or stale disposition. |
| `check-no-flex-in-backend` | `burn-tt` must have no Flex dependency in its normal, build, or dev dependency graphs; external comparisons remain allowed. |
| `check-isa-sources` | Parse `Bits32.lua` and report, generating nothing. |
| `check-no-sim-in-ship` | `cargo tree` over every `SHIPPABLE` crate (`src/ship.rs`) must not reach `tt-ttsim` / `tt-ttsim-sys`; every workspace member must be `SHIPPABLE` or `DEV_ONLY`. |
| `silicon [options]` | The silicon suite, one test per process. |
| `conformance [options]` | Burn's own backend tests against `burn-tt` on ttsim, one test per process, compared with `crates/burn-tt-conformance/expected-failures.toml`; `--exact` runs the second profile, with exact matmul accumulation (`expected-failures-exact.toml`). See that crate's README. |
| `bench [options]` | The firmware benchmarks on silicon, collected into `target/silicon/bench/`. |
| `profile <command>` | Asks a profile a question, without a card: `ls` (what is here), `show` (where the time went), `top` (ops ranked), `op` (one op in full), `rows` (any of its TSV files, filtered; in place of `awk`). `cargo xtask profile --help`, and which one answers what: [profiling.md](../docs/learnings/profiling.md#start-here). |
| `profile-diff <A dir> <B dir>` | Compares two profiles of one trace: what differs before and in a replay, op by op, with the rest named as not explained ([profiling.md](../docs/learnings/profiling.md)). |
| `plan-score --plan <dir> --profile <dir>`, `--misses` | Sets a plan's estimates beside a profile's times by kind of op; `--misses` lists the changes whose estimates were wrong (`plan-misses.tsv`). |
| `fw-size [--set <name>]... [--symbols] [--top <n>]` | Builds `crates/tt-firmware` in every shipped feature set (safe and `profile`) into `target/fw-size/` and prints each loaded image's bytes, slot and room (`dm_b`, `dm_nc`, `role_t0..2`), then the B mover's hot-path functions by address. The span comes from `sections.x`'s `__image_base`/`__image_limit` and `__bss_end`. Quote it for any firmware change: sizes move by tens of bytes with unrelated changes. |

`--check` fails if the committed file is stale instead of rewriting it. CI runs all
three generators with `--check`. All pins are in `PINS.toml`.

## `cargo xtask silicon`

Builds `tt-tests` with `--features silicon` once, then runs each test binary
directly, one test per process, single-threaded.

| Option | Meaning |
|---|---|
| `--device N\|all` | Card to run on (default 0, the validation target); `all` runs the selection on each card in turn, which only multi-card work and models too large for one card need. Passed as `TT_SILICON_DEVICE`. |
| `--filter S` | Only tests whose `binary::test` name contains `S`; repeatable, run in filter order. |
| `--smoke` | Adds the current `SMOKE` filters in `src/silicon.rs`, including native model regressions and step91–96 PRNG/BFP conversion, packed-product, propagation and mixed-training gates. |
| `--include-ignored` | Also run `#[ignore]` probes. |
| `--keep-going` | Do not stop at the first failure. |
| `--feature NAME` | Also build `tt-tests` with this feature (repeatable), for opt-in experiments such as `ttinsn-experiment`. |
| `--timeout-secs N` | Per-test wall-clock limit (default 120). The gates in `LONG` (`src/silicon.rs`), such as the 1.7B at its native context, get at least their own limit unless this is given. |
| `--release` | Optimised build. Quote timings only from this. |
| `--list` | Print the selection without touching a card. |
| `--dry-run` | Build, select and check the card lock covers the job; stop before any card is touched. |

The log, `target/silicon/<timestamp>.log`, is fsync'd after every line and stamped
with `boot_id`; each test's output goes to `target/silicon/out/`. After a host
crash, the last `START` without an `END` names the test that took it down, and a
changed `boot_id` proves a reboot. A run stops at the first failure by default,
because a failed gate may leave the card in a bad state.
Background: [`docs/learnings/silicon-operating-notes.md`](../docs/learnings/silicon-operating-notes.md).

**The card lock.** On a host whose cards are shared, `silicon` and `bench` run only under its card
lock, which exports `TT_LOCK_CARD` (`0`, `1` or `all`) and `TT_LOCK_PCI` (the shared hosts'
`tt-lock.sh 0|1|all cmd...`). Unset, they refuse any card job (a `--list` needs none). Under `0` or
`1`, where the other card may be running another job, they refuse another `--device`, `--device all`,
a `TT_TOPOLOGY` naming another card, and any selected test that opens both cards (by its binary or
name: `TWO_CARD_BINARIES` and `TWO_CARD_WORDS` in `src/silicon.rs`). A test the names miss is still
refused where it opens the other card: `tt-kmd`, built with its dev-only `dev-lock` feature (tt-tests
enables it; `check-no-sim-in-ship` refuses it in a shippable crate), will not open another `/dev/tenstorrent/N` under a
single-card lock. `cargo xtask card-reset [--dry-run]` resets the lock's cards (`TT_LOCK_PCI`) and
no other.

## `cargo xtask bench`

The benchmark preset of `cargo xtask silicon`: always `--release
--include-ignored`, a 900 s per-test limit unless `--timeout-secs` is given, and
by default the `BENCH` selection in `src/silicon.rs`:
- `silicon_bench_memory`: GDDR6 through the data mover, one tile and every tile, and tt-metal's adjacent-core
  DRAM read gate (`gddr_adjacent_banks`). Its spans are the mover's stamps, so run it with `--feature profile`.
- `silicon_bench_path`: B through T0/T1/T2, hop by hop, and real ops.
- `silicon_eth_clock`: E1's cycle counter, gated alone.
- `silicon_bench_eth`: one link, both links, both directions.
- `silicon_perf::pcie_*`.
- `bench_training` (`crates/tt-mnist/tests`): the `tt-mnist` binary's training as a user runs it (MNIST
  784-128-10 and 784-512-256-10, the transformer), three runs each, beside burn-flex, each run's accuracy
  and loss checked: the scoreboard's tt-mnist rows.

Every other `silicon` option applies; `--filter` replaces the default selection.
The ignored BFP release benchmark is selected explicitly with
`cargo xtask bench --device 0 --filter step94_bfp_storage::benchmark_resident_bfp_conversion_and_packed_product`.
It validates outputs, uses two warmups/nine samples and reports host medians
plus dataflow statistics for pack/unpack and direct packed matmul.
Every `BENCH {json}` line the tests print is collected into
`target/silicon/bench/<stamp>.jsonl` (one record per line, with its test) and
`<stamp>.md` (a table). [`docs/learnings/performance-log.md`](../docs/learnings/performance-log.md) is built from one such run.
