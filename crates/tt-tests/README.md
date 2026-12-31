# tt-tests

The gates that span several crates, on ttsim or on silicon, and the harness they share. Development only: it is the
one crate that may depend on both `tt-device` and the simulator (`DEV_ONLY` in `xtask/src/ship.rs`).

What a gate must contain is in [adding-an-op.md](../../docs/guide/adding-an-op.md#the-gate); which tier a test belongs
to is in [test-tiers.md](../../docs/learnings/test-tiers.md).

## Run

```bash
cargo xtask sim --filter step28_                                     # one gate, on ttsim
cargo xtask sim --package tt-tests                                   # every validation gate, on ttsim
cargo xtask silicon --release --device 0 --filter step28_             # the same gate, on card 0
cargo xtask silicon --smoke --release --device 0                     # the everyday check on a card
```

**Never run the silicon build with plain `cargo test`.** The runner gives each test its own process and keeps a log
that survives a crash of the host ([xtask](../../xtask/README.md)).

It needs `cargo xtask fetch-ttsim` and `fetch-mnist`; `fetch-spec` and a C compiler for the specification oracles,
which are skipped without them; and `fetch-weights` for pretrained models.

| Feature | Effect |
|---|---|
| none | The device is ttsim. Model workloads are compiled and shown as ignored. |
| `silicon` | The device is `/dev/tenstorrent/N`. The same gates run, with the silicon-only ones and the model workloads; assertions about the simulator itself are left out. |
| `profile` | Firmware that stamps its work, for profile mode and the profiling probes. |
| `ttinsn-experiment` | The `.ttinsn` experiment's firmware image. In no suite. |

Environment variables, including `TT_SILICON_DEVICE`, `TT_TOPOLOGY` and `TT_BLESS`, are in
[configuration.md](../../docs/guide/configuration.md).

## What is in `tests/`

Numbers are names, not an order; `find tests | grep <word>` finds a gate, and the comment at the top of each file states
its claim, its oracle and its negative control. The gates lie in `tests/` or in one of its folders, whatever their
number:

| Folder | Its gates |
|---|---|
| `isa/` | Single instructions and their encodings: a program of its own on one tile, or on none. |
| `noc/` | The NoC, the data movers, the TLB windows and the Ethernet links, below any tensor. |
| `matmul/` | A `Session`'s matrix products. |
| `tensor_ops/` | A `Session`'s other tensor operations, and the formats tensors are stored in. |
| `sessions/` | What a `Session` does around its operations: launches, batches, traces, programs, GDDR, their failures. |
| `burn_ops/` | Burn operations, each on its own, against burn-flex. |
| `burn_fused/` | Burn operations that stand for a composition: attention, routers, fused chains, a training step. |
| `mesh/` | Operations over two cards or more, and data-parallel training. |

A folder is one binary (`main.rs` lists its gates), because each binary is about 120 MB that a build has to link and
write. A gate keeps its name there: `step28_division::<test>` to both runners, their filters and their lists. With
Cargo alone it is `cargo test -p tt-tests --test tensor_ops step28_`.

**A new gate goes into the folder of its subject**, with a line in that folder's `main.rs`. It is a file of its own in
`tests/` when one of these holds:

- It sets something process-wide outside a fork: an environment variable, a `probe_*` or `set_*` switch, a `static`.
  Under `cargo test` the tests of one binary share their process. The two runners give each test its own.
- It is a model workload, rebuilt in release for a card again and again: a folder takes several times as long to
  rebuild as one gate.
- CI or a document names its binary.

| Files | What they hold |
|---|---|
| `step1` to `step21` | The base: transports, windows, first instructions, layout, matmul, GDDR, movers, launches; Burn and MNIST (`step11`, `step12`); Ethernet and sharding (`step13`, `step14`). |
| `step22` to `step147` | Kernels and Burn operations family by family; barriers, batching and traces; the instruction, format and NoC coverage. |
| `step148` to `step164` | Operations fixed through Burn's conformance suite, and the matmul's rounding and modes. |
| `step165` to `step279` | Pretrained models, generation, residency, packed weights, fused operations, the performance contract. |
| `step280` to `step438` | Routed and grouped experts, long-context attention, linear attention, tensor and data parallelism, layer pipelines. |
| `fma_oracle`, `sfpu_models_oracle` | The Rust ports of the specification's arithmetic, against its own C, compiled by `build.rs`. |
| `silicon_*` | What only a card can answer: benchmarks (`silicon_bench_*`), probes and two-card gates. |
| `probe_*`, `scan`, `stress_*` | Measurements and stress runs, mostly `#[ignore]`d. |
| `plan_models` | Models' traces built on dummy cards, for `cargo xtask plan`. |
| `<name>_support/` | Modules shared by a few gates; a folder's `main.rs` declares the ones its gates use. |

[`bench/`](bench) holds the scripts that measure tt-metal on the same card.

## What is in `src/`

`backend` opens the device and isolates a gate: on silicon it reads the grid from the ARC and resets the tiles.
`harness` runs a hand-built program through the `corpus` firmware. `burn_device` attaches a `TtDevice` and has
`assert_native_model`. `bench` has the statistics and the `BENCH` lines that `cargo xtask bench` collects. `data`
makes deterministic inputs. The others are host models and helpers that a few gates share.

## Rules for a gate

- **Work in a fork.** The simulator exists once per process and ends the process on a violation.
  `tt_ttsim::fork_scope` runs the gate in a child; library work in the parent that could hold a lock across the fork
  (a burn-flex reference) goes through `outside_fork`, or the child can hang on that lock.
- **Attach explicitly.** A `TtDevice` attaches itself on first use, which on a host with cards opens
  `/dev/tenstorrent/N`. Use `burn_device::with_device` or `with_mesh_device`; a test with an engine of its own takes a
  device number without a node (100 and up); a gate of the lazy path calls `register_simulator` in the child.
- **Name no tile.** `backend::GATE_TILE` is the tile gates use, and the grid comes from the chip. Accessing a
  harvested tile can hang the host.
- **Two cards:** go through `with_mesh_device` or `with_devices`, or call `burn_device::need_cards`, so that the test
  is refused under a single card's lock.
- **Model workloads never run on ttsim.** Mark them
  `#[cfg_attr(not(feature = "silicon"), ignore = "model workload, silicon tier: ...")]` and give them a `SMOKE` entry
  in `xtask/src/silicon/smoke.rs`, which is then their only routine run.
- **When the simulator and silicon differ,** record it in
  [ttsim-divergence.md](../../docs/learnings/ttsim-divergence.md).

## The MNIST golden

`tests/golden/mnist_reduced.txt` holds every loss of a reduced training run, bit for bit, written by a single-tile run
on card 0. Every tile count and card count must reproduce it. Rewrite it only for a deliberate change of the
arithmetic:

```bash
TT_BLESS=1 cargo xtask silicon --release --device 0 --filter step12_mnist::the_mlp_trains_on_a_reduced_dataset
```
