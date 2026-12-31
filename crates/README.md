# The crates

Which crate to open for what. Each has a README with its modules, its rules and how to test it. How they work together is
in [architecture.md](../docs/guide/architecture.md).

A call goes down this list, from a model to the card:

```text
tt-serve, tt-mnist        programs: a server for language models, a training demo
tt-models                 the pretrained models
burn-tt                   Burn's operations, fusion, devices
tt-kernels                every op's kernel, planning, traces, several cards
tt-device                 one chip: reads, writes, reset
tt-kmd                    the driver's /dev/tenstorrent/N      (tt-ttsim: the simulator, tt-dummy: no card at all)
tt-firmware               what runs on the card's RISC-V cores (tt-firmware-images builds and embeds it)
tt-isa                    encodings, registers and protocols that host and firmware share
```

## Where to go

| To | Open | Start at |
|---|---|---|
| add or fix a Burn operation | [`burn-tt`](burn-tt/README.md) | `burn-tt/src/ops/`; what is routed is `OVERRIDDEN` in `xtask/src/gen_burn.rs` |
| join operations into one kernel | [`burn-tt`](burn-tt/README.md) | `burn-tt/src/fusion/` |
| write a kernel, or make one faster | [`tt-kernels`](tt-kernels/README.md) | its [table of operations](tt-kernels/README.md#modules); [adding-an-op.md](../docs/guide/adding-an-op.md) |
| change how work is queued, captured or replayed | [`tt-kernels`](tt-kernels/README.md) | `tt-kernels/src/session/`, by the [map of its files](tt-kernels/README.md#inside-session) |
| place buffers in L1 | [`tt-kernels`](tt-kernels/README.md) | `tt-kernels/src/l1.rs`; the fixed regions are in `tt-isa/src/l1.rs` |
| use two cards or more | [`tt-kernels`](tt-kernels/README.md), [`burn-tt`](burn-tt/README.md) | `tt-kernels/src/mesh.rs`, `burn-tt/src/mesh_group.rs`; [multi-card.md](../docs/guide/multi-card.md) |
| find an instruction, a register or a tile's format | [`tt-isa`](tt-isa/README.md) | `tt-isa/src/isa/`, `tt-isa/src/cfg/`, `tt-isa/src/tile.rs` |
| change what the host tells the data movers | [`tt-isa`](tt-isa/README.md), then [`tt-firmware`](tt-firmware/README.md) | `tt-isa/src/dm/`, `tt-firmware/src/mover.rs` |
| change the program of a core on the card | [`tt-firmware`](tt-firmware/README.md) | its table of images |
| open, read, write or reset a chip | [`tt-device`](tt-device/README.md) | `tt-device/src/device.rs`; the driver is [`tt-kmd`](tt-kmd/README.md) |
| change how a tensor is laid out in tiles on the host | [`tt-layout`](tt-layout/README.md) | |
| add or change a model | [`tt-models`](tt-models/README.md) | the model's own README, `tt-models/src/<model>/` |
| change the server, its APIs or its tools | [`tt-serve`](tt-serve/README.md) | its [table of modules](tt-serve/README.md#code) |
| store a model in fewer bits | [`tt-quant`](tt-quant/README.md) | |
| write a gate or a benchmark | [`tt-tests`](tt-tests/README.md) | [what is in `tests/`](tt-tests/README.md#what-is-in-tests) |
| see why one of Burn's own tests fails | [`burn-tt-conformance`](burn-tt-conformance/README.md) | [burn-conformance.md](../docs/guide/burn-conformance.md) |
| see what a model would send to a card, without one | [`tt-dummy`](tt-dummy/README.md) | `cargo xtask plan` |
| fetch, generate, check, profile, or run on a card | [`xtask`](../xtask/README.md) | beside this folder, not in it |
| look up a `TT_*` variable | [configuration.md](../docs/guide/configuration.md) | |

## All of them

*Ships*: may be part of a release, so it depends on no simulator and no development-only feature. The lists are
`SHIPPABLE` and `DEV_ONLY` in `xtask/src/ship.rs`, and `cargo xtask check-no-sim-in-ship` holds the crates to them.

| Crate | Ships | What it is |
|---|---|---|
| [`tt-isa`](tt-isa/README.md) | yes | `no_std`: encodings, registers, coordinates, the L1 map, the movers' protocol |
| [`tt-device`](tt-device/README.md) | yes | `Transport`, `Device`, TLB windows, ARC telemetry, GDDR, Ethernet tiles |
| [`tt-kmd`](tt-kmd/README.md) | yes | The silicon `Transport`: `/dev/tenstorrent/N` through the tt-kmd driver |
| [`tt-layout`](tt-layout/README.md) | yes | Tilize, detilize and format conversion on the host |
| [`tt-kernels`](tt-kernels/README.md) | yes | Tensix kernels, `Session`, GDDR tensors, L1 planning, traces, meshes |
| [`tt-firmware`](tt-firmware/README.md) | embedded | Bare-metal `riscv32im` firmware, a workspace of its own |
| [`tt-firmware-images`](tt-firmware-images/README.md) | yes | Builds, checks and embeds the firmware |
| [`burn-tt`](burn-tt/README.md) | yes | The Burn backend |
| [`tt-mnist`](tt-mnist/README.md) | yes | A self-contained training binary |
| [`tt-models`](tt-models/README.md) | no | Pretrained models, one README each |
| [`tt-serve`](tt-serve/README.md) | no | An HTTP server for the language models |
| [`tt-quant`](tt-quant/README.md) | no | Quantizes a model's weights to BFP8, BFP4 and BFP2 offline |
| [`mflashkv`](mflashkv/README.md) | yes | Vendored mflashkv-rs: 4 KiB NVMe block cache, io_uring backend, sys ABI |
| [`tt-nvme-kv`](tt-nvme-kv/README.md) | no | NVMe to GDDR KV staging bridge: ring of slots, card/vector sinks, pinned staging |
| [`tt-dummy`](tt-dummy/README.md) | no | A card that executes nothing, to build a model's traces without one |
| [`tt-tests`](tt-tests/README.md) | no | The gates and benchmarks that span crates |
| [`burn-tt-conformance`](burn-tt-conformance/README.md) | no | Burn's backend tests, with the expected failures |
| [`tt-ttsim`](tt-ttsim/README.md) | no | The simulator's `Transport` |
| [`tt-ttsim-sys`](tt-ttsim-sys/README.md) | no | The simulator's raw binding |

A new crate goes into these tables and into `xtask/src/ship.rs`, with a README of its own.
