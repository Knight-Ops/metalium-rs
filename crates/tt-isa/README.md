# tt-isa

What host and firmware must agree on about a Blackhole card: instruction encodings, register and memory maps, coordinate
spaces, and the protocols between them. `no_std` and `#![forbid(unsafe_code)]`, because it is compiled twice: for the
host, which generates instruction streams, and for `riscv32im-unknown-none-elf`, which pushes them. Anything that cannot
build for both belongs elsewhere. Its one dependency is `bitflags`, for words whose bits are flags
([ADR 0011](../../docs/adr/0011-tt-isa-takes-bitflags-and-nothing-else.md)); its tests use `proptest` too.

Which instructions are supported, through which helper and gate, and which are left out:
[isa-coverage.md](../../docs/learnings/isa-coverage.md).

## Modules

**Encodings and configuration**

| Module | Contents |
|---|---|
| `isa` | The instruction set. `isa::generated` comes from `cargo xtask gen-isa`: `encode` takes words and may refuse them, `typed` takes operands whose types fit (`Bits<W>`) and cannot; each encoding has a `Provenance`, and superseded Wormhole forms are under `defs::wormhole` |
| `cfg` | Backend configuration fields, from `cargo xtask gen-cfg` |
| `backend` | Checked configuration reads, writes and changes, GPR loads, and the waits on each unit |
| `frontend` | `REPLAY` recording; `frontend::mop`, the MOP Expander's templates and a model of its expansion |
| `sfpu`, `matrix` | SFPU encoding rules and `sfpu::load_macro`; `Src` bank ownership as types (`Banks`), `matrix::debug` |
| `packer`, `unpacker`, `adc` | Packer ReLU and edge masks; unpacker tileize and transpose; address-counter steps |
| `scalar`, `sync` | GPR arithmetic, L1 loads and stores, L1 atomics (`scalar::atomic`), allowlisted registers (`scalar::mmio`); semaphores and `sync::mutex` |
| `hazard` | Which unit runs each instruction, which wait covers it, and a checker for missing or redundant waits |
| `ttinsn` | Role programs as RISC-V code that pushes itself: `emit`, `validate` (the only gate such code passes) and `execute` |
| `format`, `tile`, `numerics` | A tile's format and its byte layout; bit-exact models of the hardware's arithmetic |

**The chip**

| Module | Contents |
|---|---|
| `tensix` | A tile's memory map, its five cores (`Core`), reset control, which core may push to which thread (`PushesTo`) |
| `noc` | Coordinates typed by NoC, NIU registers, the surviving columns (`noc::grid::Tensix`), `noc::multicast`, `noc::atomic` |
| `dram`, `eth`, `arc` | GDDR channels and who owns each endpoint; Ethernet tiles and the E1 mover's protocol; telemetry tags |
| `perf`, `tag_search` | Performance counters; the L1 tag-search block (host and simulator only: it hangs a core on silicon) |

**Host and firmware protocols**

| Module | Contents |
|---|---|
| `l1` | The map of a tile's L1 (`REGIONS`, `FIXED`), checked at compile time. Kernels never name an address in `l1::DATA`: `tt_kernels::l1` places their buffers |
| `mailbox` | Status words, run descriptors, program slots, block repeats (`mailbox::loops`), run-time arguments (`params`), and `guard`, the deadline that makes a blocking instruction safe to run |
| `dm` | The data movers: list entries (`dm::op`, checked by `Entry::decode`), which mover may run which (`Mover::permits`), queues, errors |
| `dm::words` | Every entry's words by name: a struct an entry, built with `encode`, read with `of`, changed with `edit` |
| `dm::record` | Records that stand for a whole op's moves, each header a struct as `dm::words` has them. `expand` runs on the tile and, first, on the host |
| `codes` | How a word of error codes that firmware leaves in L1 gets a type of its own, with names |
| `dataflow` | The credits and streamed programs that overlap reader, roles and writer |
| `compact` | Sliding a row's chosen datums together in L1 |

## Features

`profile` is passed on by the image crates' own `profile`. No code here depends on it: the L1 layout is the same in every
build.

## Test

```bash
cargo test -p tt-isa
```

`tests/llk_crosscheck.rs` compares the generated encodings with tt-metal LLK's Blackhole macros.

## Rules

- Never edit `src/isa/generated.rs` or `src/cfg/generated.rs`. Change the input, run `cargo xtask gen-isa` or `gen-cfg`
  (after `cargo xtask fetch-spec`), then the same with `--check`, as CI does.
- A fact the specification states for Wormhole alone is a hypothesis here: several Matrix Unit fields sit one bit lower
  on Blackhole. A measured layout goes in `xtask/src/gen_isa/Bits32_BH.py`, with its evidence in `measured.rs`; once
  the specification draws it, the evidence stays in `CORROBORATED` and the drawing is held to it.
- Every constant cites the page or the measurement it came from.
- Prefer a type or a checked constructor to a comment when a wrong value can hang the tile.
