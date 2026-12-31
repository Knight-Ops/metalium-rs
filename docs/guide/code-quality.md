# Code quality

How the code is kept in shape: what a tool checks, what is left to judgement, and what looks like a finding but is meant.
The rules for writing and reviewing Rust are in the
[`rust-code-quality` skill](../../.agents/skills/rust-code-quality/SKILL.md).

## What is checked

| Check | What it holds |
|---|---|
| Clippy, on every build | `[workspace.lints]` in `Cargo.toml`, copied in `crates/tt-firmware/Cargo.toml`: change both. |
| `cargo xtask check-features` | The builds that `--workspace` does not make. A new Cargo feature gets a line in `xtask/src/features.rs`. |
| `cargo xtask check-quality` | Each crate's ceilings in `xtask/quality-ratchet.toml`, and that every link and file name in the Markdown leads somewhere. |
| `cargo doc` with warnings denied | Links in doc comments. |
| `cargo xtask fw-size` | The firmware images fit their slots. |
| `cargo xtask miri` | `unsafe` code that keeps a pointer. |

A ceiling only goes down: a change that lowers a count lowers its ceiling with `--tighten`. `cargo xtask check-quality
--list` names what is counted and the files over 1,000 lines, `--help` says how it counts.

## Judgement stays judgement

A count is a place to look, not a number to clear:

- **Arguments.** Group those that belong together, travel together or can be swapped unseen. A function whose arguments have
  nothing in common keeps its `allow`, with the reason.
- **Long functions.** Split one that has stages with names of their own. A table, one `match`, one encoder's instruction
  sequence, or a loop whose parts share most of their state stays whole. `cargo clippy -- -W clippy::too_many_lines` lists
  those over 120 lines; no check fails on one.
- **Large files.** Split by job, never at a line.
- **Caches.** Bound one only where its keys were seen to grow without end. `TT_HOST_TIMES=1` prints what each cache of
  `tt-kernels` holds ([configuration.md](configuration.md)).
- **Panics.** No request, file, environment variable or hardware error may cause one. An `expect` that states what holds is
  good code.
- **Errors.** A typed error where a caller acts on it, text where it is only printed.

## Clippy's lints

`[workspace.lints.clippy]` names those on beside Clippy's defaults. Of the stricter ones these are off, because following
them would make the code worse:

| Lint | Why it is off |
|---|---|
| `needless_pass_by_value` | A tensor passed by value is given up, and its GDDR with it ([ADR 0010](../adr/0010-a-tensor-holds-its-gddr-until-its-last-handle-drops.md)); Burn's operations take theirs so. Most findings are such handles, or things a function ends. |
| `needless_collect` | Most findings start every thread before the first is joined, or end a borrow: without the `collect` the threads would run one after another. |
| `match_same_arms` | Tables with one arm a case (formats, padding, opcodes) read better whole, each arm with its reason. |
| `unused_self` | A method that takes a token by value shows that its holder may do the thing. |
| `wildcard_imports` | The modules one file is split into use `super::*`, and see its private items through it. |
| `borrow_as_ptr` | It wants `&raw const` where `ptr::eq(i.def(), &defs::MOP)` compares two references, and says less. |
| `manual_assert` | An `if` with a `panic!` is as clear as an `assert!`. |
| `default_trait_access` | `Default::default()` in a field says enough. |
| `needless_for_each` | `for_each` at the end of a chain is as clear as a loop. |
| `cast_possible_truncation` | On only in the modules of `tt-kernels` where card addresses and lengths become words (`datapath`, `free_list`, `shard`, `tensor/alloc`). Elsewhere few casts can cut a value. There, `l1::address` and `len32` check one that could. |

## Meant as it is

Each of these was tried or measured. A comment beside the code says so where one place fits.

**`tt-isa` and `tt-firmware`**

- `expand_for` (`crates/tt-isa/src/dm/record/expand.rs`) is one function. A function a record, all `#[inline(always)]`, makes
  both movers' images larger and moves their hot code.
- A mover's entry is `[u32; 8]` where it is stored, queued and sent, and word 0 is compared with `dm::op` as it is. Its other
  words are read through its struct (`dm::words`, `dm::record`), except in `Entry::decode`'s arms for `READ`, `WRITE` and
  `WAIT`, where the struct changes the movers' code.
- A `READ` or `WRITE` with words 6 or 7 set is not refused: the check would sit on the movers' hottest path.
- The flag words of `dm/record/` keep a few raw bit tests. With `contains` there, `run_record` is laid out anew and some read
  loops grow: compare each function's instructions before changing one.
- The `u32` encoders of `sfpu.rs` stay beside the typed ones: a gate also encodes what the typed ones refuse.
- The `KIND_*` bits of the mover's `op_kinds.rs` are plain constants: one file packs and reads them, and `tt-firmware` takes
  no `bitflags` ([ADR 0011](../adr/0011-tt-isa-takes-bitflags-and-nothing-else.md)).

**`tt-kernels`**

- `Session::matmul` stages its tiles from the host, outside `TileOp`. The gates compare the products on the card with it, and
  its worth is that it uses neither the mover nor GDDR. `weight_stream` is outside `TileOp` too: it is one stream across
  units, not independent jobs.
- Some switches of `session/tuning.rs` are the process's, not a session's: programs are built once a process, by builders
  that have no session. Its module documentation names them.
- `barriers/reference.rs` and `residency/reference.rs` repeat what the planners do: they are the planners' oracles.
- `Mesh` has a `len` and no `is_empty`: a mesh never has fewer than two cards.

**`tt-models`**

- `RingLink::all` (`parallel.rs`) and the placing of a KV cache by heads panic when a card refuses. Both are called amid Burn
  operations, which panic on the same refusals and return no `Result`.
- A Qwen4 stage has `Option` fields. Their names are the paths of the checkpoint's tensors and of saved quantization plans,
  which an enum of the stage's role would change.
- Muse Glimmer's `Weights::joined` and its embedding table have no error: a mapped checkpoint's tensors are checked when it is
  opened, and the table is uploaded as Burn uploads any tensor.

**`tt-serve`**

- A message's blocks and items are `serde_json::Value`: they are rewritten as JSON for the chat template, and one that is not
  served is refused in words of its own.
- The scheduler has its `SlotDecoder` beside `TracedDecoder`: its tests serve from several staging caches, which no
  `TracedDecoder` has.

**`tt-tests`**

- A gate that sets an environment variable, a switch or a probe has a test binary of its own, unless its tests run in
  `fork_scope` children: the tests of one binary share a process, and `tt-kernels` and `burn-tt` keep state in it.
