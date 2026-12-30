# metalium-rs

A native-Rust stack for Tenstorrent Blackhole (p150a cards): bare-metal firmware for the baby RISC-V cores, host device
access, Tensix kernels, and a [Burn](https://burn.dev) backend. No Python, no C++, no TT-Metalium. Developed against the
[ttsim](https://github.com/tenstorrent/ttsim) simulator and run on two p150a cards.

What it does:

- **Burn models run and train on the card.** `burn-tt` implements Burn's float, int and bool operations natively; what the
  hardware cannot do fails by name, never by a silent host fallback.
- **Repeated work is traced:** a decode step, prompt chunk or training step is captured once and replayed from the card's
  own memory.
- **Language models decode and serve** on one or two cards: [`tt-models`](crates/tt-models/README.md) holds the models,
  [`tt-serve`](crates/tt-serve/README.md) an OpenAI-compatible server.
- **Two numeric contracts:** bit-exact *reference* for conformance and training, a faster deterministic *performance*
  contract for inference ([ADR 0006](docs/adr/0006-two-numeric-contracts-reference-and-performance.md),
  [ADR 0008](docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

Current numbers are in the [performance scoreboard](docs/learnings/performance-scoreboard.md), open work in the
[roadmap](docs/plans/roadmap.md).

## Getting started

```bash
cargo xtask fetch-ttsim   # pinned simulator builds (1, 2 and 4 chips) into vendor/
cargo xtask fetch-spec    # pinned ISA specification tree
cargo xtask fetch-mnist   # MNIST; tt-mnist's build script needs it
cargo test                # builds the riscv32im firmware and runs the simulator tier
```

Optional: `fetch-kmd` (the driver's `ioctl.h`, for its ABI test), `fetch-weights` (3.8 GB of pretrained weights;
`--model <name>` for one, and for the large checkpoints) and `fetch-burn-tests` (for `cargo xtask conformance`).
`rust-toolchain.toml` pins Rust, the firmware's target and `llvm-tools`; any build that needs the firmware builds it. On
aarch64 add `RUSTFLAGS="-C target-feature=+fp16"`, which a Burn dependency needs.

With a card (and the `tt-kmd` driver loaded):

```bash
cargo run --release -p tt-mnist -- --help                         # train on the card
cargo xtask silicon --smoke --release --device 0                  # the hardware smoke suite
cargo run --release -p tt-serve -- --help                         # serve a language model
```

### Test tiers

| Tier | Command | What it is |
|---|---|---|
| Validation | `cargo test` | Host tests and every simulator gate. No model workloads. |
| Smoke | `cargo xtask silicon --smoke --release` | `burn-tt` against `burn-flex` on a card, from single ops to models. |
| Silicon | `cargo xtask silicon --release` | Every gate on hardware, one process per test. |
| Conformance | `cargo xtask conformance --release` | Burn's own backend tests against `burn-tt`. |
| Benchmarks | `cargo xtask bench` | Device-timed benchmarks, collected in `target/silicon/bench/`. |

Never run silicon tests with plain `cargo test`. Details: [test tiers](docs/learnings/test-tiers.md),
[xtask](xtask/README.md).

## Layout

| Folder | What it holds |
|---|---|
| [`crates/`](crates/README.md) | The code. **Its README says which crate to open for what** |
| [`xtask/`](xtask/README.md) | Fetchers, generators, checks, and the simulator, silicon and bench runners |
| [`docs/`](docs/README.md) | Guides, measured facts, decisions and open plans |
| `vendor/` | Pinned inputs that `cargo xtask fetch-*` puts there; not committed |

## Documentation

- [Architecture](docs/guide/architecture.md): how the layers fit together. Read this first.
- [docs/README.md](docs/README.md): the index of guides, measured facts, decisions and plans.
- [AGENTS.md](AGENTS.md): the working rules for contributors, human or not.

Before touching a card, read the [silicon operating notes](docs/learnings/silicon-operating-notes.md): an access to a
fused-off tile hangs the NoC and can take the host down with it.
