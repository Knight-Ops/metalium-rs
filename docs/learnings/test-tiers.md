# Test tiers

Which harness a gate runs on, and why.

| Tier | How it runs | For | Not for |
|---|---|---|---|
| Validation | ttsim: `cargo xtask sim` | Encodings, single kernels and ops, mover and firmware records, residency, simulator refusals. Any risky instruction, before it reaches a card. | Model workloads: MNIST, pretrained or synthetic decoders, training loops, multi-step generation, multi-layer stacks |
| Oracle | burn-flex on the CPU, inside the gates | The reference for model-scale checks | Being the thing under test |
| Silicon | `cargo xtask silicon --release --device 0` | Every validation gate again, every model workload, all Burn ops through `--smoke` | Repeating a single-card gate on card 1 |
| Miri | `cargo xtask miri` | The unit tests that prove `unsafe` host code: borrows, uninitialised memory, data races | Anything that needs a card, the simulator, a foreign function or a mapped file |
| Plan | dummy cards: `cargo xtask plan` ([tt-dummy](../../crates/tt-dummy/README.md)) | A trace's structure without a card: ops, entries, programs, program-cache refusals | Any value or time: nothing computes |

Neither compilation nor a simulator pass establishes silicon correctness; [ttsim-divergence.md](ttsim-divergence.md)
lists the silent differences.

## Placing a gate

- **A model workload** is marked `#[cfg_attr(not(feature = "silicon"), ignore = "model workload, silicon tier:
  ...")]`. It compiles on ttsim and shows as ignored. The `silicon` feature removes the attribute.
- **It must match a `SMOKE` filter** in `xtask/src/silicon/smoke.rs`: that is its only routine run. One that needs more than
  the default 120 s needs a `LONG` entry (`xtask/src/silicon/long.rs`) too.
- **Pretrained models** need `cargo xtask fetch-weights`.
- **An exploratory probe** is a plain `#[ignore]`. The silicon runner selects it only with `--include-ignored`.
- **A single layer or op that tests a mechanism may stay on ttsim**, whatever its shape: `step17_resident`,
  `step39_traces`, one residual block in `step179_nhwc_conv_pool`, one attention or convolution, the sharded products
  of `step14_shard`.
- **What only ttsim can do stays there:** four-chip rings (`step14_shard`, `step65_burn_mesh_and_argmax`), since there
  are two cards.
- `tt-models/tests/*_host.rs` use burn-flex only. `burn-tt-conformance` runs Burn's op-level tests on ttsim and on
  silicon (`cargo xtask conformance`).

The MNIST golden (`crates/tt-tests/tests/golden/mnist_reduced.txt`) is blessed on silicon, and equals ttsim's bits:

```bash
TT_BLESS=1 cargo xtask silicon --release --device 0 \
  --filter step12_mnist::the_mlp_trains_on_a_reduced_dataset
```

## What runs automatically

| Where | What |
|---|---|
| `prek` on commit | By the files changed: formatting, clippy (workspace, silicon feature, firmware in both builds, conformance suite), firmware image sizes, generators' `--check`, the ship and no-Flex checks |
| `prek` on push | `cargo xtask check-features`, the builds that `--workspace` does not make; `cargo doc`, for links that lead nowhere; `cargo xtask miri`, if a crate it proves something of changed and its toolchain, or any nightly with Miri, is installed |
| CI, every pull request | All of that whatever changed, the firmware's instruction gate, unit and doc tests without `tt-tests`, Miri, and five simulator binaries: `step1_harness`, `step4_tensix`, `step8_eltwise`, `step172_encoded_reads`, `step173_mover_differential` |
| CI on `main`, nightly and on request | Also a build of the silicon-only suite, all of `cargo xtask sim --package tt-tests`, and the conformance suite |

CI runs a branch through its pull request; one without is run by hand (`gh workflow run CI --ref <branch>`). It has no
card: silicon gates are run by hand, for the layers a change touches.

## The simulator runner

`cargo xtask sim` runs the workspace's tests, the simulator's among them, one test a process and as many at a time as
there are processors. `cargo test` runs one test binary after another, so its full run lasts as long as all of them
together.

- **For part of the suite** use `--filter` (`step245_`, `step332_attention_flash::blocks`), as with the silicon runner: only
  the binaries a filter can select from are built. `--package` takes one crate. One binary's tests run as well under
  `cargo test -p tt-tests --test NAME`.
- **The slowest start first**, by the times of the tree's last run (`target/sim/times.tsv`), or in a new tree by `SLOW` in
  `xtask/src/sim/slow.rs`: a run cannot be shorter than its slowest test. The summary names the ten slowest.
- **A test over a minute needs a reason.** Look for repeated work first: a shape that adds no case, a warm-up whose result
  nothing reads, a time taken on ttsim, which says nothing.
- A failure is printed as it happens, and again at the end with the last lines the test wrote. All output is in
  `target/sim/<stamp>/`.
- `RAYON_NUM_THREADS=1` is set for every test when several run. A hung child is aborted 30 s before the test's limit
  (`--timeout-secs`, 1,800), so the failure says which fork hung ([Forked children](#forked-children)).

## The silicon runner

`cargo xtask silicon` runs one test a process, one at a time a card, and needs the card's lock
([handling runs](silicon-operating-notes.md#handling-the-cards-and-runs)).

- It builds only the binaries a filter can select from: the part of `--filter` before `::` must be in the name of a
  gate, which is a file of `tests/` or of a folder of gates there. If it is in none, everything is built.
- **`--split` runs a selection over both cards at once,** which the smoke set's length asks for. A test of one card runs on
  whichever is free, so it must open the card it is told (`TT_SILICON_DEVICE`) and pass on either. Its process holds that
  card's lock alone, so the driver's binding refuses it the other. Tests that open both cards are known by name (`TWO_CARD_BINARIES`
  and `TWO_CARD_WORDS` in `xtask/src/silicon/lock.rs`) and run after the rest. A failure ends both cards' work.
- **Burn's own tests run on card 0 only.** `--split` deals them there. `--device 1` leaves them out, and ends by saying how
  many. Any other selected test that did not run fails the run, by name.
- **`--split` is not for times:** the two tests share the host, and each gets twice its usual limit. Measure with the other card
  idle.
- A run's times are kept in `target/silicon/times.tsv` for the next split run's order (release runs, not profiled). A tree
  without them starts with the tests in `LONG`.
- Its time limit does not count time the runner itself was stopped.
- **Where its time goes:** the median smoke test takes 0.8 s, of which about 0.7 s is opening and closing the card
  ([host side](silicon-operating-notes.md#host-side)). Many small tests cost far more than their work.

## burn-flex on every core

- **`rayon` is on** (root `Cargo.toml`). Every parallel path splits outputs, not accumulations, so an element is
  summed in the same order on any number of threads. The one exception is a whole-tensor F32 `sum` or `mean` of 4 Mi
  elements or more; do not pin those bits.
- **`simd` stays off.** It changes the bits of sums and of `layer_norm`, by the host's vector width.
- **`fp16` changes bits too.** On aarch64 the workspace needs `RUSTFLAGS="-C target-feature=+fp16"` to build
  `gemm-f16`, and bit-exact host tests are ignored there through `#[cfg_attr(target_feature = "fp16", ignore = ...)]`.
  Use the name `fp16`, not LLVM's `fullfp16`, which sets no `cfg`.
- `cargo xtask conformance` and `cargo xtask sim` run one test a CPU and so set `RAYON_NUM_THREADS=1`.

## Miri

`cargo xtask miri` interprets the unit tests in `PROVED` (`xtask/src/miri.rs`) and stops at the first undefined access. A
test that passes on the machine says nothing of that: the compiler may use the broken rule in a later version.

- **New `unsafe` code that keeps a pointer** past the expression that made it needs a unit test there. Stand in for the card with
  plain values, and lend and return them in the order the real code does. A crate whose `unsafe` code cannot run under
  Miri (a foreign function, a mapped file) is in `NOT_PROVED` with the reason.
- **Each test runs under Stacked Borrows and under Tree Borrows,** as neither accepts all that the other does, and with
  eight seeds, which order the threads differently.
- **Keep such a test small:** Miri is hundreds of times slower than the machine. Use fewer rounds under `cfg!(miri)`.
- Its toolchain is a dated nightly, pinned in `PINS.toml` and used for nothing else. The task prints the `rustup` line that
  installs it. The firmware an embedding crate builds is still built by the workspace's toolchain.

## Forked children

ttsim ends the process on any contract violation, and is a singleton. Simulator and silicon gates therefore do their
device work in `tt_ttsim::fork_scope`. A child gets one thread but every lock and pool as they stood.

- **rayon:** the child runs in a fresh pool with the forking thread as worker 0. The inherited pool has no threads.
- **Locks held by other parent threads stay held for ever in the child.** Wrap library work in the parent that may
  overlap another test's fork in `outside_fork`: a burn-flex reference, or a plan or program of `tt-kernels`, whose caches
  and settings are behind locks. Do not hold `stdout`'s or `stderr`'s lock while calling it; `fork_scope` takes both for
  the fork. Under `cargo xtask sim` a test shares its process with no other.
- **The standard library's thread-start lock** cannot be held off, so each child first starts a probe thread. If that
  does not run in 5 s the child exits with 102 and the parent forks again, 20 times at most (`ForkError::Inherited`).
- **A child that hangs** is sent `SIGABRT` after `TT_FORK_TIMEOUT_SECS` (default 3,600; 0 waits for ever) and reported
  as `ForkError::TimedOut`.
- **To find what it waited for:** run under `ulimit -c unlimited`, let it abort (or send the child `SIGABRT`), and
  open the core with `gdb -batch -ex "thread apply all bt" <binary> <core>`. `ptrace_scope` keeps gdb from attaching
  to a live test.
