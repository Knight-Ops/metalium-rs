# tt-mnist

Trains a Burn MLP or CNN on MNIST on a Blackhole card, from one self-contained binary. Pure
Rust all the way down: `burn-tt` -> `tt-kernels` -> `tt-device` -> `tt-kmd`, with the
firmware (`tt-firmware-images`) and the dataset (compressed by `build.rs`) embedded.
The target machine needs only the card and the `tenstorrent` kernel driver (ioctl
API 2). No Python, C++ or TT-Metalium.

- **Model:** Burn `nn::Linear` x2 with ReLU (784-128-10), cross-entropy, SGD,
  batch 64, Burn autodiff. Nothing in the model knows about the hardware.
- **On the card:** every matmul (forward and backward), bias adds, ReLU and its
  gradient, bias-gradient sums, SGD updates. Dataset, weights, activations and
  gradients stay resident in GDDR6.
- **On the card:** cross-entropy and its backward pass as native kernels.

## Run

```text
tt-mnist [--model mnist|cnn|transformer] [--card N | --cards 0,1 | --data-parallel 0,1] [--tiles T] [--epochs E] [--steps S] [--host]
```

| Flag | Meaning |
|---|---|
| `--model M` | `mnist` (default), `cnn`, or `transformer`. |
| `--model cnn` | Conv2D 1→8 (5×5, stride 4), ReLU, average pool 2×2, Linear 72→10; 938 parameters. Training/inference and single-card traces share the MLP execution paths. |
| `--model transformer` | A small Burn transformer (embedding, pre-norm encoder layer, Linear head) trained `--steps S` steps (default 50) on one card and on `burn-flex`, printing the time per step of each (and, with `--eager`, burn-tt's per-op report). Takes `--card`, `--tiles` and `--eager`; rejects `--bf16`. |
| `--card N` | Train on `/dev/tenstorrent/N` (default 0). |
| `--cards 0,1` | Several cabled cards as one Burn device (`burn_tt::MeshEngine`). Buffers stay in chip 0's GDDR; matmuls are split by output columns across the cards and tile slots move between their GDDR over Ethernet, with no host staging. Everything else runs on chip 0, one compute tile per card, and the chips are not yet run concurrently, so it is much slower than one card. Cannot combine with `--tiles`. Training uses fresh dispatch (no `--train-trace`); the two- and four-chip reduced-run gates (`step12_mnist`) match the single-card golden loss curve bit for bit. For data-parallel training see `--data-parallel`. |
| `--tiles T` | Compute on `T` Tensix tiles of the card, or `all` (the default). |
| `--data-parallel 0,1` | Data-parallel training: a model replica on each card, each training its own batch of 64 a step, the gradients averaged across the cards in card order (`burn_tt::distributed::all_reduce`, host-staged: downloaded, uploaded to the other card, folded on each card) through `tt_mnist::dp`. Traced by default (two traces a card: forward and backward, then the fold and SGD; `--eager` opts out). F32 for now (no `--bf16`, `--fusion`, transformer). With `--host`, the same data-parallel steps on burn-flex. Gate `step294_dp_mnist` ([plan](../../docs/plans/data-parallel-training.md)). |
| `--resident-data` | Traced MNIST training (one card or `--data-parallel`) reads each batch from the training set kept on the card (`burn_tt::resident`: uploaded once, ~200 MB a card, refused over 512 MiB or half the free GDDR), a step writing its row indices (256 bytes) instead of the batch (200 KB). Opt-in. Gates `step300_resident_batch`, `step294_dp_mnist::resident_batches_train_as_the_written_ones`. |
| `--ethernet` | With `--data-parallel` on two cards: the all-reduce over the cards' Ethernet (`burn_tt::mesh_pair`; each gradient copied card to card as its tiles, no host), and traced as one trace a card. Gate `step296_dp_ethernet`. |
| `--eager` | Train op by op. The default on one card without `--fusion` is a hardware trace (`burn_tt::TracedTrainingStep`): step 0 captured, the steps after it replayed. On every tile it is the fastest way in every mode measured (card 0, 2026-11-09: MNIST 1.31 ms a step against 1.55-1.81 eager and 2.3-2.6 on burn-flex; the transformer 3.75 against 9.42 and 3.9-4.4). The first step costs more (MNIST ~3.4 s): it measures each product's block on the card. `--train-trace` asks for the trace explicitly. |
| `--epochs E` | Passes over the 60 000 training images (default 1). |
| `--steps S` | Stop after `S` steps. |
| `--host` | Also train the same model from the same initial weights on the CPU (`burn-flex`) and compare. |
| `--bf16` | Store single-card MNIST parameters, data and activations in BF16. Matrix accumulation/loss and trace input/output remain F32. Mesh and transformer modes reject this flag. |

The binary does not read `TT_TILES` or `TT_TOPOLOGY`; use the flags. It prints the
loss every 100 steps, then timings, test accuracy and the tensor data that crossed
PCIe.

BF16 is opt-in. Raw storage uses half-sized datums; most arithmetic widens on
Tensix to F32 and rounds ties-even back to BF16 at operation boundaries, with
BF16 subnormals flushed to signed zero on device conversion. The current packed
gather route is slower than TF32 on MNIST's measured forward GEMMs (about
662/81 us versus 94/18 us, one tile, release, both cards). This mode has native
SGD and trace gates; full MNIST BF16 accuracy has not been measured. See
[the implementation record](../../docs/completed-plans/tensix-next-features.md).

## Build

The binary embeds MNIST, so fetch it first (pinned by hash in `PINS.toml`). Without
it the build script panics, which also breaks a plain workspace `cargo build` or
`cargo test`.

```sh
cargo xtask fetch-mnist
cargo build --release -p tt-mnist
```

A static binary that runs on any x86-64 Linux:

```sh
rustup target add x86_64-unknown-linux-musl
cargo build --release -p tt-mnist --target x86_64-unknown-linux-musl
strip -o tt-mnist target/x86_64-unknown-linux-musl/release/tt-mnist
```

## Gotchas

- Card arithmetic is TF32 operands (`SrcRoute::Tf32FromFp32`, `Fidelity::HiFi4`)
  with FP32 accumulation, so loss curves match the host closely, not bit for bit.
  The bit-exact reference is `tt-tests`' `step12_mnist` golden.
- Do not run another compute process on the same card at the same time: the busy
  operating point and tile state are chip-wide (`tt_device::PowerPolicy`).


## Convolutional MNIST

```sh
cargo run --release -p tt-mnist -- --model cnn --card 0 --epochs 1 --host
cargo run --release -p tt-mnist -- --model cnn --card 0 --bf16 --train-trace --steps 100
cargo run --release -p tt-mnist -- --model cnn --card 0 --infer --trace --batch 64
```

The CNN takes the same normalized 28×28 dataset rows and reshapes them to NCHW.
Its convolution, pooling, classifier, backward passes and SGD updates run
natively. F32 and BF16 parameters use F32 cross-entropy loss. The deterministic
initial values also feed the optional Flex comparison. `--hidden` and
`--activation` configure only the MLP; the CNN architecture uses ReLU. Mesh
training uses fresh dispatch; hardware traces require one card.

`step89_mnist_cnn` checks actual MNIST learning, convolution weight updates,
scalar-only per-step downloads, and changed-batch training replay against fresh
execution with one/two Tensix tiles. The full-epoch accuracy/timing gate is
explicitly ignored in smoke and runs through the isolated runner:

```sh
cargo xtask silicon --release --device 0 --include-ignored --timeout-secs 900 \
  --filter convolutional_mnist_full_epoch_accuracy_and_timing
```


Initial one-epoch F32 result: **78.60%** on all 10,000 test images, versus Flex
78.66% from identical weights (59,968 training images, 937 steps;
run `1791252065`). This compact model is a learning/residency example, not an
accuracy improvement over the MLP. Fresh native dispatch measured 226.410 ms/step
versus Flex 1.040 ms/step, including preload and scalar loss reads in a single
release run with concurrent host regression/build work. It is not a controlled
median comparison; bounded staging and descriptor construction still need
performance work. F32/BF16 single-card replay correctness is validated separately.

## Named BFP precision policies

The library provides `precision::Mlp` (784→16→10) and
`cnn::Cnn::forward_with_precision` for shared model code that selects storage
at named weights and activation boundaries. Use
`burn_tt::storage::NativeStoragePolicy` on the native backend and explicitly
select `F32Policy` on ordinary backends. This is a library API; the CLI has no
BFP policy flag. Compiled examples live in [`src/precision.rs`](src/precision.rs).

Parameters remain F32 masters; policy casts create compressed working tensors.
F32 biases promote binary results, and sensitive loss inputs explicitly use
F32. Gradients and optimizer state remain F32. Step96 checks four policies using
BFP2/BFP4/BFP8/F32 on actual MNIST data, native gradients, parameter updates,
no intermediate downloads and changed-input replay on both cards. The small
four-image/four-step accuracy observations are diagnostics, not held-out
accuracy or convergence measurements; existing F32 goldens are unchanged.
See [the storage contract](../../docs/completed-plans/mixed-bfp-storage.md) and
[recorded accuracy and performance](../../docs/learnings/performance-log.md).
