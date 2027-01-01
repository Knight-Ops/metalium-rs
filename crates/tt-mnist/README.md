# tt-mnist

Trains a small Burn model on a Blackhole card from one self-contained binary: an MLP or CNN on MNIST, or a tiny
transformer on synthetic sequences. The firmware (`tt-firmware-images`) and the dataset (compressed by `build.rs`) are
inside the binary, so the target machine needs only the card and the `tenstorrent` kernel driver (ioctl API 2).

The models are ordinary Burn modules, trained with Burn's autodiff and SGD. They exercise `burn-tt` as any Burn
application would. Forward and backward passes, cross-entropy and the updates run on the card, with weights, activations
and gradients in its GDDR6.

## Build

The build script embeds MNIST and panics without it, which also breaks a workspace `cargo build` or `cargo test`. Fetch it
first (pinned by hash in `PINS.toml`):

```sh
cargo xtask fetch-mnist
cargo build --release -p tt-mnist
```

For a static binary that runs on any x86-64 Linux:

```sh
rustup target add x86_64-unknown-linux-musl
cargo build --release -p tt-mnist --target x86_64-unknown-linux-musl
```

## Run

```sh
tt-mnist --host                                       # one epoch on card 0, then the same on the CPU
tt-mnist --model cnn --bf16 --steps 100
tt-mnist --model transformer
tt-mnist --infer --trace --batch 64
tt-mnist --data-parallel 0,1 --ethernet --resident-data
```

| Model (`--model`) | Shape | Training |
|---|---|---|
| `mnist` (default) | MLP 784-512-256-10; `--hidden` and `--activation` change it | batch 64, SGD 0.1 |
| `cnn` | Conv2D 1→8 (5×5, stride 4), ReLU, average pool 2×2, Linear 72→10; 938 parameters | the same |
| `transformer` | embedding, one pre-norm encoder layer, Linear head; vocabulary 64, width 64, 2 heads | 4 sequences of 32, SGD 0.05; `--steps` defaults to 50; always runs burn-flex beside the card |

| Flag | Meaning |
|---|---|
| `--card N` | `/dev/tenstorrent/N` (default 0) |
| `--tiles T` | Tensix tiles to compute on, or `all` (default) |
| `--epochs E`, `--steps S` | passes over the 60,000 images (default 1); stop after `S` steps |
| `--host` | also train on the CPU (burn-flex) from the same weights, and compare the loss curves |
| `--hidden H1,H2` | the MLP's hidden sizes (default `512,256`) |
| `--activation A` | the MLP's activation: `relu` (default), `leaky-relu`, `gelu`, `tanh`, `sigmoid`, `silu`, `hard-sigmoid` |
| `--eager` | train op by op instead of from a hardware trace |
| `--train-trace` | ask for the trace where it is not the default |
| `--bf16` | parameters, data and activations in BF16; the loss stays F32. MNIST models on one card |
| `--fusion` | Burn kernel fusion (`burn_tt::Tt`), traced or not, with the bits of a run without it. Gates: `step484_fusion_training` and `step490_traced_fused_training`, smaller networks |
| `--adam` | Adam, its learning rate falling linearly from 0.001 to 0 over the run, instead of SGD at 0.1; not with `--data-parallel` |
| `--resident-data` | keep the training set on the card and write only row indices each step |
| `--data-parallel 0,1` | a replica on each card ([below](#two-cards)) |
| `--ethernet` | with `--data-parallel`, on two cards: exchange gradients over Ethernet |
| `--cards 0,1` | one device over several cards ([below](#two-cards)) |
| `--infer` | the forward pass over the test set, untrained weights, `--passes P` times (default 3) |
| `--trace`, `--batch B` | with `--infer`: replay one captured pass for each batch; batch size (default 64) |

The binary ignores `TT_TILES` and `TT_TOPOLOGY`; use the flags. It prints the loss every 100 steps, then the time a step,
where the host's time went, test accuracy, and the tensor data that crossed PCIe.

**Traced training** (`burn_tt::TracedTrainingStep`) is the default on one card: the first steps run op by op (two, or
more with `--fusion`), the next is captured, and the later ones replay it with new inputs. The first steps are slow because they build the
programs and time each product's block choice on the card. With `--adam` the learning rate and Adam's bias corrections are
others in every step, and each replay is given its own ([traced execution](../../docs/guide/traced-execution.md#training)).

**Resident data** (`burn_tt::resident`) holds about 200 MB a card and needs a trace. A step then writes 256 bytes of
indices instead of a 200 KB batch. It is refused above 512 MiB or half the free GDDR. MNIST models only.

## Two cards

[Two cards](../../docs/guide/multi-card.md) explains the mechanisms and their rules.

**`--data-parallel 0,1`** trains a replica on each card, each on its own 64 images a step, and averages the gradients in
card order. MLP and transformer, F32 only: `--bf16`, `--fusion`, `--infer`, `--model cnn` and `--cards` are refused.

- Without `--ethernet`, gradients go through the host, and a step is two traces a card (forward and backward; fold and
  update). More than two cards are accepted.
- With `--ethernet`, the cards exchange gradients themselves and a step is one trace a card. The bits are the same.
- With `--host`, burn-flex runs the same data-parallel steps: same shards, same fold order.

A two-card step is a step on 128 images, so its losses are not those of a one-card run.

**`--cards 0,1`** makes several cabled cards one Burn device (`Topology::Cards`). Tensors stay on chip 0, only matmuls are
split, and each card uses one tile, so it is much slower than one card. It exists to test distributed products. It
trains op by op, and `--tiles` and `--bf16` are refused.

## What to expect

- Current times against burn-flex, on one card and two: [performance scoreboard](../../docs/learnings/performance-scoreboard.md).
  Reproduce the two-card rows with `cargo xtask bench --device all --filter bench_data_parallel`, and
  the one-card rows with `cargo xtask bench --filter bench_training`, which also checks at least 90% test accuracy
  for the MLP after an epoch.
- Loss curves follow the CPU's closely but not bit for bit: products take TF32 operands and accumulate in F32. The
  bit-exact reference is the golden curve of `step12_mnist`.
- The CNN is a small example of learning with convolutions, not a better classifier: about 79% after an epoch, on the
  card and on burn-flex alike.
- Do not run another job on the same card at the same time: clocks and tile state belong to the whole chip.

## Library

The gates in `tt-tests` share these modules:

| Module | Contents |
|---|---|
| `cnn`, `transformer` | the two models, their fixed initial weights and training loops |
| `dp` | data-parallel training: `replicate`, `all_reduce_grads`, `step`, and the traced steps `TracedDp` (host) and `TracedDpMesh` (Ethernet), `TracedReplicas` being either |
| `trace` | `Trained`, a model and its optimizer as the state of a traced step; a module's parameters and their updates, for the data-parallel ones. These and `dp` train on `Autodiff` over `TtBackend` or `Tt` (`burn_tt::NativeBackend`); the binary's `--data-parallel` uses the first |
| `precision` | an MLP whose weights and activations take a storage format by name (`burn_tt::storage::NativeStoragePolicy`); see the module's example and [storage formats](../../docs/guide/storage-formats.md) |

The binary's own are `cli` (the flags), `train`, `train_traced` and `train_dp` (one card, one card from a trace, several),
`infer`, and `transformer_bench`, which runs burn-flex beside the card.

`cnn::Cnn::forward_with_precision` takes the same policies. Parameters, gradients and optimizer state stay F32; the policy
stores working copies in BFP2, BFP4 or BFP8. The binary has no flag for it.

## Gates

| Gate | Covers |
|---|---|
| `step12_mnist` | the MLP against its golden loss curve; the `Topology::Cards` runs |
| `step59_burn_transformer`, `step89_mnist_cnn`, `step96_mixed_bfp_mnist` | the other models and storage policies, eager and traced |
| `step294_dp_mnist`, `step295_dp_traced`, `step296_dp_ethernet` | data-parallel training against the host's fold, traced against eager, Ethernet against host |
| `step300_resident_batch` | a batch selected on the card is the written one |
| `tests/dp_flex.rs` | replicas and the fold, on burn-flex alone |

The model-scale gates run only on silicon (`cargo xtask silicon`).
