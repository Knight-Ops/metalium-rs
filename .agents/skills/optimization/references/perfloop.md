# The loop tool and its verification protocol

`scripts/perfloop.py` runs every silicon measurement of an optimization loop and keeps its ledger. One workload is one
directory with a `loop.toml` (the bench filter, configurations, floors, probes, op classes, gate sets); the tool appends
every run to its `runs.tsv` and every dossier to its `dossiers.tsv`. Workloads: `workloads/inkling`, `workloads/qwen4`.
A new workload is a new directory; the script stays generic. Extend the tool or `loop.toml` instead of writing one-off
shell scripts.

```bash
L="python3 -I .agents/skills/optimization/scripts/perfloop.py --loop .agents/skills/optimization/workloads/<name>"
$L status                                                   # the last runs and dossiers
$L abba <label> --a "<control env>" --b "<candidate env>"   # B A, then A B only near a line
$L run <label> [--config C] [--env K=V] [--profile]
$L dossier <label>                                          # the stall-dossier probe bundle, then fw-size
$L reduce-profile <profile dir>/chip0                       # op classes and structural counters, no cards
$L gates light|slice|full [--only NAME]
$L fw-size
```

Run it from the root of the checkout under test. It builds that tree at every run: never edit the tree while its runs
are going. It holds the shared card lock for the whole command, pins the measured block choices (`TT_BLOCK_CHOICES`, so
both arms run the same blocks) and resets the cards before the first run and after a failure. A command whose
configurations all name one card (`cards = [N]`) holds and resets only that card, beside another job on the other card;
after it, two-card work needs `tt-lock.sh all cargo xtask card-reset` first, which resets both in one call. Outside the
tool take the lock with `/mnt/nvme/tt-lock.sh 0|1|all <cmd>`; `cargo xtask silicon|bench` refuse to run without it.

## Protocol

Verification, not implementation, sets the cycle time, so spend card time where it decides something.

- **Screen before building.** A predicted gain that comes from removing ops gets a card A/B first: the per-op cost in the
  plan's model is a fit, not a measured saving.
- **Batch.** A slice may carry several items, each behind its own temporary knob and with its own structural gate. Read
  all the structural gates from one count or profile run, then run one ABBA with everything on against everything off.
  Leave-one-out only for an item whose gate failed, or when the batch misses its summed prediction.
- **Screen on one card or a few layers, confirm on the target.** A screen measures per-card work: ops, barriers,
  dispatch, attention, norms, trace size. It cannot measure the exchange between cards, how experts are split, BFP8
  expert products, or memory fit. A screen within 0.5 points of a line is confirmed on the target before it decides.
- **B A first.** `abba` stops after B A when the delta is at least `ab_margin_ms` from both lines. One run an arm is
  enough when the predicted effect is far above the ~1% noise.
- **Measure prefill and decode in the same runs** (`TT_GEN_PREFILLS`).
- **Check that a configuration fits** with `cargo xtask plan` (dummy cards, no hardware) before sending it to a card.
- **Keep the queue short and the card busy:** prepare the next change in another worktree while one measures.

## Gate sets

- **`light`**, each kept change: the op's own `stepNNN` gate (ttsim first for new mover or firmware behaviour, then card
  0), the ABBA, and the unit tests it touches.
- **`slice`**, each landed slice. Add with `gates full --only`: conformance when `burn-tt` ops or routing change,
  `step12_mnist` for arithmetic or execution order, the serving gate for `tt-serve` or the traced generator.
- **`full`**, daily and before a merge.

Model gates run alone on the host (memory). Gates run without `--include-ignored`.
