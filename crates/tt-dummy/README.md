# tt-dummy

A dummy Blackhole that executes nothing, for working on a model's trace structure without a card. A traced build runs
against it exactly as against silicon (the same op stream, entries, programs, program-cache refusals and trace digests)
and finishes in about a minute for a few layers, because lists "complete" as they are queued and GDDR writes are dropped.
**Development only** (`DEV_ONLY` in `xtask/src/ship.rs`).

It answers: how many ops, entries, programs and bytes does this change make, and does the capture fit? It cannot answer
whether a value is right, and its times are estimates.

## Running a plan

```bash
TT_QWEN4_LAYERS=4 cargo xtask plan --filter qwen4_traced_generation                      # one card
TT_QWEN4_LAYERS=4 TT_TOPOLOGY=tp:0,1 cargo xtask plan --filter qwen4_traced_generation   # two
cargo xtask plan-diff target/plan/<before> target/plan/<after>                           # op by op
```

| Command | What it does |
|---|---|
| `plan` | Runs one test of `crates/tt-tests/tests/plan_models.rs` and writes `target/plan/<run>/` |
| `plan-diff` | The ops whose entries, programs or bytes changed between two plans, then the totals |
| `plan-budget` | Checks each trace's size against `xtask/trace-budgets.tsv`; exits non-zero when one has grown past its limit |
| `plan-fit` | Fits the cost estimate to a card's profile of the same build |
| `plan-estimate` | Prices finished plans side by side with such a fit |
| `plan-score` | Compares a plan's estimates with a profile, by trace and class |

`--help` on each has the options. A plan test is named after the silicon benchmark it mirrors, stops after the build, and
is never compiled into a silicon build.

**Pin the block choices.** Products are blocked by measurement on a card, which a dummy cannot do, so measurement is off
here (`Session::set_measurement(false)`) and `plan` copies the block file that the newest card run of the same test used.
Give another with `--blocks <file>`. With `--blocks none`, every product runs the default block and is listed as an
unanswered question.

## What a plan contains

- `plan.json`: the test, commit, fixture, block file, unanswered questions and each trace's totals.
- `<trace>.json`: the trace's digest, ops, entries, bytes, program-cache use, barriers and notes (each capture the build
  met refused and how it retried); a footprint for each unit; and one row an op, keyed as the profile mode's `ops.tsv`.

**`est_us` is a model, not a measurement.** It adds a price for each entry on the op's busiest unit, by core and kind, to
the bytes moved and the arithmetic at the card's peak. `tt_tests::plan::CostModel` holds the prices and says which
profile each came from; `TT_PLAN_COST=<file>` uses a fit instead. Compare estimates only between plans that name the same
model, and see [profiling.md](../../docs/learnings/profiling.md) for where the model has been wrong.

## The card it pretends to be

A JSON fixture of ARC telemetry for each card, and the Ethernet cables between them (`TT_DUMMY_FIXTURE`,
`plan --fixture`). The default, `fixtures/p150-dev.json`, is two p150a cards with 120 compute tiles each and two cables;
which endpoint each cable meets on the second card is a guess. This test dumps the real cards, read-only:

```bash
cargo xtask silicon --release --device all --include-ignored --filter silicon_dump_dummy_fixture
```

The dummy reports `is_simulated() == false`, so the host takes the silicon path throughout.

## How it answers

`src/transport.rs` keeps the words the host writes to each tile and drops GDDR, which reads as zeros. `src/rules/` answers
what firmware would: movers and roles start and acknowledge runs, queued lists finish, credits land, the ARC publishes
its telemetry, and Ethernet links come up and pair. A poll that no rule answers fails after 200,000 reads, naming the
word and the tile: add the firmware's reply to the rules.

## Hazards

- **Every value is garbage.** Code that decides from a downloaded value builds something else here than on a card.
- **Lists finish at once.** An eager list may take another ring position than on a card. Captured streams are recorded on
  the host and are not affected.
- **Compare pinned builds only.** A card that measures blocks during its build leaves traces and programs behind; a pinned
  plan does not.
- **A profiled card build differs slightly.** Its stamps change which barriers merge, so `plan-fit` joins ops by sequence
  and not by index.
- Not modelled: a mesh served as one device (`Topology::Cards`), replays and generation, and the profile mode
  (`TT_PROFILE` is refused).

## Test

```bash
cargo test -p tt-dummy
```

To check the dummy against a card, run the same gate on silicon with `TT_PROBE_TRACE_DIGEST=1` and
`TT_BLOCK_CHOICES=<the plan's blocks.tsv>`, and compare the digests with `plan.json`: they should be equal.
