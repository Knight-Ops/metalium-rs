# Profiling: where does the time go?

For anyone whose model or op runs slower than it should: how to record a profile, how to ask it questions, how to read
the answers, and what they cannot tell. Profiling is one mode of the stack ([ADR
0002](../adr/0002-profiling-is-one-switchable-mode-and-costs-nothing-unless-built-in.md)). Extend it when a question
comes up again; do not write a timer for one benchmark.

Words used here: a **unit** is one Tensix tile (up to 120 a card), and an op ends when its slowest unit does. A
**trace** is a recorded list of ops, and running it is a **replay**. The **mover** is a unit's RISC-V B, which reads
data by stepping through a list of **entries**; a **record** is an entry that expands into many moves.

## Record and ask

```bash
cargo xtask bench --release --profile --device 0 --filter <benchmark>   # record, on a card

cargo xtask profile ls                                    # which profiles there are, and what each covers
cargo xtask profile show latest                           # where the time went, trace by trace
cargo xtask profile top latest --trace Step               # which kinds of op took the most
cargo xtask profile op latest float_matmul --trace Step   # everything about one op
cargo xtask profile rows latest ops --columns             # any file, by column name
```

`--profile` compiles the stamping into the firmware (`tt-tests/profile`) and sets `TT_PROFILE` for each test. It works
with `cargo xtask silicon` too. An ordinary build pays nothing and refuses `TT_PROFILE`. Results go to
`target/silicon/profile/<run>/<test>/chip<N>/`. Asking needs no card and changes nothing. `latest` may be a run's
number or a path, and `--trace` takes any part of a name that only one trace has. Each command has examples under
`--help`.

| Question | Ask (after `cargo xtask`) |
|---|---|
| What takes the time? | `profile show latest`, then `profile top latest --trace <t>` |
| Which part of the model? | `profile top latest --trace <t> --by section` (recorded with `TT_SECTIONS=1`) |
| Which ops are furthest from their best time? | `profile top latest --trace <t> --by op --sort lost_us` |
| Which ops leave the card idle? | `profile top latest --trace <t> --by op --sort idle_pct` |
| Which unit held an op up? | `profile rows latest skew --trace <t> --where index=<op> --sort work_us` |
| What was the mover doing? | `profile rows latest waits --trace <t> --sort busy_us --cols index,busy_us,room_us,land_us,label` |
| Which ops make small reads? | `profile top latest --trace <t> --sort reads_to_64` |
| Does one memory channel do the work? | `profile rows latest channels --trace <t> --where index=<op> --sort span_mb` |
| Which ops read the same bytes again? | `profile top latest --trace <t> --sort read_again_bytes` |
| What happens before each replay? | `profile rows latest replays --trace <t> --cols replay,lead_us,wall_us,host_records_us,reloads` |
| Where is time nobody can explain? | `profile top latest --trace <t> --sort part_unexplained_us` |
| What changed between two runs? | `profile-diff <profile A> <profile B>` |

## Before trusting an answer

- **Check the coverage.** Stamps of a long trace do not fit a unit's buffer, so each replay stamps a *window* of at
  most 30 ops and the next replay the next window. Each answer says how much was timed. After `WARNING: partial`,
  shares are of the timed ops and totals must not be compared with another profile's. Record more replays, or start
  the windows at the ops you want (`TT_PROFILE_FROM`).
- **A profiled run's wall time is not a timing.** Reading stamps back takes 14 to 284 ms a replay, by the ops in the
  window. A speed or a gain comes from a run without `--profile`. The times of single ops are the card's own.
- **Ops too big for the buffer are timed whole**, by their barriers. `ops.tsv` marks them `whole` in `timed`: they
  have a length but no parts. They are often the costliest ops.
- **The profile image costs the mover about 20 cycles an entry**, so ops bound by entries read 8-10% slow.
- **An op's row is a run of Burn ops between two barriers.** Its label joins their names.

## The files

`summary.md` is the full report and `trace.json` opens in Perfetto. The rest are tables, one line an op (or as named):

| File | Holds |
|---|---|
| `ops.tsv` | each op's span, its parts, traffic, best possible time, idle units, entries by kind |
| `skew.tsv` | each unit of an op: work, wait, bytes by channel |
| `waits.tsv` | what the mover did, on the slowest unit and on the mean of all |
| `channels.tsv` | reads by memory channel and NoC port |
| `tails.tsv` | reads in eighths of an op's span, and the capacity left once units finish |
| `replays.tsv` | each replay: its wall, the wait before it, the host's steps, programs put back |
| `stamps.tsv` | one stretch of raw stamps a trace, to check a reader without a new run |
| `pipeline.tsv`, `nc.tsv` | with `TT_PROFILE_DETAIL=pipeline`: each streamed batch on each unit; the writer core's time |
| `entries.tsv` | with `TT_PROFILE_DETAIL=full`: unit 0's entries by kind |
| `release.tsv` | with `TT_PROFILE_DETAIL=release`: each barrier's release taken apart |
| `counters.tsv` | with `TT_PROFILE_COUNTERS`: hardware counters by unit |

Settings, all read when a device attaches ([configuration](../guide/configuration.md)):

| Variable | Default | Effect |
|---|---|---|
| `TT_PROFILE_DETAIL` | ops | `pipeline`, `full` or `release`, as above. More stamps an op means fewer ops a window |
| `TT_PROFILE_FROM` | first op | where the windows start: an op's index, a label or a section. Ops before it are never stamped |
| `TT_PROFILE_ENTRIES` | off | `1` times every entry by kind, at about 94 cycles an entry: ops bound by entries run up to 50% slower, so take op times from another run |
| `TT_PROFILE_TOTALS` | on | `0` drops the mover's sums, and with them `waits.tsv` |
| `TT_PROFILE_PUSH` | on | `0` drops the math role's push times |
| `TT_PROFILE_COUNTERS` | off | `compute`, `pack`, `unpack` or `noc`, one set a run; with the default or `pipeline` detail only |
| `TT_SECTIONS` | off | `1` names the model's sections, needed for `--by section` and for scaling to the whole model. Fusion stops at section boundaries |

## What the time went on

The parts of an op add up to its span on unit 0. `ops.tsv` has them as `part_<name>_us`.

| Part | The time was spent | What shortens it |
|---|---|---|
| `issue` | issuing reads, each waiting for room in flight | mostly memory: read fewer bytes |
| `land` | waiting for the last reads | the same |
| `slot` | waiting for a free input slot | the kernels are behind |
| `kernels` | waiting for the kernels to finish | math, or fewer launches |
| `writer` | waiting for the writer core | fewer bytes or requests out |
| `credits` | in the pair's other credits | |
| `launch` | starting the op's kernels, once their operands landed | fewer, larger ops; a long one means late reads |
| `trace` | fetching the trace itself | fewer entries |
| `imbalance` | at the barrier, waiting for slower units | a more even deal |
| `release` | at the barrier with nobody late | fewer barriers |
| `barrier` | at the barrier, the two above not told apart | |
| `other_card` | in an exchange, waiting for the other card | |
| `data` | moving data (`full` detail only) | |
| `unexplained` | in no stamp | look at `waits.tsv`; `dropped_us` says how much a lost stamp may account for |

- **Pushing is not computing.** The math role pushes instructions into a queue, and a full queue counts as pushing.
  Near 3.3 cycles a word it ran as fast as the runner can push; far above, the queue was full. Fused code is timed but
  its words are not counted, so it has no rate.
- **The default profile times the math role alone.** When the unpack or pack role is the slow one, the math role only waits, and
  that shows as a long push. `TT_PROFILE_DETAIL=pipeline` has all three roles, a `*` by each that its own pushing binds.
  `TT_PROFILE_COUNTERS=compute` says how long the Matrix Unit was busy and how long it had operands: a low share of both with reads
  done means the unpack role is late. `unpack` says how long that role was held back by a wait.
- **Best possible time** is the largest of the times an op's bytes, reads or products need alone. `best_limit` names
  it, and `lost_us` is the rest. A rate marked `(seen)` is the highest observed so far, not a proven ceiling.

## Is the whole card working?

`summary.md` splits idle unit time by cause, because each has its own cure:

- **the op gave them nothing**: spread it over more units;
- **done before the slowest unit**: deal the work evenly. The report says whether the slowest had more entries, more
  bytes, both or neither. Neither means the same work ran slower, and another deal will not help;
- **waiting for the other card**: a faster exchange.

A product's table shows its block, chunks a job, the modelled time, and two columns on how far to trust the choice.
**Chosen by** is `measured` (timed in this run), `file` (timed earlier), `planner` (the model's pick, as asked),
`planner, not measured` (the run should have measured and did not) or `forced`. **Tied** counts blocks the model gave
the same time, among which it had no reason to choose.

## What the mover was doing

For ops that cut, join and reorder tensors, the mover's work is the op. `waits.tsv` follows the unit that finished
last and gives the mean beside it.

| If most of the time is | Then | And not |
|---|---|---|
| waiting for reads (`land_us`) or for room for more (`room_us`) | memory is behind: fewer bytes, or fewer and larger reads | a faster mover |
| copying or rearranging (`copy_us`, `rearrange_us`, `loops_us`) | the plan makes the mover do what memory or the compute cores could: read into place, transpose while computing | more bandwidth |
| in records or entries (`gather_us`, `select_us`, `indexed_us`, `records_us`, `singles_us`) | too many small moves: merge them | more bandwidth |
| `register_us` | the NoC has not taken the last request yet | fewer instructions in the mover |
| `credits_us` | the unit before is late | a change to this unit's list |
| `compute_us`, `packed_us` | the kernels are behind: look at the block and the launches | any change to the mover |
| `written_us` | writing back is behind | any change to the reads |

- **An entry's cost hardly depends on its size.** 64 bytes and 4 KiB cost the mover the same, so count requests first.
  `waits.tsv` has the slowest unit's reads by size, L1 moves, copies and credits. Many small reads that never wait for
  room are the mover's cost; tile reads that do wait are the memory's. 120 units reading 64 bytes each get about 45
  GB/s whatever the software does.
- **"What an entry costs B, measured"** in the summary gives cycles an entry and a move, by kind. A record whose move
  costs as much as a plain read saves list entries, not work. Typical costs are in the [operating
  notes](silicon-operating-notes.md#the-movers-per-entry-costs).
- **A tile the mover transposes or fills value by value takes about 8 us**, as long as about 50 plain reads take the
  mover.
- **`hidden_us`** is the part of `busy_us` the mover ran while the barrier before was still closed (split-phase
  barriers), so the op's span did not pay for it. Near `busy_us`: making the mover's work cheaper saves nothing. Near
  zero: all of it is on the critical path; find the entry that needed the release and see whether it can move later.

## Where the traffic comes from

- **Traffic at full speed** is the time a trace's bytes need at 512 GB/s with nothing in the way. A target below it
  needs fewer bytes, not a faster kernel.
- **A second read** is a byte one op fetches more than once. In a product, rows that several units need are read again
  by design. In an op that only moves data nothing needs it, and the report warns past four times. The usual cause is
  the order of steps in the model: reshape and then swap is a view as long as nothing computes in between, so put the
  swap before the first cast or norm.
- **"Who reads back what who wrote"** names pairs of ops. A write is saved only if *every* op that reads it stops
  reading it from memory.
- **One channel doing the work** usually means many units read the same address, such as one row of padding. The
  report counts different addresses, which shows it when bytes do not.
- **Rows chosen on the card** (a token's experts) have no known address. They are listed apart, as upper bounds.

## Between two replays

The host may have to put back programs that another trace pushed out of a unit's program store. `replays.tsv` and the
summary give the host's time by step, with the card idle or running, and the summary says which op needed a program
and what displaced it. The host reuses what it worked out before: a unit's programs are *kept* (the store is as this
trace left it), *moved* (as another trace left it before) or *walked* one by one, which is the slow way. Many
`units_walked` after the first replays means that something else changes the store: an eager op, a capture, or a trace
that rarely runs before this one. `TT_CHECK_REPLAY_RECORDS=1` checks each reuse against a walk.

A capture refused for room says who holds the store and why no segment was begun; the cures are in [traced
execution](../guide/traced-execution.md#what-a-capture-refuses).

## From four layers to forty

Some ops run once a layer and others once a chunk, and a short run makes them look alike. Models open a section for
each layer, with its kind and how many of it the run and the whole model have. With `TT_SECTIONS=1` the report scales
each op by its kind ("scaled to the whole model"). Without sections the table is left out.

## Comparing two profiles

`cargo xtask profile-diff <A> <B>` matches traces op by op, including one op in place of several, and says where the
difference sits: in the replay, in the wait before it, or `not explained` where the two runs did not time the same
ops. Joining ops often costs more than it saves in one of two places it shows: more bytes read again, or larger
programs that no longer fit beside other traces'.

## Plans: counting without a card

A plan builds a model's traces on dummy cards and lists what each op would read, write and compute. Counts are exact.
Times are a model's.

```bash
cargo xtask plan --filter <test> --run <name>          # a test of crates/tt-tests/tests/plan_models.rs
cargo xtask plan --show target/plan/<name>             # its summary again
cargo xtask plan-diff target/plan/<a> target/plan/<b>  # two plans, op by op
cargo xtask plan-score --plan <dir> --profile <dir>    # how far its times are from a card, by class of op
cargo xtask plan-score --misses                        # changes that past estimates got wrong
cargo xtask plan-fit --plan <dir> --profile <dir>      # fit a cost model to a profile (`TT_PLAN_COST` uses it)
```

- `--blocks` pins the products' blocks to a card run's choices. A product listed as unanswered took the planner's
  block and may differ on a card.
- For a chunk trace a plan prints its streams' bytes a row, the GDDR left, and the largest chunk that fits. Streams
  grow with a chunk's rows; weights and caches do not. For the whole model use the room the whole model leaves.

**The cost model** (`tt_tests::plan::CostModel::prior`) prices an op as the longest of its busiest unit's entries, its
bytes and its arithmetic, plus a constant. Main prices: a GDDR read 0.309 us (0.160 the mover's, 0.149 waiting for
room), an L1 move 0.293, a record's step 0.20, a write 0.218, a KB of card traffic 0.0019, a tile transposed or filled
by the mover 7.7-8.7. On the profile it was fitted to (Qwen4, four layers, `1797911835`) it gives a 1,024-row chunk
within 0.2% and a decode step within 1%.

- **It predicts changes less well than totals.** Of a held-out change that measured -0.31%, it says -0.9%. `plan-score
  --misses` keeps such cases, and a new model must come nearer on them. `--set b.read=0.16,...` tries other prices,
  and `--model-of <plan>` scores an older plan with a newer one's model.
- **Price entries, not bytes.** Moving a tensor from GDDR to L1 with the same entries pays about 0.5 ms a GB.
- **A dropped barrier saves about 1 us**, not the time shown at it: that time is mostly waiting for the slowest unit,
  which a merged run still pays.
- **A saving below a few percent needs a card.** Screen it with an A/B before building.

## What none of this can see

- **Inside the compute cores.** The profile knows when a kernel began and ended, not whether the engine computed or
  stalled. Hardware counters answer part of it. `compute` gives the Matrix Unit's busy share, whether math had its
  operands, and how often T1 was held back; `pack` and `unpack` the same around the packer and unpacker; `noc` the
  words and acknowledgements of both NoCs.
  - Math busy a third to a half of the window, with T0 and T2 held back: bound by math, usually the SFPU.
  - Every stage idle and T0 rarely held back: starved of data, so bound by the reader.
  - A processor polling "is it done?" looks busy to the hardware. Such waits have to be stamped by the software that
    waits.
  - The table says how many units were sampled and how many reads lay far from the op. A unit not sampled is missing,
    not idle.
- **A joined op's product alone.** The measured time is the whole op's.
- **Padding.** A padded row has an address like any other.

## Changing the profiler

The code is `tt_kernels::profile_mode` (attribution and the report), `burn_tt::profile` (files and settings),
`tt_kernels::profile` (stamps) and `xtask/src/profile/` (the commands). Two separate readers turn stamps into times,
and the report says how often they disagree: it should be never. Its gate needs a card:

```bash
cargo xtask silicon --release --feature profile --device 0 --filter silicon_profile_mode
```

Lint a firmware change with and without `--features profile`. `cargo xtask pipeline-report` bounds a better deal of a
product's columns from a `pipeline` profile.
