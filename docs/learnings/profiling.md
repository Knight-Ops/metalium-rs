# Where does the time go?

This guide is for anyone who has a model that runs slower than it should and wants to know why. Each section starts
from a question, says what the tools can answer, how to ask, and what they cannot tell you.

## Start here

Record a profile on a card, then ask it questions. Asking needs no card, takes under a second and changes nothing.

```bash
cargo xtask bench --release --profile --device 0 --filter <benchmark>   # record

cargo xtask profile ls                                    # which profiles are here, and what each covers
cargo xtask profile show latest                           # where the time went, trace by trace
cargo xtask profile top latest --trace Step               # which kinds of op took the most
cargo xtask profile op latest float_matmul --trace Step   # everything about one of them
```

`latest` can also be a run's number from `ls`, or a path to any folder that holds a profile. `Step` stands for the name of a
trace, or a part of it that no other trace has. Every command has an example under `--help`.

Each answer begins with how much of the trace was timed. If it says `WARNING: partial`, the shares are of the timed ops only.

For anything else, `profile rows` filters and sorts any of the profile's files by column name, so there is no need for `awk`:

```bash
cargo xtask profile rows latest ops --columns             # what can be asked of ops.tsv
cargo xtask profile rows latest ops --trace Step --where 'label~matmul' --cols index,span_us,gbps --sort gbps
```

These commands answer the questions below. Each section says more about how to read the answer.

| question | ask |
|---|---|
| What takes the time? | `profile show latest`, then `profile top latest --trace <t>` |
| Which part of the model takes it? | `profile top latest --trace <t> --by section` (a run with `TT_SECTIONS=1`) |
| Which ops are furthest from their best time? | `profile top latest --trace <t> --by op --sort lost_us` |
| Which ops leave the chip idle? | `profile top latest --trace <t> --by op --sort idle_pct` |
| Which unit held an op up? | `profile rows latest skew --trace <t> --where index=<op> --sort work_us` |
| Which ops make the most small reads? | `profile top latest --trace <t> --sort reads_to_64` |
| What was the data mover doing? | `profile rows latest waits --trace <t> --sort busy_us --cols index,busy_us,room_us,land_us,label` |
| Does one memory channel do all the work? | `profile rows latest channels --trace <t> --where index=<op> --sort span_mb` |
| Which ops read the same bytes again? | `profile top latest --trace <t> --sort read_again_bytes` |
| What happens before each replay? | `profile rows latest replays --trace <t> --cols replay,lead_us,wall_us,host_records_us,reloads` |
| Where is the time nobody can explain? | `profile top latest --trace <t> --sort part_unexplained_us` |
| What changed between two runs? | `profile-diff <profile A> <profile B>` |

Put `cargo xtask` before each. `summary.md`, in the profile's folder, has every table this guide mentions, and `trace.json`
opens in Perfetto or Chrome's trace viewer.

## The two tools

**A profile** is measured. It runs the model on a card and records how long each operation (op) took and what the card
was doing meanwhile.

```bash
cargo xtask bench --release --profile --device 0 --filter <benchmark>
```

The result is a folder under `target/silicon/profile/`, which `cargo xtask profile` reads. `summary.md` is the full report and
`ops.tsv` has every op on one line.
Recording is compiled in only by `--profile`, so ordinary runs pay nothing for it.

**A plan** is counted, not measured. It builds the same work without a card and lists what each op would read, write and
compute, with an estimate of its time. Counts are exact; times are estimates.

```bash
cargo xtask plan --filter <benchmark> --run <name>
cargo xtask plan --show target/plan/<name>        # print its summary again
```

A few words used below:

- **Unit:** one of the card's worker tiles. A card here has 120. An op is finished when its slowest unit is.
- **Trace:** a recorded list of ops that the card runs by itself. Running it once is a **replay**.
- **Mover:** the small processor in each unit that fetches and stores data by stepping through a list of **entries**.
- **Tile:** a 32 by 32 block of numbers, the size the card computes in.
- **Channel:** one of the eight independent parts of the card's memory.

**Check coverage first.** A long trace does not fit the recording buffer, so each replay records a stretch of it. Every
report says how many ops were covered. Shares are of the covered time. Never compare the totals of two
profiles that covered different ops; run more replays, or use the comparison below.

Each trace's section of `summary.md` begins with its coverage: how many ops, and how many milliseconds of a replay on the
card. Coverage falls as chunks grow. A replay records one stretch, so a trace of more ops needs more replays for one pass
over them all. At 1,024 rows a chunk took 150 replays a pass, and twelve prefills gave it 97, so only half the trace was
recorded. Count the replays before comparing chunk sizes.

An op can have more stamps than the buffer holds; such ops tend to be the worst ones, because thousands of tiny moves are
what fills the buffer. The profile times such an op whole instead: one replay records only its barriers, which gives
its length but not what it spent it on. The summary names these ops, says on how many units they are too big, and gives
their times; `ops.tsv` marks their rows `whole` in its `timed` column. Before this, such an op went missing with the op
after it. In one example, three ops out of 850 were missing, and one of them was the longest op of the chunk. It belongs
to a step that widens a mask. A fix for that step was expected to save 5.5 ms, from profiles that could not show
this op. On the card it saved 9.4 ms. The mover's own counts (see "What is the data mover doing while an op runs?")
need no stamps, so that table includes these ops too.

**A profile slows the run down.** Recording and reading the stamps back nearly doubled the wall time of the prefill used as
the example here. The times of single ops are still the card's own. To say how fast something is, or how much faster it
became, use a run without `--profile`.

The slowdown is not even, so a profiled wall cannot be corrected by a factor. After each replay the host reads the stamps
back, and that takes 14 to 284 ms per replay of the same prefill chunk, depending on which ops that replay's window
stamped. In one run, the third of three prefills took 600 ms longer than the second only because its windows fell on
costlier ops: the card's time was the same. The summary opens with this read-back by trace, and a profiled bench prints
it beside each prefill line, "(profiled: includes N ms of read-back ...)". A difference between two profiled walls is a
lead to check without the profile, not a finding.

## An example: one chunk of a prefill

The examples below come from one model unless they say otherwise: four layers of Qwen4 reading a prompt of 8,192 tokens, 256
at a time (a chunk). Without a profile a chunk takes 151 ms. It divides like this:

| part of a chunk | ms |
|---|--:|
| the 846 ops the profile timed | 108.8 |
| the rest of the trace: 3 ops never recorded, and gaps | 7.3 |
| the host preparing the next replay while the card is idle | 26.7 |
| left over | 8.0 |

The first three come from the profile and the total from a run without it, so this is a sum that fits and not a measurement.
With chunks of 512 it fits as well. The 108.8 ms divide again:

| what the ops spent it on | ms | section below |
|---|--:|---|
| waiting for data from memory | 38.5 | What takes the time? |
| moving data in ops that compute nothing | 32.7 | Is it doing its work in pieces that are too small? |
| no known cause, in ops that compute | 14.7 | What none of this can see |
| waiting for the kernels to finish | 7.7 | |
| waiting for slower units | 6.1 | Is the whole chip working? |
| everything else | 9.1 | |

## What takes the time?

`summary.md` splits every op's time into named parts: kernels computing, data moving, waiting for the other units, starting
work, reading its own instructions, and so on. Whatever it cannot name is printed as its own line and never spread over the
others.

Three parts are easy to misread:

- **Issuing reads is mostly waiting for memory.** The mover can have only so many reads in flight, so it waits while it issues
  them. In the example this part was 34.2 ms. It follows the bytes an op reads very closely (correlation 0.97) and the number of
  entries hardly at all (0.13). To make it shorter, read less.
- **Pushing is not computing.** The math processor pushes instructions into a queue. When the queue is full the push waits,
  and that wait counts as pushing. A long push time can mean heavy arithmetic or a stalled engine, and the profile cannot
  tell which. A rate in cycles a word helps: near 3.3 the push ran as fast as the runner pushes, far above it the queue was
  full. Fused code (the math role's programs that push by running, the default for long programs) is timed but its words are
  not counted, so its pushing has no rate: the table prints its time apart and draws the rate from the other ops only. Older
  profiles divided all the pushing by the other ops' words. In one Inkling prefill that gave 341 cycles a word, where the ops
  whose words were counted took 72 to 90, and three quarters of the pushing, the fused code's, had no rate at all. In an older
  profile, read the rate only from labels whose words are counted.
- **Data time is the mover's whole stay in a stretch of moves.** It includes waiting for memory and the mover's own work of
  reading its list, which are not separated.
- **The remainder holds what lost stamps covered.** The card's timestamper sometimes repeats or loses a stamp written right
  after another. The time of a phase whose stamp was lost is in no part, so it lands in the remainder. `summary.md` says at
  most how much time that is, and `ops.tsv` gives it per op (`dropped_us`), so a remainder can be checked against it.

## What does a run of four layers say about forty?

Less than it seems. Some ops run once for every layer and others once a chunk, such as building the positions or the final
norm. In a short run both look equally important, but only the first kind grows with the model.

A model says where a layer begins by opening its section, with the kind of layer and how many of that kind the run and the
whole model have. Run with `TT_SECTIONS=1`, and the report then scales each op by its own kind in the table "scaled to the
whole model". Without those sections the table is left out: the tool does not guess from how often an op appears. An op
that appears once may well belong to a layer, if the run has only one layer of that kind.

A plan scales the same way. For the example, with 1 of the model's 10 attention layers and 3 of its 30 others:

| | here, ms at full speed | whole model |
|---|--:|--:|
| attention layers | 12.7 | 126.9 |
| the other layers | 22.0 | 219.6 |
| once a chunk | 5.1 | 5.1 |
| **all** | **39.8** | **351.7** |

So moving the bytes of one chunk of 256 tokens takes the whole model 352 ms on one card, before any other cost. A prompt of 8,192
tokens is 32 chunks: about 11.3 s on one card. With half the layers on each of two cards, working on different chunks at once, it is
about 5.8 s: 33 turns of half that time, since the second card starts one turn late. Work done once a chunk is an eighth of the short
run and 1.5% of the whole model.

## How fast could this op be?

The "best possible time" table sets each op beside the least time its bytes, its reads and its products could take, each
worked out alone. The largest of these is the best possible time, and the report names it. The rest is lost time, whatever
the cause.

Every limit says where its rate comes from. Some were measured as a ceiling. Others are only the highest rate seen so far,
marked `(seen)`: an op that reaches one is as fast as anything we have run, which does not prove it can go no faster.

## Is the whole chip working, or is it waiting for a few cores?

An op that keeps eight units busy holds up the other 112 until it ends. The report adds up that idle time and keeps its three
causes apart, because each has a different cure:

- **waiting for the other card**: needs a faster exchange between the cards;
- **the op gave them nothing**: needs the op spread over more units;
- **done before the slowest unit**: needs the work dealt more evenly.

For the third, the report also says whether the slowest units had more entries, more bytes, both or neither. `neither` means
they did the same work more slowly, so dealing it differently will not help.

In the example a third of the units' time was idle: the 120 units did the work of 80. One running sum used 8 units and took 377
us, with 93% of the chip idle. It took 379 us with twice the rows, on 16 units.

## Is it doing its work in pieces that are too small?

Each piece of work costs a fixed amount to hand over, whatever its size. An op cut into many small pieces can be slow while
no limit is near.

**Small moves.** The report opens with the number of reads and how small they are. In the example: 14.7 million reads a chunk, half
of them of 64 bytes, and 70% of those from just four ops, which gather the inputs of the routed experts. Two different limits can
then apply, and they need different cures:

- **The memory.** Those four ops read 655 times a microsecond, close to the most the card has been seen to serve. A faster mover
  would not help them. Fewer or larger reads would.
- **The mover.** The table "the mover's own work" multiplies each kind of move by its cost. In the 274 ops that only move data it
  explains about 26 of 39 ms, while their bytes need 6. One reshape made 4,864 small copies within each unit's own memory: 1.3 ms
  for bytes worth 0.1.

The same table shows tiles that the mover **rearranges value by value**, to transpose them or to repeat one column across them.
One tile takes about 8 us, as long as 26 plain reads. Two ops that expand a tensor spent 4.2 ms a chunk this way.

**Small jobs.**

The "slowest unit" table shows, for the unit everyone waits for, how many pieces it was handed, how many tile products each
held and how long each took, beside the least time its own bytes, reads and products need. It marks an op `few units`,
`slow units` or both.

The products table then shows how each product was planned: the block it is cut into, the chunks each job runs one after
another, and the time the planner's model expected. Two columns tell you how far to trust the choice:

- **Chosen by** says where the block came from. `measured`: timed on the card in this run. `file`: timed in an earlier run and
  read back. `planner`: the model's pick, as asked. `planner, not measured`: the run was set to measure, but nothing was timed
  for this product. `forced`: somebody set it. A block you believe was measured may not have been, so look here first.
- **Tied** is how many blocks the model gave the same time. The planner had no reason of time to choose among them, and the one
  it took may be the worst of them on a card.

An example from a plan of Qwen4's first four layers. One product is 8 by 256 by 1 tiles and runs on eight units:

| block | chunks a job | modelled us | tied | fewest chunks among the tied |
|---|--:|--:|--:|---|
| 1x3x1 | 86 | 299.6 | 16 | 1x64x1, 4 chunks, 299.6 us |

Sixteen blocks have the same modelled time, because the model charges only for bytes. The planner took one of 86 chunks where
another needs 4. Each of those products took about 400 us on the card, with the work joined to it. *What 4 chunks would take is
open: it has not been run.*

What it cannot tell: how long the product alone took when other work was joined to it. The measured time is the whole op's.

## What is the data mover doing while an op runs?

Many ops compute little or nothing: they cut, join and reorder tensors. Their time is the mover's, and knowing only when
the op began and ended does not say what the mover was busy with. So the mover keeps count itself, on every unit, and the
report has one table that adds up to the ops' whole time, then the ten classes of ops that took the most.

| if most of the time is | then | and not |
|---|---|---|
| waiting for its reads, or for room for more reads | the memory is behind: fewer bytes, or fewer and larger reads | a faster mover |
| copying words, rearranging tiles | the op's plan makes the mover do work the memory or the compute cores could do: read straight into place, or transpose while computing | more bandwidth |
| issuing moves | too many small moves: merge them | more bandwidth |
| finding the command register busy | the network has not taken the last request yet | fewer instructions in the mover |
| waiting for other units | the work is handed from unit to unit, and the one before is late | a change to this unit's list |
| waiting for the compute cores, or for a result slot they have not packed yet | the mover is not the cause: look at the product's block and its launches | any change to the mover |
| waiting for a result slot that is not written back yet | writing back is behind: fewer bytes out, or more slots | any change to the reads |
| the barrier | the slowest unit is done and the others are told | anything inside the op |

The table follows the unit that finished last in each op, because the op is over when that unit is. `waits.tsv` has every op on
a line, with the mean over all units beside the slowest one. If the slowest unit is far above the mean, the work is uneven, and
that is the first thing to fix.

**Records are timed by kind; every entry, when asked.** With the sums on, the mover reads the clock before each record and
after it ends, takes away what the other sums counted inside it, and adds the rest to a sum for its kind: gather, row-select,
indexed-gather or other records (read, expanded and issued). With `TT_PROFILE_ENTRIES=1` it does the same for every entry,
from before it is read out of the list: GDDR reads, L1 moves, copies (their checks, not their loops) and other entries of
their own. Entries the profile stamps (launches, kernels, slot handovers, barriers) and those that stamp a wait inside them
are in none, so nothing is counted twice. What is left in no sum and no stamp is stepping past the stamped entries, the
mover adding up its sums between entries, and, without `TT_PROFILE_ENTRIES`, the entries of their own. If that line is large
in a run with it, something new is untimed.

**The per-entry meter is not free.** It costs the mover ~94 cycles an entry (`step403_mover_totals::what_an_entry_costs_alone`
on card 0: a plain read is 194 cycles without it, 219 of its own plus 69 between entries with it), against ~200 for the
entry itself. An op bound by its entries runs up to ~50% slower, and a Qwen4 1,024-row chunk ~4% (6.5 ms of 156, profile
`1797911835`). So it is off in a plain `--profile` run: use it to learn what a request costs, and take op times from a run
without it. The summary says beside the table which it was, and how much the meter added on the path.

**What does one request cost the mover, and is it the mover or the memory?** Below the classes of ops the report has *What an
entry costs B, measured*: for each kind, on each op's slowest unit, how many entries the trace gave it, how many moves they expand
to, and the cycles an entry and a move took there, with the wait for room in flight beside it as cycles a GDDR read. Read it
before designing a cheaper record or a different read path:

| if | then | and not |
|---|---|---|
| a record's cycles a move are near a plain read's | the record saves list entries, not work: its loop is as slow as the list | more records of the same kind |
| a record's cycles a move are far below a plain read's | expanding is cheap: turn more plain reads into records | a faster loop |
| room is large beside the moves' own cycles | the memory is behind (often 64-byte reads on many units): fewer, larger reads | a faster mover |
| copies or other entries of their own are large | the plan makes the mover check and fence many small things: merge them | more bandwidth |

The rates are a profiled mover's: each entry's own time holds ~25 cycles of the meter, so take that off for the cost without
it. Compare kinds within one profile, and the same kind across profiles. Records are always in the table; entries of their own
only with `TT_PROFILE_ENTRIES=1`.

*Qwen4, four layers, one 1,024-row chunk on card 0* (profile `1797911835`, meter on, ~25 cycles taken off): own GDDR reads
~216 cycles, L1 moves ~395, copies' checks ~247, other entries ~241; a row-select's 64-byte read ~226 (the rate 120 units
reading 64 bytes get from the memory, whatever the loop); a gather's tile ~320 and an indexed gather's ~302, each record's
start spread over its moves; other records ~385 a move. Waiting for room: ~201 cycles a GDDR read beside them.

**A window times at most 30 ops.** Each op's barrier, and the one before the window's first op, writes the mover a row of
these sums, and its table holds 31 rows (23 words each). So a run of more than 30 small ops is split over more replays, never
cut short: every op still gets its row, and a trace of many tiny ops (a decode step) takes more replays to profile than before
2026-12-22, when the table held 45 rows and windows were not capped by it. Should a row still not fit, the summary says how
many were lost ("rows did not fit the table"), and those ops are missing from the tables above, not shown as zero.

**Reaching the ops you want in a long trace: `TT_PROFILE_FROM`.** A replay stamps one window, the next replay the next, so
the ops at the end of a long trace (a 40-layer chunk's last layers, an op that appears late) are stamped only after a window
over everything before them. `TT_PROFILE_FROM=<op>` starts each trace's windows at that op and wraps back to it: an index
(`op` in `ops.tsv`), or a label or a `TT_SECTIONS` section (its first op). The ops before it are never stamped, and the
summary says so beside the tables rather than leaving them out silently. Their whole time is still in the replay's wall.

**Which requests did that time go to?** Below the classes of ops, the report counts what the slowest unit asked for in
each op: its reads from memory by size (64 bytes or less, to 1 KB, to a tile, larger), with those that are entries of their
own told from those a record expands, and its moves within L1, its copies and its credits. The counts come from the trace, so
they are exact, and `waits.tsv` has them on each op's line. The mover pays for each request about the same, whatever its size,
so the counts say where to look. Many small reads that never wait for room in memory are the mover's own cost, and reading larger
pieces removes them. Tile reads that wait for room are the memory's cost, and a faster mover would only wait longer.

**Launching includes a wait for memory.** The mover starts the compute cores only once their operands have landed, so a long launch
means that the reads are late.

**A barrier's wait can fall after the next op has begun.** The mover arrives at an op's barrier and goes on with what of the next
op can run before the release: its launches and the fetch of its trace. It waits only when it reaches something that cannot run
yet. Profiles run this way too, as production does. The wait is charged to the barrier it waited for, in the op that arrived, and
the next op keeps only its own work, including the part that ran during the barrier. So the barrier line is how long the barrier
really held the mover up, not the time from its arrival to its release.

**How much of an op's work did the barrier hide?** The part the mover ran before it had to wait is the op's own work and is counted
with the rest of it. The summary also says how much of the mover's work ran this way, and `waits.tsv` has it for each op
(`hidden_us`). This is the time that split barriers save. An op whose launch and fetch are hidden in full costs the mover nothing
for them. Where little is hidden, the mover reached something that could not run until the release, early in the op, and moving
that later would let the barrier hide more.

*Reading `hidden_us`.* Each op's row holds all of the mover's work for that op, wherever it ran. `hidden_us` is the part that ran
before the mover waited for the previous op's barrier, so the op's span did not pay for it. The rest of `busy_us` ran after the
release. The time spent in that wait belongs to the barrier, not to either op. `hidden_us` is never more than `busy_us`, and the card
gate checks this. Read the two together:

- `hidden_us` near `busy_us`: the op's mover work was done before its compute could start, and making that work cheaper saves no
  time. Look at the compute side or the barrier instead.
- `hidden_us` near zero on an op with large `busy_us`: the mover's first entry needed the release, so all its work is on the
  critical path. Find that entry (the stamped parts say which) and see whether it can move later in the op.

On Qwen4 at four layers, the decode step hides 0.35 ms a replay (3.8% of the mover's work) and a 256-row prefill chunk 0.93 ms
(1.2%). Nearly all of the mover's work runs after the release, so split barriers buy little there today. Work cut from the
mover's side comes straight off the step.

**An example, from Qwen4's prefill.** Four layers were profiled at 256 and at 512 rows, and each kind of layer was scaled to the twenty
that one card holds. The sum is 217 ms for every further 256 rows. The whole model, run without these sums, took 210, so the
parts add up to within 3%. Then the questions, in order:

1. *Where is most of the time?* In a chunk of 256 rows, about 400 ms, the mover spends 201 issuing moves.
2. *Is the network holding it up?* No: the command register was found busy for 0.6 ms.
3. *Is it work or waiting?* The single moves are 109 ms of the 201. Their count, times what each costs on an idle card, is 69. So at
   least 40 ms of that line are waiting, most of it in softmax and the products. (Measured then from counts; the entries' own sums
   and *What an entry costs B* now tell it in one profile.)
4. *Why does one move cost so much?* A plain read takes the mover about 400 cycles in a profiled run, whatever its size. Counting the
   instructions of the mover's image (326 a read, without profiling) shows why: about 130 only pass values through memory
   from one function to the next, and about 50 repeat a check or a lookup already done. That is the mover's code and can be changed.

The count in step 4 gives the measured cycles only if the processor guesses nearly every branch right. That was assumed after seeing
the profiled mover's numbers. The same assumption then gave 360 cycles for the mover without profiling, where 359 to 361 had been measured.

Two separate readers turn the stamps into times, and the report says how often they disagree. It should be never. The folder also
keeps one stretch of raw stamps per trace in `stamps.tsv`, so a mistake in reading them can be corrected without a new run.

The checks of the profile itself need a card: `cargo xtask silicon --release --feature profile --device 0 --filter
silicon_profile_mode`.

The counting costs the mover some time of its own. `TT_PROFILE_TOTALS=0` turns it off, so the same run with and without it shows
how much.

## Is everything coming from one memory channel?

Eight channels answer at once only if the reads are spread over them. The report names ops whose busiest channel alone needs
longer than anything else counted, and lists the addresses read most often.

A known case: products over padded rows. Every padded row fetched the same row of zeros, so a few addresses on channel 0
were read tens of thousands of times each, 64 bytes at a time. Counting bytes alone does not show this, because the
bytes are few. The count of different addresses shows it at once.

That case also shows how to rule out a wrong answer, with the per-unit times in `skew.tsv`. If each unit had been waiting for one
read at a time at a fixed speed, units with equal reads would have finished together. In one of those products they finished
anywhere from 399 to 1,066 us, so something they shared was serving them unequally. (Those times are from a build before the
cause was removed.)

## Is it reading the same thing again and again?

The report sets the bytes an op moves beside the different bytes it touches. `times over 8` means each byte was fetched
eight times on average. Some repetition belongs to the algorithm: a product's rows are needed on many units. It is
listed because it costs time, not because it is wrong.

A plan shows the same figures, so this can be found without a card. In a plan of Qwen4's first four layers, one
attention product reads 219 MB, but only 13 MB of it is different: 16 times over. On the card it took 959 us, and moving 219 MB
at full speed takes 429 of them.

Two terms are easy to mix up:

- A **second read** is a byte that one op fetches more than once.
- Traffic **beyond need** is every byte moved that is not an input, a weight, carried state or a result.

A value that one op writes and the next reads back, once, is beyond need but is not a second read.

**Repetition in an op that only moves data is different.** Nothing in its result needs a second read, so the report and the plan both
print a warning when such an op reads its source more than four times over. The plan of the example names 38 ops, which together
read 694 MB more than they need. Fifteen of them split or join the DeltaNets' heads: each reads 37.7 MB to move 4.3 MB, about nine
times over, and together they took 4.2 ms on the card. The cause is the order of the steps
in the model's code. Reshape, then swap, is a view as long as nothing computes in between: each head is a block of the tiles
already there, and nothing is copied. Put the swap before the first op that computes (a cast, a norm), because that op stores
whatever order it is given. Here a cast and a norm came first, so one head's rows were spread over many tiles and the swap
had to gather them one by one. (This is read from the code. What moving the swap saves has not been measured.)

**Where does the traffic come from?** The table "traffic at full speed" gives the time all of a trace's bytes need with nothing else
in the way. In the example that is 38.6 ms of the 108.8. If a target is below that line, no faster kernel or mover can reach
it: the trace has to move less. The table then says where the bytes come from: weights, state carried from chunk to chunk, values
made earlier in the same trace, and how much is a second read of the same bytes. A plan has the same table. This one is from a
plan of the example, which comes to 39.8 ms because its trace is not quite the one the card ran:

| read from | GB | of that, a second read | ms at full speed |
|---|--:|--:|--:|
| rows picked on the card, places not known | 4.96 | not known | 9.7 |
| what the op right before wrote | 4.76 | 2.74 | 9.3 |
| what an earlier op wrote | 2.86 | 1.01 | 5.6 |
| weights and inputs | 1.96 | 0.94 | 3.8 |
| what the same op wrote | 1.06 | 0.25 | 2.1 |

A value written by one op and read by the next is the kind that joining two ops can save.

**A run's reads of another run's output were credited to itself** (fixed 2026-12-22). An op of the table is a run of
Burn ops between two barriers, and a later op of a run may write where an earlier one read: the place of a tensor freed
inside the run. Every address the run wrote counted as its own, so such a read went to "the same op" and its true
writer's bytes to "read by no op". A read is now the run's own only where the unit that reads it wrote that place
earlier in the run, and what a run reads back itself counts as used. In a plan of Qwen4's first four layers at 1,024
rows, "read by no op" fell from 2.28 GB to 0.28 GB and "the same op" from 2.80 GB to 1.86 GB; the rest moved to the ops
that wrote it.

**Which op reads back what which other wrote?** The table "who reads back what who wrote" names the pairs, the largest over the whole
model first. Both the report and the plan have it. From the example, inside the experts:

| written by | read by | MB a layer | what it shows |
|---|---|--:|---|
| the step before the experts | gathering each expert's rows | 83.9 | the value is only 2.1 MB: it is read 40 times over |
| that gathering | the gate product | 83.9 | every page is read, those without a token too |
| that gathering | the up product | 83.9 | the same rows, read a second time by another op |

The first row says what to look at: the gathering fills 10,240 slots, and only 2,048 of them hold a token. The profile puts a time on it:
2.0 ms in every layer, 7% of the chunk.

Read such a table with two things in mind. The write is saved only if every op that reads the value stops reading it from memory, so look
for its other rows. And some ops can skip what an index on the card marks as empty. Neither a plan nor a profile knows what was skipped, so their figures are
the most it can be. (In this example nothing is skipped.)

Two smaller tables say how much of this could go away at all:

- **Read again.** Of the 4.94 GB of second reads, 2.56 GB are products whose rows several units need, so each has to get its copy.
  Only the other 2.4 GB may be called avoidable.
- **Written.** Of what the trace writes, 1.43 GB is read by no op at a known place. The table sets apart what the trace keeps as its result
  or state, and what a later op may pick rows from on the card. The rest stays "not known why": a place to look, not proven waste.

Rows picked on the card are split by what is known about them: 4.54 GB come from weights, nearly all of them the experts', and 0.42 GB
from values the trace made itself.

It cannot say how much is padding. A row of padding has an address like any other.

**What it cannot tell: rows chosen on the card.** Some ops read or write rows whose numbers the card itself works out,
such as the experts a token is sent to. Neither a plan nor a profile sees those numbers. It can count how many reads
there are and how big, but not where they go. Such moves are listed in a table of their own, "addresses not known", and
left out of every figure about channels or repeated addresses. The counts are upper bounds: a row written twice is
written once on the card, and an empty page is not read.

An example of what the count alone can show: gathering the inputs of the routed experts makes 1,310,720 reads of 64
bytes, four times in that chunk. That is a great many small requests for 84 MB, wherever they go. The plan does not show
that most of them fetch the same row; the code does, because unused slots point to row 0 and 8,192 of the 10,240 slots
are unused.

## What happens between two replays?

Before a replay, the host may have to put programs back that another trace pushed out of the units' small program store. The
report lists the host's time by step and says for each whether the card was idle or running. It also lists, for every program put
back, which op needed it and what had displaced it.

In the example every one of the 385 replays began this way, and the card sat idle for 26.7 ms each time:

| step of the host | ms | the card |
|---|--:|---|
| checking that nothing would be written over a paused capture | 4.4 | idle |
| working out which programs had left, and making room | 21.6 | idle |
| queueing the copies | 0.5 | idle |

The steps add up to 26.4 ms and the card measured 26.7, so nothing is missing between the two. Copying the programs was
not the cost. The host's own bookkeeping was, about a sixth of the whole prefill, and no table of ops would have shown it.

Work the host does after it has started the last unit is listed too, with the card `running`. It costs nothing while a replay takes
longer than that work, and becomes the limit once the replay is faster.

**Did the host work out the programs again, or reuse what it found before?** Working them out is the expensive step above, so the
host keeps what a replay found and reuses it when the program store holds what it held then. A unit's programs are then
*kept*, if the trace's own last replay left the store as it is now, or *moved*, if the store is as another trace's replay left
it the last time this trace followed that one. Otherwise they are *walked*, program by program. `replays.tsv` counts the units
each way (`units_kept`, `units_moved`, `units_walked`) beside the host's time for it (`host_records_us`). A replay with many units
walked after the first few replays is paying for something that changed the store between replays: an eager op, a capture, or a
trace that does not usually run before it. `TT_CHECK_REPLAY_RECORDS=1` checks every reuse against a fresh walk, and fails the
replay if they differ.

## Why was a capture refused for room in the program store?

A unit's program store is small (240 KiB), and a long capture can fill it. When one does, the capture normally carries
on: it starts a new segment, and its replays copy the later programs in as they run. A capture is refused only when it
cannot do even that, and the refusal says why in two parts.

**Who has the room.** The store's bytes are split four ways:
- the capture's own programs;
- other traces' programs (evictable, since their next replay puts them back);
- programs that queued work is still running;
- free bytes.

Next to that it gives the largest free run and what the refused list needed, so you can tell a full store from a
fragmented one. A per-op table then shows which of the capture's ops own its share. That table covers the whole
capture, including programs placed before a measured block choice paused it.

**Why no segment was begun.** One of:
- segments are off (a measured candidate's capture turns them off);
- lists were still queued on the unit;
- the capture's programs are scattered and its caches were not cleared for it, with what reset that;
- the repair is turned off for a test.

A scattered capture is retried once in cleared caches, and only then does a scattered refusal begin a segment.

In one Qwen4 build the capture held 241 KB of the store's 245.8 KB, every byte its own. The refused list needed 4.6 KB
and the largest free run was 4.5 KB. The per-op table, reset by the block measurements, showed only 19 KB of the 241,
which made the store look as if another trace held it. The cause was a scattered capture on a tree where only a capture
that already had segments could begin one.

## How large a chunk will fit, and what are its streams made of?

A chunk's trace is stored in GDDR as one stream of entries per unit, and the stream grows with the chunk's rows. The
weights, caches and programs do not grow with it. So the largest chunk a card can hold at a given context is
the GDDR left over, divided by the stream's bytes a row. The plan answers this before a card is asked.
`cargo xtask plan` prints, for each chunk trace:

- its streams' bytes and entries a row;
- the GDDR left once the trace was stored;
- **the largest chunk at this context**, for the layers the run had.

With layer marks (`TT_SECTIONS=1`) it also prints the stream a row scaled to the whole model's layers, and the rows
each GB of room holds. A run of four layers leaves far more GDDR free than the whole model would, so for the whole
model, take the room the whole model leaves (a silicon run says it) and divide by that figure.

The table under that line says which ops the entries come from, a label at a time: its entries a row, its share,
how many of them are in-L1 copies, and the same scaled to the whole model. On Qwen4's prefill at 8k, reshapes,
repeats, cats and expands are about a third of the whole model's entries, most of them in the DeltaNet layers. Ops
that become views, or that read their input in place, remove their entries from every chunk. That raises the largest
chunk, and it also cuts the time the movers spend reading the streams (about 32 bytes an entry, every replay).

## Why did one bigger op lose to several small ones?

Joining ops saves their fixed costs, but the joined op can cost more elsewhere. Compare two profiles:

```bash
cargo xtask profile-diff <profile A> <profile B>
```

It matches the two traces op by op, including one op standing in for several, and lists where the difference sits. Here eleven
small ops became one (an earlier build, kept because the cause is understood):

```text
B takes +1562 us a replay (+5.1%): +1074 us before the replay and +488 us in it.

- +1074 us: before the replay: 114.3 KB of programs are put back against 0.0 KB.
- +176 us: op 16 [...] in B in place of ops 16 to 26 (11) [...]
- +315 us: not explained. Ops not sampled in one of them are in it, and units that overlap from op to op.
```

Two causes, neither visible in the op's own code: the joined op read 281.2 MB where the eleven had read 52.1 MB, and the
trace's programs no longer fitted beside the others. The 315 us stays "not explained" because the two runs did not record all
the same ops. The tool says so and does not guess.

## Can I trust this estimate?

A plan's times come from a cost model, which was checked against a card only at some sizes and for some kinds of op. The plan's
summary says which model it used and where it was checked, or `not checked at this size`.

To see how far a plan is from a measured run, kind by kind:

```bash
cargo xtask plan-score --plan <plan folder> --profile <profile folder>
```

`cargo xtask plan-score --misses` lists changes whose estimates were wrong. A new cost model should come closer on them:

| change | measured | predicted |
|---|--:|--:|
| ten ops of a grouped norm made one, prefill | +4.3% | -1.9 to -1.6% |
| fewer ops a chunk | -16.4 ms | -2.1 ms |
| chunks of 512 rows in place of 256, prefill | -15.4% | -12 to -10% |
| tensors kept in L1 below the residency region, prefill | -0.31% | -2.0% (-0.9% by today's prior) |

The second miss shows why counts matter as much as estimates. About two thirds of the 16.4 ms was one padding row being
read again and again from a single memory channel. The model prices those reads like any others, so it saw almost
nothing to gain. The question about memory channels above is the one that finds it.

Be careful with a constant that was fitted to whole runs. It can absorb time nobody has explained: the prior before 2026-12-22
charged 23.5 us for each op, while a probe that added small ops to a trace measured about 4.7 us for an op joined to its neighbour and
about 6.3 us for one with a barrier of its own (a point where every unit waits for the others).

## Why did the plan predict a gain the card did not give?

Usually because it priced bytes where the card spends time on entries. Outside products, an op's time follows the
entries its busiest unit's mover works through, not the bytes they move. Keeping tensors in L1 below the residency region
(L1 dataflow 1B) swapped GDDR reads for L1 moves, but the entries stayed the same: 0.74% more of them, the same count the plan gave. The old prior priced the
saved bytes at about 2.3 ms a GB and predicted -2.0%. The card gave -0.31%, about 0.5 ms a GB.

The prior (`tt_tests::plan::CostModel::prior`) now prices each entry slot on the op's busiest unit by its core and kind,
and each step a record expands to. It takes the longest of those entries, the op's bytes and its arithmetic, plus a cost
an op. The B mover's prices are its own cycles, measured by its entry-loop stamps (profile `1797911835`, main `35ddf977`,
card 0, the meter's own cost removed, on each op's slowest unit, at 1.35 GHz):

| B slot | us | cycles |
|---|--:|--:|
| a GDDR read of its own, at 64 B or 4 KB | 0.160 | 216 |
| waiting for room, a GDDR read on average | 0.149 | 201 |
| an L1 move | 0.293 | 395 |
| a copy, fill or pick (its check; its loops apart) | 0.183 | 247 |
| a credit or release | 0.179 | 241 |
| a record's step: a 64 B face row, a gathered tile, an indexed gather, a fill | 0.168 to 0.285 | 226 to 385 |

A plan cannot tell one kind of record from another yet, so a step costs 0.20 us. A free fit gives 0.197.

The rest is fitted to the same profile by non-negative least squares (`target/session-2026-12-19-overseer/entrycost/fit4.py`):
- an NC write costs 0.310 us, a record 0.709 and a credit 3.31. The credit stands for the wait on a producer, not the credit's own cycles;
- a KB of the card's GDDR traffic costs 0.0024 us, and a KB of the busiest unit's L1 bytes 0.0468;
- an op costs 1.41 us.

Qwen4's four layers, at a cache of 9,216 (plan `entry-stamped`, the profile's build):

| trace | card | old prior | today's prior | B 0.015 us lower an entry, refitted |
|---|--:|--:|--:|--:|
| a 1,024-row chunk | 149.0 ms (156.1 metered) | 108.8 ms (-27%) | 143.0 ms (-4.0%) | 141.7 ms (-4.9%) |
| a decode step | 9.02 ms | 10.38 ms (+15%) | 9.05 ms (+0.3%) | 9.05 ms (+0.3%) |
| 1B's change to the chunk (held out) | -0.31% | -1.98% | -0.90% | -0.91% |

The B prices come from the profile image, whose list loop costs 17-22 cycles an entry more than the shipped image's,
traced or not (the mover's measure, 2026-12-22: a GDDR read 216 cycles profiled, 194 with the stamping compiled out).
The last column takes 0.015 us off each B slot and each record step and refits the rest
(`DROP=0.015 DROP_STEPS=1 fit4.py`). The fit gives the time back elsewhere: B's part of the chunk falls from 36.1 to
33.8 ms, an NC write rises to 0.322 us, a record to 0.744 and a credit to 3.38, an op falls to 1.34 us. R^2 stays at
0.954-0.955, and the held-out change moves by 0.01 points. The prior keeps the profiled prices: the shipped image's are
lower, but the fit to unprofiled time already absorbs the difference, and no estimate here moves by more than 1.3 ms a
chunk.

`plan-score` compares with the profile as recorded, meter included (-8.4% on the chunk's 583 ops it joins); take off
the meter's ~4.6% before reading it against a run without one.

Most of what the chunk missed was in one kind of op. The four `products gather` ops, each layer's router logits
(`burn_tt::row_products`), take 2.4 ms each, where the model gave them 0.74 ms: F32 products on the SFPU, on which the
mover waits for the compute cores for 80% of the op, priced at the Matrix Unit's peak. A plan now counts an op's SFPU
FLOPs apart (`sfpu_flops`, from `Session::note_flops` without a fidelity) and the prior prices them at the SFPU's own
rate, 0.465 TFLOP/s card-wide (the routers: 1.07 GFLOP in 2.31 ms, meter off). The chunk's estimate is then 149.3 ms
against the card's 149.0 (+0.2%); the decode step's routers are a single row and stay entry-bound (9.05 ms).

The plan also priced a tile transposed as it is read as a plain read. R1g stage 1 (Qwen4, `d9acf321`) read each block
of the delta rule's `Kd^T` from `Kd` with `READ_RUN` bit 3 in place of a copy, and the plan said -1.12 ms on
`deltanet.rule`; the card gave +1.84 (profiles `1797947466` and `1797947665` against `1797947071` and `1797947270`). The
mover does such a tile in software: it waits for every read in flight to land, reads the tile into its scratch slot,
waits for it, then moves its 1,024 values one at a time (`mover.rs`, `transpose_from_scratch`). The delta rule's busiest
unit does 128 of them, 985 us more an op on the card, where the copy it replaced spent 263 us. Waiting for the reads in
flight to land added 13 us an op.

The mover has five such kinds of work, which a plan now counts on each unit (`load.soft`, `profile_mode::mover::Soft`)
and the prior prices beyond the entry's own slot or step. Each price is the mover's own stamped time on the op's slowest
unit (profile `1797911835`, its `rearrange_us`, `copy_us` and `loops_us`) over the plan's count there:

| work | counted as | us | cycles | in the 1,024-row chunk |
|---|---|--:|--:|--:|
| a tile rearranged: transposed (`READ_TRANSPOSED`, `READ_RUN` bit 3, a gather's transposed F32 operand) or a column spread (`READ_BROADCAST_COL`) | tiles | 7.68 | 10,370 | 3.5 ms (`block copy list`s, the routers' `row_products` copy) |
| a word copied (`COPY_WORDS`, `COPY_HALFWORDS`: repacks) | words | 0.0056, priced at 0 | 7.6 | 5.4 ms (`float_cat`, `float_sum_dim`) |
| a datum picked by index (`INDEX_PICK`) | rows by columns | 0.0365 | 49 | 0.7 ms (`route_pages`) |
| a tile laid out between rows and tiles (`TILIZE`, `UNTILIZE`) | tiles | 2.23 | 3,010 | 2.8 ms (the experts' dispatch, `float_select + float_reshape`) |
| a tile filled (`FILL`) | tiles | 8.7 | 11,750 | 0.2 ms |

The copies are counted and priced at nothing: the writer's credits already wait for them (the repacks' NC credits are
what the fit's 3.3 us a credit stands for), and pricing both put the chunk 3% over the card. With the other four
priced, the NC and byte prices were refitted to the same profile (`entrycost/fit5.py`, plan `soft`, the profile's
build): an NC write 0.218 us, an L1 move 0.056, a record 0.212, a credit 3.26; a KB of the card's GDDR traffic 0.0019 us,
of the busiest unit's 0.0441, of its L1 bytes 0.0083; an op 0.046. The chunk is 149.3 ms against the card's 149.0
(+0.2%), the decode step 9.02 against 9.02, and R^2 rises from 0.954 to 0.986 on the chunk's ops and to 0.992 on the
step's. 1B's held-out change stays at -0.87% (card -0.31%).

R1g stage 1 again, plans of `d9acf321` with and without `TT_PROBE_R1G` (the card's arms):

| section | card | the earlier prior | today's prior |
|---|--:|--:|--:|
| `deltanet.rule` | +1.84 ms | -0.95 ms | +1.36 ms |
| `attn.core` | -2.71 ms | -2.21 ms | -2.10 ms |
| the 1,024-row chunk | -1.24 ms (-0.86%) | -3.66 ms (-2.6%) | -1.19 ms (-0.86%) |

A form that took the longer of the two movers in place of their sum fitted the chunk as well (R^2 0.986) but gave the
delta rule's transposes nothing: its writer waits on the compute cores, and the reader's transposes come before those
start, so the two add.

To score a plan made before this prior with it, use `cargo xtask plan-score --plan <older plan> --profile <dir> --model-of <newer plan>`.
`--set b.read=0.16,...` changes the prior's prices, including a kind it prices at nothing.

## What none of this can see

**A profiled image's own cost.** The `profile` image's list loop decides, entry by entry, whether to stamp, and that code
costs RISCV B ~17-22 cycles an entry in every profiled run, traced or not: with the stamping taken out of the loop (two
out-of-line calls), an untraced GDDR read cost 194 cycles instead of 216, a copy 285 instead of 303 (card 0, step403
`what_an_entry_costs_alone`, runs `1797922948`-`52`; moving the stamping's state to local data RAM alone changed nothing,
`1797927018`-`22`). The shipped image compiles the stamping out, so it should run at the lower cost: inferred, not measured,
since B's sums exist only in the profile image. So B-bound ops read ~8-10% slow in a profile, and per-kind B prices taken
from one (the planner's) carry that offset. The calls were not kept: in a traced run they cost 12-18 cycles an entry more
than the inline code. A loop chosen once a list, traced or not, would remove it, at the cost of a second copy of the loop.

The profile knows when each step began and ended, and what the mover did meanwhile. It does not see inside the compute cores:
whether the math engine was computing or stalled.

The chip's hardware counters answer part of this, for traced ops. `TT_PROFILE_COUNTERS=<set>` has each tile's writer core read
a few counters as it takes an op's writer section and again once that op's writes have landed. It works at the default detail,
which adds only the writer core's log to what B stamps, so an op whose batches would outrun the pipeline detail's window (a
long attention op: each batch is stamped) is still counted; with `TT_PROFILE_DETAIL=pipeline` the same counts come beside the
batches. summary.md then gives a table by label, each counter as a share of the cycles between the two reads, and counters.tsv gives the
same by unit. A bank shows one counter at a time, so a set holds one counter a bank and a question may need two runs:

- `compute`: whether the math unit was busy, whether it had its operands, and how often the math thread's next instruction
  was held back. Together they say whether a long op was computing, starving for data, or waiting on its own instruction
  stream.
- `pack` and `unpack`: the same for the packer and the unpacker beside the math unit.
- `noc`: the reads and words NoC 0 brought in, and the writes and words NoC 1 sent out.

The two reads bound the op only as closely as the writer core sees it. The writer takes up an op 300 to 450 cycles after
the reader starts it, so a first read that late is the ordinary pick-up, not a miss. The table counts as misses the ops where
either read lay more than 1,000 cycles from the mover's own stamps of the same op: their counts may include a neighbour's
work. It also gives the largest share of any op's window lost to the late first read, so a reader can see that the shares
are trustworthy (a few percent at most on Qwen4's prefill). It also says how many of the units that ran each label were sampled: a unit not sampled is missing from
the counts, not counted as idle. Only the profile image reads the counters, and only when a set is asked for. Its cost is the difference
from a run at the same detail with no set.

"Held back" counts the cycles in which a thread's next instruction could not issue. It says which side a busy stage waits
on, read with the stage's own busy share:

- The math unit busy a third to a half of the window, with the unpack thread held back (it cannot load sources that math
  has not freed) and the pack thread held back more (it waits for math to finish): the op is bound by its math, typically
  the SFPU. Softmax, sigmoid and row products read so on Qwen4.
- Every stage idle (math, unpacker and packer busy a few percent) and the unpack thread rarely held back: the op is starved
  of data. Its tiles are not in L1 yet, so it is bound by the reader core, not by the Tensix. Plain element-wise ops read so.

They have a limit that matters here. Many of our waits are loops in which a processor keeps asking "is it done?". To the
hardware that processor is busy, so a counter of stalled cycles will not show it waiting. Such waits have to be timed by the
software that does the waiting.
