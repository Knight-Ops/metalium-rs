# Where does the time go?

This guide is for anyone who has a model that runs slower than it should and wants to know why. Each section starts
from a question, says what the tools can answer, how to ask, and what they cannot tell you.

## The two tools

**A profile** is measured. It runs the model on a card and records how long each operation (op) took and what the card
was doing meanwhile.

```bash
cargo xtask bench --release --profile --device 0 --filter <benchmark>
```

The result is a folder under `target/silicon/profile/`. Start with `summary.md`; `ops.tsv` has every op on one line.
Recording is compiled in only by `--profile`, so ordinary runs pay nothing for it.

**A plan** is counted, not measured. It builds the same work without a card and lists what each op would read, write and
compute, with an estimate of its time. Counts are exact; times are estimates.

```bash
cargo xtask plan --filter <benchmark> --run <name>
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

## What takes the time?

`summary.md` splits every op's time into named parts: kernels computing, data moving, waiting for the other units, starting
work, reading its own instructions, and so on. Whatever it cannot name is printed as its own line and never spread over the
others.

Two parts are easy to misread:

- **Pushing is not computing.** The math processor pushes instructions into a queue. When the queue is full the push waits,
  and that wait counts as pushing. A long push time can mean heavy arithmetic or a stalled engine, and the profile cannot
  tell which. `not counted` in the words column means the instructions ran in a form that skips the counter. It does not
  mean there were none.
- **Data time is the mover's whole stay in a stretch of moves.** It includes waiting for memory and the mover's own work of
  reading its list, which are not separated.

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

*Example open: it will come from a card run of the current code.*

## Is it doing its work in pieces that are too small?

Each piece of work costs a fixed amount to hand over, whatever its size. An op cut into many small pieces can be slow while
no limit is near.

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
another needs 4. *The measured time beside it is open until the card run.*

What it cannot tell: how long the product alone took when other work was joined to it. The measured time is the whole op's.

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

*Example open: it will come from a card run of the current code.*

## Is it reading the same thing again and again?

The report sets the bytes an op moves beside the different bytes it touches. `times over 8` means each byte was fetched
eight times on average. Some repetition belongs to the algorithm: a product's rows are needed on many units. It is
listed because it costs time, not because it is wrong.

A plan shows the same figures, so this can be found without a card. In a plan of Qwen4's first four layers, one
attention product reads 219 MB, but only 13 MB of it is different: 16 times over. *What that costs in time is open until
the card run.*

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
report lists the host's time by step, and for every program put back, which op needed it and what had displaced it.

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

The second miss shows why counts matter as much as estimates. About two thirds of the 16.4 ms was one padding row being
read again and again from a single memory channel. The model prices those reads like any others, so it saw almost
nothing to gain. The question about memory channels above is the one that finds it.

Be careful with a constant that was fitted to whole runs. It can absorb time nobody has explained: the model charges 23.5 us
for each op, while a probe that added small ops to a trace measured about 4.7 us for an op joined to its neighbour and
about 6.3 us for one with a barrier of its own (a point where every unit waits for the others).

## What none of this can see

The profile knows when each step began and ended. It does not see inside a step: whether the math engine was computing or
stalled, or whether the mover was waiting for memory or working through its list.

The chip has hardware counters that can answer part of this, and they are not used yet. They have a limit that matters here. Many
of our waits are loops in which a processor keeps asking "is it done?". To the hardware that processor is busy, so a counter of
stalled cycles will not show it waiting. Such waits have to be timed by the software that does the waiting.
