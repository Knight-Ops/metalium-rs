# Qwen4-35B-A3B: benchmarks

Where the time of a decode round goes, on two p150a cards, with the profile it was read from. A round is one guess of
two tokens (the MTP layer, on card 1) and one pass of three rows through all 40 layers (layers 0-19 on card 0, then
20-39 and the head on card 1). The cards work one after the other, so their times add up.

**Conditions:** `2109ed4f` with the hyper-connections' boundary as one op, release, performance contract, BFP8 experts,
4,096 positions, a 64-token prompt, chunks of 64, one sequence. Both cards reset together before the first run, no other
builds or card jobs during the timed runs, block choices pinned.

## Speed, without the profiler

Medians of a run's greedy and sampled rounds, ms, in two runs one after the other.

| | `1798866692` | `1798866810` |
|---|--:|--:|
| **A greedy token** | **26.11** | **26.02** |
| A greedy round | 64.09 | 64.15 |
| - the guesses | 8.84 | 8.84 |
| - card 0's layers | 27.40 | 27.48 |
| - card 1's layers and head | 27.80 | 27.82 |
| A sampled token | 27.82 | 27.84 |
| A sampled round | 67.07 | 67.11 |
| A step without guessing | 37.94 | 37.95 |

## Where a round goes

With the profiler on. It makes a card's pass 5-7% longer (28.9 and 29.8 ms), so use these times for shares and not as
speeds.

| | Ops | Time, ms | Sum of each op's best | Read, GB | Written, GB |
|---|--:|--:|--:|--:|--:|
| Card 0, pass | 735 | 29.26 | 7.52 | 3.49 | 0.26 |
| Card 1, pass | 714 | 30.10 | 8.61 | 4.02 | 0.29 |
| Card 1, guesses | 173 | 8.50 | 3.34 | 1.53 | 0.12 |
| **Round** | **1,622** | **67.9** | **19.5** | **9.0** | **0.7** |

"Best" is the longest of an op's limits: its bytes at 512 GB/s, its busiest channel, its busiest unit, its arithmetic.
It takes the ops as they are. Fusing ops, or keeping values in L1, lowers it.

### By part of the model

Both cards' passes; the guesses are not in it.

| Part | Sections | Ops | Time, ms | Best, ms |
|---|---|--:|--:|--:|
| **Routed experts** | `experts` | 280 | **14.2** | 6.5 |
| DeltaNet rule | `deltanet.rule`, and most of the ops without a section | 131 | 8.2 | 1.1 |
| Attention | `attn.core` | 260 | 7.4 | 1.0 |
| Hyper-connections | `attn.in`, `mlp.in`, `final` | 120 | 7.3 | 1.8 |
| DeltaNet's output, convolution, norms | `deltanet.out`, `.conv`, `.prep` | 180 | 5.4 | 1.0 |
| Shared expert | `experts.shared` | 200 | 4.2 | 0.8 |
| Router | `router` | 80 | 4.1 | 0.4 |
| Attention's block index | `attn.index` | 140 | 3.4 | 0.7 |
| DeltaNet's first product | `deltanet`, `.in` | 27 | 2.5 | 1.5 |
| Head | `head` | 1 | 1.4 | 1.1 |
| The rest | | 30 | 1.4 | 0.4 |

Of the hyper-connections, 77 boundaries are one op each, 79 us. The router, the experts and the shared expert are the
same 14 ops in every layer, about 0.56 ms: 22.5 of the round's 67.9.

### By an op's length

| Length | Ops | Time, ms | Best, ms |
|---|--:|--:|--:|
| Under 20 us | 735 | 9.3 | 0.9 |
| 20-40 us | 321 | 8.8 | 1.4 |
| 40-80 us | 370 | 21.9 | 3.6 |
| 80 us and over | 196 | 27.8 | 13.7 |

### What the time is spent on

Each op's busiest unit, percent of a pass, as `cargo xtask profile show` splits it
([what the parts mean](../../../../../docs/learnings/profiling.md)):

| | Card 0 | Card 1 |
|---|--:|--:|
| **Issuing reads, moves and copies** | **32** | **35** |
| In no stamp (`unexplained`) | 31 | 30 |
| The kernels | 8 | 8 |
| Waiting for slower units (`imbalance`) | 7 | 6 |
| Waiting for the writer | 5 | 5 |
| Waiting for memory (`land`) | 5 | 5 |
| Launch, trace fetch, credits, release | 10 | 10 |
| Waiting for a free input slot | 2 | 1 |

## What it says

1. **The experts' block comes first.** Its two products of the routed experts take about 150 and 132 us, the ops between
   them another 70, and the router's choice and the shared expert's last product wait for one unit each.
2. **Requests, not bandwidth.** Card 0 reads and writes 3.75 GB in 29.3 ms, 7.3 ms' worth at 512 GB/s. It waits for memory
   5% of the time and issues requests 32% of it. A read inside a
   gather record costs about 300 cycles, an indexed one about 1,080, an L1 move 360 (`1798397069`, at `010ca284`). A bare
   loop issues a read in 90-105
   ([probe](../../../../../docs/learnings/performance-log.md#read-loop-probe-what-the-interpreter-costs-per-read-entry-2026-10-13-card-0)).
3. **Uneven deals.** Units are idle 61% of the time: 40% because the op gave them nothing, 21% because they finished
   before the slowest unit. The ops one unit holds up most, card 0, ms a pass (8.0 over all ops):

   | Op | Ops | Slowest unit | Mean unit | Slowest is |
   |---|--:|--:|--:|---|
   | The router's softmax and top-k | 20 | 1.31 | 0.13 | always unit 0 |
   | Expert products (`matmul_routed` + two `float_matmul`) | 20 | 2.65 | 1.56 | mostly units 2 and 3 |
   | DeltaNet's convolution and decay | 15 | 0.91 | 0.28 | always unit 0 |
   | DeltaNet's masks and rule | 14 | 0.78 | 0.25 | always unit 0 |

4. **The arithmetic units hardly work.** The FPU is busy 2% of the time the units have a share of an op, all arithmetic
   7%, the packer 1% (`1798395019`, `1798397683`, at `010ca284`).

These costs overlap: a fused kernel also removes requests and barriers. Do not add their savings.
[improvements.md](improvements.md) lists what could be done about them.

## The profile

`round/card0` and `round/card1` hold the `Round` trace, and on card 1 the `Guess` trace, of run `1798872819`: every op,
440 replays, with the model's sections. Read it with the usual tool:

```bash
cargo xtask profile show crates/tt-models/src/qwen4/benchmarks/round --chip card0
cargo xtask profile top crates/tt-models/src/qwen4/benchmarks/round --chip card1 --trace Round --by section
```

It is a cut of the full profile: `ops.tsv`, `waits.tsv` and `replays.tsv`, without some columns, so that a file stays
under the commit hook's 500 KB. The other files (each unit, channel and counter) are not committed. Sections may keep a pair of
ops from fusing: one of card 0's 1,403 at `010ca284`, the time the same within 0.1 ms.

| Run | Adds |
|---|---|
| `1798872819` | `TT_SECTIONS=1` |
| at `010ca284`: | |
| `1798397069` | `TT_PROFILE_ENTRIES=1` |
| `1798396351`, `1798399037` | `TT_PROFILE_DETAIL=pipeline`, `release` |
| `1798395019`, `1798395674`, `1798397683`, `1798398336` | `TT_PROFILE_COUNTERS=compute`, `noc`, `pack`, `unpack` |

## Measuring again

A new measurement replaces this one, here and in `round/`. Its history goes to the
[performance log](../../../../../docs/learnings/performance-log.md). Both cards are needed; leave `--profile` and
`TT_SECTIONS` out for the speeds.

```bash
TT_SECTIONS=1 TT_GEN_GUESS=1 TT_GEN_MAX_LEN=4096 TT_GEN_CHUNKS=64 TT_GEN_PREFIXES= TT_GEN_STEPS= TT_GEN_PREFILLS=1 \
  TT_GEN_PREFILL_LEN=64 TT_GEN_SAMPLES=1 TT_GEN_NEW=128 \
  cargo xtask bench --release --profile --timeout-secs 5400 \
  --filter silicon_bench_models::qwen4_pipeline_generation_on_cards

# Cut a run to the committed files and columns.
run=<run id>; out=crates/tt-models/src/qwen4/benchmarks/round
for card in card0 card1; do for file in ops waits replays; do
  tsv=$out/$card/$file.tsv; cols=$(head -1 $tsv | tr '\t' ',')
  cut() { cargo xtask profile rows $run $file --chip ${card/card/chip} --trace $1 --cols $cols --all --tsv; }
  cut Round > $tsv.new
  if [ $card = card1 ]; then cut Guess | tail -n +2 >> $tsv.new; fi
  mv $tsv.new $tsv
done; done
```
