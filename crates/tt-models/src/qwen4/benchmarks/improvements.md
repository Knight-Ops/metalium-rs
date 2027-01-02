# Qwen4-35B-A3B: what could make a round faster

Candidates read from [the profile](README.md). Times are ms of a round's 68 with the
profiler on, both cards' passes. "At stake" is what the part costs today, not what a change would save. The items
overlap (a fused op also needs fewer reads), so do not add them.

| # | Candidate | At stake | Where |
|--:|---|--:|---|
| 1 | The experts' block in fewer, wider ops | 22.5, best 7.7 | `tt-kernels`, `burn-tt` |
| 2 | Work that one unit holds up | 15.9 over all ops: slowest less mean unit | `tt-kernels` |
| 3 | Products on more than eight units | 7.8, in 274 ops on 1-8 units | `tt-kernels` |
| 4 | Fewer, larger reads | about 20 issuing requests | layouts, `tt-kernels` |
| 5 | A cheaper reader | the same 20 | `tt-firmware` |
| 6 | Values kept in L1 | 0.71 of card 0's 4.22 GB was read back at `2109ed4f` | `tt-kernels`, `burn-tt` |
| 7 | BFP4 experts | 14.2, best 6.5 | `tt-quant` |

1. **The experts' block.** In each of the 40 layers, us: the router's product 35 and its choice 67; the experts' first product 150,
   then `silu * up`, the weights of the choices and the rearranging between the products 70, the second product 132; the
   shared expert 110, of which 47 are one product on one unit. The second product's slowest unit takes 1.7 times the
   mean. Without `silu * up`, every multiplication and every reshape, four layers take 8.11 ms a round against 8.41 and 8.53
   ([log](../../../../../docs/learnings/performance-log.md#qwen4-35b-a3b-a-hyper-connections-boundary-as-one-op-2027-01-02-cards-0-and-1)):
   at most 4%, attention's own multiplications included. More has to come from the products themselves.
2. **One unit holds the op up.** The DeltaNet's convolution (1.2 ms of both cards) and its masks (1.1) always wait for
   unit 0, the expert products (2.2) mostly for units 2 and 3. The router's choice (2.4) waits for unit 0 too, but not for its rows: one row takes
   64.7 us and three take 67.2, so a unit a row would save 0.1 ms a round. It would take the 256 scores of a row over several
   units.
3. **Narrow products.** *First step:* time the router's product (eight units) and the shared expert's last (one) on more units. More units can also each read
   the same operand again, which lost on Muse Glimmer's few-row products
   ([failed approaches](../../../../../docs/learnings/failed-approaches.md#decode-products-of-a-few-rows)).
4. **Larger reads.** A request costs the mover about the same at 64 bytes and at 4 KiB, and one can carry 16 KiB. On each
   op's busiest unit about nine reads in ten are of one tile or less. *First step:* find which operands of the products
   are read a tile at a time although their tiles could lie together, as weights laid by column do.
5. **The reader**, below.
6. **L1.** *First step:* list the values that a pass writes and reads back by size
   ([l1-residency.md](../../../../../docs/guide/l1-residency.md)).
7. **BFP4 experts.** Fewer bytes, but the time is mostly not bytes: with every expert in BFP4 a round takes 90.3 ms against 92.7. The
   agreement floors are not shown to hold.

## The reader: compiled or interpreted

B's firmware is already a compiled, generic reader: Rust built for the RISC-V core, given a list of reads. What it
interprets is the list. A list holds either one entry a read or, for less to fetch, a record ("these rows of this tensor")
that B expands into reads. Cycles a read:

| | Cycles |
|---|--:|
| A bare loop, no list to decode and nothing checked | 90-105 |
| Reads the host had encoded to the last register, a list entry each | 99 |
| tt-metal's compiled reader, 4 KiB pages | about 125 |
| A read in a gather record, one unit on an idle card | 201 |
| The same in a round, with the profiler's meter on, at `010ca284` (alone: 214) | 299 |

- **Of a gathered read, about 76 cycles issue the request.** No reader avoids them. The rest was about 100 of loop,
  address and checks when it was last taken apart
  ([log](../../../../../docs/learnings/performance-log.md#a-gather-row-in-one-small-loop-2026-11-26-card-0)).
- **What a round adds is not explained.** Units competing for memory, B's instruction cache of about
  4 KiB and the meter are candidates. A leaner loop helps only against the second.
- **A flat list of finished reads was built and removed** (`fast-reads`). It gained at most 1.4% on SmolLM2-1.7B and
  Qwen3.5-4B, and a read the card has not checked can hang the NoC and the host
  ([log](../../../../../docs/learnings/performance-log.md#d2-the-shipped-read-mode-safe-against-fast-reads-against-the-guard-2026-11-27-card-0)).
  It never covered records or a trace's lists, which are what a round runs, so that result does not settle this case.
- **Estimate for a round, at `010ca284`:** all 72,684 gathered reads on the busiest units at 99 cycles in place of 201 would save 5.5 ms,
  5%, if every one is waited for. It needs the address checks kept, an entry a read in every trace, and the lists fetched
  from GDDR.
- **No test of free reads covers a round yet.** One skipped the reads of the products' first operand, `A`, in a one-row step
  of four layers: 7.40 ms against 7.43-7.64
  ([log](../../../../../docs/learnings/performance-log.md#room-in-the-profiling-images-and-the-movers-own-memcpy-2026-12-27-cards-0-and-1)).
  `A` is 14 of that step's 1,068 MB read, 1% (`1798391702`); in card 0's pass of a round it is 446 of 4,081 MB, 11%.
  *First step:* a round with the products' gathers skipped, weights too (`tensor::probe_skip_block_gathers`). Its time is
  what no reader can beat.
- **Cheaper to try:** small compiled loops for the hot shapes, as `planned_row` in `mover/reads.rs` is for a gather's row (266 to
  215 cycles). Next would be indexed gathers (4.5 ms, about 1,080 cycles a move) and L1 moves (3.6 ms, 360 a move). An
  indexed read costs 160 alone and 410 with 120 units reading, so find out first what it waits for. Code added to B
  can slow every other op through its instruction cache.
- **The compute cores need no such change.** The host already builds their Tensix instructions, and T0-T2 only push
  them.

**Order:** items 1-4 remove requests or spread them, which helps whatever a request costs. The reader comes after them.
