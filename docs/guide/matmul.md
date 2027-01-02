# Matrix products

How `A @ B` runs on the card: how it is cut into jobs, how the cut is chosen, how units share reads, and how to find
out why a product is slow. Most of a language model's time is products, so most of the scheduler's care goes into
them.

Code, under `crates/tt-kernels/src/`: `tile_op/matmul.rs` (the kernels), `tile_op/{dst,reuse,multicast}.rs`,
`tensor/matmul_dram.rs` and `tensor/matmul_dram/` (planning), `session/ops/{matmul,batched}.rs` (`matmul_dram*`), `session/measure.rs` (timing candidates), `shortlist.rs`. What Burn sees of a product
(ranks, dtypes, `MatmulMode`) is in [burn-op-notes.md](burn-op-notes.md); formats are in
[storage-formats.md](storage-formats.md).

## Units, pairs and jobs

A tensor is tiles of 32x32. A product of `mt x kt` by `kt x nt` tiles is `mt * nt` output tiles, each the sum of `kt`
**tile pairs**. A **unit** is one Tensix tile: B reads `A` and `B` from GDDR into L1, T0 unpacks, T1 multiplies on the
Matrix Unit, T2 packs, NC writes the result. A grid has up to 120 units. The scheduler cuts the product into jobs and
deals the jobs to units.

Three things can bind a product:

- **Bytes read.** If each job reads its own operands, a weight tile is read once for every job that uses it.
- **How fast a unit moves them.** Requests are small, and the reads in flight on a unit and on a channel are limited.
- **The Matrix Unit.** A pair takes 16 `MVMUL`s a fidelity phase. The ceilings by fidelity are in the
  [scoreboard](../learnings/performance-scoreboard.md).

A decode step's products (one tile row of `A`) are bound by reads. A long prompt chunk's come closer to compute.

## Schedules

`tile_op::matmul::Schedule` has four forms. A profile names the one a product ran.

| Schedule | A job | `K` | When |
|---|---|---|---|
| `BlockStream` ("block stream") | a block of `mb x nb` output tiles | in chunks of `kq` tiles, partial sums in L1 | large products; the default where a block is modelled or measured faster |
| `Blocks` ("whole K") | a few output tiles | whole, held in `Dst` | products whose `K` fits in L1 |
| `KBlocks` ("K blocks") | one output tile | in blocks, partials through the result in GDDR | a `K` too long for L1 |
| `Stream` | one output column of one tile row | in chunks, read while the last is multiplied | one-row products: a decode step |

**Block stream** is the form to understand. A unit reads `mb x kq` tiles of `A` and `kq x nb` of `B`, multiplies them
into its `mb x nb` partial sums, and goes on to the next chunk of `K`. Each tile of `A` serves `nb` output columns and
each tile of `B` serves `mb` rows, so a larger block reads fewer bytes. A larger block also means fewer jobs, which
can leave units without work.

- Inputs and partials each have two halves in L1. A chunk's partial is reloaded from the other half and packed into
  its own, never in place: a chunk's gather is ordered only after the scatter two chunks back, so packing in place
  could overwrite slots still being read. The number of chunks is therefore even.
- `Dst` holds up to 4 F32 output tiles at a time (a **subblock**). A tile of `A` stays in its source bank while a
  subblock's tiles of `B` pass it. `TT_DST_SUBBLOCKS=0` turns this off.
- **Pair order** (`matmul::PairOrder`) is how T1 visits the faces of a pair. `Tiles` holds both whole tiles in the
  source banks and is the fastest. `Auto` uses it where both formats can be unpacked a whole tile at a time
  (`TileFormat::whole_tile_unpack`), else `Faces`. Every order gives the same bits.
- **A pair is two words of T1's** in the `Tiles` order: its `MVMUL`s but the last from the replay buffer, then the last, which
  hands back the source banks and steps `Dst` by address modifiers 6 and 7. A word between two pairs is a cycle without an
  `MVMUL`, and at LoFi a pair is 16 cycles. The SFPU's row loops use modifier 7 too, so a subblock after a rounded
  output writes it again.
- **T0 never drains its unpackers between tiles of `B`.** An `UNPACR` takes its base address as it is issued, so the next
  tile's can be written behind it.
- **A transposed operand is read as it lies.** `B` is transposed by its unpacker on the way into `SrcA`. `A` goes to
  `SrcB`, whose unpacker cannot, so the kernel turns `A`'s tiles in their L1 slots before the product
  (`matmul::turned`): through `SrcA`, `Dst` and back, once for as long as the unit holds them. That is for an F32 `A` that
  no unit shares. Any other transposed `A` is transposed by the mover, a value at a time, about 7.7 us a tile.
- **Live rows:** where the last tile row is mostly padding, its pairs compute 8 or 16 rows, and only used rows of `A`
  are read.
- No product runs under the `MOP` expander. It is no faster on silicon, and it overflows ttsim's instruction FIFO
  ([ttsim-divergence.md](../learnings/ttsim-divergence.md)).

A block must fit three limits, and a candidate that does not is dropped: `DATA` (896 KiB of L1, see
[l1-residency.md](l1-residency.md)), `mailbox::PROGRAM_MAX` (8,192 words a program), and a unit's program cache.

## How the block is chosen

`TT_MATMUL_BLOCK` (`Session::set_block_stream`) takes `off`, `auto`, `measured` (the default) or a fixed `mb,kq,nb`.

**`auto` is a model.** For each block it estimates the slowest unit's reads and compute and the card's traffic. It
takes a block only if the estimate is under 0.9x that of the other schedules. It considers products of at least two
tile rows and two tiles of `K`.

**`measured` asks the card.** The model is often wrong by more than the difference between candidates, so a capture on
silicon times them:

1. The product's **question** is its shape in tiles, whether it is transposed, its units, formats and fidelity
   (`tensor::BlockQuestion`). Every product with the same question gets the same answer.
2. Candidates are Auto's block and a fixed list, with more small ones for up to 8 tile rows. Three climbs then step
   one side at a time while a step gains 1%, up to 64 timings.
3. Each candidate is captured as a trace of `n` copies and one of `2n`, and timed as the difference, so a replay's
   fixed cost cancels. A product timed alone favours blocks that leave units out, and a model's step does not pay what
   that saves.
4. Candidates within 3% of the best are timed again and the median decides.

A candidate that cannot be captured is skipped and printed. If the card fails, the measurement stops and Auto's block
is kept.

**Where `measured` does not measure:** eager products, ttsim, batched products, and sessions with
`Session::set_measurement(false)` (dummy cards). These run Auto's block. Eager products stay unmeasured because timing
candidates costs more than an eager run gets back.

**One-tile-row products of more than one row** (a batch of sequences, a short chunk) have their own question,
`tensor::ThinQuestion`: columns unshared, `A` pulled from 8, 16 or 32 holders, a one-row block `[1, kq, nb]`, or that
block with `A` pulled. It is asked only with `TT_OPERAND_REUSE=auto`.

### Where the choices are kept

- `<cache root>/blocks/<fingerprint>.tsv` holds the answers. The fingerprint covers the kernels' source, the firmware
  and every `TT_*` variable, so changing any of them asks again.
- `<cache root>/shortlists/<product>.tsv` holds each question's five fastest candidates and the best of each kind,
  across builds. After a kernel change only the shortlist is timed, and it is trusted only if each time is within 10%
  of the old one.
- `TT_BLOCK_CHOICES=<file>` pins a file of answers. **Use it for an A/B**: otherwise the two arms may answer a
  question differently, and the difference you measure is the blocks'. The optimization skill's workloads keep such
  files (`.agents/skills/optimization/workloads/*/blocks.tsv`).
- `TT_CACHE_DIR` moves the root, `TT_CACHE=0` turns it off ([configuration.md](configuration.md)).

A stale or different choice costs speed, never bits: every schedule keeps the same accumulation order.

## Sharing reads between units

`TT_OPERAND_REUSE` (`Session::set_operand_reuse`), default `auto`. Results are bit for bit the same in every mode.

- **Pull.** Units in a group need the same strip of `A`. A few **holders** read it from GDDR, and the others copy it
  from a holder's L1. Credit words order the copies: a holder posts "ready", readers post "freed", and a holder does
  not reuse a slot before its readers have freed it. Under `auto` the candidates include blocks with `A` pulled from 4
  holders a group. `B` is not pulled: the holders' outgoing traffic then binds.
- **Multicast** (`mcast[:a|b|ab]`, opt-in). Senders read a strip and multicast it, `A` along grid rows and `B` down
  columns, over a full rectangle of units. It wins on some large shapes and loses on others, so the default does not
  use it.
- A linked product's programs are placed on every unit before any mover list is queued (`Session::place_linked`). A
  unit that waited for a credit from a unit whose program did not fit would wait for ever.

## A weight stream

`matmul::weight_stream` is a form of its own, outside `tile_op`. Each unit keeps a strip of `A`, two tile rows of a part
of `K`, in L1. The columns of `B` pass by in chunks, each read from GDDR once and multicast. A unit's partial sums stay in `Dst` for
all of its `K`, so nothing is reloaded.

- **Parts.** Where a strip does not fit, `K` is cut over up to four units. Each hands its FP32 partial to the unit of the
  next part, so every sum takes its tiles in the same order as in one unit, and the bits do not change.
- **All of `A` is read before the first columns are done.** Every unit needs its whole strip for its first subblock. Where
  `A` is large beside `B`, its reads stand in front of the product and GDDR has little to do after them.
- **Who sends** (`Feed`). `Stream`: one of the units that compute. `Spare`: a unit beside them that does nothing else.
  A sender's rectangle and its tree pass no other sender's: two multicasts that meet can jam the NoC
  ([operating notes](../learnings/silicon-operating-notes.md)).
- **A chunk costs the slower of its kernel and its sender.** A sender takes about 5.6 us for a chunk of 140 KB, so a kernel
  of fewer cycles than that waits for it: LoFi products, and HiFi2 ones of a BF16 `B`, whose chunks hold fewer tiles.

A capture chooses `Stream` for HiFi2 products of a BF16 `A` and a block-float `B` (`weight_stream::choose`).

## Compiled programs

`tt_kernels::compiled` holds programs written whole: every unit's job laid out together, where an op's builder lays out
one job and deals copies of it. `Session::compile_gemm` makes a large dense product whose `B` is
sent by spare units (`compiled::Gemm`), cut as its time model says or as asked. `Session::submit_compiled` runs it. No
model calls it yet; training calls the product below.

### A product that goes round the grid

`Session::compile_rotated` makes the faster one, for products whose every side is large (`compiled/rotated.rs`). Every unit
multiplies, and keeps the sums of its own block of the product in L1, where the packer adds to them. `K` passes by in chunks:

- **`B`.** A unit reads one chunk of its columns in each group of ten from GDDR. Every other one it copies out of the L1 of the
  unit above, over NoC #0, after that one has used it.
- **`A`.** All units of a row work on one chunk. Those at the row's ends multicast its strip on NoC #1; the others read it
  from GDDR, a piece each, and write the pieces to them. A strip lands in one of three places, two of them under the kernels.
- **The result** leaves all at the end, as FP32 or as BF16. Under the performance contract the packer rounds it
  (`Out::Bf16TiesAway`), which is the fastest; `Out::Bf16` rounds ties to even on the SFPU and costs more than its bytes save.

`A` may be FP32, BF16 or BFP8. The smaller its tiles, the fewer chunks `K` is cut in, and the less goes over the NoC: at LoFi a BFP8 `A` is
a fifth faster than a BF16 one.

No step waits for what the step before it sets off, and a chunk's kernel starts while the one before still packs. It needs
three rows of units, blocks at most 64 tiles wide, and room in L1 for blocks, strips and chunks: `compile_rotated` says so
where it does not have them. The packer's counters reach 64 tiles. In a larger block it starts again at the address of the
block row that it has come to.
On ttsim and a card it is exact wherever its sums are.

- **A transposed `B`** is read as it lies, its tile `(j, k)` to where tile `(k, j)` belongs, and the unpacker turns each. A
  weight laid by column is read in whole runs then too.
- **Who uses it.** Its partial sums are rounded a chunk at a time, so a caller has to allow any order of adding
  (`ResultAs::sums`, `SumOrder::Any`). `burn-tt` does that for the products of a training capture under the performance
  contract, and for no others: not under the reference contract, and not in an inference trace. The session
  then uses it in a capture with measured blocks for a product of 512 rows or more that is large enough
  (`Rotated::pays`), and the blocks wherever it cannot be cut so.

### The checks

Before a tile is touched, `submit_compiled` checks the lists that it would send:

| Check | Refuses |
|---|---|
| tiles | jobs laid out for other tiles than the session's, which the card's ARC lists |
| L1 | a plan that overlaps, or that leaves the arena (`l1::check`) |
| entries | what the mover would not decode, an address outside the arena, a tile with no part in the program |
| multicasts | two units' trees that share a router |
| GDDR | a read or a write outside the tensors it declares |
| credits | a program that would wait for ever, or leave a credit word that is not zero |

The credits are checked by running all units' lists on the host, in the tightest order a card could fall into
(`compiled/flow.rs`). That is the program itself, not a description of it that could differ. A kernel's code needs no check here:
only `code::Code` makes it, and it has validated what it fused.

That shows that every wait ends, not that a slot is free when it is written again: a credit that is there but counts too
much would pass. No check knows a wrong address from a right one inside the declared tensors. Two forgeries in
`step510_compiled_gemm` show that the product does.

## Reads

- **Weights are laid by column** ([storage-formats.md](storage-formats.md)), so a job that reads whole columns asks
  for up to 16 KiB at a time.
- **Reads in flight a unit** are capped: 8 for tiles, 2 for a stream of F32 weights, 3 for packed ones. More does not
  go faster: 120 units then queue on the same channels.
- **Prefetch.** While one op runs, units already read the next product's `B`: idle units (up to 40), and busy ones
  once their own reads are out. The cap is 2 reads, or 1 with weights laid by column, whose requests are larger: more
  would slow the small op they run beside. Prefetched reads have their own transaction id, so an op that drains its
  reads does not wait for them.
  A one-row blocked product reads up to two chunks ahead, one a half of `B`'s ring. The first chunk's half is the upper
  one, at the arena's end: an op that plans below it lets the first chunk be read, and that is the one the product waits
  for. The mover holds two prefetches, so queueing both holds up nothing after them: their reads go out while the unit
  waits. A third one issues what is left of the first two.
- **Fewer units for one-row products.** From 32 tiles of `K`, a one-row product runs on 64 units with an F32 `B` and
  96 with a packed one. Every unit reads all of `A`, and more units queue on the channels.
- **Even deal.** The columns of a one-row product are dealt evenly over all of its units, those that read ahead
  included.
- A one-row `A` with at least 32 tiles of `K` is packed into whole tiles first, and each unit reads it once.

## Numerics

- The order of a sum is fixed: `K` ascending in groups of eight products (`MatmulMode::Fast`), partials in F32. Only a
  [product that goes round the grid](#a-product-that-goes-round-the-grid) adds in another. Blocks, sharing, pair order and the number of units do not change a bit. `step158` holds the bound of a group's
  rounding.
- Packed operands are read in their own format. The result is bit for bit the F32 product of the decoded values.
- A BF16 result (`matmul_dram_as`) is rounded once, at the end of its `K` chain: with ties to even by the SFPU, or with
  ties away from zero by the packer, which costs nothing (`Bf16Rounding`). `burn-tt` asks for the second under the
  performance contract ([storage-formats.md](storage-formats.md#where-conversions-happen)).
- **Fidelity** is `TtConfig::fidelity`, `HiFi4` by default under both contracts. The performance contract changes
  formats and allows other orders ([storage-formats.md](storage-formats.md)); it does not lower the fidelity. Muse
  Glimmer asks for `HiFi2` itself (`glimmer::traced::FIDELITY`). `TT_DERIVED_FIDELITY=1` runs only the phases that the
  operands' formats can affect; the bits then differ where a product overflows F32.
- Lower fidelity speeds up only products bound by compute. At one row it moves nothing.
- Packer L1 accumulation is used only by a product that goes round the grid. It gives other bits, and in blocks the
  reloads that it saves are a small part of a deep product ([failed-approaches.md](../learnings/failed-approaches.md)).

## Other products

| Form | Entry | What it is |
|---|---|---|
| Batched | `Session::matmul_dram_batched`, `_with` a `BatchedLayout` | many small products in one op, each reading a tile-aligned block of `A` and `B` where it lies. Each item gets a share of the units, and may run as Auto's block |
| Grouped | `Session::matmul_grouped` | experts' products: a page of 32 rows for one expert ([mixture-of-experts.md](mixture-of-experts.md)) |
| Row products | `burn_tt::row_products`, `Session::sum_products_columns` | sums of F32 products on the SFPU, in row order: small, exact scores where the Matrix Unit's rounding would change a decision. `TT_ROW_PRODUCTS=0` composes them from Burn ops |

## Limits

- A packed `A` cannot be transposed: store its transpose. `I32` and `Bool` are refused; `int_matmul` is another path.
- A BF16 result has no `KBlocks` form, because its partials would be rounded in GDDR. A `K` that fits neither L1 nor a
  block stream must return F32.
- Padding matters only along `K`. It is refilled with zeros if the operand does not already declare it zero.
- A fixed `TT_MATMUL_BLOCK` that does not fit prints a line, and the product runs another schedule.
- Blocks are chosen a product at a time. The choice does not see that a barrier follows, or that a neighbour reads the
  same operand.
- Batched products are never measured.

All `TT_*` settings of products and of reading ahead, with their defaults, are listed in
[configuration.md](configuration.md#tuning-knobs).

## Analysing a slow product

1. **Which form ran?** `cargo xtask bench --release --profile --device 0 --filter <bench>`, then `cargo xtask profile
   op <name>`. The profile names each product's schedule, block, units, whether the block was modelled or measured,
   and the rivals. See [profiling.md](../learnings/profiling.md).
2. **What binds it?** Compare its time with three floors: GB moved over the card's bandwidth, the slowest unit's bytes
   over a unit's rate, and pairs times the pair cost over units. If the time is near the largest floor, the shape must
   change. If it is far above, something waits.
3. **Reads or compute?** `TT_PROFILE_DETAIL=pipeline`, then `cargo xtask pipeline-report <dir>`, shows how much of
   each unit's work is reads, credits and math. Three probes bound a fix without building it, and give wrong results
   on purpose: `tensor::probe_skip_a_reads`, `tensor::probe_skip_block_gathers` and `matmul::probe_skip_reload`. `matmul::probe_accumulate` puts the packer's
   accumulation in the reload's place, and the product stays right.
4. **Is another block better?** `silicon_probe_block_sweep` sweeps blocks for a shape (`TT_PAIR_SHAPES`,
   `TT_SWEEP_FORMATS`, `TT_SWEEP_CONTRACT=performance`). `silicon_probe_performance_contract` has a language model's
   products at one row, a batch and a chunk (`decode_products`, `prefill_products`, `prefill_map`).
5. **Try it in a model step**, with `TT_BLOCK_CHOICES` pinned for both arms. A product that is faster alone can slow
   the step, because its reads compete with its neighbours'.

Read [failed-approaches.md](../learnings/failed-approaches.md) before building anything: more units, more reads in
flight, balanced deals and other layouts have been measured.

## Gates

| Gate | Holds |
|---|---|
| `step18_dram_matmul`, `step20_many_tiles` | GDDR products equal the host-staged one, on any number of units |
| `step241_one_matmul_builder` | every pair of operand formats, on every schedule |
| `step68_k_block_matmul`, `step158_matmul_accumulation` | long `K`; the rounding bound |
| `step229_block_stream_product` | block streams and pair orders, with chunks in reverse as the negative control |
| `step246_dst_subblocks`, `step203_live_rows` | subblocks; trimmed last rows |
| `step244_operand_reuse`, `step274_operand_multicast` | pull and multicast |
| `step445_weight_stream`, `step510_compiled_gemm` | weight streams; compiled programs, refused ones included |
| `step190_thin_matmul`, `step204_packed_thin_a`, `step198_resident_activation` | one-tile-row products |
| `step205_weight_prefetch`, `step216_busy_prefetch`, `step268_column_weights` | reads ahead; weights by column |
| `step239_packed_weight_products`, `step269_performance_contract`, `step270_native_bf16` | packed formats and BF16 results |
| `step514_packer_rounded_products` | BF16 results rounded by the packer, on every schedule; `rates` times them |
| `step60_batched_blocks`, `step184_ragged_batched_matmul`, `step324_route` | batched products; row products |

After any change here also run `step12_mnist` on card 0, and `cargo xtask conformance --release`.
