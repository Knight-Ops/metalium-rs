# Zero-copy data movement: one mechanism, where it pays (proposal, 2026-11-29)

Status (2026-11-29, `tp-mesh`): **Z0 done; Z1's ring built and measured.** Z0 (d), a Tensix NC writing and crediting
an Ethernet tile's L1 on NoC #1, passed on silicon (`step297_eth_push`). The E1 ring's wire protocol runs 39-47 GB/s at
16-32 KiB pages (`1795976350`-`dfab01a`); its ends are the work: one NC pushes ~21 GB/s, and E1's NoC #1 reads from GDDR
only ~15 GB/s, and several producers into one ring were slower, not faster (its slots too few to hold their batches;
killed). So data leaves GDDR on NoC #0 (B) and is pushed by one producer a ring into E1's slots on NoC #1, never pulled
by E1 from GDDR (~19 GB/s an E1); `Mesh` stays on queue mode (its exchange 3.1 / 7.7 us since its lists load once a trace) until
the push ring beats it ([tensor-parallelism.md](../plans/tensor-parallelism.md), Z1). The original status line follows.

Original status: **proposal, not built.** A viability study and a design. Nothing here was run on a card; every number is
quoted from a measurement with its source, or marked **[est]** (an estimate worked out here) or *inferred* (a
conclusion the code or docs do not state). Code citations are to the `tp-mesh` tree (`/mnt/nvme/metalium-rs-tp`),
except `burn_tt::distributed`, `mesh_pair` and `tt-mnist/src/dp.rs`, which exist only on `dp-training`. tt-metal
citations are to `/mnt/nvme/tt-metal` at `a11d86c19d3`, most of them through
[tt-metal-ethernet-review.md](../learnings/tt-metal-ethernet-review.md) (§ numbers below are that review's).

Lanes it touches: [tensor-parallelism.md](../plans/tensor-parallelism.md) (W10, T1-T4), the data-parallel lane
(`docs/plans/data-parallel-training.md` on `dp-training`), W2/G1 (prefill), and training traces.

## Summary

- **The mechanism is the one the repo already has: `channel::Ring`.** A producer writes page `k` into slot `k % depth`
  of a ring its consumer owns, then credits the consumer; the consumer waits, uses the page and frees the slot
  (`crates/tt-kernels/src/channel.rs:156-405`). This proposal makes that the only way data crosses a boundary. It adds
  one kind of slot (in an Ethernet core's L1), one relay process (E1, which forwards a ring's pages over the wire), and
  one rule: **a credit that an existing barrier already proves is elided; one that it does not prove rides that
  barrier's list rather than adding an op.** Everything else is already there: residency's handoffs, packed twins,
  `CREDIT` / `WAIT_CREDIT`, `Mesh`'s persistent words.
- **Where it pays, ranked** (§4): (1) the card-to-card gather as a ring with no op and no allocation of its own, the
  go/no-go for tensor parallelism at batch 1; (2) row-form payloads (a packed twin's half) on the wire; (3) gradients
  over a pipelined ring instead of the host, overlapped with the backward pass; (4) prefill's `A` delivered from L1
  shards instead of being re-read 23-59x from GDDR; (5) training's parameters updated in place instead of a
  `copy_into` a parameter a step.
- **Where it does not pay:** more L1 handoff at batch-1 decode (the small ops move 26 MB a step; they are bound by
  their count and barriers, D0), credits replacing barriers in general (edge credits, deleted 2026-11-28), landing a
  gathered row in every consumer's L1 by multicast, host-to-GDDR without the card's L1 hop, and striping a symmetric
  exchange over both links.
- **First step:** the measurement, not a build. Take the 38.7-us exchange apart (`traced_exchange_decomposed`, built)
  with E1's trace ring stamped in the same replay, and prove E1 clean on NoC #1. Then the slotted ring in E1 (Z1).

---

## 1. What "zero copy" means on Blackhole

### 1.1 The places and the paths

| Place | Size | Written by | Read by | Rate (measured) |
|---|---|---|---|---|
| GDDR6 | 32 GiB, 8 channels | NC (NoC #1, one port a channel); E1; host DMA through a Tensix | B (NoC #0, two ports a channel); E1 | 469-511 GB/s reads, 389 writes (scoreboard:59-65) |
| Tensix L1 | 1,536 KiB a tile; `DATA` 896 KiB | its own packer (T2); peers' NC (`WRITE_L1`, `WRITE_L1_MCAST`) | its own unpacker (T0); peers' B (`READ_L1`) | NoC link 86.4 GB/s a direction; NC write 74.9 GB/s a tile (PL:268) |
| Ethernet core (E1) L1 | 512 KiB; customer buffers `0x20000..0x70000`, 320 KiB (`tt_isa::eth::BUFFERS`, `crates/tt-isa/src/eth.rs:154`) | the partner E1 over the wire (TT-link L1 write); any NoC initiator | its own TX queue; E1 itself | wire 48-51 GB/s a byte a link (scoreboard:66) |
| Host memory | pinned 1 GiB hugepage ring (`HOST_DMA_STAGING`, `session.rs:1114`) | host (tilize into it); card (downloads) | card DMA (uploads); host (detilize) | DMA 19-27 GB/s raw; session transfers 8-9.6 up, 5.5-6.7 down, host-tilize bound (PL:276, dp-training PL:522) |

The NoCs carry everything on a card. Their rules bind the design:
- **B reads on NoC #0, NC writes on NoC #1** (`streaming-dataflow-architecture.md:32-40`); each GDDR endpoint belongs
  to one NoC (SYS-1419, `DramChannel::owns`; ttsim divergence row 73).
- **E1 belongs on NoC #1**, because Blackhole's base firmware on E0 uses NoC #0 concurrently (review §1.1, E1 in §4;
  `active_erisc.cc:239-244`, `erisc_datamover_builder.hpp:250-253`). E1 on NoC #1 is built and gated on ttsim, not yet
  run on silicon (tensor-parallelism.md, "E1 hangs").
- **NoC #1 owns one GDDR port a channel**, so an E1 reading GDDR on NoC #1 has half the endpoints B has. Its rate is
  unmeasured (tensor-parallelism.md T3, S3: "measure an E1 NoC #1 read's rate before relying on one").
- **The wire writes only into the partner Ethernet core's L1** (or one of its MMIO registers). Nothing on the wire lands
  in a Tensix tile or GDDR directly (`EthernetTile/EthernetTxRx.md:24`, `:73-75`).

### 1.2 What counts as a copy

**A copy** is a byte written to a place its consumer does not read from, then moved again by a step whose only work is
moving it: store and forward. **Zero copy** means every byte is written by its producer into the slot its consumer
reads, and the handoff is a credit.

Some moves are not copies, because nothing can do them in one step. **These are inherent:**
- **Crossing a boundary that no single agent spans.**
  - *The wire.* Only E1 L1 to E1 L1 is possible, so a card-to-card byte takes at least three hops: the producer
    writes it into the sender E1's slot, the wire carries it, and the receiver E1 writes it out. tt-metal's fabric
    has the same three hops (review §1.2).
  - *PCIe.* A NoC read lands in the reader's L1, so an upload passes through a Tensix L1 on its way to GDDR
    (`host_dma_jobs`, `tensor.rs:1243`).
- **Layout changes the hardware needs:**
  - tilize and detilize (row-major to 16x16 faces);
  - BFP packing (a shared exponent per 16 values);
  - the packer's format conversion.

  These are transformations, not copies. The rule is to fuse each into a step that exists already: pack at the
  producer, tilize while writing the pinned page.
- **Format changes the contract requires:** rounding to BF16 at pack under the performance contract (ADR 0006,
  FP32 math rounded once at pack). Under the reference contract, F32 values cross unchanged.
- **Fan-out:** one producer, several places that consumers read (a row's tiles and its packed twin; the local GDDR slot
  and a remote card's ring). This is several writes from the same L1 source, not a copy, as long as no step reads a
  place only to write it again.

**Push or pull.** A consumer reading a producer's place over the NoC is also zero copy: B pulling `A` from holders'
L1 (`READ_L1`), or E1 reading a gradient where the backward pass left it in GDDR. Push is preferred where a read is
slow or adds a round trip to latency, which means E1 on NoC #1. Pull is acceptable where the producer's place is the
consumer's natural input anyway, as GDDR is in today's scheduler. A design that pulls must keep the producer's slot
alive until the read completes, which is the same free credit in the other direction.

**A GDDR round trip is not automatically a copy.** In today's scheduler GDDR is where most consumers read. An op that
writes GDDR and a consumer that reads it there is one write and one read: zero copy by this definition. A GDDR round
trip is a copy only when the data was already in the consumer's L1 or on its way to another card.

---

## 2. The mechanism: the ring

### 2.1 The rule

> Data crosses a boundary only through a **ring**: `depth` slots owned by the consumer side, a page written into a slot
> by its producer, then a **credit** to the consumer (`received`). The consumer waits, uses the page and **frees** the
> slot (`freed`). Rings and their words are **persistent**: placed by the planner once, held by traces, never reset by
> the card (counts run modulo 2^32, and each replay leaves them where it found them). **Nothing is staged:** no step
> exists whose only work is to read a place and write it again.

### 2.2 What already exists, and is the mechanism

| Piece | Where | What it already does |
|---|---|---|
| `channel::Kind` | `channel.rs:47` | `Local`, `Remote` (producer writes consumer's L1, credits by NoC atomic), `Broadcast`, `Gddr`, `Roles` |
| `channel::Slots`, `Ring` | `channel.rs:145`, `:168` | a ring of `depth` slots in consumers' L1 or in GDDR; `send` (`:320`: wait for the slot's free, write, credit every consumer), `receive` (`:365`), `fetch` (`:370`), `free` (`:398`) |
| `Ring::check_send` | `channel.rs:406` | refuses a producer list that writes outside its slot, before the slot is freed, after the credit, or credits before all bytes are written |
| `channel::Graph::check` | `channel.rs:502`, `:520` | rates balance, deadlock refused before emission (DC §7) |
| `channel::prepare` | `channel.rs:710` | the host writes initial counts before either side runs |
| `dm::op::CREDIT`, `WAIT_CREDIT` | `crates/tt-isa/src/dm.rs:618`, `:627` | the credit drains the mover's writes, then sends one atomic (credit after data, T7); the wait is a fenced, abort-aware local poll |
| op-level credit words | `tt_isa::dm::CREDITS`, 8 words (`dm.rs:321-323`) | words outside any arena; an op credits back down to where it began |
| Planned residency | [planned-l1-residency.md](../completed-plans/planned-l1-residency.md), on by default | products write their outputs into their readers' L1 ("write both"); the residual stream, RMSNorm and `silu_mul` read no GDDR in captures. **This is a `Ring` with `Slots::L1` whose credits a barrier proves.** |
| Packed twins | `set_packed_twins`, `session.rs:10485` | a one-row result also writes its row packed `[K/32, 32]` from the same L1: a fan-out write in the consumer's layout |
| `Mesh` words | `mesh.rs:41-47` (`BELL`, `ARRIVED`), `:401` | persistent credit words for card-to-card, credited back down each exchange |
| E1 queue mode | `eth_e1.rs`, `tt_isa::eth::mover::queue` (`eth.rs:546-640`) | device-started transfers, a doorbell, a signal by NoC atomic, vectored pieces, bounded waits, quiesce |

Measured costs of the parts: a credited handoff between two units is **1.81 us** against a two-unit barrier's 2.59-2.66
(`silicon_bench_channel_credit`, `1793200301`; scoreboard:73). An E1 exchange round of 4 / 16 KiB is **2.46 / 3.00 us**
(`1795960810`; scoreboard:69).

### 2.3 What the ring needs that it does not have

1. **A slot kind in an Ethernet core.** Add `Slots::Eth { tile, base }` and an E1 endpoint. Producers write into it
   with `WRITE_L1` and credit it with `CREDIT`. Both refuse any coordinate but a Tensix's today
   (`is_tensix_geometry`, `dm.rs:560`, `:615`). The extension accepts the translated coordinates `(20..31, 25)`, but
   only those of Ethernet tiles that ARC reports enabled and whose E1 runs the ring image, and only into the ring's
   region. Coordinates are the same on both NoCs under translation (`NoC/Coordinates.md`, the table's `Y = 25` row).
   NC's writes and credits already go out on NoC #1 (`dm.rs:565-581`, `WRITE_NOC`), so a push into E1 is on NoC #1.
   *Inferred:* the hardware permits this, since tt-metal workers write payloads into ERISC L1 slots
   (`edm_fabric_worker_adapters.hpp:352-368`). Gate it on ttsim first, then in an isolated silicon gate: a write to a
   non-existent Ethernet coordinate is the harvested-tile hang class.
2. **A relay.** E1 is a process with one input ring and one output ring:
   - its TX slots are the input ring's slots;
   - its partner's RX slots are the wire ring's slots;
   - the consumer's place (GDDR or L1) is the output ring's slots.

   `channel::Graph` gets E1 as an endpoint kind with rates of one page in, one page out. Its deadlock check then runs
   over **both cards' graphs joined at the relays**, so a ring too shallow for a cross-card cycle is refused before
   emission.
3. **Pages with many writers.** `Ring` has one producer and many consumers. A split product's output row half is
   written by 32-96 units, each its own columns. A page with `N` writers is complete at `received = N (k + 1)`. This
   is synchronous dataflow's tokens per firing (`End::tokens`, `channel.rs:63-71`), already in the graph's vocabulary.
4. **Credits that ride barriers.** In the per-op scheduler every op ends in a barrier (DC T10). So:
   - A credit that a barrier already orders is dropped. This is what residency does today, and why it needs no words.
   - A credit the barrier does not order, such as a remote card's arrival, goes into the list of the unit the barrier
     waits on, before its arrival. It is not an op of its own: `WAIT_CREDIT` on `ARRIVED` in unit 0's last list
     before the barrier means every unit's next op starts after the data.

   This is the difference from edge credits (killed 2026-11-28, failed-approaches:70). Edge credits *replaced*
   barriers with per-edge waits, and the waits cost more than the barriers at batch 32. Here no barrier is removed and
   no op is added. A wait is placed only where data arrives from outside the card's barrier domain.

That is the whole extension. No second protocol, no new mover op family. `Mesh::exchange`'s op (`mesh.rs:401-436`,
`submit_jobs_on_first`), its allocation (`Session::empty`, `session.rs:3700`, via `mesh.rs:242-245`) and its per-replay
list reload (`mesh.rs:468-479`) all disappear into rings placed at capture.

### 2.4 The three cases

**(a) Tensix to the far card's Tensix or GDDR** (§5 has the detail):
1. The producer's NC writes the page into the sender E1's TX slot on NoC #1, as a fan-out beside its local write. It
   then credits E1's `READY`, a word in E1's own L1. E1 never reads a doorbell over the NoC.
2. E1 sends the slot over TT-link into the partner's RX slot, followed by a 16-byte record on the same TX queue, so
   the record lands after the data (review §1.4).
3. The partner E1 writes the page out to the consumer's slot on NoC #1, with a transaction ID per slot and no wait.
   Once the write is acknowledged, it credits the consumer's `ARRIVED` word by a NoC #1 atomic.
4. Acks go back on the wire: a first-level ack frees the TX slot, and a completion ack frees the RX slot (review §1.2).

**(b) Tensix to Tensix between consecutive ops.**
- A residency handoff is already a ring with `Slots::L1` whose credits the op barrier proves. Nothing changes for
  batch-1 decode (§4, not viable as a lever).
- For prefill and batched decode, G1's "activations L1-sharded between consecutive ops" is the same ring with
  `Slots::L1` placed in the consumer's *sender* layout. The producer writes each output tile into the L1 of the unit
  that will multicast it to its row strip. The product's `A` senders then gather nothing from GDDR (§4 item 4).

**(c) Host to card.**
- The pinned staging ring is the producer's slot ring already. The host tilizes straight into it
  (`staging_region`, `session.rs:4374`, synced only on wrap), and the card's B reads it into L1 and NC writes GDDR.
  The L1 hop is inherent.
- Downloads mirror this: the card writes the pinned page and the host detilizes out of it (`dma_download`,
  `session.rs:5002`).
- The ring vocabulary changes nothing here. What is left is the host's own extra copies (§3, H-rows) and paths that
  skip the DMA altogether (BF16 weights over the BAR).
- **Data-parallel gradients leave this path entirely:** they become case (a).

### 2.5 Placement and lifetimes

- **Tensix rings** are declared as today, through `l1::Requirements::channel` (`l1.rs:451`). Their lifetimes cover trace
  holds and concurrent ops (`l1::Kind::Credit`, a word alone in its 16 bytes). Residency's planner places
  cross-op slots over a captured graph (planned-l1-residency.md, "The mixed planner").
- **E1 rings** get the same treatment in a small `eth::Requirements` over the customer buffers
  (`0x20000..0x70000`, 320 KiB; firmware's `0x6000..0x7000` and `0x72000..` untouched, `eth.rs:125`). Today's fixed
  `TX_STAGE` / `RX_LAND` (128 KiB each, `eth.rs:437-438`) become the ring slot region. The list and pieces
  (`eth.rs:606`, `:626`) become ring descriptors.
- **Defaults must scale.** E1 L1 is a fixed 320 KiB, whatever the model. The consumer's slots are the tensors it
  would read anyway: a gathered half lands in the whole-width tensor the T4 design already allocates
  (tensor-parallelism.md T4, "No join op"). **No default holds anything twice and no GDDR grows.**
- **Traces.**
  - A mesh trace's rings are placed at capture and their descriptors loaded into E1 once.
  - A replay rings and waits on the same words, credited back down, as `Mesh` does now (`mesh.rs:409-424`).
  - The host writes no E1 word per replay.
  - Trace holds keep the consumers' destinations and E1 regions alive. `Session::restore_programs`
    (`session.rs:7451`) is unaffected: rings are data, not programs.

### 2.6 Hazards and how the ring meets them

| Hazard | Source | How it is met |
|---|---|---|
| Credit before data | NoC T7: a write then an atomic is unordered | `CREDIT` drains the mover's writes first (`dm.rs:607-618`). On the wire, the record follows the data on the same TX queue (review §1.4) |
| A TT-link slot reused while the TX queue may re-send it | "it may need to read the packet data out of L1 several times if re-sends are required" (`EthernetTxRx.md:100`) | A TX slot is freed only by the partner's first-level ack, never at `cmd_ongoing` clear |
| E1 on NoC #0 | review H1 | E1 issues on NoC #1 only. Tensix pushes into E1 come from NC (NoC #1); B never writes an E1 |
| SYS-1419 | divergence row 73 | E1 writes GDDR only through NoC #1's port (`DramChannel::endpoint`), as NC does, so both are on the same NoC at that endpoint. Consumers read the other ports on NoC #0 |
| Deadlock across cards | a ring full on one card while the other waits | `Graph::check` over the joined graph (§2.3.2). Each replay's pages are bounded by the ring's depth and checked |
| A lost increment | `1795962800`, under NoC #0 | `ANOMALIES` / `LAST_OLD` stay (`eth.rs:578-587`). A credit word has one incrementer per ring |
| Parking mid-request | review H4 | the quiesce handshake (`QUIESCE`, built) before any park. Rings are drained at quiesce |
| Harvested or absent coordinates | T9, AGENTS.md | Ethernet coordinates only from ARC's enabled set, refused by the host and in `dm` checks. ttsim and an isolated gate before any list sends one |
| A trace reading stale data | failed-approaches:60 (residency and two products in one op) | a ring's slot is reused only after its free credit or a proven barrier. `check_send` already refuses the unproven case |

---

## 3. Inventory: where data is written once and moved again today

Workloads: the 1.7B decode at batch 1 (B1) and 32 (B32), Qwen3.5-4B decode (Q4), prefill chunks (PF), MNIST and the
small transformer training (TR), data-parallel (DP) and tensor-parallel (TP). "PL" is performance-log.md.

### 3.1 Card to card

| # | What moves twice | Code | When / workload | Bytes | Time |
|---|---|---|---|---|---|
| C1 | `Mesh::exchange`: producer writes GDDR, a barrier, an op on unit 0 (`CREDIT` bell, `WAIT_CREDIT`, `CREDIT` back), E1 polls a Tensix doorbell over the NoC, E1 reads GDDR pieces into `TX_STAGE`, wire, `RX_LAND`, E1 writes GDDR pieces, atomic, the consumer reads GDDR | `mesh.rs:238-283`, `:366-436`; E1 `doorbell` `eth_e1.rs:393`, `send_vectored` `:303`, `receive_vectored` `:336`, `signal` `:417` | every TP gather; DP gradient exchange | 64 KiB of F32 tiles for a `[1, 512]` row (2 KiB of data) | **38.72 us** traced, 59.27 at 256 KiB (`1795962825`); ~31 us fixed, 9.3 GB/s a byte through GDDR pieces (tensor-parallelism.md, "Transfer speed") |
| C2 | A new tensor allocated per exchange | `mesh.rs:242-245` → `Session::empty` `session.rs:3700` | every `Mesh::exchange` / `exchange_many` | — | in C1's fixed ~31 us; `exchange_into` (`mesh.rs:261`) avoids it |
| C3 | Each replay reloads E1's transfer list from the host, after a host wait for the sender to idle | `Mesh::replay` `mesh.rs:468-479`, `load` `:379`, `settle_sender` `:208` | every mesh trace replay | 32 B an entry, 32 B a piece | unmeasured; a host wait a replay |
| C4 | E1 store and forward: NoC in, then wire, then NoC out, in series on one core | `eth_e1.rs` `send` `:352`, `receive` `:456` | every transfer | — | 22.3 GB/s a byte against the wire's 48-51; three stages in series give 20.8 (PL:489-541) |
| C5 | Whole 32-row tiles for one decode row | `slot_ranges` `mesh.rs:536-566` | TP decode gathers | 32x the row's bytes. 4 TP gathers a layer, F32/BF16 tiles: ~448-576 KiB a layer a direction, 10.5-13.5 MB a step **[est]** | at 22 GB/s, 0.49-0.63 ms a step **[est]** |
| C6 | BF16 widened to F32 for the old mesh path; A and B sent whole to the peer and C back each product | `MeshEngine::matmul_bf16_widened` `burn-tt/src/server.rs:5467`; `Fabric::matmul_resident` `tt-kernels/src/shard.rs:369` (transposes, `copy_blocks`, `transfer_tensor`, `gather_rows`) | `Topology::Cards` products (proof of concept) | 2x on BF16 operands, plus A whole | host-posted 6.47 us a transfer in a stream (PL:10820-10846); replaced by T4 |
| C7 | DP gradients through the host: GDDR → L1 → pinned page (detilize) → host → pinned page (tilize) → L1 → GDDR | `HostStaged::all_gather`, `distributed.rs:67-118` (dp-training); traced form `tt-mnist/src/dp.rs:410-506` | every DP step | MNIST 2.14 MB a card each way; transformer 0.17 MB in 19 tensors | MNIST **0.77 ms down + 0.54 up = 1.31 ms** at 2.8 / 4.3 GB/s a card; transformer 0.34 ms down, ~18 us a transfer (data-parallel-training.md:222-237, dp-training). The DP step is 3.38 ms against one card's 1.34 |

### 3.2 On the card

| # | What moves twice | Code | When / workload | Bytes | Time |
|---|---|---|---|---|---|
| K1 | Products' `A` re-read from GDDR by every unit of a row block | the block gathers (`GATHER`) | PF at 128-256 rows | `A` read 23-59x: 121 MB of `A` a layer for 0.5-2.1 MB of activations at 128 tokens | the products 607 us a layer against the weights' 139 at 512 GB/s; `A`'s reads bound at **-5.8 / -6.0 ms** a 128 / 256-token chunk (PL:2562-2600; roadmap W2 "Short-chunk products", P0) |
| K2 | `A` gathered from GDDR by the multicast senders | W2 / G1 multicast product | PF at long chunks | one gather a strip | without the senders' gathers the product +9% / +17% (roadmap, G1 box) |
| K3 | Activations through GDDR between ops where residency does not reach | the per-op scheduler | B32, PF | B32: `[32, 2048]` F32 = 256 KiB a tensor, ~10 a layer **[est]** | unmeasured at B32; at B1 residency already removed most (PL "Residency on by default") |
| K4 | Packed twins written and never read (an op writes a row as tiles *and* packed where the next op reads one) | `packed_twin_writes`, `tensor.rs:~4545` | B1 (F32 era) | **38.7 MB a step**, 147 tensors (planned-l1-residency.md:240-242) | residency's resident twin replaced both writes in captures; at BFP8 today unmeasured |
| K5 | A separate packing op when no twin exists | `pack_row` `tensor.rs:2237`, `Session::pack_row` `session.rs:8004` | eager; any product whose `A` producer writes no twin | `[1, K]` → `[K/32, 32]` | "97 packing ops a step, ~6-7 us each" before twins (decode-to-bandwidth.md:285) |
| K6 | KV cache: write-back copies when not donated (the whole cache copied, scattered, copied back) | `scatter_rows_native` `burn-tt/src/ops/index.rs:313`, `:394`; `copy_into` | eager, or `set_state_in_place(false)` | 4.2 MB a cache, 48 a step (0.83 GB) in the old form | 5.02 ms → in place, -2.83 ms (in-place-cache-write.md:16-23; PL:8120-8126). **Fixed in captures**; kept as the model of an in-place fix |
| K7 | Batched decode: each sequence's prefilled cache copied into its block of the batch's cache | `write_state_block` `burn-tt/src/trace.rs:833` | B32, once a prefill | 48 copies | **59.6 ms** at ~1.7 GB/s (PL:1791-1792) |
| K8 | Training traces: one `copy_into` a parameter, new into original, every step | `TracedTrainingStep::capture` `burn-tt/src/trace.rs:1211-1228` | TR, DP, every step | MNIST 2.1 MB of parameters **[est]**; transformer 19 tensors | not measured. 6 / 19 copy ops at ~5-10 us each **[est]**: 2-5% of a 1.31 / 3.75 ms step |
| K9 | BF16 `slice_assign` and `cat` move halfword by halfword (`repack_many`, a source a datum) | `slice_assign_native` `burn-tt/src/ops.rs:1414` (`:1460-1495`); `cat` `region.rs:~226-245`; card side `bf16.rs:352` | any Burn model doing these in BF16 | a sequence's cache | **26.6 s** on the 1.7B, against one `SCATTER_ROWS_BF16` (roadmap:458) |
| K10 | Program restores: GDDR → program cache | `Session::restore_programs` `session.rs:7451` | PF, per generation | 0.8-2.4 MB a generation | ~1.25 ms a MB: 1-3 ms of a 26-44 ms prefill (PL:2327-2329). A cache fill, not a data copy; roadmap W2 box |
| K11 | Casts that write a second buffer: `widen_bf16`, `expand` on half tensors (widen, expand, narrow), BF16 to F16 via F32 | `session.rs:3867`; `ops.rs:1578-1584`; `ops.rs:249-251` | eager paths | 2x a tensor | not measured; not on the parity models' traced paths **[inferred]** |

### 3.3 Host and card

| # | What moves twice | Code | When | Time |
|---|---|---|---|---|
| H1 | BF16 weights built tile by tile and written through the BAR, not the DMA | `upload_bf16_laid` `session.rs:4032` (`dram_write`); `upload_bf16_weight` `:3805` | load time | BAR 0.15 GB/s (PL:276); a 201 MB BF16 table ~1.3 s **[est]** |
| H2 | BFP weights widened to F32 on the host, uploaded F32, packed on the card into a second buffer | `widened_on_host` `burn-tt/src/tensor.rs:563`; `with_storage` `storage.rs:50` | load time | "every stored matrix passes through GDDR as F32 first" (failed-approaches:162). It fragmented Inkling's channels (a whole BF16 table found no run) |
| H3 | `to_dram` deep-clones the host `TensorData`, then `to_vec` copies again, before the tilize | `burn-tt/src/tensor.rs:673-685`, `host.rs:33` | every upload from Burn | not measured **[inferred: two whole-tensor host copies]** |
| H4 | Non-interleaved tensors (weights laid by column) upload tile by tile through the BAR | `session.rs:4335-4337` | load time | PL:2200-2202 |
| H5 | Trace I/O: each `[1, 1]` id or position written as a 4 KiB tile | `write_trace_inputs` `burn-tt/src/server.rs:1360` | every replay | inputs 0.07 ms, the logits read 0.47 ms (replay-fixed-cost.md:117-136). With the pick on the card, a token is read |

**Already zero copy, kept as models:**
- `DramTensor::rows_view` (`tensor.rs:1085`) and Burn's `Strided` views;
- the donated in-place state write;
- `scatter_rows` reading value rows where they lie;
- `Mesh::exchange_into` / `exchange_many_into` into persistent tensors (`mesh.rs:261`, `:323`);
- packed twins (no packing op);
- tilize straight into the pinned page.

---

## 4. Viability by area, ranked

Each item states its contract and the parity workload it is judged on, with the 3% rule (big-bet rule, roadmap:58-60)
and the 0.5% rule (no default slower by more than 0.5%).

### 1. The card-to-card gather as a ring (TP decode; the go/no-go)

- **What:** C1-C3 and S1/S4 of the review: no allocation, no exchange op, no per-replay list reload. The doorbell is
  pushed into E1's L1, and the arrival wait rides the consumer's existing barrier.
- **Contract:** either one; bit for bit (a copy).
- **Predicted gain:** **the TP step itself.**
  - With today's 38.7 us a gather, 97 gathers cost 3.75 ms. The split step would be 2.90 + 2.73 + 3.75 = **9.4 ms,
    slower than one card's 7.66**: TP at batch 1 is dead in the mesh's current form.
  - With the ring at **~1.5-3.5 us a gather [est, §5.6]**, the step is 2.90 + 2.73 + 0.15-0.34 = **5.8-6.0 ms**
    (1.28-1.32x one card). The plan's own central case at g = 6.5 us is 6.26 ms.
  - The ring's increment over that central case is 0.26-0.48 ms, **4-8% of the split step**.
- **Cost and risk:**
  - E1 L1: a ring of 8 x 16 KiB slots each way, 256 KiB of the 320.
  - Ethernet coordinates in `WRITE_L1` / `CREDIT` (the harvest-hang class: ttsim and an isolated gate first).
  - A deadlock check across two cards.
  - Nothing in failed-approaches covers it. Edge credits differ: no barrier is removed (§2.3.4).
  - No GDDR growth.
- **3% rule:** clears it by a wide margin against today's form, and by 4-8% against the plan's assumed g.
- **First measurement:** `traced_exchange_decomposed` (built) with E1's trace ring and `TT_PROFILE` stamped in the
  same replay. It splits the 33 us into allocation, the op and its barrier, E1's doorbell read, GDDR pieces in, the
  wire, pieces out, the signal and the consumer's wait.
- **Kill:** if `exchange_into` with the op folded into a neighbour's list (a cheap prototype, no firmware change: the
  `CREDIT` / `WAIT_CREDIT` entries appended to the producer's and consumer's unit-0 lists) still costs over 10 us a
  gather, the orchestration is not where the time is. Re-examine before building Z2.

### 2. Row-form payloads: a packed twin's half on the wire

- **What:** send exactly what the consumer reads.
  - A decode row's half that feeds a product is its packed twin's half `[K/32, 32]`, laid by `pack_row`
    (`tensor.rs:2220-2237`): one FP32-sized tile slot a 1,024 columns, 4 KiB F32 or 2 KiB of BF16 data.
  - The split product writes it as a fan-out (it already writes twins, `packed_twin_writes`) into E1's TX slot.
  - The receiver lands it in the far card's twin at the same place.
- **Contract:** either one; bit for bit (the same bytes the consumer reads; BF16 only where the consumer reads BF16).
- **Predicted gain:** whole tiles are 448-576 KiB a layer a direction (C5) **[est]**. On the pipelined ring at ~40
  GB/s that is ~0.27-0.35 ms a step; at today's 22 GB/s, 0.49-0.63 ms. Row form is ~18 KiB a layer.
  **Saves ~0.25-0.6 ms of a ~6 ms split step: 4-10%.**
- **Cost and risk:**
  - Consumers that read tiles rather than twins (RMSNorm's divide, the residual add) need either the twin or a
    whole-tile transfer. *Inferred:* the T4 design can arrange that every gathered tensor's consumer reads its twin.
    RMSNorm's statistic already does (decode-to-bandwidth.md:589); its divide does not.
  - **Differs from "`A` laid by row" (killed, failed-approaches:114):** that changed the *storage* layout every op
    reads. This changes only the wire payload, to a layout that already exists.
- **3% rule:** clears it if the consumers read twins; under it if half the bytes must still go as tiles.
- **First measurement:** after Z1, the hop's per-byte slope on the ring. If whole BF16 tiles cost under 3% of the
  split step at that slope, the row form is deferred.

### 3. Gradients over a pipelined ring (DP training)

- **What:** C7 off the host.
  - The Ethernet transport (`mesh_pair::exchange`, dp-training) already removes the host bounce, but on C1's form:
    ~32 us fixed an exchange at 9.5-22 GB/s.
  - The ring adds bucketing (`exchange_many`, built, `mesh.rs:292`, no burn-tt caller yet), pipelined slots (S3,
    towards the wire's rate), and the doorbell per gradient riding its producing op's barrier, so the exchange
    overlaps the backward pass.
  - Bulk gradients already sit in GDDR, the fold's natural input. E1 reading them there (pull from the producer's
    place) is zero copy, and needs no Tensix change, *if* NoC #1 reads are fast enough (measured in Z0). Otherwise
    the producing op writes a fan-out into the ring as in item 1.
- **Contract:** reference (F32, the gate's exact fold). No narrowing of gradients.
- **Predicted gain** (MNIST 784-512-256-10, 2.30 MB of padded tiles a card):
  - host-staged today: 3.38 ms a step, **1.31 ms of it the gradients' read and write**;
  - Ethernet on C1's form, bucketed: ~1.6-1.8 ms (data-parallel-training.md:287-290, dp-training);
  - the ring: the transfer 2.30 MB / 35-45 GB/s = **51-66 us [est]** against 0.14-0.27 ms bucketed. The step is
    **~1.45-1.65 ms**, 5-12% over the bucketed C1 form, and more with overlap;
  - the transformer (0.17 MB) gains nothing past bucketing: fixed-cost bound.
- **Cost and risk:** as item 1, plus a ring deep enough to stream 2 MB through 128-256 KiB of slots (flow control
  under load). It depends on E1 on NoC #1 being clean on silicon (the DP lane's own block).
- **3% rule:** the transport clears it hugely against the host (~2x the DP step). The ring's increment over bucketed
  C1 clears it on MNIST, not on the transformer.
- **First measurement:** `step296` and `--ethernet` on silicon once E1 is on NoC #1, bucketed, with the step's
  exchange time read from the breakdown. If the exchange is already under 3% of the step, the pipelining (Z1's bulk
  half) is deferred for DP.

### 4. Prefill's `A` from L1 shards (G1)

- **What:** K1 and K2.
  - The op that makes a product's `A` (RMSNorm, attention, `silu * up`) writes each output tile into the L1 of the
    unit that will multicast that tile to its row strip. The layout is block-sharded, `A [m, K]` over the grid: a
    `[256, 2048]` BF16 chunk is ~8.7 KiB a unit on 120 units **[est]**.
  - The product's senders then multicast from L1 and read nothing from GDDR. tt-metal's 2-D multicast matmul takes
    block-sharded `in0` the same way.
- **Contract:** performance (the inference default); bit for bit within it (bytes move, `K` order unchanged).
- **Predicted gain:**
  - At long chunks: the product with the senders' gathers gone is +9% / +17% (measured, G1 box). Products are
    43-51% of a chunk (PL:2562-2580), so **~4-9% of the chunk [est]**.
  - At 128-256-token chunks: `A`'s reads are bounded at -5.8 / -6.0 ms a chunk of 26.5 / ~44 ms (P0). If the
    multicast realises 30-60% of that, it is **-1.7 to -3.5 ms, 6-13% [est]**.
- **Cost and risk:**
  - L1 room: blocks leave ~110 KB at prefill; a shard is ~9-35 KiB at 256-512 rows.
  - Multicast contention: one sender a rectangle at a time; rotating senders by `K` chunk keep that.
  - Failed-approaches' W2 rows say the sender's NC and B lists are the critical path, not the reads alone. "Short-chunk
    products spread over the grid" lost while `A` and `B` still needed per-unit reads; this is the condition it names
    for a retry.
- **3% rule:** likely clears it at short chunks; unproven at long ones.
- **First measurement:** the W2 multicast product at 128 / 256 / 512 rows with `A` placed in the senders' L1 by the
  host beforehand: reads skipped, **multicasts still sent** (the meter failed-approaches:103 says to use). Kill if the
  chunk gains under 3%.

### 5. Training: parameters updated in place

- **What:** K8. The optimizer's update writes the parameter's own buffer (donated, as the KV cache's write is since
  in-place-cache-write.md) instead of a new tensor plus one `copy_into` a parameter a step.
- **Contract:** reference; bit for bit (same arithmetic, different destination).
- **Predicted gain:** 6 / 19 copy ops a step at ~5-10 us **[est]**: **2-5%** of a 1.31 / 3.75 ms step (MNIST /
  transformer), on one card and in each DP rank.
- **Cost and risk:** aliasing in the trace's buffer lifetimes, the same class the KV cache's donation solved
  (`server::donate`).
- **3% rule:** borderline; measure first.
- **First measurement:** `TT_PROFILE` on `bench_training` (MNIST, transformer): the summed spans of the `copy_into`
  ops. Kill if under 3% of the step.

### Smaller items: fix as defects or load-time work, not as levers

- **K9, BF16 `slice_assign` / `cat` halfword by halfword:** a 26.6-s cliff for any Burn model that uses them (goal 2,
  "usable by default"). Route whole tile rows to the row scatter or tile copies, as `copy_into_bf16` already was
  (roadmap:458). Not a parity-workload gain: the shipped models use `scatter_nd`.
- **K7, batched decode's per-prefill state copy:** 59.6 ms a batch's prefill at ~1.7 GB/s. Prefill writing each
  sequence's keys and values straight into its block of the batch cache is the ring rule applied to a cache. It is
  already done for several prompts in one chunk (scoreboard:98); what is left is the 256-token one-at-a-time path.
- **H1 / H2 / H4, weights:** upload BF16 and by-column weights through the DMA, and pack BFP on the host into the
  final format. This removes the F32 GDDR pass and the fragmentation it caused (failed-approaches:162, "retry with
  host-side packing"). Load time and capacity, not step time.
- **H3, two host clones in `to_dram`:** cheap to remove; measure an upload's host time first.
- **K10, program restores:** not a data copy; already a roadmap W2 box.

### Not viable, and why

| Idea | Why not |
|---|---|
| More L1 handoff at batch-1 decode (1.7B, Qwen3.5-4B) | D0 (PL:1248-1290): the small ops move **26 MB** a step (~65 us at 400 GB/s) in 2.73 ms; "a hypothesis for the small ops must remove ops or their barriers, not bytes". Residency already holds the residual stream, RMSNorm and `silu_mul` in L1. Under 1% |
| Credits replacing barriers to overlap ops | Edge credits: +10% at batch 32, +0.5% Qwen decode; deleted 2026-11-28 (failed-approaches:70). The ring keeps every barrier |
| Spatial pipelining linked by L1 rings at batch 1 | H5 killed: reads beside the slowest units slow them (failed-approaches:71) |
| Weights in L1, or a second weight copy in the consumer's layout | Arithmetic (~63 cards) and "a default holds a weight's bytes once" (failed-approaches:49, :159) |
| Landing a gathered row in every consumer's L1 by multicast from E1 | E1 multicast to a Tensix rectangle is unverified on Blackhole; multicasting rows to every reader was measured at 43.9 ms a step (failed-approaches:86). Land in GDDR, or in the twin's two holders |
| Host DMA straight to GDDR, skipping the card's L1 | Uploads are bound by the host's tilize (8-9.6 GB/s against the DMA's 19-27), not by the L1 hop. *Inferred:* a NoC read lands in L1, so the hop is inherent |
| Striping a symmetric exchange over both links | Each E1 would then both send and land: the same bytes through each core, no gain (tensor-parallelism.md, "The per-byte slope"). One-way bulk only (~2x) |
| BFP8 or BF16 activations on the wire where the consumer reads F32 | Changes the result: not a copy. The performance contract's residual is F32 |
| Buda-style NoC overlay streams forwarding from the Ethernet RX straight to Tensix | Only Wormhole-era evidence; Blackhole behaviour not established (AGENTS.md). Out of scope |
| Batch-32 decode activations kept in L1 (K3) | Marginal: ~0.3 GB of activation traffic a step **[est]**, ~0.7 ms at 400 GB/s if none were hidden; 0-4%. **Measure before deciding**: the residency plan report's bytes still through GDDR at batch 32, and `TT_RESIDENCY=0` against default |

---

## 5. The networking design in detail

### 5.1 Who owns what

| Buffer | Owner (placed by) | Written by | Read by | Freed by |
|---|---|---|---|---|
| TX slots, sender E1 L1 | sender E1 (`eth::Requirements`, at `Mesh` creation or capture) | producer NCs (push, NoC #1); or E1 itself from GDDR (bulk, pull from the producer's place) | sender's TX queue | the partner's first-level ack |
| RX slots, receiver E1 L1 | receiver E1 | the wire (TT-link L1 write) | receiver E1's write-out | E1 itself, once its write-out is acknowledged; the sender learns it from the completion ack |
| Destination slots, consumer card | the consumer's planner (`DramAlloc` for GDDR; `l1::Requirements` / residency for L1) | receiver E1 (NoC #1, a transaction ID a slot) | the consumer's B (NoC #0) or T0 | the consumer's free credit, **elided where the graph proves the next page comes after the consumer** (below) |
| `READY[r]` | sender E1's L1 | producer NC `CREDIT` (NoC #1) | sender E1 (local poll) | never reset; counts mod 2^32 |
| `ARRIVED[r]` | consumer card, unit 0's op-level credit word (`tt_isa::dm::CREDITS`) | receiver E1 (NoC #1 atomic, after its write's ack) | unit 0's `WAIT_CREDIT` before the barrier that precedes the consumer | credited back down in the same list (`mesh.rs:414-423`'s pattern) |

**Why the destination's free credit is usually elided.** In a decode step every gather's consumer runs before the
next gather's producer on the same card. Card A's next page into card B's slot `k` therefore follows card A's
consumption of card B's later pages, which follow card B's consumption of page `k`. The joined graph check proves
it. Where it cannot (a ring deeper than the step's dependence chain, a pipeline-parallel stream), the consumer frees
explicitly: an NC `CREDIT` into the receiver E1's `CONSUMED[r]`.

### 5.2 Slots, credits and acks

- **Slot geometry.**
  - Decode rings: 8 slots x 16 KiB each way (one NoC request a slot; `MAX_REQUEST_BYTES`).
  - Bulk rings: 16 x 8 KiB.
  - tt-metal's Blackhole defaults are 32 x 4,352 B, up to 15,232 B (`erisc_datamover_builder.hpp:362-385`,
    `fabric_static_sized_channels_allocator.cpp:462-472`). Our record travels after the data, not in the slot, so a
    slot can be a full 16 KiB.
  - Its depth comes from the measured stage rates, NoC in 74 GB/s, wire ~49, NoC out 70 (PL:10820-10846): two pages
    in flight keep the wire busy, and four cover a stalled write-out **[est]**.
- **Sender loop.** For each ring, if `READY` > sent, the TX slot is filled, and an RX slot is free (completion acks
  received > sent - depth), issue the TT-link L1 write of the slot, then the 16-byte record on the same queue. The only
  waits are a free slot and the TX queue's `cmd_ongoing` (BH-55-safe, `eth_e1.rs:41-54`).
- **Receiver loop.** On a record:
  1. send the first-level ack at once (the data is in the RX slot), which frees the sender's TX slot;
  2. issue the write-out with transaction ID `slot % 16`, without waiting;
  3. on later passes, check the ID's counter; when it drains, `CREDIT` the consumer's `ARRIVED` and send the
     completion ack.

  This is tt-metal's two-level ack (`fabric_erisc_router.cpp:1378-1420`) and its transaction-ID write-out
  (`fabric_edm_packet_transmission.hpp:173-185`). Before E1 parks, it clears its packet tags, which tt-metal does
  (`fabric_erisc_router.cpp:2585-2589`, review E6).
- **One core, both directions.** Our E1 is the only user core (E0 stays base firmware's). The loop interleaves its
  rings' send and receive steps; the NoC and the TX queue are both asynchronous engines, so one core can keep both
  busy (*inferred*, review S3). tt-metal's two-ERISC split is a later option (tensor-parallelism.md, "Later").
- **Register credits** (tt-metal's stream-register `remote_update_ptr_val`) are not used: TXQ2, our data queue, cannot
  send TT-link MMIO writes (`EthernetTxRx.md:41`). The record after the data, on one queue, is our ordering.

### 5.3 How a `Mesh` exchange becomes the producer writing into remote slots

At capture, `Mesh::gather_into(view, ring)` (replacing `exchange` / `exchange_into` for traced use) annotates
instead of enqueueing:
1. **The producing op's writer lists** on its units get a fan-out: for each output page (a twin's half, or tile
   slots), `WRITE_L1` to the ring's TX slot at the page's offset, beside the local write. Each unit then credits
   `READY` by one (a page with `N` writers is ready at `N (k + 1)`). `Ring::check_send` checks each unit's list.
2. **The consumer's preceding barrier:** unit 0's last list before it gets `WAIT_CREDIT ARRIVED >= pages` and the
   credit back down. The consumer op runs unchanged on its usual barrier.
3. **Each E1** has the ring's page descriptors loaded once, with the destination pieces per page: today's vectored
   pieces, `eth.rs:614-640`.

No op, no allocation, no host action per exchange. The eager form keeps `exchange_into` with the same rings (a host
wait before reuse, as today's `settle`).

**The doorbell's form is measured, not assumed.** `N` producer credits into one E1 word serialize at that word
(*inferred*: 32-96 atomics). The alternative is one credit from unit 0's list after the producing op's barrier, which
adds the barrier's release latency to the send. tt-metal avoids `N` writers with one worker per link and a mux
(`unicast_writer.cpp:114-141`). Z2 measures both.

### 5.4 Fewer bytes

- **Send what the consumer reads,** never a format it does not.
  - A product's `A` is read as a packed twin: BF16 under the performance contract (2 KiB of data a 1,024 columns,
    in a 4 KiB FP32-sized slot; the wire carries only the 2 KiB if the twin's BF16 rows are contiguous, *inferred*
    from `pack_row`'s two 32-byte writes a tile), F32 under the reference.
  - The residual stream is F32 in both contracts.
- **Row form against tiles** (§4 item 2): 18 KiB against 448-576 KiB a layer a direction.
- **BFP8** goes over the wire only where the consumer reads BFP8: weights moved between cards (an Inkling expert
  rebalanced). Never for activations (contract) or gradients (reference fold).
- **Padding:** DP's MNIST gradients are 2.30 MB of tiles for 2.14 MB of values (7%). Not worth a layout.

### 5.5 Several tensors at once (`exchange_many`, DP)

- A ring carries pages from several tensors. `exchange_many_into` (`mesh.rs:323`) becomes: each tensor's pages
  appended to the ring's page list, one `READY` count (the sum), one `WAIT_CREDIT` on the summed arrivals.
- For DP, each gradient's page group rings `READY` from its own producing op's list as the backward pass makes it.
  The exchange then streams while later gradients are computed, and only the last group's transfer is exposed.
  Gradients that already sit in GDDR are read by E1 (pull) while NoC #1 reads measure fast enough. Otherwise the
  producing op's NC pushes them as in §5.3.
- Ring depth bounds the bytes in flight, not the bucket: 2.3 MB streams through 128-256 KiB of slots under credits.

### 5.6 Predicted times

**A 4-16 KiB gather on the critical path** **[est]**, from today's measured parts:

| step | 4 KiB | 16 KiB | basis |
|---|--:|--:|---|
| producer's fan-out write into the TX slot, beyond its local write | 0.1-0.3 | 0.2-0.5 | NC write 74.9 GB/s a tile; the ack wait shared with the local write's drain |
| `READY` credit (NoC #1 atomic, response waited) | 0.3-0.6 | 0.3-0.6 | the 1.81-us handoff holds a write, a credit and a poll |
| E1 pickup (local poll) | ~0.1 | ~0.1 | |
| wire plus record | 0.3-0.5 | 0.5-0.8 | 4 KiB / 49 GB/s = 0.08 us; staged fixed cost 0.75 us held a record and an ack round trip (PL:10820) |
| write-out and its ack (NoC #1) | 0.3-0.6 | 0.5-0.8 | NoC out 70 GB/s |
| `ARRIVED` atomic to the consumer card | 0.3-0.6 | 0.3-0.6 | |
| **critical path** | **~1.5-2.7 us** | **~1.9-3.4 us** | today's E1 exchange round is 2.46 / 3.00 us with a remote doorbell read in it; tt-metal's worker-to-worker hop is 0.82 us at 4 KiB, its all-gather ~5 us (review §2.1) |

- **Against today:** 38.7 us (`Mesh::exchange`, 64 KiB of tiles, traced) and the plan's floor estimate of 7-10 us
  (tensor-parallelism.md, "Transfer speed").
- **Against kill line 1:** well under 15 us.
- If the wait does not ride a barrier (the consumer's barrier would have been released earlier), the gather costs
  its arrival time minus the barrier's own time. A symmetric step hides part of it **[est]**.

**2 MB of gradients:**
- 2.30 MB / 35-45 GB/s (the pipelined ring's slowest stage, the wire; tt-metal's fabric unicast is 38.4 GB/s a link,
  review §2.1) plus ~3 us fixed = **~55-70 us** for the exchange (both directions at once, one link each).
- Against: **1.31 ms** host-staged (0.77 down + 0.54 up, measured); today's mesh form ~0.30-0.43 ms unbucketed,
  ~0.14-0.27 ms bucketed (predicted, dp-training).
- With the backward overlap, most of the 55-70 us hides behind compute **[est]**.

**Kill numbers for the ring, before TP or DP builds on it:** the ring's hop slope under 30 GB/s at 64-128 KiB, or a 4-KiB
gather over 6 us on the critical path (the plan's central g).

### 5.7 Traces

- Rings and E1 descriptors are placed at the mesh trace's capture. A replay writes nothing to any E1 and waits for no
  sender.
- `Mesh::replay`'s per-replay list reload and settle (`mesh.rs:468-479`) go away.
- Every word is credited back to where it began, so replays of different traces may interleave on the same rings
  provided their page sequences are the same. Otherwise each trace gets its own ring.
- **Abort:** `WAIT_CREDIT` is abort-aware (`dm.rs:627-635`), and E1's waits are bounded with codes (`eth_e1.rs:32-54`).
  A lost page cancels the consumer card's run at its deadline, as `step291`'s negative control does today.
- **Recovery:** after any E1 error, both cards' rings are re-prepared (counts written by the host before either side
  runs, `channel::prepare`), and every trace that holds them is replayed from a clean start.

---

## 6. Phased plan

Each phase states its gate and its kill before it is built. Tests go in the 290s (the TP lane's numbers). Every silicon
gate is on cards 0 and 1, the mesh being multi-card.

**Z0. Measure (no build).** Prerequisite: E1 on NoC #1 clean on silicon (tensor-parallelism.md, experiments 1-3).
- [ ] `silicon_bench_mesh_exchange::traced_exchange_decomposed`, with E1's trace ring (`mover::TRACE`) and
  `TT_PROFILE` in the same replay: the 33 us split into allocation, op and barrier, doorbell, pieces in, wire, pieces
  out, signal and wait.
- [ ] The cheap prototype: `exchange_into` with its three entries appended to the neighbouring ops' unit-0 lists (no
  firmware change). **Kill for item 1's shape:** over 10 us a gather.
- [ ] `one_link_noc1`: an E1 NoC #1 read's rate (Tensix L1 and GDDR). Decides pull or push for bulk.
- [ ] A Tensix NC `WRITE_L1` / `CREDIT` into an enabled Ethernet tile's L1 on NoC #1: ttsim first (does ttsim model
  it? If not, a divergence row and an isolated silicon gate whose refusal of a disabled coordinate is checked on ttsim
  first).

**Z1. The ring in E1 (firmware).**
- [ ] `tt_isa::eth::mover::ring`: slot regions, descriptors, `READY` / `CONSUMED` / ack words; `eth::Requirements`.
- [ ] Sender and receiver loops: first-level and completion acks, a transaction ID a slot, tags cleared at quiesce.
- [ ] Gate `step29x_eth_ring` (ttsim dual chip): pages in order, bit for bit, at depths 1-16 and 4-128 KiB.
  - Negative controls: a TX slot freed at `cmd_ongoing` instead of on the ack (a mutation that must corrupt under
    forced re-send, or be shown unobservable on ttsim and gated on silicon); a page credited before its last byte
    (`check_send` refuses).
  - Firmware linted with and without `profile`.
- [ ] Measure (`silicon_bench_eth_hop` on the ring): the hop at 4 / 16 / 64 / 128 KiB. **Kill:** a slope under 30
  GB/s, or a 4-KiB hop slower than today's 1.41 us. Update the scoreboard rows 68-71.

**Z2. Push from Tensix, and the gather with no op.**
- [ ] `Slots::Eth`, E1 endpoints in `channel::Graph`, the joined two-card check (a too-shallow cross-card ring
  refused: the negative control).
- [ ] `dm` checks for Ethernet coordinates (enabled set only); NC fan-out writes into TX slots.
- [ ] `Mesh::gather_into`: credits riding the producer's and the consumer's existing lists; the two doorbell forms.
- [ ] Gate `step291` variants: an `N`-split product gathered bit for bit, traced, three replays. Mutation: a dropped
  page fails every positive test.
- [ ] Measure: a traced chain of 96 gathers at 4 / 16 KiB (`silicon_bench_mesh_exchange`). **Kill:** over 6 us a
  gather (re-run the TP prediction), over 15 us (kills the batch-1 lever, as the plan's criterion 1).

**Z3. Row form and DP over the ring.**
- [ ] TP: the split product's twin half as the page; the far card's twin as its destination (with T4's placement).
  Measure the split step against one card (T4's kill 2).
- [ ] DP: `exchange_many` over a bulk ring, each gradient rung from its own op's list. Gate `step296` (bit for bit
  against the host fold). Measure MNIST and the transformer. **Kill** for the pipelined form: the DP step not 3% faster
  than bucketed C1.

**Z4. On the card.**
- [ ] Item 5: the training profile first; build in place only if the `copy_into`s are 3% or more of the step.
- [ ] Item 4 (G1): the W2 probe with `A` pre-placed in the senders' L1 (sends kept). Build only past 3% of a chunk.
- [ ] K9 as a defect fix (BF16 whole-tile-row `slice_assign` and `cat` through the row scatter or tile copies), with
  a conformance check.

**Z5. Host, load time.**
- [ ] BF16 and by-column weights through the DMA; BFP packed on the host into its final format; `to_dram`'s two
  clones. Measured as load time and GDDR fragmentation, not step time.
  - [x] BFP packed on the host into its final format, either layout, through the DMA (2026-12-07,
    [startup-cache.md](../plans/startup-cache.md) Phase 2, gate `step306_packed_upload`): `with_storage` of a host F32
    tensor; H2 remains for BF16 checkpoints widened by `widened_on_host` and for experts dealt on the card first.

---

## 7. What is inferred, and open questions

- **That Tensix NC writes and atomics into an Ethernet core's L1 work on NoC #1 on Blackhole.** Inferred from tt-metal's
  workers (`edm_fabric_worker_adapters.hpp:352-368`, `:668-696`) and the translated coordinate table. Our `dm` checks
  refuse it today. Z0 settles it.
- **That one E1 can overlap NoC and wire traffic for both directions** (review S3, inferred). Z1 measures it.
- **The `N`-writer doorbell's cost** (atomics serializing on one word). Z2 measures it against the post-barrier credit.
- **Which TP consumers can read packed twins** decides how much of item 2 is real. It is T4's design, not this one's.
- **Batch-32 activation traffic through GDDR** (K3) is unmeasured; it is listed as marginal until the residency report
  says otherwise.
- **The 1.3-ms "host staging" figure** in the brief is the DP meter's 0.77 ms read plus 0.54 ms write of the gradients.
  The host's own copy is 0.002 ms (data-parallel-training.md:237, dp-training).
