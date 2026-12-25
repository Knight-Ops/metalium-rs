# The x280 cores as an on-card host

A design note for a decision: not scheduled, nothing built, nothing measured on these cores.

## The problem

The host is far away. A replayed trace ([traced-execution.md](../guide/traced-execution.md)) removes the host's cost
of building operations, but not what has to happen *between* replays: writing the next input, reading a result,
choosing a token or a batch, deciding whether to stop. Each is host code behind PCIe, and a small transfer costs far
more in latency than in bytes.

## What is on the card

Blackhole has four L2CPU tiles, each a coherent cluster of four SiFive x280 cores: sixteen 64-bit RISC-V harts with
the vector extension. A tile has a direct connection to one GDDR tile (D5, D6 or D7), cached or uncached, without a
NoC hop; 256 TLB windows onto the NoC, which reach every Tensix tile's L1 (the movers' queues and mailboxes that the
host drives today) and the PCIe tile; and its own caches. In short, a small host on the far side of PCIe.

## What it could do, by payoff

1. **Drive traces without the host.** A loop on an x280 replays a trace for each entry of a queue in GDDR. The host
   fills the queue and drains results.
2. **Do the work between replays** next to the data: sampling's bookkeeping, batch selection, stop decisions.
3. **Dispatch.** The session (list building, program placement, enqueueing) runs against the NoC instead of PCIe, and
   the host sends operation-level requests. This is tt-metal's fast dispatch with a general-purpose CPU as the
   dispatcher.
4. **Train on the card**, from batch slicing to the optimizer, given the other three.

## What makes it hard

- **Reset happens once.** A tile's harts can be brought out of reset once; putting them back needs a reset of the
  whole chip. Software must be able to take a running hart back, by parking it in machine mode through an RNMI. A bug
  there costs a board reset.
- **Clocks.** The harts must leave reset with a low L2SYS clock, then be raised by programming PLLs through the ARC
  (`tt-bh-linux` has a reference).
- **Memory.** The L1 data cache allows one outstanding miss, so loads over the NoC are slow: work belongs in the local
  GDDR tile, cached, with Tensix L1 touched only for doorbells and mailboxes. Coherence between the caches and NoC
  writes into GDDR must be designed.
- **No simulator.** ttsim is not known to model these tiles, so every gate would run on silicon only.
- **Toolchain.** Bare-metal `riscv64gcv` Rust, trap handlers, parking, a loader, and a way to see what a hart is
  doing.
- **Safety.** A hart can reach the whole NoC, so every rule about harvested tiles and posted writes applies to it
  ([silicon-operating-notes.md](../learnings/silicon-operating-notes.md)).

## Stages

Each is gated on silicon and useful alone.

1. **Bring-up and park.** Release one tile's harts at a low clock, run a heartbeat, park and retake them repeatedly,
   raise the clock. Parking is the gate: without it the first bug is a board reset.
2. **NoC access.** Write a Tensix L1 word that the host reads back; read GDDR through the local tile and through the
   NoC. Measure both.
3. **Drive a mover.** Enqueue a list on a data mover and wait for it. Compare the cost of a list with the host's.
4. **Replay from a queue.** The inference loop with a host that only fills the queue, bit for bit the host-driven one.
5. **Work between replays**, only if the host's round trips still dominate after stage 4.
6. **Dispatch.** The session's list building on the x280.

## Decisions it needs

- Is the reset-once risk acceptable on cards that are in service?
- Is training without the host a goal? That decides how far stages 5 and 6 go.
- Which L2CPU tile is the dispatcher, and so which GDDR tile does it share with our tensors?

## References

`vendor/tt-isa-documentation/BlackholeA0/L2CPUTile/`: `README.md`, `MemoryMap.md`, `TLBWindows.md`, `Caches.md`,
`RNMIs.md`, `MSICatcher.md`.
