# How tt-metal uses Ethernet on Blackhole

Facts read from tt-metal's source (tree `a11d86c19d3`, paths relative to it), kept because they explain our own rules
or are options we have not tried. Nothing here was measured by us unless it says so. Our design, its rules and its
costs: [two cards](../guide/multi-card.md). What our cards did: [silicon operating notes](silicon-operating-notes.md).
Wormhole-only code is left out: it does not establish Blackhole behaviour.

## Who runs on the Ethernet tile

- **Base firmware on ERISC0 uses NoC #0 while user code runs on ERISC1.** User code on ERISC1 is therefore forced to
  NoC #1 (`tt_metal/hw/firmware/src/tt-1xx/active_erisc.cc:239-244`, `:298-305`;
  `tt_metal/fabric/erisc_datamover_builder.hpp:250-253`). Both cores use the same command-buffer numbers
  (`noc_nonblocking_api.h:62-71`), so the choice of NoC is all that keeps them apart. We follow this, and measured what
  breaks without it.
- **tt-metal's default takes ERISC0 over as well** (two-ERISC mode, Ethernet firmware 1.7.0 or later; ours is 1.12.2). It
  sends base firmware an `ETH_MSG_RELEASE_CORE` message (`risc_firmware_initializer.cpp:1288-1309`), resets ERISC0 once
  because its state is otherwise unreliable (`active_erisc.cc:157-160`), and from then on calls base firmware's link
  service itself. We never run on E0.
- **The link status check runs at most once a second**: more often "can result in link instability"
  (`eth_fw_api.h:470-485`).
- **During a link retrain, base firmware reaches the Ethernet subsystem over the NoC**, and the other ERISC must stay off
  it (`fabric_erisc_router.cpp:976-987`). Our E1 is not told of a retrain; its bounded waits report it as `LINK`.

## The data path

- **Two cores, split by direction:** ERISC0 sends (TXQ0), ERISC1 receives and acknowledges (TXQ1), each on its own NoC
  (`erisc_datamover_builder.cpp:127-147`, `:198-199`, `:269-272`).
- **Producers push.** A Tensix writes payload and header straight into a free slot of the ERISC's L1, then writes a
  credit to a stream register (`edm_fabric_worker_adapters.hpp:306-368`, `:668-696`). The sender never reads the payload
  over the NoC.
- **Slots:** up to 32 each way; 4,352 B of payload by default (four BFP8 tiles), 15,232 B at most
  (`erisc_datamover_builder.hpp:362-385`, `fabric_static_sized_channels_allocator.cpp:462-472`).
- **The receiver writes out without waiting**, one transaction ID a slot. It acknowledges twice: once on arrival, which
  frees the sender's slot, and once when that ID has flushed (`fabric_erisc_router.cpp:1378-1420`).
- **Credits across the link are remote register writes** that the hardware adds atomically (`fabric_stream_regs.hpp:96-105`),
  not words in L1. Order comes from one TX queue: data, then the register write.
- **More than one worker a direction goes through a mux core**, not to the ERISC directly
  (`all_gather/device/kernels/unicast_writer.cpp:114-141`). Our own test of several producers on one E1 ring was slower
  with each one added ([failed approaches](failed-approaches.md)).

## Errata and rules

| Rule | Where | Ours |
|---|---|---|
| BH-55: read another register of the TX queue (`CMD`) before every `STATUS` read | `tunneling.h:73-82` | followed (`txq_idle`) |
| Atomics are never posted, and inline writes never target L1: either can hang | `noc_nonblocking_api.h:526-529`, `:1251-1255` | followed |
| Stop an ERISC by message, never mid-request | `active_erisc.cc:269-285` | followed (`QUIESCE`, `park_quiesced`) |
| Clear packet tags on the NoC before exit: a tagged write's completion does not reset the command buffer's transaction ID | `fabric_erisc_router.cpp:2585-2589` | not done; a start with requests outstanding is refused (`NOC_INHERITED`) |
| Instruction gathering and the L1 data cache off on every RISC, Ethernet included | `firmware_common.h:300-351` | not set for E1, which relies on `fence` before each poll |
| Map each TX queue to a receive queue, with packet resend on | `fabric_txq_setup.h:33-134` | base firmware's defaults on queue 2 |

Useful host reads, all in firmware L1 or registers and harmless: retrain count `0x7CE00`, live status from `0x7CC00`, PCS
status register `0xFFB9_800C` (`eth_fw_api.h:175-265`, `:415-427`). `Mover::link_health` reads them.

## Their numbers

| What | Number | Source |
|---|---|---|
| Fabric unicast, one hop, 4,096-B packets, a link | 38.4 GB/s; flat from 1 to 4 links | `golden_bandwidth_summary_blackhole_p150_x4.csv` |
| The same with 2,048-B packets | 19.2 GB/s | same file |
| One hop, worker to worker, one way | 0.68 us at 16 B, 0.82 us at 4 KiB | `golden_latency_summary_blackhole_p150_x4.csv` |
| Raw ERISC to ERISC, one direction, 16 slots | 19.7 GB/s at 4 KB, 24.2 GB/s at 8 KB | `test_all_ethernet_links_bandwidth.py:81` |
| Two-device all-gather or reduce-scatter, 4-16 KiB | about 5 us | [comparison](tt-metal-comparison.md) |
| Bandwidth their collective model assumes a link | 25 GB/s | `ccl_common.cpp:2026-2033` |

Their tensor-parallel decoders run two reduce-scatters and two all-gathers a layer, on whole tiles in BFP8 or BF16, over
both links.

## Not tried here

- **`ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD` = 32** on the TX queue (`fabric_erisc_router.cpp:2605`): packets accepted before
  earlier ones are sent. Ours keeps base firmware's value.
- **Two-ERISC mode**, which would let sending and receiving overlap on separate NoCs. It means owning E0 and the link
  service, against our rule to leave E0 alone.
- **Checking that TX queue 2 lands in RX queue 2** by sampling all three queues' outstanding-write counts at the far end.
  `LANDING_WAIT` depends on it. A wrong assumption would show as corrupt data, not a hang.
