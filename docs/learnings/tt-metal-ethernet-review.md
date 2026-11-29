# tt-metal's Blackhole Ethernet path, against our E1 mover (2026-11-29)

A read-only review of how tt-metal moves data between Blackhole chips over Ethernet, set beside our
E1 mover (`crates/tt-firmware/src/bin/eth_e1.rs`, `tt_isa::eth::mover`, `tt_kernels::{link, mesh}`). It
has two aims: to find why our E1s stop on silicon, and to find why card-to-card transfers are slow.
Nothing here was run on a card.

- **tt-metal:** `/mnt/nvme/tt-metal` at `a11d86c19d3`. Paths below are relative to that tree; line numbers
  are 1-based.
- **Architecture:** a finding marked **BH** is Blackhole code or data. **WH** is Wormhole only, and does
  not establish Blackhole behaviour.
- **Labels:** *Inferred* marks a conclusion the tree does not state. *Not in tree* marks a question the
  tree does not answer.
- **Already recorded, not repeated:** [tt-metal-comparison.md](tt-metal-comparison.md) §4.7 (multi-chip),
  §4.9 (E0/E1) and the Multi-card fixes.

**Summary.**
- **The hang.** Our E1 issues every NoC request on NoC #0. That NoC's command buffers and NIU belong to the
  base firmware running on E0 at the same time. tt-metal forbids exactly this on Blackhole, in three
  places and in so many words. This is the leading explanation for both the frozen heartbeat and the lost
  atomic.
- **The slope.** E1 is store-and-forward: NoC in, then the wire, then NoC out. tt-metal instead keeps 32
  packet slots each way and splits the work across two ERISCs. It also never makes the ERISC read the
  payload over the NoC: the producing Tensix core writes it straight into the ERISC's slot.
- **The ~33 us of `Mesh` overhead.** This is card-side orchestration: a card-wide barrier, a unit-0 op and
  GDDR pieces. tt-metal's decode CCLs do none of these.

---

## 1. The data path's architecture on Blackhole

### 1.1 Which ERISC runs what

- **Base firmware owns ERISC0 and keeps using NoC #0 while user code runs on ERISC1 (BH).**
  - In single-ERISC mode, tt-metal's runtime firmware runs on ERISC1 and initialises only its own NoC:
    "Base FW on ERISC0 uses NoC0 concurrently, so only touch our own NoC"
    (`tt_metal/hw/firmware/src/tt-1xx/active_erisc.cc:239-244`, with `static_assert(PHYSICAL_AERISC_ID == 1)`).
  - The kernel's NoC is forced to NoC #1: "the noc_index will be NOC_1 which ensures no conflict with base
    firmware running concurrently on ERISC0" (`active_erisc.cc:298-305`).
  - The fabric builder says the same:
    - "erisc0 runs base firmware. Base firmware may occasionally use noc0, so fabric on 'erisc0' is forced onto
      noc1" (`tt_metal/fabric/erisc_datamover_builder.hpp:250-253`).
    - "erisc0 will be used by base FW and may periodically use noc0 for link health related functionality"
      (`erisc_datamover_builder.cpp:278-285`).
  - Context switches sync only NoC #0, "because base firmware only uses NOC0"
    (`tt_metal/hw/inc/internal/ethernet/erisc.h:29`).
- **Two-ERISC mode is the default on Blackhole.**
  - tt-metal takes ERISC0 over from base firmware with an `ETH_MSG_RELEASE_CORE` mailbox message
    (`tt_metal/impl/device/firmware/risc_firmware_initializer.cpp:1288-1309`).
  - It then resets ERISC0 once, because "after running the base firmware, some core state (for erisc0) seems
    broken, so jumps into the kernel may occasionally hang" (`active_erisc.cc:157-160`, `:248-253`).
  - From then on, ERISC0 calls base firmware's own routines itself (`aerisc_context_switch`,
    `tt_metal/hw/inc/internal/tt-1xx/blackhole/eth_fw_api.h:487-504`):
    - it bumps the heartbeat;
    - it services the base-firmware mailbox;
    - it runs the link status check, debounced to once a second, because "calling this too many times can
      result in link instability" (`eth_fw_api.h:470-485`, interval `:35`).
  - Before each such call, ERISC0 waits for its own NoC #0 traffic to finish (`erisc.h:26-36`).
- **The fabric router splits the work by direction (BH).**
  - With two ERISCs, ERISC0 serves only sender channels and ERISC1 only receiver channels
    (`erisc_datamover_builder.cpp:127-147`).
  - Each ERISC uses its own NoC: `risc_id == 0 ? NOC_0 : NOC_1` (`erisc_datamover_builder.cpp:198-199`).
  - Each uses its own TX queue: the sender sends on TXQ0 and the receiver acknowledges on TXQ1
    (`erisc_datamover_builder.cpp:269-272`; `fabric_erisc_router.cpp:2674-2687`).
  - Only the link-training ERISC context-switches to base firmware. While it retrains, the other ERISC "will
    spin idly ... to avoid potential noc resource conflicts", because during link training base firmware
    reaches part of the Ethernet subsystem "only over the noc" (`fabric_erisc_router.cpp:976-987`, `:989-1066`).
- **Two-ERISC mode needs ERISC firmware 1.7.0 or later** (`firmware_capability.cpp`, as cited in
  tt-metal-comparison §4.9). `TT_METAL_DISABLE_MULTI_AERISC=1` falls back to single-ERISC mode.

**What this means for us.** The repo's rule (code on E1 only, E0 untouched) matches tt-metal's single-ERISC
mode. But that mode comes with a second rule we do not follow: **E1 stays off NoC #0.**

### 1.2 Who pushes, who pulls

- **Workers push into the ERISC's L1 (BH and WH).**
  - The producing Tensix kernel waits for a free slot in the router's sender channel
    (`tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp:306-313`).
  - It then NoC-writes the payload and the packet header straight into that slot (`:352-368`, `:776-785`).
  - Finally it writes a credit, `-1`, inline into one of the router's overlay *stream registers* (`:668-696`).
- **The ERISC never reads the payload over the NoC on the send side.**
  - The sender ERISC only issues `eth_send_packet_bytes_unsafe` from the slot to the remote receiver slot.
  - It then sends a remote **register** write that increments the receiver's "packets sent" stream register
    (`send_next_data`, `tt_metal/fabric/impl/kernels/edm_fabric/fabric_erisc_router.cpp:496-541`;
    `fabric_stream_regs.hpp:96-105`).
- **The receiver ERISC writes out without waiting.**
  - It NoC-writes each slot to its destination with a transaction ID per slot and does not wait for the write
    (`fabric_edm_packet_transmission.hpp:173-185`).
  - It acknowledges in two levels:
    - a first-level ack as soon as the packet is seen, which frees the sender's slot;
    - a completion ack once that slot's transaction ID has flushed (`fabric_erisc_router.cpp:1378-1420`).

### 1.3 Slots, sizes and pipelining

- **Packet payload (BH).**
  - The default is 4,352 B, four BFP8 tiles.
  - The Blackhole maximum is 15,232 B, set by a 16 KiB maximum NoC packet
    (`erisc_datamover_builder.hpp:362-385`).
  - The QB2 Llama decoder sets 8,192 B (`models/demos/llama31_8b_qb2/tt/generator_vllm.py:14-23`).
- **Slot counts (BH).** The allocator tries {sender, receiver} = {32, 32} first, then {16, 32}, {16, 16} and
  so on (`tt_metal/fabric/builder/fabric_static_sized_channels_allocator.cpp:462-472`). WH starts at {16, 16}.
  - *Inferred:* 32 slots of about 4.4 KiB each way fit Blackhole's 512 KiB Ethernet L1.
- **Pipelining.**
  - With 32 slots, a worker can fill slot *k+1* while the router sends slot *k*, and the far router writes
    out slot *k-1* with its transaction ID still in flight.
  - On top of that, the two ERISCs run the send side and the receive side concurrently.
  - Mux golden numbers show what depth buys: 10.0 / 19.5 / 39.1 / 52.0 GB/s at 1 / 2 / 4 / 8 buffers a
    channel (`fabric_mux_v2_throughput_golden_blackhole.csv`; tt-metal-comparison §4.7).
- **TX queue setup (BH).** The router sets `ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD` = 32 on its TX queues
  (`fabric_erisc_router.cpp:2605`, `:2673`; `erisc_datamover_builder.cpp:925`). The register is described as
  "Number of packets to accept before previous ones sent" (`tt_eth_ss_regs.h:92`).
  - For the second queue, the router enables packet-resend mode and maps each TX queue to a receive queue
    explicitly, by destination MAC type (`fabric_txq_setup.h:33-134`). Our mover programs neither.

### 1.4 Flow control across the link

- **Credits are remote register writes into stream registers, not L1 payloads (BH).**
  - `remote_update_ptr_val` issues `ETH_TXQ_CMD_START_REG` to `STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE`
    (`fabric_stream_regs.hpp:96-105`; `tunneling.h:122-140`).
  - The hardware adds the value atomically. The reader reads one register, `get_ptr_val`, with no cache
    question (`fabric_stream_regs.hpp:38-72`).
  - The same registers take a worker's NoC inline write (`edm_fabric_worker_adapters.hpp:687-690`).
- **No receive-queue drain check.**
  - tt-metal never reads `ETH_RXQ_OUTSTANDING_WR_CNT`; a grep for it over `tt_metal/` finds nothing.
  - It relies on in-order delivery within one TX queue: the data packet first, then the register write on the
    same queue (`send_next_data`, `fabric_erisc_router.cpp:518-540`).
- **The older `eth_send_bytes_over_channel` API (BH and WH)** sends the payload, then a 16-byte
  `bytes_sent` record on TXQ0 (`tt_metal/hw/inc/internal/ethernet/dataflow_api.h:241-271`). That is our
  record pattern. The fabric does not use it.

### 1.5 How the NoC is used

- **Command buffers are shared by number (BH).** BRISC and NCRISC (and ERISC0 and ERISC1) use the *same* four
  numbers: WR=0, RD=1, WR_REG=2, AT=3 (`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h:62-71`;
  `dataflow_cmd_bufs.h:20-31`).
  - They are kept apart only by using different NoCs.
  - *Inferred:* our E1 on NoC #0 shares physical command buffers with base firmware on E0.
- **Atomics are always non-posted on Blackhole.**
  - "issuing inline writes and atomics requires all 4 memory ports to accept the transaction at the same time
    ... the transaction will hang" (`noc_nonblocking_api.h:1251-1255`, `:526-529`).
  - Inline writes to L1 are emulated as ordinary writes from a scratch word; inline writes go only to
    registers (`dataflow_api.h:2496`).
  - Ours match: our atomics are response-marked, and `MmioInline` refuses L1.
- **Data and completion.**
  - The receiver's writes use transaction IDs and are non-posted (`noc_async_write_one_packet_with_trid`).
  - A destination semaphore increment follows a `flush_write_to_noc_pipeline` only when the packet asks for
    one (`fabric_edm_packet_transmission.hpp:96-123`, `:187-199`, `:214-235`).
  - The all-gather writer calls `async_writes_flushed` before its atomic increments
    (`ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/unicast_common.hpp:156-223`).
- **Transaction IDs on Blackhole.** "Tagged write completion does not reset command-buffer transaction IDs",
  so the router clears packet tags on its own NoC before exiting (`fabric_erisc_router.cpp:2585-2589`).

### 1.6 Tensix workers to the Ethernet cores

- **Connections.**
  - A worker opens a connection to the router's single worker sender channel
    (`WorkerToFabricEdmSender::open/close`, `edm_fabric_worker_adapters.hpp:446+`, `:559`, `:624`).
  - With more than one worker a direction, workers go through a fabric mux core instead
    (`ttnn/.../all_gather/device/kernels/unicast_writer.cpp:114-141`).
- **Semaphores.**
  - The model creates double-buffered global semaphores once (`models/tt_transformers/tt/ccl.py:61-109`).
  - Ops allocate theirs on a program-cache miss only (`all_gather_unicast_factory.cpp:43-63`).
  - With a persistent output buffer, the start barrier is skipped (`unicast_factory.cpp:136`).

---

## 2. Speed

### 2.1 Goldens (BH)

| Source | What | Number |
|---|---|---|
| `tests/tt_metal/tt_fabric/test_infra/golden/golden_bandwidth_summary_blackhole_p150_x4.csv:14-17` | fabric unicast, 1 hop, 4,096 B packets, per link | **38.4 GB/s** (1, 2, 3 or 4 links each) |
| same file, `:2-5` | same, 2,048 B packets | 19.2 GB/s |
| same file, `:230-249` | linear multicast, 8,704 / 15,232 B packets | 41.1 / 41.8 GB/s |
| `golden_latency_summary_blackhole_p150_x4.csv:2-3` | 1 hop, worker to worker, one-way (`per_hop`) | **0.68 us** at 16 B, **0.82 us** at 4 KiB |
| `ttnn/cpp/ttnn/operations/ccl/ccl_common.cpp:2036-2049` | marginal one-way hop latency, 1D | 515 ns |
| `tests/tt_metal/microbenchmarks/ethernet/test_all_ethernet_links_bandwidth.py:81` | raw ERISC to ERISC, uni-directional, 16 slots | 19.7 GB/s at 4 KB, 24.2 GB/s at 8 KB |

- **Bandwidth model.** tt-metal's CCL model uses 25 GB/s a link on Blackhole: "currently devices limited to
  half BW" (`ccl_common.cpp:2026-2033`). Our wire measured 48-51 GB/s, so our link is not the slow part.
- **What the tree lacks.** There is no p150_x2 or p300 golden, and no Blackhole raw-ERISC latency golden.

### 2.2 Links

- **Routing planes.** Each direction gets one routing plane per Ethernet link, two on Blackhole
  (`tech_reports/TT-Fabric/TT-Fabric-Architecture.md:388`).
- **Link counts.** CCLs use `num_links=2` on P300 and P150x4 (`models/common/modules/tt_ccl.py:166-178`), and
  the QB2 decoder sets it too (`models/demos/llama31_8b_qb2/tt/decoder.py:439-470`). The per-link goldens are
  flat from 1 to 4 links, so aggregate bandwidth scales with link count.
- **Descriptors.** `p150_x2` has 4 channels and `p300` has 2 (`tt_metal/fabric/mesh_graph_descriptors/*`). A
  P150 QSFP-DD port carries 2 channels (`tools/scaleout/board/board.cpp:339-343`). *Inferred:* our single cable
  gives the two channels X 3 and X 13; tt-metal's reference `p150_x2` assumes two cables.

### 2.3 Keeping NoC-in, wire and NoC-out busy at once

tt-metal never puts all three stages on one ERISC in series:

1. **NoC-in is the producer's job.** The worker writes into the slot.
2. **The wire belongs to the sender ERISC.** It sends a slot and issues the register credit. Its only waits
   are a free slot and a TX queue that is not busy.
3. **NoC-out belongs to the receiver ERISC.** It writes with a transaction ID and goes on to the next slot,
   checking completion later.
4. **32 slots each way decouple the three stages.**

---

## 3. CCL ops for tensor parallelism

- **Which ops.**
  - Current: `ttnn.all_gather` (unicast and multicast factories), `reduce_scatter` (with a one-shot "direct"
    path at 512 KB or less, "MEASURED ... blackhole 1x8 ring", `reduce_scatter.cpp:38-54`) and `all_reduce`
    (= `all_reduce_async`: RS + AG, or AG + local sum).
  - Experimental: `all_gather_async`, `all_gather_matmul_async`, `matmul_reduce_scatter_async`, `llama_*`.
  - The legacy EDM kernel survives only in gtests.
- **Decode layout: whole 32x32 tiles.**
  - The page is the buffer page, a full tile (`all_gather_async_default_program_factory.cpp:287`), with up to 4
    pages a packet (`:383-398`).
  - `tt_transformers` pads batch-1 decode activations to 32 rows (`model_config.py:2780-2796`) and sends them
    as `bfloat8_b` (`:1211`). The QB2 decoder sends `bfloat16`.
  - So tt-metal also pays 32x padding for one token. It narrows the bytes by **dtype**, not by row form.
  - Tiny tiles (8x32) appear only in `reduce_to_root` (BH test
    `blackhole_CI/box/nightly/test_reduce_to_root_trace.py:138`). Row-major is supported in the new all_gather.
- **Persistent state.**
  - Global semaphores are created once and cycled (`tt_transformers/tt/ccl.py:61-109`).
  - Persistent output buffers skip the start barrier.
  - The reader subtracts this launch's credits instead of resetting the semaphore, because a faster rank may
    already have sent the next launch's (`minimal_default_reader.cpp:400-405`). Our `Mesh` does the same thing
    with `CREDIT` by `-k`.
- **Fusion with matmul.**
  - `AllGatherFusedOpSignaler` and `MatmulFusedOpSignaler` (`ccl_op_fusion.hpp:32-131`): the gather signals a
    semaphore per slice, and the matmul's in0 reader waits per slice, local slice first
    (`worker_sync_utils.hpp:67-113`, `:160-297`).
  - `ReduceScatterOpReceiver::wait_for_matmul_batch` runs the other way (`:301-319`).
  - In `tt_transformers`, fused all-gather-matmul needs 8 devices in a ring (`model_config.py:849-855`), so it
    is off on 2 chips.
- **What a TP decoder gathers per layer.**
  - `tt_transformers` on a 1xN mesh: after WO and after W2, a reduce-scatter (`attention.py:1001-1016`,
    `mlp.py:398-414`); before each RMSNorm, an all-gather (`distributed_norm.py:135-155`). That is 2 RS + 2 AG a
    layer on `[1,1,32,dim]` tiles.
  - QB2 Llama 8B (Blackhole, 1x4 ring): 2 `all_gather_async` + 2 `reduce_scatter` a layer, with `num_links=2`,
    `chunks_per_sync=1` and `num_workers_per_link=1` (`decoder.py:439-470`).
  - `tt_transformers` lists P300 (two chips) for Llama-3.1-8B (`model_config.py:758-760`) and uses Linear
    topology there.
- **Measured CCL time per layer.**
  - Only Wormhole Galaxy numbers exist: AllGatherAsync 7.1 us, AllReduceAsync 13.3 us, LlamaReduceScatter
    7.2 us (`llama3_70b_galaxy/.../decoder_perf_targets_6u.json`).
  - *Not in tree:* any Blackhole per-layer CCL target. `tt_transformers`' `perf_targets/` directory does not
    exist.
  - The only Blackhole small-transfer numbers are the n=2 all_gather / reduce_scatter of about 5 us at
    4-16 KiB (tt-metal-comparison §4.7, `CCL_bandwidth.md`).

---

## 4. Hang-relevant errata and rules in tt-metal

| # | Rule or erratum | Where | Arch | Do we follow it? |
|---|---|---|---|---|
| E1 | User code on ERISC1 must not use NoC #0: base firmware on ERISC0 uses it "concurrently", "occasionally", "periodically ... for link health" | `active_erisc.cc:239-244`, `:298-305`; `erisc_datamover_builder.hpp:250-253`; `.cpp:278-285`; `erisc.h:29` | BH | **No.** Every E1 request goes through `Niu::Noc0`, initiator 0 (`eth_e1.rs`; `tt-firmware/src/lib.rs` `issue_on`) |
| E2 | During link (re)training, base firmware programs part of the Ethernet subsystem over the NoC, and the other ERISC must stay off the NoC | `fabric_erisc_router.cpp:976-987` | BH | **No.** E1 never learns of a retrain |
| E3 | BH-55: do not poll `TXQ STATUS.cmd_ongoing` back to back; read another register of the same queue (`CMD`) before every `STATUS` read | `tunneling.h:73-82` | BH | **Partly.** `tt_link` reads `CMD` once after issuing; `txq_idle` then spins on `STATUS` alone |
| E4 | Gathering off (tt-metal#16439) and the L1 data cache **off** by default on every RISC, Ethernet included; the router runs with the cache off | `firmware_common.h:300-351`, `active_erisc.cc:202`, `erisc_datamover_builder.cpp:979` | BH | **No** for E1. `disable_gathering` is called on Tensix cores only, and E1 runs with the cache on, relying on `fence` (which tt-metal's `invalidate_l1_cache` also uses, `cache.h:12-16`) |
| E5 | Atomics and inline writes are forced non-posted; inline writes never target L1 | `noc_nonblocking_api.h:1251-1255`, `:526-529` | BH | Yes |
| E6 | Clear packet tags on a kernel's own NoC before exit: tagged write completion does not reset command-buffer transaction IDs | `fabric_erisc_router.cpp:2585-2589`; `active_erisc.cc:243` | BH | **No.** E1 is parked by soft reset whenever the host chooses |
| E7 | An ERISC is stopped by message, not mid-request: a run flag or go-signal handshake (`active_erisc.cc:269-285`; `llrt.cpp:638-700`); a timeout says "Try resetting the board" | as cited | BH | **No.** `park_e1` asserts reset at any instant, including during a queue-mode E1's doorbell read |
| E8 | ERISC0 state is "broken" after base firmware, so tt-metal resets it once before running kernels | `active_erisc.cc:157-160` | BH | Not applicable: we never run on E0 |
| E9 | The link status check is debounced to once a second; more often "can result in link instability" | `eth_fw_api.h:470-485` | BH | We never call it. Base firmware on E0 runs it at its own pace, *inferred* to touch NoC #0 (E1) |
| E10 | Explicit TX/RX queue setup: packet-resend mode, TX-to-RX routing by destination MAC type, `DATA_PACKET_ACCEPT_AHEAD` = 32 | `fabric_txq_setup.h:33-134`; `fabric_erisc_router.cpp:2600-2605`, `:2673` | BH | **No.** We take base firmware's defaults on TXQ2 and assume TXQ2 lands in RXQ2 (`LANDING_WAIT` reads RXQ2's count) |
| E11 | Link-up checks: `is_link_up` reads the PCS status register. On ERISC1 it does not wait; ERISC0 waits and rechecks | `eth_fw_api.h:415-427` (`0xFFB9800C`) | BH | **No.** E1 does not check the link, so a link down makes `txq_idle` spin forever |
| E12 | Base firmware's live counters: retrains, link flaps, per-TXQ resends, per-RXQ drops, corrected and uncorrected codewords | `eth_fw_api.h:175-209`, `:212-265`; `dev_mem_map.h:268` (`MEM_RETRAIN_COUNT_ADDR 0x7CE00`) | BH | We do not read them. Reading them is host-only and touches nothing |

---

## 5. Our deviations, each with a silicon test

The current E1 loop is `eth_e1.rs` in the `tp-mesh` worktree, with its working-tree changes: bounded
`drain`, `PHASE`, anomaly checks.

### Hang hypotheses, ranked

**H1. E1 shares NoC #0 (initiator registers, transaction-ID counters) with base firmware on E0.** (E1, E2)
- **For:**
  - Three independent tt-metal statements forbid it on Blackhole.
  - Command-buffer numbers are identical for both cores, so NoC choice is the only separation.
  - It explains the frozen heartbeat with no error. Run `1795962852` ran the *old* image, whose
    `noc::wait(TXN)` was unbounded: a request whose completion never counted, or an outstanding count that E0
    disturbed, spins forever "inside its receive of transfer 2,014".
  - It explains the lost atomic: E0 writing initiator 0's `TARG`/`AT_DATA` between our register writes and our
    `CMD_CTRL` sends our increment elsewhere.
  - It explains the rarity: base firmware touches the NoC "occasionally".
- **Against:**
  - Over 100,000 transfers passed per process.
  - We do not know which initiator base firmware uses.
  - The TP lane's `e0_noc_activity` probe may show nothing moving in a one-second sample.
- **Tests:**
  1. `silicon_probe_eth_hang::e0_noc_activity` (already written): sample NIU #0 **and** NIU #1 counters on
     every Ethernet tile with E1 parked, for at least 3 s, because the check interval is 1 s
     (`eth_fw_api.h:35`). Look in particular at `NiuState::initiator0`, which shows a target or `AT_LEN_BE`
     that E1 never wrote. Do the same during a link retrain, if one can be provoked.
  2. The decisive test: an E1 image on **NoC #1**.
     - Use `Niu::Noc1` for every request, with NoC #1 coordinates for Tensix tiles.
     - For GDDR, use only the NoC-#1-owned port of each channel, per the SYS-1419 rule. E1 reads GDDR, so this
       changes the "reads on NoC0" convention for E1 only. The ownership check in `Command::registers` should
       refuse anything else.
     - Rerun the striped ping-pong and the exchange with 10x the transfers.
     - Prediction if H1 holds: zero stalls and zero `ANOMALIES`.
  3. If a stall still occurs with NoC #1, read `NiuState` on NoC #1. It should be ours alone.

**H2. Link retrain or link-health activity on E0 during traffic.** (E2, E9, E11, E12)
- **For:**
  - Our notes record links that drop and need `tt-smi -r`.
  - A retrain stalls the TX queue, which `txq_idle` waits on with no bound.
  - tt-metal halts the non-training ERISC for the whole retrain.
- **Test:** before and after every stress run, and in every stall dump, read the following from each live
  tile (host reads of firmware L1 only):
  - `MEM_RETRAIN_COUNT_ADDR` (`0x7CE00`);
  - `eth_live_status` (`0x7CC00 + offsetof`): `retrain_count`, `link_flap_count`, `txq2_resend_cnt`,
    `rxq2_pkt_drop`, `corr_cw`/`uncorr_cw`;
  - `debug_buf` (`0x7C400`): `link_down_cnt`, `runtime_*_retrain_cnt`, `eth_link_status_check_timestamp`;
  - the PCS status register `0xFFB9800C`.

  A stall that lines up with a retrain or flap confirms H2. The fix is a bounded `txq_idle` that reports a new
  `error::LINK`, and a mover that pauses while the PCS reads down.

**H3. BH-55: `txq_idle` polls `STATUS` back to back.** (E3)
- **For:** tt-metal's documented workaround is a `CMD` read before *each* `STATUS` read. Our wait has no bound
  and no breadcrumb other than `PHASE`.
- **Against:** our first poll after an issue is preceded by the `CMD` read-back.
- **Test:**
  - At a stall, read TXQ2's `CMD`, `STATUS`, `TRANSFER_CNT`, `PKT_START_CNT`, `PKT_END_CNT`, `WORD_CNT` and
    `RESEND_CNT` (`tt_eth_ss_regs.h:76-91`) on both ends, plus `PHASE`.
  - Then A/B a fix: `rd(CMD)` inside the `txq_idle` loop, and the loop bounded.
  - If `PHASE` names a send or ack step and `STATUS` shows the command still ongoing, it is H2 or H3. If not,
    it is H1.

**H4. Parking E1 while a NoC request is in flight.** (E6, E7)
- **For:**
  - A queue-mode E1 reads its doorbell over the NoC on every loop pass, so almost any park lands mid-request.
  - The NIU's per-ID outstanding counter and the late read response survive the core reset. The response lands
    in the new image's `POLL`.
  - "Second of two back-to-back processes" fits this.
  - tt-metal never resets an ERISC mid-kernel.
- **Test:**
  - Park and restart E1s mid-queue 1,000 times. After each park, read `NiuState::outstanding[1]` and check
    that the first transfers of the restart run.
  - Fix: a `QUIESCE` mailbox word. E1 drains, stops polling and acknowledges; the host checks
    outstanding(1) = 0 before asserting reset; the new image also clears packet tags at start.

**H5. E1 runs with the L1 data cache and gathering on.** (E4)
- **For:** tt-metal turns both off everywhere.
- **Against:** our fences are tt-metal's own invalidation, and gathering concerns Tensix instruction pushes.
- **Test:** set `cfg0` bits 3 and 18 in E1's start-up code, and A/B the stress suite. This is low priority.

**H6. TXQ2 traffic may not land in RXQ2.** (E10)
- **Effect:** if it lands elsewhere, `LANDING_WAIT` reads a counter that is always 0, and the receiver may
  NoC-copy `RX_LAND` before the last packet has committed.
- **Symptom:** silent data corruption, not a hang. The current checks are bit-for-bit, so it has not shown.
- **Test:** during a 128 KiB transfer, sample all three RXQs' `OUTSTANDING_WR_CNT` (`+0x50`) at the far end.
  Only RXQ2's should move.

**Why no error was reported:** `txq_idle` and the `CMD_CTRL` wait in `issue_on` are still unbounded. Bound
both, with distinct error codes, so the next stall says which.

**The lost increment.**
- One cause, the host write over an addition, is found and fixed.
- What remains is H1, unless `ANOMALIES` shows a repeated old value with no host write. A repeated old value
  means an increment that never reached the word. A gap in the old values would mean a foreign write.

### Speed gaps, ranked

**S1. Card-side orchestration in `Mesh`, about 33 us of the 38.7 us exchange.**
- **What tt-metal does differently:**
  - Its decode CCLs have no card-wide barrier: a consumer waits on a global semaphore, and persistent buffers
    and semaphores mean nothing is allocated per call.
  - A producer's writer kernel feeds the fabric directly, and a fused matmul consumes slice by slice
    (`ccl_op_fusion.hpp`).
- **What ours does:** it puts a unit-0 op behind the producer's barrier, the E1 doorbell read, GDDR pieces in
  many channels, the arrival wait, the decrement, and a barrier for every later op.
- **First, measure.** Stamp E1's trace ring and the `TT_PROFILE` device timestamps in the same replay, to split
  the 33 us into the producer barrier, `CREDIT`, E1 pickup, GDDR NoC-in, wire, GDDR NoC-out, signal,
  `WAIT_CREDIT` and the follow-on barrier.
- **Predicted gain:** the larger part of 33 us. tt-metal's all-gather is about 5 us at this size.
- **Adopting it means:** replacing the separate exchange op with a send step in the producer op (its writer
  rings E1 per finished slice) and a wait step in the consumer op (`WAIT_CREDIT` on the arrival word), with no
  card barrier.

**S2. Bytes on the wire: F32 whole tiles.**
- **Comparison:** tt-metal also pads decode rows to 32, but sends BFP8 or BF16.
- **Our cost:** we send F32 whole tiles, 64 KiB for `[1,512]` and 256 KiB for `[1,2048]`. The measured slope
  between those two points is 20.6 us / 192 KiB, about 0.107 us a KiB.
- **Options:** the planned row form (2 KiB, about 6.7 us saved at `[1,512]` and about 27 us at `[1,2048]`,
  *inferred* from that slope), or BF16/BFP8 tiles (2x or about 3.8x fewer bytes).
- **Adopting it means:** the T3 "row form" item, or packed formats over the mesh.

**S3. Store-and-forward on one core: the ~22 GB/s slope.**
- **The design to copy:** tt-metal's slot ring (32 slots of 4-15 KiB) with NoC-in by the producer and NoC-out
  with transaction IDs that are checked later.
- **Predicted gain:** the slope goes towards the wire's 38-48 GB/s; a 64 KiB hop goes from 4.16 to about
  2.6 us. For 4-16 KiB the gain is small, 0.2-0.5 us.
- **Adopting it means, inside the E0 rule (one core, E1):**
  - Split `TX_STAGE` and `RX_LAND` into N slots, each with its own record or credit.
  - Issue the NoC reads for slot *k+1* before sending slot *k*.
  - Write out slot *k* with transaction ID *k* and check completion on later passes.
  - Acknowledge per slot.
- Two-ERISC parallelism is not available to us. *Inferred:* one E1 can still overlap NoC traffic with the
  wire, because both are asynchronous engines.

**S4. Two NoC round trips and an L1 record per transfer on the receive side.**
- **Ours:** `receive` waits for every write's acknowledgement, then issues a response-marked atomic and waits
  for it, then sends a 16-byte ack packet. The sender polls an L1 ack behind a fence, and E1 reads its doorbell
  over the NoC (one more round trip, about 1 us per exchange round by stage 2's measurement).
- **tt-metal's:** a first-level ack as soon as the packet is seen, credits as stream-register writes, and
  workers that *push* their credit into the ERISC instead of being read.
- **Predicted gain:** about 0.5-1 us a hop (*inferred*).
- **Adopting it means:**
  - an early ack on record receipt, which frees the sender; it is safe because the data is already in
    `RX_LAND`;
  - a Tensix mover that writes the doorbell into E1's L1, or into a stream register, instead of E1 polling the
    Tensix tile (the plan's open "doorbell placement" question);
  - remote-register credits, which first need ttsim support checked.

**S5. TX queue configuration.**
- **The gap:** `DATA_PACKET_ACCEPT_AHEAD` is 32 in tt-metal; ours is base firmware's default, whatever that is.
- **Test:** read the register on TXQ2, set it to 32 (E1 owns TXQ2's settings), and re-measure the 64 KiB hop
  and the both-links stream.
- **Possible gain:** some of the 27-of-100 GB/s two-link figure. This is unknown until measured.

**S6. Both links for decode.**
- tt-metal uses both (`num_links=2`). Our plan already bounds the striping gain for symmetric exchanges at
  about 0%, and decode gathers at under 1%.
- Once S3 pipelines each link, run both directions on each link (exchange halves striped) for bulk traffic.
- This stays behind S1-S4.

### What to do first

1. **For the hang:**
   - Bound `txq_idle` and the `CMD_CTRL` wait (H3 and the missing error report).
   - Read the base-firmware counters in every dump (H2).
   - Run `e0_noc_activity` on NoC #0 and NoC #1.
   - Then the NoC #1 E1 image (H1), which is the most likely single fix and is cheap to try.
2. **For speed:** measure the `Mesh` breakdown (S1) before building the pipelined mover (S3), because the
   orchestration dwarfs the wire at decode sizes.
