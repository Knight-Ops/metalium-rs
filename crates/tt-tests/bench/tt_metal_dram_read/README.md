# tt-metal DRAM read bandwidth (development only)

tt-metal's counterpart of this repository's GDDR read benchmark (`silicon_bench_memory`). N cores each read their
share of one DRAM buffer into their own L1; the tile's wall clock times it from inside the kernel, and the bytes of
every iteration are checked. No build or suite uses it. It needs a built tt-metal checkout: both scripts name theirs
(`/home/carl/projects/tt-metal-v077`, `build_Release`), so edit the paths on another host.

```sh
crates/tt-tests/bench/tt_metal_dram_read/build.sh
CORES=1,2,4,8,16,32,64,110 crates/tt-tests/bench/tt_metal_dram_read/run_bw.sh out.log \
    --page 4096 --batch 8 --noc 0 --iters 7
```

| Option | Meaning |
|---|---|
| `--page` | Bytes a page: 2048 is a BF16 tile, 4096 an F32 one. |
| `--batch` | Requests a barrier. |
| `--noc 0\|1` | BRISC on NoC0, or NCRISC on NoC1 (tt-metal's default reader). |
| `--pinned 1` | Core `i` reads bank `i mod 8` directly instead of through the interleaved accessor. |

- `run_bw.sh` uses card 1 only (`TT_VISIBLE_DEVICES=1`): tt-metal starts every card it can see. Hold that card's lock.
- Fast dispatch reserves cores, so the grid is 11x10 = 110.
- **Reset the card before the first run after this repository's gates.** Our Ethernet image stays on the E1 cores, and
  tt-metal times out returning them to its firmware
  ([silicon-operating-notes.md](../../../../docs/learnings/silicon-operating-notes.md)).

Results:
[performance-log.md](../../../../docs/learnings/performance-log.md#tt-metal-reference-dram-reads-by-core-count-2026-10-13-card-1).
