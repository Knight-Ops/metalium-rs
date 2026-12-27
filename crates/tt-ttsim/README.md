# tt-ttsim

A safe wrapper over Tenstorrent's Blackhole simulator (`libttsim.so`, through `tt-ttsim-sys`) that implements
`tt_device::Transport`, so that device gates run bit-exact without a card. **Development and test only**:
`cargo xtask check-no-sim-in-ship` keeps it out of every shipped crate.

## What it provides

| Item | What it does |
|---|---|
| `Simulator::open()`, `open_path()` | The one simulator a process may have; neither `Send` nor `Sync`. `chip_count`, `transport`, `transports`, `clock(n)` |
| `LibTtsim` | The `Transport`. It checks each access against a copy of ttsim's decode map first, and returns `TransportError` where ttsim would end the process |
| `fork_scope(f)` | Runs `f` in a forked child, so that a fatal simulator error becomes a failure of the test that caused it |
| `outside_fork(f)` | For library work in the parent (a burn-flex reference, say) that could hold a lock across a fork |
| `default_lib_path`, `x2_lib_path`, `x4_lib_path` | The one-, two- and four-chip builds in `vendor/` for this host's architecture |

`TT_TTSIM_LIB`, `TT_TTSIM_LIB_X2` and `TT_TTSIM_LIB_X4` override those paths. Pointing `TT_TTSIM_LIB_X2` at the one-chip
build shows whether a two-chip gate proves anything.

## Test

```bash
cargo xtask fetch-ttsim
cargo test -p tt-ttsim
```

`tests/fatality.rs` goes around the wrapper and shows, in forked children, that the accesses it refuses really are fatal.
If one starts to pass, delete the matching rule.

## Rules

- The library is initialized once a process and is not thread-safe. Use it only through `Simulator`, in `fork_scope`.
- The simulator is not the card. It has every tile, no cycle-accurate timing, and
  [logged differences](../../docs/learnings/ttsim-divergence.md); a pass is evidence about the simulator. Which gates
  belong on it: [test-tiers.md](../../docs/learnings/test-tiers.md).
