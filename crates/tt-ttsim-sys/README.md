# tt-ttsim-sys

Raw FFI bindings to Tenstorrent's `libttsim.so`, the Blackhole simulator. **Development and test only**: it is in
`DEV_ONLY` in `xtask/src/ship.rs`, and `cargo xtask check-no-sim-in-ship` fails if a shipped crate depends on it.

Use [`tt-ttsim`](../tt-ttsim/README.md) instead. Every entry point here acts on one simulator per process that is
single-threaded, not reentrant and has no handle, and any violation of its contract ends the process through `_Exit`: no
unwinding, no destructors, no panic hook.

- It declares the ten symbols that ttsim's linker script exports. ttsim ships no header; the signatures come from
  `libttsim_api.md` in ttsim's own source tree, which is not vendored here. `PINS.toml` (`[ttsim]`) pins the release.
- The library is opened with `dlopen`, so its path can be configured and a missing simulator does not break the build.

```bash
cargo xtask fetch-ttsim   # this host's one-, two- and four-chip builds into vendor/, SHA-256 checked
```
