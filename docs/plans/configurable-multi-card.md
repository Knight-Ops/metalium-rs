# Plan: configurable multi-card layouts and cross-model generalization

**Goal.** Replace the three hardcoded two-card silos (`TpEngine`, `mesh_pair` + `ShardedGlimmer`, `TracedPipeline`) and
duplicated model runtimes with a unified, generic architecture
([ADR 0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)). Make **1-card and 2-card
layouts configurable now** (`tp`, `pp`, or single-card) while establishing a clean, 4-chip-`ttsim`-verified
**ring-only N-card extension point** for future 4+ card rigs.

**Scope decisions.**
- **Ring-only interconnect for `N > 2` cards.** We have two physical cards today, so we do not build arbitrary-graph
  routing tables; we build a clean ring abstraction tested on 4-chip `ttsim` (`TT_TTSIM_LIB_X4`) and `tt-dummy`, with
  today's dual-link 2-card direct exchange kept as the zero-overhead fast path.
- **Active models:** Qwen4-35B-A3B and Muse Glimmer 1.5. **Inkling 2 Mini stays on hold** (no card time spent on it,
  though the generic traits below will cover it cleanly when un-held).
- **Depends on:** `#262` (per-card server threads) and `#194` (E1 receiver hardening) from
  [stabilize-and-startup.md](stabilize-and-startup.md).

## Where it stands

| Layer | Today (hardcoded 2-card) | File |
|---|---|---|
| Interconnect & mesh | `cards: [Card<T>; 2]`, `movers: [Mover; 2]`, pairwise only | [mesh.rs](../../crates/tt-kernels/src/mesh.rs), [link.rs](../../crates/tt-kernels/src/link.rs) |
| Burn multi-card | `PairOps`, `PairTrace`, `PairStateTraces`, `[BufferId; 2]` | [mesh_pair.rs](../../crates/burn-tt/src/mesh_pair.rs) |
| Topology config | `Topology::TensorParallel { cards: [u16; 2] }`, `Cards::Pipeline([u16; 2])` | [topology.rs](../../crates/burn-tt/src/topology.rs), [models.rs](../../crates/tt-serve/src/models.rs) |
| Pipeline schedule | `slots: Vec<[Option<Visit>; 2]>`, `cards.iter().all(\|&c\| c < 2)` | [pipeline.rs](../../crates/tt-models/src/pipeline.rs) |
| Sharding `Link` | Lives inside `glimmer/sharded.rs`; `Ethernet` assumes 2 shards | [sharded.rs](../../crates/tt-models/src/glimmer/sharded.rs), [traced.rs](../../crates/tt-models/src/glimmer/traced.rs) |
| Prefix caching | `Saved` supports `SharedStateTraces` only (no Glimmer or TP) | [saved.rs](../../crates/tt-models/src/saved.rs) |
| Speculative decode | `Verifier`/`Drafter` is host-only greedy; Qwen4 MTP and Glimmer drafting are separate | [speculative.rs](../../crates/tt-models/src/speculative.rs) |
| Device openers | `with_devices` and `with_mesh_device` open cards `0..n` regardless of `--device` | [roadmap.md](roadmap.md#tooling-and-tests) |

**Design choice: `ShardedModel` + `Link` vs `TpEngine`.** Per [multi-card.md](../guide/multi-card.md), `TpEngine`
([tp.rs](../../crates/burn-tt/src/tp.rs)) stays intact and is **not** deleted. However, configurable TP/PP layouts for
Qwen4, Muse Glimmer, and future models standardize on the explicit **`ShardedModel` + `Link` + `mesh_group`** pattern
already proven in Glimmer: it scales cleanly to `N` shards, supports arbitrary `TP x PP` composition, and has no 32-row
dense matmul cap.

```mermaid
flowchart TB
    CFG["LayoutSpec<br/>cards=[0,1] (or [0,1,2,3])<br/>tp, pp, replicas"] --> GRP["burn-tt::mesh_group<br/>N TtDevices, N server threads,<br/>GroupTrace / GroupStateTraces"]
    GRP --> RING["tt-kernels::mesh::Mesh (Ring)<br/>N cards, link::discover ring,<br/>N==2 direct fast path, ring collectives"]
    CFG --> PAR["tt-models::parallel<br/>ShardSpec, StageSpec, Link, RingLink"]
    PAR --> RUN["tt-models::TracedRunner<br/>Unified multi-slot driver over<br/>N-stage Schedule + Saved + DraftVerify"]
    RUN --> SRV["tt-serve::models<br/>ModelDescriptor table"]
```

## Implementation steps

### Step 1: Ring-only N-card `Mesh<T>`

Files: [link.rs](../../crates/tt-kernels/src/link.rs), [mesh.rs](../../crates/tt-kernels/src/mesh.rs),
[eth_e1.rs](../../crates/tt-firmware/src/bin/eth_e1.rs).

1. **Ring discovery and validation (`RingTopology`).**
   - Extend `link::discover` usage to scan all opened chips `cards: &[u16]` pairwise and find a directed cycle
     `cards[0] -> cards[1] -> ... -> cards[n - 1] -> cards[0]` (plus reverse links where present).
   - Return a descriptive `MeshError::Topology` naming any missing hop instead of panicking or silently picking two
     cards.
   - Store any parallel cables connecting the same adjacent pair `(r, (r + 1) % n)` so point-to-point `send_into` can
     stripe large transfers (> 32 KiB) across them (measured 1.66x at 128 KiB in
     [multi-card.md](../guide/multi-card.md)).
2. **Generalize `Mesh<T>` from 2 cards to `N >= 2`.**
   - Replace `cards: [Card<T>; 2]` and `movers: [Mover; 2]` with `cards: Vec<Card<T>>` and per-rank neighbor movers
     (`next_mover: Vec<Mover>`, `prev_mover: Vec<Mover>`).
   - **Zero-overhead `N == 2` fast path:** When `N == 2` with dual cables, `next_mover[0]` is `links[0]` (`0 -> 1`)
     and `next_mover[1]` is `links[1]` (`1 -> 0`) — identical to today's 3.1 us traced exchange path.
   - Preserve every E1 safety rule ([multi-card.md](../guide/multi-card.md#rules-that-must-hold)): NoC #1 only,
     `park_quiesced`, BH-55 `CMD` read before `STATUS`, `#194` sequence hardening, and `f + 2` landing-buffer reuse.
3. **Ring collectives.**
   - `send_into(from_rank, to_rank, src, dst)`: single-hop transfer between adjacent ranks (striped over parallel
     neighbor cables when `len >= 32 KiB`). Refuse non-adjacent pairs unless routed via the ring relay below.
   - `ring_all_gather(tensors)`: for `N == 2`, runs today's single bidirectional `exchange_many`; for `N > 2`, runs
     `N - 1` synchronous ring shifts so every rank receives all `N` shards in rank order.
   - `ring_all_reduce(parts, op)`: builds on `ring_all_gather` (or chunked reduce-scatter + all-gather for large
     tensors), folding in deterministic ascending rank order (`Sum` left-to-right; `Mean` multiplies by `fl(1/n)`).
   - **Optional E1 relay forwarding (only for non-adjacent ring hops):** Wire `Signal::Ethernet(EthTile)` (already
     defined in [link.rs](../../crates/tt-kernels/src/link.rs)) strictly for forwarding along `(rank + 1) % n` using
     E1's ~42 KiB free L1, avoiding Tensix bounce copies. Do **not** build general shortest-path graph routing.
4. **Fix card-index selection.**
   - Audit `with_devices`, `with_mesh_device`, and `KmdEngine` openers so explicit card lists (e.g. `[1]`, `[0, 1]`, or
     future `[2, 3]`) open only the named `/dev/tenstorrent/<id>` nodes instead of `0..n`. Respect `--device` locks.
5. **Gates:**
   - Existing 2-card gates pass unchanged: `step290_eth_queue`, `step291_mesh_gather`, `step292_tp_engine`,
     `step296_dp_ethernet`, `step396_link_bringup`, `step402_e1_receiver_hardening`.
   - New **4-chip `ttsim` gate** (`TT_TTSIM_LIB_X4`, `step46x_ring_mesh`): 4-card ring discovery, `send_into`,
     `ring_all_gather`, and `ring_all_reduce` bit-for-bit equal to a 1-card reference fold.
   - Negative controls: broken ring (one link removed) refused with `MeshError::Topology`; lagged rank replay keeps
     correct ordering and values.
   - Silicon A/B on cards 0 and 1: `silicon_bench_mesh_exchange` matches pre-change latency within noise.

### Step 2: Generalized `mesh_group` and declarative `LayoutSpec`

New file: `crates/burn-tt/src/mesh_group.rs`. Modified: [mesh_pair.rs](../../crates/burn-tt/src/mesh_pair.rs),
[topology.rs](../../crates/burn-tt/src/topology.rs).

1. **Define `LayoutSpec` in `crates/burn-tt/src/topology.rs`:**
   ```rust
   /// Physical cards and logical parallelism for one model instance.
   /// Invariant: cards.len() == tp * pp * replicas, all entries distinct, all >= 1.
   #[derive(Clone, Debug, PartialEq, Eq)]
   pub struct LayoutSpec {
       pub cards: Vec<u16>,
       pub tp: usize,
       pub pp: usize,
       pub replicas: usize,
   }
   ```
   - Parse shorthand forms alongside the full form so existing scripts keep working:
     - `"0"` -> `{ cards: [0], tp: 1, pp: 1, replicas: 1 }`
     - `"tp:0,1"` -> `{ cards: [0, 1], tp: 2, pp: 1, replicas: 1 }`
     - `"pipeline:0,1"` / `"pp:0,1"` -> `{ cards: [0, 1], tp: 1, pp: 2, replicas: 1 }`
     - `"cards=0,1,2,3;tp=2;pp=2"` -> `{ cards: [0, 1, 2, 3], tp: 2, pp: 2, replicas: 1 }`
   - Expose `rank_of(stage, tp_rank) -> usize` and `stage_cards(stage) -> &[u16]`.
   - Validate in `LayoutSpec::check()` and refuse invalid splits by name before opening any card.
2. **Build `burn-tt::mesh_group` on top of `#262`'s per-card threads:**
   - Replace hardcoded 2-card `Pair<T>` / `PairOps` with `Group<T>` / `GroupOps` over `N` `TtDevice`s.
   - Run one server thread per card (`Turns` generalized from 2 threads to an `N`-thread barrier for collectives,
     paired captures, and replays).
   - Provide `GroupTrace` and `GroupStateTraces<K>` (and `run_slot` across arbitrary `N` cards).
   - Keep `mesh_pair` public functions as thin 2-card wrappers calling `mesh_group` so existing callers and gates keep
     compiling while models migrate.
3. **Gates:**
   - Unit tests for `LayoutSpec` parsing and invalid-shape refusals.
   - `tt-dummy` and `ttsim-x4` tests for 4-card `GroupStateTraces` capture, replay, and thread-barrier coordination.
   - Existing silicon tests (`step296_dp_ethernet`, `silicon_pipeline_qwen4`, `step398_glimmer::four_sequences`) pass
     through the `mesh_pair` wrappers.

### Step 3: Shared sharding and N-stage pipeline abstractions

New file: `crates/tt-models/src/parallel.rs`. Modified: [pipeline.rs](../../crates/tt-models/src/pipeline.rs),
[sharded.rs](../../crates/tt-models/src/glimmer/sharded.rs).

1. **Create `crates/tt-models/src/parallel.rs`:**
   - Move `Link<B>`, `SameDevice`, and `Echo` out of [sharded.rs](../../crates/tt-models/src/glimmer/sharded.rs) and
     re-export them from `glimmer::sharded` during migration.
   - Add `RingLink` backed by `mesh_group::exchange_ring` (supports `N == 2` fast path and `N > 2` ring shifts).
   - Define `ShardSpec { rank: usize, world: usize }` and
     `StageSpec { stage: usize, stages: usize, layers: Range<usize> }`.
   - Helper `partition_layers(total_layers, weights_per_stage, stages) -> Vec<Range<usize>>`: balances stages by
     estimated time (accounting for embeddings on stage 0 and `lm_head` + MTP on the last stage), not bare `layers / S`.
2. **Generalize `pipeline::Schedule` to `S` stages over `N` cards:**
   - Change `slots: Vec<[Option<Visit>; 2]>` to `slots: Vec<Vec<Option<Visit>>>` and remove the `c < 2` assert.
   - Keep every `Schedule::check` invariant: `WrongCard`, `NotOnce`, `BeforeItsInput`, `BeforeItsState`, and
     `InputOverwritten`.
   - Support **hybrid `TP x PP`**: each stage owns a `tp`-wide slice of cards (`GroupStateTraces` of size `tp`), and an
     inter-stage hop sends rank `r` of stage `s` to rank `r` of stage `s + 1` in parallel (`tp` concurrent neighbor
     sends).
   - Keep looped-model compatibility (visiting the same stage more than once per chunk) so Inkling can adopt it later
     without redesign.
3. **Gates:**
   - Unit tests for `Schedule::new` and `Schedule::check` across `S = 1, 2, 3, 4`, looped stages, and hybrid
     `tp=2, pp=2` schedules, plus negative controls triggering every `Fault` variant.
   - `ttsim-x4` test running a synthetic 4-layer decoder as `pp=4`, `tp=4`, and `tp=2, pp=2` and asserting exact match
     against `pp=1, tp=1`.

### Step 4: Cross-model runtime generalization and configurable layouts

Files: [generate.rs](../../crates/tt-models/src/generate.rs), [saved.rs](../../crates/tt-models/src/saved.rs),
[speculative.rs](../../crates/tt-models/src/speculative.rs), [traced.rs](../../crates/tt-models/src/glimmer/traced.rs),
[models.rs](../../crates/tt-serve/src/models.rs).

1. **Unified `TracedRunner` (multi-slot, single or multi-card).**
   - Unify the shared scheduling/capture machinery of `TracedGenerator` (1-slot single card), `glimmer::traced::Traced`
     (multi-slot sharded), and `TracedPipeline` (multi-slot staged) into a single generic runner parameterized by
     `GroupStateTraces`, `LayoutSpec`, and `SlotConfig`.
   - Every model using `TracedRunner` automatically gains consistent capture order (slots share program layouts),
     `TT_CAPTURE_REUSE`, scratch sharing, and snapshot integration from [stabilize-and-startup.md](stabilize-and-startup.md).
2. **Universal `Saved` prefix cache ([saved.rs](../../crates/tt-models/src/saved.rs)).**
   - Extend `PageShapes` / `Saved` from `SharedStateTraces` to `GroupStateTraces` (one page set per card in the group)
     and add a `RingState` descriptor for sliding-window ring caches (checking `resumes(held, common)` before
     reloading).
   - Outcome: Muse Glimmer 1.5 and sharded/TP models reuse the same GDDR + host RAM prefix cache that Qwen4 already uses.
3. **Generic `DraftVerify` trait ([speculative.rs](../../crates/tt-models/src/speculative.rs)).**
   - Extend `speculative.rs` beyond host-only greedy `Verifier`/`Drafter` with a traced-device `DraftVerify` trait:
     - `guesses(&self) -> usize`
     - `draft(&self, context) -> Vec<i32>`
     - `verify_rows(&self, slot, tokens, positions, picks) -> Result<VerifyResult>`
     - `commit_or_settle(&self, slot, accepted, held) -> Result<()>` (covers both KV truncation and recurrent
       DeltaNet/conv state holding like Qwen4's `settle_held`).
   - Adapt Qwen4 MTP (`Mtp::guess_for`) onto `DraftVerify`, leaving a single integration point for Glimmer assistant
     drafting (in [serving-and-models.md](serving-and-models.md)) and future Inkling DSpark.
4. **Configurable model layouts in `tt-serve` ([models.rs](../../crates/tt-serve/src/models.rs)).**
   - Replace per-model match arms in `EngineConfig::check`, `with_decoder`, and `with_slots` with a `ModelDescriptor`
     table describing:
     - `supports_tp: bool`, `supports_pp: bool`, `supports_slots: bool`, `supports_guess: bool`,
     - `default_layout(available_cards: usize) -> LayoutSpec`,
     - `min_gddr_bytes(quant_manifest, max_len, slots)` (clear pre-flight error message if a chosen layout will not
       fit, pointing users to PTQ or more cards).
   - Wire both active models to accept valid `LayoutSpec` values via `--layout` / `--topology` / `config.toml`:
     - **Qwen4-35B-A3B:** `pp=2` (2-card default), `pp=1` (1-card option once Phase 3 BFP4 PTQ shrinks weights),
       `tp=2` (experimental shard option), and `pp=4` / `tp=2,pp=2` (4-card ring extension, gated on `ttsim-x4` +
       `tt-dummy`).
     - **Muse Glimmer 1.5:** `tp=2` (2-card default), `pp=2` (2-card pipeline option), `tp=1` (1-card option if PTQ
       fits), and `tp=4` / `tp=2,pp=2` (4-card ring extension, gated on `ttsim-x4` + `tt-dummy`).
   - Leave **Inkling 2 Mini** unchanged in behavior and marked on hold.

## Done when

- [ ] `Mesh<T>` and `mesh_group` support `N >= 2` cards over a ring topology, keeping `N == 2` dual-link exchange
  latency unchanged on cards 0 and 1.
- [ ] Explicit card selection works without hardcoding `0..n`.
- [ ] 4-card `ring_all_gather`, `ring_all_reduce`, `pp=4`, `tp=4`, and `tp=2,pp=2` pass on `ttsim-x4` (`TT_TTSIM_LIB_X4`)
  and `tt-dummy`, with broken-ring and lagged-rank negative controls.
- [ ] `tt-serve` accepts `--layout` / `LayoutSpec` for both Qwen4-35B-A3B and Muse Glimmer 1.5 via `ModelDescriptor`,
  supporting configurable 1-card and 2-card layouts (and refusing impossible fits with clear guidance).
- [ ] `Saved` prefix caching works on `GroupStateTraces` (including Glimmer sliding rings), and Qwen4 MTP runs through
  the generic `DraftVerify` trait.
- [ ] [multi-card.md](../guide/multi-card.md) and [tt-serve](../../crates/tt-serve/README.md) describe the new
  `LayoutSpec` and ring extension point, with `TpEngine` preserved.
