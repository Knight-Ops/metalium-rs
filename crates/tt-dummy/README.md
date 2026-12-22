# tt-dummy: a card that executes nothing

A host-only dummy Blackhole for iterating on op count and trace structure without cards. A model's
traced build (`TracedGenerator::new`) runs against it exactly as against a card -- the same op
stream, entries, programs, program-cache refusals and trace digests -- in under a minute, because
nothing runs: lists "finish" as they are queued, and GDDR is dropped. Development only
(`DEV_ONLY` in `xtask/src/ship.rs`); nothing shipped depends on it.

## Running a plan

```bash
TT_QWEN4_LAYERS=4 cargo xtask plan --filter qwen4_traced_generation          # one card
TT_QWEN4_LAYERS=4 TT_TOPOLOGY=tp:0,1 cargo xtask plan --filter qwen4_traced_generation   # two
cargo xtask plan --filter step305_four_layers_traced --blocks <file>
cargo xtask plan-diff target/plan/<before> target/plan/<after>
cargo xtask plan-fit --plan target/plan/<run> --profile target/silicon/profile/<run>
cargo xtask plan-estimate --cost target/plan/<run>/cost.txt target/plan/<a> target/plan/<b>
```

`cargo xtask plan --help` has the options. A plan test lives in
`crates/tt-tests/tests/plan_models.rs`, named as the silicon benchmark it mirrors, and stops after
the build: every value on a dummy is garbage, so generating would mean nothing. It never opens a
card, and is not compiled into a silicon build. Qwen4-35B-A3B's four layers plan in ~41 s on one
card and ~51 s on two, at ~10 GB of host memory.

**Does it fit?** `cargo xtask plan --filter fits_8192_with_chunks_of_1024 --blocks none` (Qwen4's four
layers, `Shapes::new(8192, &[1024])`) answered in 9 min (the 1,024-row chunks' eager warm-ups are
~105 s each on the host): the eight steps capture, and the first 1,024-row chunk is refused for
room even spread -- unit (7, 5)'s program cache full at 245,680 of 245,760 bytes, `float_matmul`'s
programs 94 KB of it -- with `Auto`'s blocks (unpinned).

**Block choices.** A dummy's times mean nothing, so measurement is off on its sessions
(`Session::set_measurement(false)`): a product the block cache has no answer for runs what a failed
measurement runs (`Auto`'s block; a one-tile-row product unshared) and is listed in `plan.json` as
an unanswered question. Pin a card run's block file to build what that card built: `cargo xtask
plan` copies it (`--blocks <file>`, by default the file the newest card run of the test named in
its `BENCH` records' `block_cache`) and pins the copy, so nothing reaches the card's file.

## What a plan contains

`target/plan/<run>/<trace>.json`, one a trace (`Step(64)` -> `step_64.json`):

- the trace's totals: `digest` (`TT_PROBE_TRACE_DIGEST`, on in a plan), `pass`, `ops`, `units`,
  `entries`, `entries_max`, `padding`, `top_level`, `gddr_bytes`, `program_store_bytes`,
  `programs_max`, the program cache held at most and its size, GDDR read/write and L1 bytes,
  FLOPs, barriers, `est_us`, and `notes`: each capture refusal the build met and retried (a
  cached or planned capture refused, programs scattered, crowded and spread);
- `cards`: each card's stored record (two on a tensor-parallel device);
- `footprint`: per unit, entries, padding, top-level entries, GDDR and program-store bytes,
  programs and their bytes, the cache held and its size;
- `op_rows`: each op keyed `(trace, index, label, what)` as the profile mode's `ops.tsv` keys it,
  with `units`, `entries` and `entries_busiest`, `programs`/`programs_busiest` and their bytes
  (what the op added to the capture: `trace::OpCost`), `barrier`, `gddr_read`, `gddr_write`,
  `l1_bytes`, `unit_bytes_busiest`, `flops` (products built by `matmul_dram_inner`; other product
  paths report none yet) and `sfpu_flops` (those of them on the SFPU), `stamps` (what a profile would add), and `est_us`.

`plan.json`: the bench, commit, fixture, block file, unanswered questions and each trace's totals.

`est_us`: without a fit, `op_us + max(entries, bytes, flops / peak)`. `entries` prices each entry slot on
the op's busiest unit by its core and kind (`load.kinds_busiest`), plus each step a core runs beyond its slots,
a record's expansion (`load.b_run`/`nc_run`), plus what core B works through value by value in its own code
on the unit with the most of each (`load.soft`: tiles `rearranged` as they are read, transposed or one column
spread, 7.68 us each; datums `picked` by index 0.0365; tiles `laid` out 2.23 and `filled` 8.7; words `copied`
counted but priced at nothing, since the writer's credits already wait for them). B's prices are the mover's
measured cycles (a GDDR read 0.309 us with its wait for room, an L1 move 0.293, a copy 0.183, a credit 0.179, a
record's step 0.20); NC's are fitted (a write 0.218, an L1 move 0.056, a record 0.212, a credit 3.26, which
stands for waiting on a producer). `bytes` is 0.0019 us a KB of the card's GDDR traffic, 0.0441 a KB of the
busiest unit's and 0.0083 a KB of its L1 bytes; `op_us` is 0.046. Arithmetic is the
Matrix Unit's FLOPs at 663 TFLOP/s plus the SFPU's (`sfpu_flops`, F32 products summed on the vector unit) at 0.465. Calibrated on 2026-12-22 against profile `1797911835`
([profiling.md](../../docs/learnings/profiling.md#why-did-the-plan-predict-a-gain-the-card-did-not-give)).
Earlier priors priced every entry alike and are not comparable: until 2026-12-19 `op_us` and `move_us` were
missing (2.4x low on Inkling's chunks), and until 2026-12-22 the estimate was ~30% low on Qwen4's 1,024-row
chunks and priced bytes moved to L1 as if saved. **Do not compare `est_us` with an older plan's**; `plan.json`
names the model each was made with, and `cargo xtask plan-score --model-of <newer plan>` rescores an older
one. With `TT_PLAN_COST=<file>` from `cargo xtask plan-fit`: each
op class (its first list's name: `matmul gather`, `native repack`, `delta rule gather`...) costs
`intercept + entry * entries_busiest + unit * unit_KB_busiest + l1 * l1_KB_busiest + flop * MFLOPs`,
fitted to a profile of the same build by non-negative least squares; a class the profile did not show
costs the pooled fit's (`*`). One cost an entry cannot fit a decode step and a 16-row chunk together (a
chunk's entry moves 16 rows; the delta rule's 5 entries loop over the tokens in L1), so the classes
are fitted apart. The delta rule and attention report their products' FLOPs, which carry those
loops. `cargo xtask plan-estimate --cost <file> <plan>...` costs plans side by side with a fit, no
rebuild.

**Fitted and held out** (2026-12-17, `3959a993`, Qwen4's four layers, card 0, 8,192 cache, chunks of
16, the token op): the plan `fit4-token` against profile `1797485680`, 918 ops joined by sequence,
27 classes on eight features: R^2 0.995 (rms 17 us of a mean span 68 us; one pooled fit alone: 0.53).
The features that made it fit are a plan row's every entry slot and its in-L1 copy entries
(`listed`, `copies`, found by the Inkling session's memory probe): 99% of a chunk trace's entries sit in
`PAIR` sections and repacks' `COPY_WORDS`, which the units' own stream entries (`entries`) do not
count. With stream entries, GDDR/L1 bytes and FLOPs only (`51f6afa`), R^2 was 0.978 and decode ~20%
high, most of it `native repack` priced by bytes. Joined ops' sums, card / fit / prior: a 16-row
chunk 44.0 / 44.0 / 10.1 ms, `Step(64)` 9.1 / 9.5 / 3.2 ms, `Step(8192)` 7.7 / 7.9 / 1.6 ms.

**What no replay measures.** An op of more stamps than a profile window holds (928) overflows every
window it is in: the QSA top-k's sort (3,118 stamps, two units) has no row in any profile. `plan-fit`
costs such a class from each trace's median replay wall less its measured spans and the fit's other
unmeasured ops: **2.15 ms a sort**, three a four-layer trace. That is ~6.4 ms of a decode step at an
8,192 cache (19.1 ms median replay) and of a 16-row chunk (51.6 ms), invisible to every profile so far.
Whole traces, fitted against the card's median replay: a 16-row chunk 50.8 / 51.6 ms, `Step(8192)`
20.0 / 19.1 ms, `Step(64)` 9.5 / 9.1 ms.

Held out, the WY delta rule (qwen4-loop 6.13a), planned from its commits' model files and costed with
that fit:

| 16-row chunk | dummy, 4 layers | card, 40 layers, two cards (8,000 tokens) |
|---|--:|--:|
| WY, blocks of 64 (`ae3eae8`) | 46.26 ms (-8.9%) | 188.78 s (-10.8%) |
| token op | 50.80 ms | 211.60 s |
| WY, blocks of 4 (`91db4b1`) | 57.53 ms (+13.2%) | 247.61 s (+17.0%) |

The ranking is the card's, and each ratio to the token op is within 3.5% of the card's (0.911
against 0.892; 1.132 against 1.170). With the first fit (`51f6afa`) they were within 8% (0.851, 1.079):
blocks of 4's many small ops were priced at half their cost. Capping a class at two terms
(`--terms 2`) fits as well in sample and worse held out (0.875, 1.073), so the default keeps all eight.
The comparison spans 4 layers on one card against 40 layers on two. The DeltaNet share matches (3 of 4
layers, 30 of 40), but the exchanges do not.

## The card it pretends to be

A JSON fixture of ARC telemetry per card and the Ethernet cables between them
(`TT_DUMMY_FIXTURE`, `cargo xtask plan --fixture`). The development one,
`fixtures/p150-dev.json`, is two p150a as `docs/learnings/silicon-operating-notes.md` and
`tt_isa::arc::tag` record them measured: `ENABLED_TENSIX_COL` 0xfff (harvested at X 15 and 16),
`ENABLED_ETH` 0x3edf, `ENABLED_GDDR` 0xff, `GDDR_STATUS` 0x55555555, cabled at E4 and E7 (which
endpoint each cable meets on card 1 is a guess). Dump the real one, read-only (not run yet):

```bash
cargo xtask silicon --release --device all --include-ignored --filter silicon_dump_dummy_fixture
```

The dummy says it is silicon (`is_simulated() == false`), so the host takes the silicon path:
the fixture's grid, no simulator push window, matmul `Config.simulated` off, the block cache on.

## The rules

The transport keeps every tile's words the host writes (sparse pages), drops GDDR (reads zeros),
gives the host a `Vec` for DMA, and answers what the firmware would (`src/rules/`):

- releasing B or NC from reset starts its mover: `STATUS = RUNNING`, `CAPS = VALID`;
- releasing a role core runs its image: `ACK = GENERATION` (resident) or `STATUS = DONE` (once);
  a role's `GENERATION` written while it runs is acknowledged;
- a mover's `SEQ` finishes (`DONE = SEQ`, `ERROR = NONE`); its `QUEUE_HEAD` finishes every list up
  to it (`QUEUE_DONE`, `QUEUE_ERROR = NONE`, `TRACE_PROGRESS`), and those lists' `CREDIT` entries
  land on their words (a Tensix credit word, an Ethernet ring's doorbell);
- the ARC publishes the fixture's telemetry table and answers `AICLK_GO_BUSY`/`GO_LONG_IDLE`
  (moving AICLK between the fixture's points); any other message fails, naming it;
- Ethernet: base firmware's `BOOT_RESULTS` from the cables (Up and MACs exchanged), so
  `link::discover` pairs them in its own order; releasing E1 sets its `STATUS = RUNNING`;
  `QUIESCE` is acknowledged; `SEND_SEQ` is sent and acknowledged (`SENT = ACKED`); a queue's
  `ISSUED` reads as far as its doorbell reaches.

A poll no rule answers fails after 200,000 reads with no write between, naming the word and tile
("dummy card 0: no rule answers the host's poll of Ethernet word queue ISSUED at tile (3, 1)").
Add the firmware's reply to the rules.

## Checked against a card

At `a6d2d61` (qwen4-router), with the block file that card run used
(`~/.cache/metalium-rs/blocks/c117fed6138863af.tsv`), the development fixture, and step305's
traced gate's build (`step305_four_layers_traced`), the dummy's trace table equals card 0's run
`1797443050`
(`target/silicon/out/1797443050-dev0-step305_qwen4__the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them.txt`)
on every structural column of all six records: ops 580/761/761, units, entries
569,049/2,660,700/4,333,868, max a unit 10,516/36,968/55,029, padding, top level, GDDR MB, programs
MB and programs max 332/380/381. That card run printed no digests.

**Digests compared** (2026-12-17, `615b3ce`, Qwen4's four layers, `qwen4_traced_generation` with
`TT_QWEN4_LAYERS=4 TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=16 TT_GEN_PREFIXES= TT_GEN_STEPS=64`): card 0's
run `1797486194` (`TT_PROBE_TRACE_DIGEST=1`, the blocks pinned to the plan's `blocks.tsv`) and the
plan `target/plan/fit1-token` agree on every trace's digest and entries: `Step(64)` 52c579937d0a14fc
(605,606), `Step(8192)` 84c06354e0257117 (815,798), `Chunk { c: 16, len: 8192 }` 84145af6df4112de
(5,085,517), `CatchUp` fff6f78f37c14e05 (371,483). A **profiled** card build differs: its stamps
change one barrier run (`Step(64)` op 57, `float_add` and `float_matmul` merged on the dummy and in
the unprofiled build, not in the profiled one; 605,672 entries), so `plan-fit` aligns a trace's ops
by sequence, not by index. To compare at another commit:

```bash
# On the card (another session, holding the cards): step305's gate with digests and the blocks pinned.
TT_PROBE_TRACE_DIGEST=1 TT_BLOCK_CHOICES=<blocks.tsv> \
  cargo xtask silicon --release --device 0 --filter step305_qwen4::the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them
# Here: the same build on the dummy, the real fixture, the same blocks.
cargo xtask plan --filter step305_four_layers_traced --blocks <blocks.tsv> --fixture <cards.json> --run check
# Compare the `digest` column of the card's "Traces stored" table with target/plan/check/plan.json
# (trace ids differ where the card measured: compare by order of the planned records).
```

At `a6d2d61` itself the dummy is not in the tree: apply this branch's commits (or, as done here,
put `crates/tt-models` back to `a6d2d61` on this branch: `git diff ae3eae8 a6d2d61 --
crates/tt-models | git apply`, which is the only code that differs) before planning.

## Hazards

- **Values are garbage.** Uploads are dropped and downloads read zeros (GDDR) or whatever the
  staging buffer last held (host DMA). Anything that decides from a downloaded value builds
  differently. Qwen4's loader does not: its storage formats come from its configuration
  (`Format`), its host-side conversions read the real weights from the checkpoint, and its
  `into_data` calls are in tests and `copied_to` (host to host).
- **The dummy finishes at once.** `DataMover::enqueue` reads the queue's progress only when its
  ring or slots are full and then waits for the oldest list; on a card fewer lists may have
  finished at that read, so an eager list may land at another ring position. Captured streams are
  recorded on the host and do not depend on it; `Session` drains (`drain_unit`) wait, so
  `unit.queued` -- what `place_programs`' eviction (`in_flight`) and every idle check read -- is
  the same on both. No decision found that reads device progress opportunistically.
- **Cold and warm block caches differ.** A card that measures in its build leaves measurement
  traces and programs behind; a pinned plan measures nothing. Compare pinned builds only (the
  check above matched a card that measured 9 questions cold).
- **No profile mode** (`TT_PROFILE` is refused by `cargo xtask plan`): the dummy's stamps would
  read back as zeros.
- **Not modelled:** a mesh of cards (`Topology::Cards`, the driver's only), trace replays and
  generation (their results are garbage and the plan stops before them), a profiling image's
  `CAPS.STAMPS`, ttsim's behaviour (`is_simulated` is false).
