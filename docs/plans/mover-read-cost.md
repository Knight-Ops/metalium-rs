# What one read costs the mover

Status: **spec, 2026-12-19. No mover change is built.** Phase 0 ran in part on 2026-12-20 and has not decided: its all-unit bound was
wrong and is to be run again ([what was measured](#phase-0-so-far)).

Scope: RISCV B's read records for every model (`tt-isa`, `tt-firmware`). The question: a read costs B ~250 cycles of software. Can a
record be checked once and its reads then issued at 100 cycles or less, without the card ever trusting an unchecked read?

All gains are **modelled**, from Inkling 2 Mini's 128- and 256-row plans of `64b37a96`, which predate R0
([operand-reuse.md](operand-reuse.md) §4.5: 0.19 us a read plus bytes, 23.5 us an op, 0.07 us of compute a weight tile in series with a
grouped product's reads). That model is 1.1-1.2x under the card.

## 1. What it is worth

Seconds saved at 8k if one class falls from ~256 to 100 cycles a read:

| Reads | 128 rows | 256 | 512 | 2,048 |
|---|--:|--:|--:|--:|
| Row selects (`SELECT_ROWS`) | 4.1 | 3.5 | 3.1 | 2.9 |
| Row gathers (single `READ`s) | 2.3 | 2.1 | 1.9 | 1.8 |
| **Selects and gathers** | **6.5** | **5.5** | **5.0** | **4.7** |
| Grouped products, before / after R1 (#113) | 0.6 / 2.7 | 2.8 / 1.7 | 0.3 / 0.7 | 0 / 0.4 |
| Grouped products, after R1 and with reads and compute overlapped (R1b) | 1.1 | 0.8 | 0 | 0 |
| The whole prefill today, same model | 44.8 | 35.9 | 28.0 | 23.5 |

The grouped rows are counted by whole pages, from `step382`'s page times; the others are a line through two plans.

- **Order: selects, then gathers, then grouped products.** R0 already removed part of the row gathers, so that row is too high until R0's
  own plan is priced.
- **Grouped products should not be a reason to build this.** Their pages cannot be split, so some units get one more
  than others; that, not the read's cost, is most of their wait, and R1b attacks it with no firmware. With every unit reading 1,152-byte tiles the
  card's bandwidth binds at ~383 cycles a read, so a cheaper read gains nothing.
- **Qwen4:** 451 -> 392 ms a 128-row chunk (-13%) if every read fell to 100 cycles, from an older plan at a 4,096 cache. That model is
  ~1.6x under the card for Qwen4.
- **Decode** is not priced here. It shares the code, so it is a regression check (section 5).

**All of it assumes the card's GDDR can serve 120 units at that rate, which is not known.** 100 cycles a face row on 120 units is ~104 GB/s of
64-byte reads. The most measured is 46 (`SELECT_ROWS`, `1797726158`).

**Measured since, and lower:** a model's selects cost ~210 cycles a read, not 256, so a fall to 100 saves at most ~70% of the table: ~3.3-4.6 s
of selects and gathers, not 4.7-6.5 ([why](#phase-0-so-far)). That is an upper bound: it needs the card's GDDR to serve ~100 cycles on every
unit, and a layer pipeline, R5 and row layout would each remove some of the same reads.

## 2. Where the cycles go

| Path | Cycles a read | Known parts |
|---|--:|---|
| Bare loop over host-checked requests, one unit (`1791859752`) | **101** at 64 B, 106 at 4 KiB | loads the request from L1, issues it |
| The same, address stepped in registers | 90 / 95 | the issue alone |
| The same, only changed registers written (X6) | 69 / 89 | |
| `GATHER`, and `GATHER_INDEXED` once its index is read: a gathered tile | 215 (`1795725757`, 2,112 B, one unit); ~253 in a grouped product (`step382`) | before the one-loop change: issue ~95, checks ~4-20, expansion ~149 |
| `SELECT_ROWS`: a face row | 217 on one unit, 224 on 120 (`1797726158`); 209-213 in Inkling's large selects | never taken apart |
| Row gather: one `READ` entry a face row | 359 on one unit; 401-413 on 120; 760 at 524k face rows | `exec` ~312, of it decode and checks ~95; list loop ~59 |

What the code says about the two unsplit paths (read, not timed):
- **`SELECT_ROWS`** builds an eight-word entry for each face row and calls `PlannedReads::entry`, out of line. That decodes it again
  (`ReadPlan::request`) and looks the channel and endpoint up each time. The endpoint table the gathers use (`dm::ReadTable`) is never reached.
- **A row gather** is a list entry: fetched, decoded, dispatched and checked one by one. Past ~512k entries its own list competes with
  the reads for GDDR.

So the checks themselves are a small part. The cost is rebuilding, for each read, what the record already fixed.

## 3. Design

### 3.1 Check the record, then only add and issue

A run of reads in a record is described by few numbers: the tensor's channels and bases, a first slot, a stride, a length, an L1 start and
step. Before the first read of a run, the card proves for **all** of them:

| Every read must | Proved once by |
|---|---|
| use a channel this chip has, on an endpoint B's NoC owns | each of the tensor's (at most 8) channels has non-zero words in `ReadTable` for all three ports |
| stay inside its channel | the highest slot the run reaches, plus length, for the highest base |
| land inside L1 | the L1 start plus the whole run's span |
| be aligned (GDDR and L1 agree mod 64) | each base against the L1 start, and both strides multiples of 64 |
| fit one request | the length, which the run shares |

Then the loop steps channel, slot, port and L1 address in registers and issues. A run that fails the proof takes today's checked path, which refuses
the bad read by name. Nothing is skipped and the host is not trusted.

**One trap.** `SELECT_ROWS` checks every index, then reads each again from L1 where it uses it. Today the per-read checks catch a word
that changed in between. Without them the loop must use the value that was checked: the (at most 32) indices are copied to local memory as
they are checked.

### 3.2 The three paths

1. **`SELECT_ROWS`.** A `Sink::face_rows` beside `Sink::row`: one call an index, two reads a tile column, endpoints from `ReadTable`. First with
   today's checks, then with 3.1.
2. **Row gathers.** Host-known rows sent as a record. `SELECT_ROWS` with an uploaded index already does this for a tensor's rows (`step357`'s own
   advice above 512k). A repeated or strided row needs a small record of its own: a source row, a stride, a count. Decide after R0's plan.
3. **`GATHER_INDEXED` and `GATHER`.** 3.1 in `planned_row`. Last, and only if section 1's grouped rows still show a gain.

The issue itself can drop ~20 cycles more at 64 B by writing only changed registers (X6, gated by `step118`). That path exists and is off.

### 3.3 Limits

- **B's image.** 6,804 bytes free, but only **140 in the `profile` build** ([replay-start.md](replay-start.md)). **This is phase 1's first gate** (section 5): the
  `SELECT_ROWS` path must shrink as much as it adds, or the profile image needs room first. Earlier additions to B's hot code also slowed every product by 2-3%, through the
  instruction cache, so the new loop stays out of line.
- **In-flight cap.** 8 reads a unit. At 100 cycles a read that is an 800-cycle round trip; a longer one under load binds before the software
  does. Phase 0 runs caps 8 and 32.
- **NoC.** Reads stay on NoC 0 and on B's endpoints, as the table holds them.

## 4. Against what was tried, and against row layout

| Earlier attempt ([failed-approaches.md](../learnings/failed-approaches.md)) | Its retry condition | Here |
|---|---|---|
| A gather's reads as one tight loop | landed later, 266 -> 215 | the same idea for `SELECT_ROWS`, which never got it |
| `fast-reads` (the host encodes, the card trusts) | gather records bound at 3% of a prefill | not revived: the card proves, the host is not trusted |
| Sealed gather records (checks ~7% of a read) | the expansion made cheap first | same order: cheap loop first, then the proof |

**Row layout** ([row-layout.md](row-layout.md)) stores rows as rows, so a selected row is one large read instead of 144 small ones (2,304 wide, F32).

| | This spec | Row layout |
|---|---|---|
| Selects and gathers, most it can save at 8k (128 / 2,048 rows) | 6.5 / 4.7 s, at 100 cycles | 9.2 / 6.5 s, at the card's bandwidth |
| Its own prediction | none before Phase 0 | 5.8 s, and 3.0 s more from producers |
| Touches | two record paths in B | a tensor layout, views, records, the unpacker |
| Unproven hardware | whether GDDR serves 120 units of small reads | unpacking rows as tiles, its Phase 0 |
| If the other lands first | loses most of its value | still has 2-3 s |

- **Row layout removes more; this is simpler.** They attack the same time, so their savings do not add.
- **Recommendation:** run Phase 0. If the memory can serve it, build step 1 for `SELECT_ROWS` alone (small, every model, no new layout), then re-price
  row layout against what is left. If it cannot, drop this and put the effort into row layout, whose large reads avoid the limit.

## 5. Phases

**Phase 0: measure** (`silicon_probe_read_cost`, `step357_face_row_issue::face_row_cost`; card 0 with both cards locked, no model). Cycles a read for the
three paths on one unit and on all, and the bound: a bare loop at ~100 cycles on 1, 8, 32 and all units, over a select's own list of reads and over
scattered ones. The card does not check the bare loop's requests, so the host makes each with `DramMove::new`, and `step386` runs the image on ttsim
first. Every landed byte is compared, and a changed index or request must be caught.

| On all units, a select's own 64 B reads | Decision |
|---|---|
| Bare loop at 150 cycles or less | build phase 1 |
| Between 150 and 80% of `SELECT_ROWS`' figure | re-price section 1 at the measured rate; build only if it still saves 1 s at 2,048 rows |
| Above 80% of it | **killed for face rows:** the card's GDDR binds, not B |

#### Phase 0 so far

Card 0, release, 2026-12-20, cycles a 64-byte read a unit:

| Units | `SELECT_ROWS`, cap 8 | Cap 32 | Bare loop, a select's reads, cap 8 | Cap 32 |
|--:|--:|--:|--:|--:|
| 1 | 217 | 209 | 99.6 | 88.8 |
| 8 | 217 | 209 | 99.6 | 88.8 |
| 32 | 218 | 210 | 99.6 | 88.9 |
| 120 | 224 | 375 | **void** | **void** |

- **`SELECT_ROWS` (`1797726158`)** is timed by the host over units that start at one barrier. At cap 8 all units cost 3% more than one: the mover's
  software binds. At cap 32 all units are 67% slower than at cap 8.
- **The bare loop on 120 units (`1797726411`) is void.** It printed 113 cycles, which would have meant "build". The same run put 1,152-byte reads at
  1,283 and 2,048 GB/s, over the card's 512, so the units did not all read at once. Each was timed by its own clock. It is now timed
  by the host from the first start to the last end, a rate above the card's peak fails the run, and the 1,152-byte reads must reach 400 GB/s.
- **`GATHER_INDEXED` did not run:** the host refused its list, which named a BFP8 slot in the tensor reference (only the gather's flags can).
  `step386` now runs both lists on ttsim and checks every unit's.
- **`step357`'s 325-422 on 120 units is its own work's shape.** It divides by the average unit; on the busiest unit the figures are 297-338. With one
  record a unit it is 239. The rest appears when a unit has two or more records, so reads overlap writes; that this is
  the cause is not shown. Inkling's 107 MB selects take 209-213 cycles a read in the data phase on 120 units (profile `1797668322`, 128-row
  chunks), ~240 with the wait for the slowest unit.

**Phase 1: `SELECT_ROWS`** with the endpoint table and its own loop, checks kept. **Size first:** `cargo xtask fw-size` with the `profile` feature, on the
tree with every other pending change to B merged, before anything else is built or measured. If it does not fit, stop and make room. Kill if a face row is not at least 20% cheaper on all units.

**Phase 2: the proof of 3.1** for `SELECT_ROWS`. Target 100 cycles a read on one unit. Kill if it gains under 10% on phase 1.

**Phase 3: row gathers as records,** after R0's plan is priced.

Each phase needs:
- `step172` and `step173`, and the record's refusals on ttsim before silicon: a channel the chip lacks, one past the end of a channel and of L1, a
  misaligned base, an index at its bound, and an index changed after it was checked;
- mutation tests of the proof: each line of 3.1's table removed must fail a test;
- the same reads in the same order as the host's expansion, compared entry by entry;
- `cargo xtask fw-size` for both images, and no decode step or product more than 0.5% slower.
