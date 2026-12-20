//! What one read costs RISCV B, on one unit and on every unit at once, and what it could cost
//! (`docs/plans/mover-read-cost.md`, phase 0).
//!
//! `cargo xtask bench --release --device 0 --filter silicon_probe_read_cost`
//!
//! - **shipped**: `SELECT_ROWS` (64-byte face rows) and `GATHER_INDEXED` (1,152-byte BFP8 tiles)
//!   through the shipped mover, as lists of records.
//! - **bound**: the same sizes from `read_loop_b`, which replays a table of requests the host made
//!   and checked with `DramMove::new` (`tt_tests::read_loop`, gated on ttsim by `step386`): scattered
//!   addresses, and a selection's own list of neighbouring tiles. No record, no check on the card: about 100 cycles a read on
//!   one unit (perf-log, 2026-10-13). On every unit it says whether the card's GDDR can serve
//!   reads that fast. If it cannot, a cheaper loop in the mover is worth only what this shows.
//!
//! Single face-row `READ` entries, the row-gather path, are `step357_face_row_issue`'s (one unit and
//! all). Every run's landed bytes are compared, and each half has a control that must not match.

#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::record::{self, TensorRef};
use tt_isa::dm::{self, op};
use tt_isa::dram::Dram;
use tt_isa::noc::niu::DramRequest;
use tt_isa::noc::read_loop as rl;
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tile::L1Format;
use tt_kernels::dm::DataMover;
use tt_tests::backend::{device_index, tensix_grid};
use tt_tests::bench::{on_card, pattern, report, Conditions, Stats};
use tt_tests::harness::{tensix_tile, tile, Dev};
use tt_tests::read_loop::{collect, go, load, poisoned, request, sum, Run};

type Entry = [u32; 8];

/// Where reads land: 256 KiB clear of the mover's regions, as `silicon_bench_memory`'s.
const L1: u32 = 0x2_0000;
/// The index words, past the widest strip below.
const IDX: u32 = L1 + 0x3_D000;
/// Each channel's data: its own pattern, so a read from the wrong channel is caught.
const BASE: u64 = 64 << 20;
const SPAN: usize = 16 << 20;
const CAPS: [u32; 2] = [8, 32];
const SAMPLES: usize = 5;
const FACE_ROW: u32 = 64;
const BFP8: u32 = 1152;
const DATA: u32 = tt_isa::dm::TILE_DATA as u32;
const SLOT: u32 = tt_isa::dm::TILE_SLOT as u32;

struct Card {
    w: Window,
    dram: Dram,
    tiles: Vec<NocCoord<Noc0>>,
    /// By channel, in the grid's order.
    data: Vec<Vec<u8>>,
    channels: Vec<u8>,
    c: Conditions,
}

impl Card {
    fn open(d: &mut Dev<'_>) -> Card {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let c = Conditions::measure(d, device_index(), tensix_tile());
        c.print();
        let coords: Vec<NocCoord<Noc0>> = tensix_grid(d).tiles::<Noc0>().collect();
        let tiles = coords.iter().map(|t| tile(d, t.x(), t.y())).collect();
        let mut data = Vec::new();
        let mut channels = Vec::new();
        for ch in dram.channels() {
            let bytes = pattern(SPAN, 7 + 2 * ch.index() as u32);
            d.dram_write(&w4, ch.range(BASE, SPAN as u64).unwrap(), &bytes)
                .unwrap();
            data.push(bytes);
            channels.push(ch.index());
        }
        assert_eq!(data.len(), 8, "the placements assume all eight channels");
        Card {
            w,
            dram,
            tiles,
            data,
            channels,
            c,
        }
    }

    /// `len` bytes at `offset` past [`BASE`] of the `c`th channel.
    fn bytes(&self, c: usize, offset: usize, len: u32) -> &[u8] {
        &self.data[c][offset..offset + len as usize]
    }

    /// Units counts to run: one, a channel's worth, a quarter of the card, all of it.
    fn units(&self) -> [usize; 4] {
        [1, 8, 32, self.tiles.len()]
    }

    /// Every channel, `ct` tiles of `slot` bytes wide (0 for FP32's), from tile `first`.
    fn tensor(&self, slot: u32, ct: u32, first: u32) -> TensorRef {
        let mut t = TensorRef {
            n: 8,
            base: [BASE as u32; 8],
            ct,
            first,
            slot,
            ..TensorRef::default()
        };
        t.channels.copy_from_slice(&self.channels);
        t
    }

    fn say(&self, what: &str, units: usize, len: u32, cap: u32, cycles: &[f64]) {
        let s = Stats::of(cycles.iter().copied());
        let rate = units as f64 * len as f64 / s.median * self.c.counter_mhz / 1e3;
        println!(
            "MEASURE read cost: {what}, {units} units, cap {cap}: {rate:.1} GB/s over the card"
        );
        report(
            &format!("read cost: {what}, {len} B, {units} units, cap {cap}: cycles a read"),
            "cycles",
            "device",
            s,
        );
    }
}

/// A step of a fixed sequence (`tt_tests::bench::pattern`'s), for addresses.
fn next(s: &mut u32) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s
}

/// One unit's records, what they read, and the bytes the last one leaves in L1.
struct Work {
    list: Vec<Entry>,
    reads: u32,
    /// Index words to write first: address, value.
    index: Vec<(u32, u32)>,
    /// Address in L1, bytes.
    landed: Vec<(u32, Vec<u8>)>,
}

/// A selection's shape: rows a record, tile columns, records, the table's rows and tile columns.
const ROWS: u32 = 32;
const COLS: u32 = 24;
const RECORDS: u32 = 16;
const TABLE_ROWS: u32 = 4096;
const TABLE_CT: u32 = 96;
const _: () = assert!(TABLE_ROWS / 32 * TABLE_CT / 8 * SLOT <= SPAN as u32);
const _: () = assert!(L1 + COLS * SLOT <= IDX);

fn select(card: &Card, unit: usize) -> Work {
    let table = card.tensor(0, TABLE_CT, 0).encode();
    let j0 = unit as u32 % (TABLE_CT / COLS) * COLS;
    let mut seed = 0x5EED | (unit as u32) << 16;
    let mut out = Work {
        list: Vec::new(),
        reads: RECORDS * ROWS * COLS * 2,
        index: Vec::new(),
        landed: Vec::new(),
    };
    let face_row = |r: u32, h: u32| DATA + ((r / 16 * 2 + h) * 16 + r % 16) * FACE_ROW;
    for q in 0..RECORDS {
        // Row `q` of one index slot.
        let at = IDX + q * FACE_ROW;
        out.list
            .push([record::SELECT_ROWS, at, ROWS, TABLE_ROWS, j0, COLS, L1, 0]);
        out.list.extend(table);
        for r in 0..ROWS {
            let v = next(&mut seed) % TABLE_ROWS;
            out.index.push((at + DATA + (r / 16 * 256 + r % 16) * 4, v));
            if q + 1 < RECORDS {
                continue;
            }
            for j in 0..COLS {
                let t = v / 32 * TABLE_CT + j0 + j;
                for h in 0..2 {
                    let from = t / 8 * SLOT + face_row(v % 32, h);
                    let bytes = card.bytes(t as usize % 8, from as usize, FACE_ROW).to_vec();
                    out.landed.push((L1 + j * SLOT + face_row(r, h), bytes));
                }
            }
        }
    }
    out
}

/// An indexed gather's shape: a page's `K` by columns of one expert, records, distinct row blocks.
const KT: u32 = 36;
const FF: u32 = 6;
const PAGES: u32 = 80;
const BLOCKS: u32 = 4;
const EXPERTS: u32 = 128;
const _: () = assert!(BLOCKS * KT * EXPERTS * FF / 8 * BFP8 <= SPAN as u32);
const _: () = assert!(L1 + KT * FF * BFP8 <= IDX);

fn indexed(card: &Card, unit: usize) -> Work {
    let ct = EXPERTS * FF;
    let a = card.tensor(0, KT, 0).encode();
    let flags =
        KT << 8 | record::GATHER_A_RESIDENT | record::gather_b_format(L1Format::Bfp8).unwrap();
    let mut list = Vec::new();
    for p in 0..PAGES {
        let b = card.tensor(BFP8, ct, p % BLOCKS * KT * ct).encode();
        list.extend([
            [record::GATHER_INDEXED, flags, L1, L1, 0, 1, 0, FF],
            a[0],
            a[1],
            b[0],
            b[1],
            [IDX, 0, FF, EXPERTS, record::GATHER_INDEXED_COLUMNS, 0, 0, 0],
        ]);
    }
    let first = (PAGES - 1) % BLOCKS * KT * ct;
    let landed = (0..KT * FF)
        .map(|i| {
            let t = first + i / FF * ct + unit as u32 * FF + i % FF;
            let from = (t / 8 * BFP8) as usize;
            (
                L1 + i * BFP8,
                card.bytes(t as usize % 8, from, BFP8).to_vec(),
            )
        })
        .collect();
    Work {
        list,
        reads: PAGES * KT * FF,
        index: vec![(IDX + DATA, unit as u32)],
        landed,
    }
}

/// Whether `unit` holds what its last record read.
fn holds(d: &mut Dev<'_>, card: &Card, unit: usize, work: &Work) -> bool {
    let mut l1 = vec![0u8; (IDX - L1) as usize];
    d.l1_read(&card.w, card.tiles[unit], L1 as u64, &mut l1)
        .unwrap();
    work.landed.iter().all(|(at, bytes)| {
        let at = (at - L1) as usize;
        l1[at..at + bytes.len()] == bytes[..]
    })
}

#[test]
#[ignore = "benchmark"]
fn shipped_records() {
    on_card(|d| {
        let card = Card::open(d);
        let mut movers: Vec<DataMover<Noc0>> = card
            .tiles
            .iter()
            .map(|&t| {
                DataMover::start(d, &card.w, t, &card.dram, tt_firmware_images::DM_B.1).unwrap()
            })
            .collect();
        // Every unit's list behind one barrier, so they read together; the host's time from the last
        // list submitted to the last seen done.
        let together = |d: &mut Dev<'_>, m: &mut [DataMover<Noc0>], lists: &[Vec<Entry>]| {
            let at = card.tiles[0];
            d.write32(&card.w, at, dm::BARRIER_COUNTER, 0).unwrap();
            let barrier = [
                op::BARRIER,
                lists.len() as u32,
                at.x() as u32,
                at.y() as u32,
                0,
                0,
                0,
                0,
            ];
            let mut t0 = Instant::now();
            for (m, list) in m.iter_mut().zip(lists) {
                let list: Vec<Entry> = std::iter::once(barrier)
                    .chain(list.iter().copied())
                    .collect();
                t0 = Instant::now();
                m.submit_list(d, &card.w, &list).unwrap();
            }
            for m in &m[..lists.len()] {
                m.wait(d, &card.w).unwrap();
            }
            t0.elapsed().as_secs_f64() * 1e6
        };
        let index = |d: &mut Dev<'_>, unit: usize, work: &Work| {
            for &(at, v) in &work.index {
                d.write32(&card.w, card.tiles[unit], at as u64, v).unwrap();
            }
        };
        type Make = fn(&Card, usize) -> Work;
        let paths: [(&str, u32, Make); 2] = [
            ("SELECT_ROWS", FACE_ROW, select),
            ("GATHER_INDEXED", BFP8, indexed),
        ];
        for (name, len, make) in paths {
            let works: Vec<Work> = (0..card.tiles.len()).map(|u| make(&card, u)).collect();
            for (u, work) in works.iter().enumerate() {
                index(d, u, work);
            }
            for cap in CAPS {
                for units in card.units() {
                    let lists: Vec<Vec<Entry>> =
                        works[..units].iter().map(|w| w.list.clone()).collect();
                    let idle = vec![vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]]; units];
                    for m in &movers[..units] {
                        m.set_in_flight_cap(d, &card.w, cap).unwrap();
                    }
                    together(d, &mut movers, &lists);
                    let mut cycles = Vec::new();
                    for _ in 0..SAMPLES {
                        // The last record's bytes gone, so each run has to land its own.
                        for u in 0..units {
                            d.l1_write(
                                &card.w,
                                card.tiles[u],
                                L1 as u64,
                                &vec![0xA5u8; (IDX - L1) as usize],
                            )
                            .unwrap();
                        }
                        let empty = together(d, &mut movers, &idle);
                        let us = together(d, &mut movers, &lists) - empty;
                        cycles.push(us * card.c.counter_mhz / works[0].reads as f64);
                        for (u, work) in works[..units].iter().enumerate() {
                            assert!(
                                holds(d, &card, u, work),
                                "{name}: unit {u} read other bytes"
                            );
                        }
                    }
                    card.say(name, units, len, cap, &cycles);
                }
            }
            // The control: one index of unit 0 changed, and its bytes must not be the expected ones.
            let (at, v) = *works[0].index.last().unwrap();
            d.write32(&card.w, card.tiles[0], at as u64, v ^ 1).unwrap();
            together(d, &mut movers, &[works[0].list.clone()]);
            assert!(
                !holds(d, &card, 0, &works[0]),
                "{name}: a changed index was not caught"
            );
        }
        for m in movers {
            m.set_in_flight_cap(d, &card.w, dm::TILE_IN_FLIGHT_CAP)
                .unwrap();
            m.stop(d, &card.w).unwrap();
        }
    });
}

/// Passes over a table in one repetition: ~10 ms at 100 cycles a read of 512, far over what the host
/// takes to start every unit.
const PASSES: u32 = 256;
const BOUND_REPS: u32 = 3;

/// One unit's table for the bare loop, and the window of L1 it must leave.
type Table = (Vec<DramRequest>, Vec<u8>);

/// `count` reads of `len` bytes at scattered places, the channels in turn, packed in L1.
fn scattered(card: &Card, unit: usize, len: u32, count: u32) -> Table {
    let mut seed = 0xB0BA | (unit as u32 + 1) << 16;
    let mut window = Vec::new();
    let requests = (0..count)
        .map(|i| {
            let c = (i as usize + unit) % card.channels.len();
            let off = next(&mut seed) % (SPAN as u32 / len) * len;
            window.extend_from_slice(card.bytes(c, off as usize, len));
            request(
                &card.dram,
                card.tiles[unit],
                card.channels[c],
                (i % 3) as u8,
                BASE + off as u64,
                L1 + i * len,
                len,
            )
        })
        .collect();
    (requests, window)
}

/// A selection's own reads, in its own order: the first [`rl::TABLE_MAX`] of what `unit`'s
/// `SELECT_ROWS` records expand to (`record::expand_reads`), ten rows of neighbouring tiles.
fn as_a_select(card: &Card, unit: usize) -> Table {
    let work = select(card, unit);
    let mut reads = Vec::new();
    let index = |at: u32| work.index.iter().find(|w| w.0 == at).unwrap().1;
    record::expand_reads(&work.list[..3], index, |e| {
        reads.push(e);
        Ok(())
    })
    .unwrap();
    reads.truncate(rl::TABLE_MAX as usize);
    let mut window = poisoned((COLS * SLOT) as usize);
    let requests = reads
        .iter()
        .map(|&[kind, ch, port, off, to, len, _, _]| {
            assert_eq!((kind, len), (op::READ, FACE_ROW));
            let c = card.channels.iter().position(|&x| x as u32 == ch).unwrap();
            let from = (off as u64 - BASE) as usize;
            let at = (to - L1) as usize;
            window[at..at + len as usize].copy_from_slice(card.bytes(c, from, len));
            request(
                &card.dram,
                card.tiles[unit],
                ch as u8,
                port as u8,
                off as u64,
                to,
                len,
            )
        })
        .collect();
    (requests, window)
}

#[test]
#[ignore = "benchmark"]
fn bound_by_a_bare_loop() {
    on_card(|d| {
        let card = Card::open(d);
        // Every unit's repetitions in cycles a read, and whether each landed `tables`' windows.
        let run = |d: &mut Dev<'_>, tables: &[Table], requests0: &[DramRequest], cap: u32| {
            for (u, (requests, window)) in tables.iter().enumerate() {
                let run = Run {
                    requests: if u == 0 { requests0 } else { requests },
                    window: L1..L1 + window.len() as u32,
                    passes: PASSES,
                    reps: BOUND_REPS,
                    cap,
                };
                load(d, &card.w, card.tiles[u], &run);
            }
            for &t in &card.tiles[..tables.len()] {
                go(d, &card.w, t);
            }
            let (mut cycles, mut landed) = (Vec::new(), true);
            for (u, (requests, window)) in tables.iter().enumerate() {
                let t = card.tiles[u];
                let reps = collect(d, &card.w, t, BOUND_REPS)
                    .unwrap_or_else(|e| panic!("unit {u} refused its run: {e:#x}"));
                for (c, s) in reps {
                    cycles.push(c as f64 / (requests.len() as u32 * PASSES) as f64);
                    landed &= s == sum(window);
                }
                let mut back = vec![0u8; window.len()];
                d.l1_read(&card.w, t, L1 as u64, &mut back).unwrap();
                landed &= back == *window;
            }
            (cycles, landed)
        };
        let all = 0..card.tiles.len();
        let arms: [(&str, u32, Vec<Table>); 3] = [
            (
                "bare loop, a select's reads",
                FACE_ROW,
                all.clone().map(|u| as_a_select(&card, u)).collect(),
            ),
            (
                "bare loop, scattered",
                FACE_ROW,
                all.clone()
                    .map(|u| scattered(&card, u, FACE_ROW, rl::TABLE_MAX))
                    .collect(),
            ),
            (
                "bare loop, scattered",
                BFP8,
                all.map(|u| scattered(&card, u, BFP8, 216)).collect(),
            ),
        ];
        // The control first, on one unit: its last request swapped for another unit's is caught.
        for (name, len, tables) in &arms {
            let mut wrong = tables[0].0.clone();
            let last = wrong.last_mut().unwrap();
            let other = tables[1].0.last().unwrap();
            (last.targ, last.targ_hi) = (other.targ, other.targ_hi);
            let (_, landed) = run(d, &tables[..1], &wrong, 8);
            assert!(
                !landed,
                "{name}, {len} B: a read aimed elsewhere was not caught"
            );
        }
        // Units grow at the default cap before the cap does; the first failure ends the test.
        for cap in CAPS {
            for units in card.units() {
                for (name, len, tables) in &arms {
                    let (cycles, landed) = run(d, &tables[..units], &tables[0].0, cap);
                    assert!(
                        landed,
                        "{name}, {len} B, {units} units, cap {cap}: other bytes"
                    );
                    card.say(name, units, *len, cap, &cycles);
                }
            }
        }
    });
}
