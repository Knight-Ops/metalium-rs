//! Step 403: RISCV B's sums of what it did between its barriers (`tt_isa::dm::b_totals`), one row a
//! barrier in a table in L1, in a `profile` image.
//!
//! - **A copy's words and cycles are in the row of the barrier after it**, and in no other: rows
//!   beside it, of the same list, have none. Twice the words take about twice the cycles.
//! - **Fills are counted as loops**, not as copies, and **a credit as a credit**.
//! - **A record's tiles rearranged are counted once**: as rearranging, and not again in the record's
//!   own time. The same record reading its tiles as they lie has no rearranging.
//! - **The parts fit in the time**: no row's sums exceed the time between its two clocks.
//! - **Rows that do not fit are counted**, never written: a list of more barriers than the table has
//!   rows fills it, counts the others as lost, and leaves the words after the table alone.
//! - **The negative control**: the same list without the flag leaves the table empty.
//!
//! - **A wait for a result slot is in the sum of whom it waits for**, the compute cores or the core that
//!   writes back, and in no other.
//!
//! - **Rows without reads wait for none**: neither for room nor for the NoC's command register.
//! - **Each entry's own time is in the sum for what it is** (`bt::of_entry`), from reading it out of the
//!   list to its end, less the other sums inside it: a record's in its record sum, a credit's in the
//!   other entries', and a wait's in none. No other entry sum holds it. Without
//!   `TraceFlags::ENTRIES` (a plain profile's sums) only records are timed.
//! - **What an entry costs when nothing holds it up**: lists of one kind of entry on a unit alone, 100 and
//!   200 of them, so that the difference is the entries' own. It prints cycles an entry, its own sum
//!   and what is in none (B adding up the sums between entries); on a card these, times a trace's
//!   entries, are what its mover needs for single moves at least, and the time beyond them is
//!   waiting. The simulator only says that every entry is accepted and timed where it belongs.
//!
//! Waits for GDDR are zero here: the simulator's reads land at once (divergence row 72). They are a
//! card's to check, and so is a command register found busy: nothing here makes one busy for sure.
#![cfg(feature = "profile")]

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::b_totals::{self as bt, What};
use tt_isa::dm::trace_mode::{TraceFlags, TraceWord};
use tt_isa::dm::{self, op, record, Mover};
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, L1Writes};
use tt_kernels::profile_mode::waits::Row;
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev};

const SRC: u32 = tt_isa::l1::DATA.base as u32 + 0x1_0000;
const DST: u32 = SRC + (32 << 10);

fn start(d: &mut Dev<'_>, w: &Window) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let b = DataMover::start_on(d, w, t, &dram, Mover::B, tt_firmware_images::DM_B.1).unwrap();
    d.write32(w, t, dm::BARRIER_COUNTER, 0).unwrap();
    d.write(w, t, dm::BATCH_LOG, &[0; 8]).unwrap();
    b
}

/// The tile alone at its barrier number `n`, from 1.
fn barrier(n: u32) -> [u32; 8] {
    let (x, y) = GATE_TILE;
    [op::BARRIER, n, u32::from(x), u32::from(y), 0, 0, 0, 0]
}

/// An entry whose own time goes to entry sum `s` (`bt::of_entry`).
fn entry_op(s: usize) -> u32 {
    [
        record::GATHER,
        record::SELECT_ROWS,
        record::GATHER_INDEXED,
        record::READ_RUN,
        op::READ,
        op::READ_L1,
        op::COPY_WORDS,
        op::CREDIT,
    ][s - bt::ENTRIES]
}

fn copy(words: u32) -> [u32; 8] {
    [op::COPY_WORDS, SRC, DST, words, 4, 4, 0, 0]
}

/// The table's rows and how many were lost.
fn rows(d: &mut Dev<'_>, w: &Window) -> (Vec<Row>, u32) {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let used = d.read32(w, t, dm::BATCH_LOG).unwrap();
    let lost = d.read32(w, t, dm::BATCH_LOG + 4).unwrap();
    let words: Vec<u32> = (0..used * bt::ROW_WORDS)
        .map(|k| d.read32(w, t, bt::row(0) + 4 * u64::from(k)).unwrap())
        .collect();
    (Row::parse(&words), lost)
}

/// [`rows`], where a test's own `rows` hides it.
fn read_rows(d: &mut Dev<'_>, w: &Window) -> (Vec<Row>, u32) {
    rows(d, w)
}

/// Run `list` with the sums asked for, every entry timed, and nothing stamped: the simulator has
/// no timestamper.
fn run(d: &mut Dev<'_>, w: &Window, b: &mut DataMover<Noc0>, list: &[[u32; 8]], on: bool) {
    let word = if on {
        TraceWord::default().with(TraceFlags::TOTALS | TraceFlags::ENTRIES)
    } else {
        TraceWord::default()
    };
    run_with(d, w, b, list, word);
}

fn run_with(
    d: &mut Dev<'_>,
    w: &Window,
    b: &mut DataMover<Noc0>,
    list: &[[u32; 8]],
    word: TraceWord,
) {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    d.write32(w, t, Mover::B.at(dm::TRACE), word.bits())
        .unwrap();
    for part in list.chunks(dm::LIST_MAX as usize) {
        b.run_list(d, w, part).unwrap();
    }
}

#[test]
fn a_row_holds_what_the_mover_did_before_its_barrier() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut b = start(d, &w);
        d.l1_write(&w, t, u64::from(SRC), &[7; 8192]).unwrap();
        let list = |from: u32| {
            [
                barrier(from),
                copy(256),
                barrier(from + 1),
                copy(1024),
                copy(1024),
                barrier(from + 2),
                barrier(from + 3),
                [op::FILL, 0x3f80_0000, 0, DST, 0, 0, 0, 0],
                barrier(from + 4),
            ]
        };
        // The negative control first: without the flag B writes no row.
        run(d, &w, &mut b, &list(1), false);
        assert_eq!(rows(d, &w), (Vec::new(), 0));

        run(d, &w, &mut b, &list(6), true);
        let (rows, lost) = rows(d, &w);
        eprintln!("{rows:#?}");
        assert_eq!((rows.len(), lost), (5, 0));
        let of = |k: usize, what: What| rows[k].sums[what as usize];
        // The first row's time began in the list before.
        let words: Vec<u32> = (1..5).map(|k| of(k, What::Words)).collect();
        assert_eq!(words, [256, 2048, 0, 0]);
        let cycles = |k| of(k, What::Copy);
        assert!(cycles(1) > 0 && cycles(2) > 6 * cycles(1), "{rows:?}");
        assert_eq!((cycles(3), cycles(4)), (0, 0));
        assert!(of(4, What::Loops) > 0 && of(3, What::Loops) == 0);
        // No read was issued after the first barrier, so none waited for room or for the register.
        for k in 1..5 {
            assert_eq!(
                (of(k, What::Room), of(k, What::Register)),
                (0, 0),
                "row {k}"
            );
        }
        for (k, r) in rows.iter().enumerate().skip(1) {
            let parts: u32 = r.sums[..bt::CYCLES].iter().sum();
            let busy = r.arrived.wrapping_sub(r.released);
            assert!(parts <= busy, "row {k}: {parts} of {busy}");
            assert!(!r.sat_out);
        }
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn a_record_and_a_credit_are_each_in_their_own_sum() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let mut b = start(d, &w);
        // A credit may land only where the host allows it: the last words of this tile's own data.
        let end = tt_isa::l1::DATA.end;
        b.set_l1_writes(L1Writes {
            tiles: vec![GATE_TILE],
            window: end - 256..end,
            ..Default::default()
        })
        .unwrap();
        const TILES: u32 = 4;
        let x = record::TensorRef {
            n: 8,
            channels: std::array::from_fn(|c| c as u8),
            base: [(300 << 20) + 0x200_0000; 8],
            first: 0,
            ct: TILES,
            col_tiles: 0,
            slot: 0,
        }
        .encode();
        // Four tiles of a row: as they lie, and (flag bit 3) as a transpose's, down a column.
        let read = |flags: record::ReadRunFlags, ct: u32| {
            [
                [record::READ_RUN, 0, TILES, DST, flags.bits(), ct, 0, 0],
                x[0],
                x[1],
            ]
        };
        let (tx, ty) = GATE_TILE;
        let word = end as u32 - 64;
        let credit = [op::CREDIT, u32::from(tx), u32::from(ty), word, 1, 0, 0, 0];
        let mut list = vec![barrier(1)];
        list.extend(read(record::ReadRunFlags::empty(), TILES));
        list.push(barrier(2));
        list.extend(read(record::ReadRunFlags::TRANSPOSED, 1));
        list.push(barrier(3));
        list.push(credit);
        list.push(barrier(4));
        run(d, &w, &mut b, &list, true);
        let (rows, lost) = rows(d, &w);
        eprintln!("{rows:#?}");
        assert_eq!((rows.len(), lost), (4, 0));
        let of = |k: usize, what: What| rows[k].sums[what as usize];
        assert!(of(1, What::Records) > 0 && of(1, What::Rearrange) == 0);
        // Each tile rearranged is over a thousand words moved one by one; what is left to the record
        // is its expansion and its four reads, as in the row before.
        assert!(of(2, What::Rearrange) > TILES * 1024);
        assert!(of(2, What::Records) > 0 && of(2, What::Records) < 4 * of(1, What::Records));
        assert!(of(3, What::Credits) > 0 && of(3, What::Records) == 0);
        assert_eq!(of(1, What::Credits) + of(2, What::Credits), 0);
        // Each entry's own time is in its sum alone: a `READ_RUN` is an other record, a credit an
        // other entry of its own (its wait is the credits').
        let entries = |k: usize| -> Vec<What> {
            (bt::ENTRIES..bt::CYCLES)
                .filter(|&s| rows[k].sums[s] > 0)
                .map(|s| bt::of_entry(entry_op(s)).unwrap())
                .collect()
        };
        assert_eq!(entries(1), [What::Records]);
        assert_eq!(entries(2), [What::Records]);
        assert_eq!(entries(3), [What::Singles]);
        // Without `ENTRIES` (a plain profile's sums) only the records are timed: the credit's own
        // time is in no sum, its wait still in the credits'.
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        d.write(&w, t, dm::BATCH_LOG, &[0; 8]).unwrap();
        let again: Vec<[u32; 8]> = list
            .iter()
            .map(|e| match e[0] {
                op::BARRIER => barrier(e[1] + 4),
                _ => *e,
            })
            .collect();
        run_with(
            d,
            &w,
            &mut b,
            &again,
            TraceWord::default().with(TraceFlags::TOTALS),
        );
        let (records_only, lost) = read_rows(d, &w);
        assert_eq!((records_only.len(), lost), (4, 0));
        let entries = |k: usize| -> Vec<What> {
            (bt::ENTRIES..bt::CYCLES)
                .filter(|&s| records_only[k].sums[s] > 0)
                .map(|s| bt::of_entry(entry_op(s)).unwrap())
                .collect()
        };
        assert_eq!(entries(1), [What::Records]);
        assert_eq!(entries(2), [What::Records]);
        assert!(entries(3).is_empty() && records_only[3].sums[What::Credits as usize] > 0);
        for (k, r) in rows.iter().enumerate().skip(1) {
            let parts: u32 = r.sums[..bt::CYCLES].iter().sum();
            let busy = r.arrived.wrapping_sub(r.released);
            assert!(parts <= busy, "row {k}: {parts} of {busy}");
        }
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn rows_past_the_table_are_counted_and_not_written() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut b = start(d, &w);
        let end = bt::row(bt::ROWS);
        assert!(end <= dm::BATCH_LOG_END);
        let tail: Vec<u64> = (end..dm::BATCH_LOG_END).step_by(4).collect();
        for &at in &tail {
            d.write32(&w, t, at, 0xA5A5_A5A5).unwrap();
        }
        let list: Vec<_> = (1..=bt::ROWS + 9).map(barrier).collect();
        run(d, &w, &mut b, &list, true);
        let (rows, lost) = rows(d, &w);
        assert_eq!((rows.len() as u32, lost), (bt::ROWS, 9));
        for &at in &tail {
            assert_eq!(d.read32(&w, t, at).unwrap(), 0xA5A5_A5A5, "{at:#x}");
        }
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn a_wait_for_a_result_slot_names_whom_it_waits_for() {
    use tt_isa::dataflow::{Release, OUTPUT};
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut b = start(d, &w);
        // What is there already, so neither waits for long.
        let packed = d.read32(&w, t, OUTPUT).unwrap() & 0xffff;
        let written = d.read32(&w, t, OUTPUT + 4).unwrap() & 0xffff;
        let released = |target, which: Release| [op::RELEASED, target, which.word(), 0, 0, 0, 0, 0];
        let list = [
            barrier(1),
            released(packed, Release::Packed),
            barrier(2),
            released(written, Release::Written),
            barrier(3),
            barrier(4),
        ];
        run(d, &w, &mut b, &list, true);
        let (rows, lost) = rows(d, &w);
        eprintln!("{rows:#?}");
        assert_eq!((rows.len(), lost), (4, 0));
        let of = |k: usize, what: What| rows[k].sums[what as usize] > 0;
        let told = |k| (of(k, What::Packed), of(k, What::Written));
        assert_eq!(told(1), (true, false));
        assert_eq!(told(2), (false, true));
        assert_eq!(told(3), (false, false));
        b.stop(d, &w).unwrap();
    });
}

/// Cycles an entry of each kind that a trace runs outside records, on an idle card.
#[test]
fn what_an_entry_costs_alone() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut b = start(d, &w);
        // Alone: unsplit barriers. Split, a wait with nothing in flight runs under the barrier
        // before it, before its row's release clock (`dm::split_early`), and costs that row nothing.
        b.set_split_barriers(d, &w, false).unwrap();
        let end = tt_isa::l1::DATA.end;
        b.set_l1_writes(L1Writes {
            tiles: vec![GATE_TILE],
            window: end - 8192..end,
            ..Default::default()
        })
        .unwrap();
        let (x, y) = (u32::from(GATE_TILE.0), u32::from(GATE_TILE.1));
        let gddr = |i: u32| (300u32 << 20) + 0x200_0000 + i * 8192;
        let read = |i: u32, len: u32| [op::READ, i % 8, 0, gddr(i), DST + i % 8 * 8192, len, 0, 0];
        let near = |i: u32, len: u32| {
            [
                op::READ_L1,
                x,
                y,
                end as u32 - 8192,
                DST + i % 8 * 8192,
                len,
                0,
                0,
            ]
        };
        // Output batches already written out: nothing to wait for.
        let out = d.read32(&w, t, tt_isa::dataflow::OUTPUT + 4).unwrap() & 0xffff;
        // A record of four whole tiles from GDDR, as they lie (its reads planned) and transposed (each
        // through `exec`, then rearranged): a record's start and moves.
        let tensor = record::TensorRef {
            n: 8,
            channels: std::array::from_fn(|c| c as u8),
            base: [(300 << 20) + 0x200_0000; 8],
            first: 0,
            ct: 4,
            col_tiles: 0,
            slot: 0,
        }
        .encode();
        let read_run = |flags: record::ReadRunFlags, ct: u32| {
            vec![
                [record::READ_RUN, 0, 4, DST, flags.bits(), ct, 0, 0],
                tensor[0],
                tensor[1],
            ]
        };
        // Each kind with the sum its own time goes to (`bt::of_entry`): a wait's is in none.
        type Entry<'a> = (&'a str, Option<What>, &'a dyn Fn(u32) -> [u32; 8]);
        let records: [(&str, u32, Vec<[u32; 8]>); 2] = [
            (
                "record: 4 tiles read as they lie (a move)",
                4,
                read_run(record::ReadRunFlags::empty(), 4),
            ),
            (
                "record: 4 tiles read transposed (a move)",
                4,
                read_run(record::ReadRunFlags::TRANSPOSED, 1),
            ),
        ];
        let kinds: [Entry<'_>; 11] = [
            ("copy 2 words", Some(What::Copies), &|_| copy(2)),
            ("copy 16 words", Some(What::Copies), &|_| copy(16)),
            ("read 64 bytes", Some(What::Reads), &|i| read(i, 64)),
            ("read 1152 bytes", Some(What::Reads), &|i| read(i, 1152)),
            ("read 4160 bytes", Some(What::Reads), &|i| read(i, 4160)),
            ("read 64 bytes of L1", Some(What::L1), &|i| near(i, 64)),
            ("read 4096 bytes of L1", Some(What::L1), &|i| near(i, 4096)),
            ("credit", Some(What::Singles), &|_| {
                [op::CREDIT, x, y, end as u32 - 64, 1, 0, 0, 0]
            }),
            ("output released", Some(What::Singles), &|_| {
                [op::RELEASED, out, 0, 0, 0, 0, 0, 0]
            }),
            ("wait, nothing in flight", None, &|_| {
                [op::WAIT, 0, 0, 0, 0, 0, 0, 0]
            }),
            ("fill a whole tile's padding", Some(What::Copies), &|_| {
                [op::FILL, 0, 0, DST, 0, 0, 0, 0]
            }),
        ];
        let mut at = 1;
        eprintln!(
            "cycles an entry: its own | in no sum | register, room, land, copy, credits, loops, \
             written | all of it, meter off | the same traced (OPS, on a card)"
        );
        for (name, into, entry) in kinds {
            let mut told = Vec::new();
            for n in [100u32, 200] {
                d.write(&w, t, dm::BATCH_LOG, &[0; 8]).unwrap();
                let mut list = vec![barrier(at)];
                list.extend((0..n).map(entry));
                list.push(barrier(at + 1));
                at += 2;
                run(d, &w, &mut b, &list, true);
                let (rows, lost) = rows(d, &w);
                assert_eq!((rows.len(), lost), (2, 0), "{name}");
                let r = &rows[1];
                let parts: u32 = r.sums[..bt::CYCLES].iter().sum();
                let busy = r.arrived.wrapping_sub(r.released);
                assert!(parts <= busy, "{name}: {parts} of {busy}");
                told.push((busy - parts, r.sums));
            }
            let each = |a: u32, b: u32| (f64::from(b) - f64::from(a)) / 100.0;
            // And without the per-entry meter (the sums alone, as a plain profile keeps them): the
            // entry's whole cost, from one barrier's release to the next one's arrival.
            let mut busy = Vec::new();
            for n in [100u32, 200] {
                d.write(&w, t, dm::BATCH_LOG, &[0; 8]).unwrap();
                let mut list = vec![barrier(at)];
                list.extend((0..n).map(entry));
                list.push(barrier(at + 1));
                at += 2;
                run_with(
                    d,
                    &w,
                    &mut b,
                    &list,
                    TraceWord::default().with(TraceFlags::TOTALS),
                );
                let (rows, lost) = read_rows(d, &w);
                assert_eq!((rows.len(), lost), (2, 0), "{name}");
                busy.push(rows[1].arrived.wrapping_sub(rows[1].released));
            }
            let whole = each(busy[0], busy[1]);
            // On a card, the same in a traced list (`trace_mode::OPS`, the profile mode's default
            // detail, no window): what deciding whether to stamp each entry costs a profiled run,
            // beyond its stamps (an entry of these kinds has none in `OPS`; the barriers do).
            #[cfg(feature = "silicon")]
            let traced = {
                use tt_isa::mailbox::{TRACE_BUFFER, TRACE_BUFFER_BYTES};
                let mut busy = Vec::new();
                for n in [100u32, 200] {
                    d.write(&w, t, dm::BATCH_LOG, &[0; 8]).unwrap();
                    d.configure_trace(&w, t, TRACE_BUFFER, TRACE_BUFFER_BYTES)
                        .unwrap();
                    d.write32(&w, t, Mover::B.at(dm::TRACE_WINDOW), 0).unwrap();
                    let mut list = vec![barrier(at)];
                    list.extend((0..n).map(entry));
                    list.push(barrier(at + 1));
                    at += 2;
                    run_with(
                        d,
                        &w,
                        &mut b,
                        &list,
                        TraceWord::new(dm::trace_mode::OPS).with(TraceFlags::TOTALS),
                    );
                    let (rows, lost) = read_rows(d, &w);
                    assert_eq!((rows.len(), lost), (2, 0), "{name}, traced");
                    busy.push(rows[1].arrived.wrapping_sub(rows[1].released));
                }
                format!(" | {:.1} traced", each(busy[0], busy[1]))
            };
            #[cfg(not(feature = "silicon"))]
            let traced = "";
            let rest = each(told[0].0, told[1].0);
            let sum = |k: What| each(told[0].1[k as usize], told[1].1[k as usize]);
            // Its own time is in its sum and in no other entry sum.
            let entries = |s: &[u32; bt::COUNT]| -> u32 { s[bt::ENTRIES..bt::CYCLES].iter().sum() };
            let own = each(entries(&told[0].1), entries(&told[1].1));
            match into {
                Some(k) => assert!(sum(k) > 0.0 && sum(k) == own, "{name}: {told:?}"),
                None => assert_eq!((entries(&told[0].1), entries(&told[1].1)), (0, 0), "{name}"),
            }
            eprintln!(
                "{name}: {own:.1} | {rest:.1} | {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} | {whole:.1}{traced}",
                sum(What::Register),
                sum(What::Room),
                sum(What::Land),
                sum(What::Copy),
                sum(What::Credits),
                sum(What::Loops),
                sum(What::Written),
            );
            // What B does between entries to add up their time.
            assert!(rest > 0.0, "{name}: {told:?}");
        }
        // The records, a move: their own time (meter on) and their whole cost (meter off).
        for (name, moves, rec) in &records {
            let mut cost = |flags: TraceFlags, at: &mut u32| -> f64 {
                let mut got = Vec::new();
                for n in [25u32, 50] {
                    d.write(&w, t, dm::BATCH_LOG, &[0; 8]).unwrap();
                    let mut list = vec![barrier(*at)];
                    for _ in 0..n {
                        list.extend(rec.iter().copied());
                    }
                    list.push(barrier(*at + 1));
                    *at += 2;
                    run_with(d, &w, &mut b, &list, TraceWord::default().with(flags));
                    let (rows, lost) = read_rows(d, &w);
                    assert_eq!((rows.len(), lost), (2, 0), "{name}");
                    let r = &rows[1];
                    got.push(match flags.contains(TraceFlags::ENTRIES) {
                        false => r.arrived.wrapping_sub(r.released),
                        true => r.sums[What::Records as usize],
                    });
                }
                (f64::from(got[1]) - f64::from(got[0])) / f64::from(25 * moves)
            };
            let own = cost(TraceFlags::TOTALS | TraceFlags::ENTRIES, &mut at);
            let whole = cost(TraceFlags::TOTALS, &mut at);
            assert!(own > 0.0 && whole > 0.0, "{name}");
            eprintln!("{name}: {own:.1} | | | {whole:.1}");
        }
        b.stop(d, &w).unwrap();
    });
}
