//! Step 386: `read_loop_b`'s table loop, on one unit with a small table, before it runs on a card's
//! every unit (`silicon_probe_read_cost`;
//! `docs/learnings/performance-log.md`, "What one read costs the mover").
//!
//! The image issues requests it does not check, so the host makes each one
//! (`tt_tests::read_loop::request`). Here: every repetition of several passes lands the table's bytes
//! and nothing else, in a second run of the same load too; a table with one request aimed elsewhere
//! does not; and the image refuses a run of no passes.
//!
//! And the lists of records the card's run times (`tt_tests::read_cost`), whole, on one unit: every
//! unit's list passes the host's check (on 2026-12-20 the card's run ended at one that did not), and
//! what they leave in L1 is the bytes they name; a changed index leaves others. And the banded reads
//! the card's run times (`read_cost::band`, an elementwise operand `k` tiles a read): every unit's list
//! passes the check, units 0 and 119 land their bands' bytes, and a read sent to another channel does not.

use tt_device::tlb::WindowKind;
use tt_isa::dm::op;
use tt_kernels::dm::DataMover;
use tt_tests::backend::GATE_TILE;
use tt_tests::bench::pattern;
use tt_tests::harness::{in_device, tile};
use tt_tests::read_cost::{band, holds, indexed, select, Placed, Work, BANDS};
use tt_tests::read_loop::{go, hold, load, poisoned, repetitions, request, sum, wait, Run};

const L1: u32 = 0x2_0000;
const BASE: u64 = 64 << 20;
const SPAN: u32 = 64 << 10;
/// Wider than the reads: what they leave alone must stay as it was.
const WINDOW: u32 = 8 << 10;

#[test]
fn a_table_issued_many_times_lands_its_bytes_and_no_others() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let data: Vec<(u8, Vec<u8>)> = dram
            .channels()
            .map(|ch| {
                let bytes = pattern(SPAN as usize, 7 + 2 * u32::from(ch.index()));
                d.dram_write(&w4, ch.range(BASE, u64::from(SPAN)).unwrap(), &bytes)
                    .unwrap();
                (ch.index(), bytes)
            })
            .collect();
        // Both sizes the card's run uses, over every channel and port, with gaps between them in L1.
        for (len, count) in [(64u32, 24u32), (1152, 6)] {
            let step = len + 64;
            assert!(count * step <= WINDOW);
            // Read `i`, from `at(i)` of its channel.
            let at = |i: u32| (i * 37 % (SPAN / len)) * len;
            let channel = |i: u32| &data[i as usize % data.len()];
            let table = |wrong: bool| -> Vec<_> {
                (0..count)
                    .map(|i| {
                        let from = match wrong && i + 1 == count {
                            true => at(i + 1),
                            false => at(i),
                        };
                        let (port, to) = ((i % 3) as u8, L1 + i * step);
                        request(
                            &dram,
                            t,
                            channel(i).0,
                            port,
                            BASE + u64::from(from),
                            to,
                            len,
                        )
                    })
                    .collect()
            };
            let mut want = poisoned(WINDOW as usize);
            for i in 0..count {
                let (from, to) = (at(i) as usize, (i * step) as usize);
                want[to..to + len as usize]
                    .copy_from_slice(&channel(i).1[from..from + len as usize]);
            }
            let mut run = |requests: &[_], passes: u32, cap: u32| {
                let reps = 2;
                let run = Run {
                    requests,
                    window: L1..L1 + WINDOW,
                    passes,
                    reps,
                    cap,
                };
                load(d, &w, t, &run);
                // Twice over one load, as the card's samples are.
                let mut got = Ok(());
                for seq in 1..=2 {
                    go(d, &w, t, seq);
                    got = got.and_then(|()| wait(d, &w, t, seq));
                }
                let got = got.map(|()| repetitions(d, &w, t, reps));
                hold(d, &w, t);
                let mut back = vec![0u8; WINDOW as usize];
                d.l1_read(&w, t, u64::from(L1), &mut back).unwrap();
                (got, back)
            };
            for cap in [8, 32] {
                let (got, back) = run(&table(false), 3, cap);
                let got = got.expect("the image refused a good run");
                assert_eq!(got.len(), 2);
                assert!(
                    got.iter().all(|(_, s)| *s == sum(&want)),
                    "{len} B, cap {cap}: a repetition landed other bytes"
                );
                assert!(
                    back == want,
                    "{len} B, cap {cap}: other bytes in the window"
                );
            }
            // The control: one request aimed elsewhere is seen, by the image's sums and here.
            let (got, back) = run(&table(true), 3, 8);
            assert!(got.unwrap().iter().all(|(_, s)| *s != sum(&want)));
            assert!(back != want);
            let (got, _) = run(&table(false), 0, 8);
            assert_eq!(got, Err(0xBAD), "a run of no passes");
        }
    });
}

#[test]
fn the_shipped_records_lists_pass_the_check_and_land_their_bytes() {
    in_device(|d| {
        let data = Placed::write(d);
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut m =
            DataMover::start(d, &data.w, t, &data.dram, tt_firmware_images::DM_B.1).unwrap();
        type Make = fn(&Placed, usize) -> Work;
        for (name, make) in [
            ("SELECT_ROWS", select as Make),
            ("GATHER_INDEXED", indexed as Make),
        ] {
            // Every unit of the largest grid, and as the card sends it: behind a barrier.
            let barrier = [
                op::BARRIER,
                1,
                u32::from(t.x()),
                u32::from(t.y()),
                0,
                0,
                0,
                0,
            ];
            for unit in 0..120 {
                let list = [vec![barrier], make(&data, unit).list].concat();
                m.check_list(&list)
                    .unwrap_or_else(|e| panic!("{name}, unit {unit}: {e:?}"));
            }
            for unit in [0, 119] {
                let work = make(&data, unit);
                for &(at, v) in &work.index {
                    d.write32(&data.w, t, u64::from(at), v).unwrap();
                }
                m.submit_list(d, &data.w, &work.list).unwrap();
                m.wait(d, &data.w).unwrap();
                assert!(
                    holds(d, &data, t, &work),
                    "{name}, unit {unit}: other bytes"
                );
                // The control: one index changed.
                let (at, v) = *work.index.last().unwrap();
                d.write32(&data.w, t, u64::from(at), v ^ 1).unwrap();
                m.submit_list(d, &data.w, &work.list).unwrap();
                m.wait(d, &data.w).unwrap();
                assert!(
                    !holds(d, &data, t, &work),
                    "{name}, unit {unit}: a changed index was not caught"
                );
            }
        }
        m.stop(d, &data.w).unwrap();
    });
}

#[test]
fn the_banded_reads_lists_pass_the_check_and_land_their_bytes() {
    in_device(|d| {
        let data = Placed::write(d);
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut m =
            DataMover::start(d, &data.w, t, &data.dram, tt_firmware_images::DM_B.1).unwrap();
        let barrier = [
            op::BARRIER,
            1,
            u32::from(t.x()),
            u32::from(t.y()),
            0,
            0,
            0,
            0,
        ];
        for (name, k, slot, tiles) in BANDS {
            for unit in 0..120 {
                let list = [vec![barrier], band(&data, unit, k, slot, tiles).list].concat();
                m.check_list(&list)
                    .unwrap_or_else(|e| panic!("{name}, unit {unit}: {e:?}"));
            }
            for unit in [0, 119] {
                let mut work = band(&data, unit, k, slot, tiles);
                d.l1_write(
                    &data.w,
                    t,
                    u64::from(L1),
                    &vec![0xA5; (tiles * slot) as usize],
                )
                .unwrap();
                m.submit_list(d, &data.w, &work.list).unwrap();
                m.wait(d, &data.w).unwrap();
                assert!(
                    holds(d, &data, t, &work),
                    "{name}, unit {unit}: other bytes"
                );
                // The control: every pass's first read from the next channel over.
                let bands = (tiles / k) as usize;
                for e in work.list.iter_mut().step_by(bands) {
                    let c = data
                        .dram
                        .channels()
                        .position(|ch| u32::from(ch.index()) == e[1])
                        .unwrap();
                    e[1] = u32::from(data.dram.channels().nth((c + 1) % 8).unwrap().index());
                }
                m.submit_list(d, &data.w, &work.list).unwrap();
                m.wait(d, &data.w).unwrap();
                assert!(
                    !holds(d, &data, t, &work),
                    "{name}, unit {unit}: a read from another channel was not caught"
                );
            }
        }
        m.stop(d, &data.w).unwrap();
    });
}
