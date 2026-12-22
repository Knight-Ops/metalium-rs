//! `SKIP_IF` (`tt_isa::dm::op::SKIP_IF`), B's half, on ttsim: a list's data entries after it are
//! stepped over when the word it reads is at least its bound (`tt_isa::dataflow::dead`), a record
//! whole and undecoded, until the next `CB` or the list's end; anything else under the skip is
//! refused; the next list starts live. The roles' half (a streamed batch's kernel skipping its
//! body, its credits kept) is gated with its first user, the online attention (step366).
//!
//! Cases: a dead gate leaves its reads out and a live one runs them; the word read by the entry
//! just before the gate (Inkling's dropped-row pages: a page's id, then its row reads), which B
//! lands first; one gate a read and one over several; records skipped whole, undecoded (garbage
//! records the tile would refuse if it decoded them: the live run is that negative control); a
//! list after a dead one runs live; refusals on one unit (a non-data entry under the skip, a
//! record cut by the list's end, a misaligned word, `SKIP_IF` on NC), by the host and, its check
//! bypassed, by the tile.
//!
//! Deferred (2026-12-22): refusals on one of several units, until a refusal there reports the
//! refusing unit (perf/rows-drop-x-select's `drain_watching`): on this base it surfaces as
//! another unit's barrier time-out.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::{self, op, record, Mover};
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev};

/// The destination window, from the data arena's base, and the gate's word past it.
const L1_AT: u32 = tt_isa::l1::DATA.base as u32;
const WINDOW: usize = 64 << 10;
const WORD_AT: u32 = L1_AT + WINDOW as u32;
const POISON: u8 = 0xA5;
/// The source: channel 0, a pattern; the page id at `PID_AT` (a 64-byte read's first word).
const DRAM_AT: u64 = (300 << 20) + 0x100_0000;
const REGION: usize = 256 << 10;
const PID_AT: u64 = DRAM_AT + REGION as u64;
const PID: u32 = 7;

fn start(d: &mut Dev<'_>, w: &Window, mover: Mover) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let image = match mover.core {
        tt_isa::tensix::Core::NC => tt_firmware_images::DM_NC.1,
        _ => tt_firmware_images::DM_B.1,
    };
    DataMover::start_on(d, w, t, &dram, mover, image).unwrap()
}

/// Channel 0's source bytes (a pattern, then the page id), written to the card; the pattern kept.
fn fill(d: &mut Dev<'_>, w: &Window) -> Vec<u8> {
    let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
    let dram = d.dram_grid(w).unwrap();
    let ch = dram.channels().next().unwrap();
    let pattern: Vec<u8> = (0..REGION).map(|i| (i * 37 + i / 251) as u8).collect();
    d.dram_write(&w4, ch.range(DRAM_AT, REGION as u64).unwrap(), &pattern)
        .unwrap();
    let mut pid = vec![0u8; 64];
    pid[..4].copy_from_slice(&PID.to_le_bytes());
    d.dram_write(&w4, ch.range(PID_AT, 64).unwrap(), &pid)
        .unwrap();
    pattern
}

/// A read of `len` bytes from offset `off` of the source into the window at `at`.
fn read(off: usize, at: usize, len: usize) -> [u32; 8] {
    [
        op::READ,
        0,
        0,
        (DRAM_AT + off as u64) as u32,
        L1_AT + at as u32,
        len as u32,
        0,
        0,
    ]
}

fn gate(bound: u32) -> [u32; 8] {
    [op::SKIP_IF, WORD_AT, bound, 0, 0, 0, 0, 0]
}

/// Poison the window, set the word, run `list` (checked by the host unless `raw`), and return the
/// window and the run's result.
fn run(
    d: &mut Dev<'_>,
    w: &Window,
    m: &mut DataMover<Noc0>,
    word: u32,
    list: &[[u32; 8]],
    raw: bool,
) -> (Vec<u8>, Result<(), DmError>) {
    let t = m.tile();
    d.l1_write(w, t, L1_AT as u64, &vec![POISON; WINDOW])
        .unwrap();
    d.l1_write(w, t, WORD_AT as u64, &word.to_le_bytes())
        .unwrap();
    let ran = if raw {
        m.enqueue_raw(d, w, list)
    } else {
        m.enqueue(d, w, list)
    }
    .and_then(|n| m.wait_for(d, w, n));
    let mut back = vec![0u8; WINDOW];
    d.l1_read(w, t, L1_AT as u64, &mut back).unwrap();
    (back, ran)
}

/// The window a list of `reads` leaves when they run.
fn landed(pattern: &[u8], reads: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut want = vec![POISON; WINDOW];
    for &(off, at, len) in reads {
        want[at..at + len].copy_from_slice(&pattern[off..off + len]);
    }
    want
}

#[test]
fn a_dead_gate_leaves_its_reads_out_and_a_live_one_runs_them() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let pattern = fill(d, &w);
        let mut m = start(d, &w, Mover::B);
        let reads = [(0, 0, 4096), (0x1000, 0x2000, 2048), (0x3000, 0x4000, 64)];
        let list: Vec<[u32; 8]> = reads.iter().map(|&(o, a, l)| read(o, a, l)).collect();
        let none = vec![POISON; WINDOW];
        let all = landed(&pattern, &reads);
        // One gate over several reads: dead at the bound and past it (unsigned), live below.
        for (word, bound, want) in [
            (5, 3, &none),
            (3, 3, &none),
            (u32::MAX, 3, &none),
            (2, 3, &all),
            (5, u32::MAX, &all),
        ] {
            let gated: Vec<[u32; 8]> = std::iter::once(gate(bound))
                .chain(list.iter().copied())
                .collect();
            let (got, ran) = run(d, &w, &mut m, word, &gated, false);
            ran.unwrap_or_else(|e| panic!("word {word}, bound {bound}: {e}"));
            assert!(got == *want, "word {word}, bound {bound}: the window");
        }
        // The next list starts live: the skip ends with its list.
        let (got, ran) = run(d, &w, &mut m, 5, &list, false);
        ran.unwrap();
        assert!(got == all, "a list after a dead one");
        // One gate a read: the reads before a gate run, those after a dead one do not.
        let per = [
            read(0, 0, 4096),
            gate(3),
            read(0x1000, 0x2000, 2048),
            gate(3),
            read(0x3000, 0x4000, 64),
        ];
        let (got, ran) = run(d, &w, &mut m, 5, &per, false);
        ran.unwrap();
        assert!(got == landed(&pattern, &reads[..1]), "a gate a read, dead");
        let (got, ran) = run(d, &w, &mut m, 1, &per, false);
        ran.unwrap();
        assert!(got == all, "a gate a read, live");
        m.stop(d, &w).unwrap();
    });
}

/// Inkling's dropped-row pages: the page's id read just before the gate, which B lands before it
/// reads the word. The word starts at 0 (live at the bound), so a gate that read it early would run
/// the dead page's reads.
#[test]
fn the_word_read_just_before_the_gate_lands_first() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let pattern = fill(d, &w);
        let mut m = start(d, &w, Mover::B);
        let rows = [(0x800, 0x8000, 4096), (0x2800, 0x9000, 4096)];
        for (bound, dead) in [(PID, true), (PID - 1, true), (PID + 1, false)] {
            let mut list = vec![
                [op::READ, 0, 0, PID_AT as u32, WORD_AT, 64, 0, 0],
                read(0, 0, 4096),
                gate(bound),
            ];
            list.extend(rows.iter().map(|&(o, a, l)| read(o, a, l)));
            let (got, ran) = run(d, &w, &mut m, 0, &list, false);
            ran.unwrap();
            let mut want = landed(&pattern, &[(0, 0, 4096)]);
            if !dead {
                want = landed(&pattern, &[(0, 0, 4096), rows[0], rows[1]]);
            }
            assert!(got == want, "page id {PID}, bound {bound}: dead {dead}");
        }
        m.stop(d, &w).unwrap();
    });
}

/// Records under a dead gate are stepped over whole, by their length, undecoded: garbage records
/// pass dead (the window untouched, the list done) and are refused live (the negative control:
/// the tile would decode them), each record kind on its own mover run.
#[test]
fn records_under_a_dead_gate_are_skipped_whole_undecoded() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        fill(d, &w);
        let garbage = |op: u32| {
            let mut r = vec![[u32::MAX; 8]; record::len(op)];
            r[0][0] = op;
            r
        };
        for op in [
            record::GATHER_INDEXED,
            record::SELECT_ROWS,
            record::GATHER,
            record::READ_RUN,
        ] {
            let mut list = vec![gate(3)];
            list.extend(garbage(op));
            list.push(read(0, 0, 64));
            let mut m = start(d, &w, Mover::B);
            let (got, ran) = run(d, &w, &mut m, 5, &list, true);
            ran.unwrap_or_else(|e| panic!("{op:#x} dead: {e}"));
            assert!(got == vec![POISON; WINDOW], "{op:#x} dead: the window");
            let (_, ran) = run(d, &w, &mut m, 1, &list, true);
            assert!(
                matches!(ran, Err(DmError::Queued { .. })),
                "{op:#x} live: the garbage record was taken: {ran:?}"
            );
            m.stop(d, &w).unwrap();
        }
    });
}

/// What a dead gate may not step over, refused by the tile (the host's check passes a list whose
/// entries are each valid); a record cut by the list's end; a misaligned word and a gate on NC,
/// refused by the host and, its check bypassed, by the tile. One unit each (refusals on several
/// units are deferred: see the module docs).
#[test]
fn what_a_skip_cannot_step_over_is_refused() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        fill(d, &w);
        let queued = |ran: Result<(), DmError>, code: u32, what: &str| {
            assert!(
                matches!(ran, Err(DmError::Queued { code: c, .. }) if c == code),
                "{what}: {ran:?}"
            );
        };
        // A `WAIT` (no data move) under a dead skip; live, the same list runs.
        let list = [
            gate(3),
            read(0, 0, 64),
            [op::WAIT, 0, 0, 0, 0, 0, 0, 0],
            read(64, 64, 64),
        ];
        let mut m = start(d, &w, Mover::B);
        let (_, ran) = run(d, &w, &mut m, 1, &list, false);
        ran.unwrap();
        let (_, ran) = run(d, &w, &mut m, 5, &list, false);
        queued(ran, dm::error::OP, "a WAIT under a dead skip");
        m.stop(d, &w).unwrap();
        // A record cut short by the list's end, under a dead skip.
        let mut m = start(d, &w, Mover::B);
        let mut cut = vec![gate(3)];
        cut.push([record::GATHER, 0, 0, 0, 0, 0, 0, 0]);
        let (_, ran) = run(d, &w, &mut m, 5, &cut, true);
        queued(
            ran,
            dm::error::LENGTH,
            "a record past the list under a dead skip",
        );
        m.stop(d, &w).unwrap();
        // A misaligned word: the host refuses it, and the tile does too.
        let mut m = start(d, &w, Mover::B);
        let mut odd = gate(3);
        odd[1] += 2;
        let e = m.enqueue(d, &w, &[odd]).unwrap_err();
        assert!(matches!(e, DmError::Invalid(dm::error::ALIGNMENT)), "{e}");
        let (_, ran) = run(d, &w, &mut m, 5, &[odd], true);
        queued(ran, dm::error::ALIGNMENT, "a misaligned word");
        m.stop(d, &w).unwrap();
        // NC runs no gate (phase 1): the host refuses its direction, the tile the op.
        let mut m = start(d, &w, Mover::NC);
        let e = m.enqueue(d, &w, &[gate(3)]).unwrap_err();
        assert!(matches!(e, DmError::Invalid(dm::error::DIRECTION)), "{e}");
        let (_, ran) = run(d, &w, &mut m, 5, &[gate(3)], true);
        queued(ran, dm::error::OP, "a gate on NC");
        m.stop(d, &w).unwrap();
    });
}

#[cfg(not(feature = "silicon"))]
fn with_tiles(
    count: usize,
    test: impl FnOnce(&mut tt_kernels::session::Session<tt_ttsim::LibTtsim<'_>>),
) {
    use tt_kernels::session::{Session, TileChoice};
    tt_ttsim::fork_scope(|| {
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        let mut session = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
            |_, _| Ok(None),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn with_tiles(count: usize, test: impl FnOnce(&mut tt_kernels::session::Session<tt_kmd::Kmd>)) {
    use tt_kernels::session::{Session, TileChoice};
    tt_ttsim::fork_scope(|| {
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

/// The roles' half, through a streamed op (`Session::probe_gated_sum`): each of 10 units sums a
/// tile row of 5 tiles through an SFPU kernel a tile, batches 1-3 gated on the row's first datum.
/// Rows 3 and 7 are dead (their datum past the bound): their sums are tiles 0 and 4 alone, every
/// other row's all five, bit for bit. A dead job's credits, pops, retires and generations are a live
/// one's, so the ops after it run: the same op ungated, all dead, and ungated again, with the math
/// role's fused code on and off. No peer waits on a dead job (one job a unit, no pair or
/// multicast between units here).
#[test]
fn dead_jobs_on_some_units_keep_their_counts_and_their_peers_run() {
    const UNITS: usize = 10;
    const TILES: usize = 5;
    let dead_rows = [3usize, 7];
    let bound = 2.0f32.to_bits();
    // Tile `(j, t)` holds `t + 1` everywhere but its first datum in tile 0: 4.0 (dead) or 1.0.
    let x: Vec<f32> = (0..32 * UNITS)
        .flat_map(|r| {
            (0..32 * TILES).map(move |c| {
                let (j, t) = (r / 32, c / 32);
                if t == 0 && r % 32 == 0 && c % 32 == 0 {
                    if dead_rows.contains(&j) {
                        4.0
                    } else {
                        1.0
                    }
                } else {
                    (t + 1) as f32
                }
            })
        })
        .collect();
    let sum = |row: usize, col: usize, tiles: &[usize]| -> f32 {
        tiles
            .iter()
            .map(|&t| x[row * 32 * TILES + 32 * t + col])
            .sum()
    };
    let want = |gated: bool, all_dead: bool| -> Vec<u32> {
        (0..32 * UNITS)
            .flat_map(|r| {
                let dead = gated && (all_dead || dead_rows.contains(&(r / 32)));
                (0..32).map(move |c| {
                    let tiles: &[usize] = if dead { &[0, 4] } else { &[0, 1, 2, 3, 4] };
                    sum(r, c, tiles).to_bits()
                })
            })
            .collect()
    };
    for fused in [true, false] {
        with_tiles(UNITS, |s| {
            s.set_ttinsn(fused);
            let t = s.upload(&x, 32 * UNITS, 32 * TILES).unwrap();
            let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for (bound, all_dead, what) in [
                (None, false, "ungated"),
                (Some(bound), false, "rows 3 and 7 dead"),
                (Some(0), true, "every row dead (bound 0)"),
                (None, false, "ungated after"),
            ] {
                let out = s
                    .probe_gated_sum(&t, bound)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let got = bits(s.download(&out).unwrap());
                assert!(
                    got == want(bound.is_some(), all_dead),
                    "{what}, fused {fused}"
                );
                s.free(out).unwrap();
            }
            s.free(t).unwrap();
        });
    }
}
