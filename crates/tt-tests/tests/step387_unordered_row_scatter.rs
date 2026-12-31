//! A row scatter whose batches are dealt over the units (`Repeats::Unordered`,
//! `Session::scatter_rows_with`): how `Session::route_pages` puts a chunk's picks in their slots.
//!
//! `step189` gates the ordered form, which keeps more than 32 indices of one tile column on one
//! unit so that the last of a repeated index wins. A chunk's picks do not need that: every slot is
//! one pick's but a spare one, the sentinel, which the caller writes afterwards.
//!
//! The claims, against a host that writes rows of a `Vec` (raw words: bit for bit):
//! - rows named once land exactly, **neighbouring rows from different units** among them: a tile's
//!   data starts 16 bytes into a 64-byte GDDR word, so two such rows share a word;
//! - picks in their slots with every other one on the spare row, then the spare row restored, are
//!   the host's and the ordered form's, for 1 to 4,096 picks, fresh and replayed over other picks;
//! - **the restore waits for every unit**: a trace keeps the barrier between the two. The ordered
//!   form, one unit's work throughout, has it pruned, so the claim can fail.
//!
//! Negative control: two units writing one real slot leave another pick's slot unwritten, which
//! the comparison reports.
//!
//! `what_the_scatter_costs` times both forms on every unit of a card, at a 128- and a 512-token
//! chunk's picks.

use tt_kernels::index::Repeats;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{BlockOperand, DramTensor, Elem};
use tt_ttsim::fork_scope;

const UNITS: usize = 16;

#[cfg(not(feature = "silicon"))]
fn with_units(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    with_tiles(TileChoice::Count(UNITS), f);
}

#[cfg(not(feature = "silicon"))]
fn with_tiles(tiles: TileChoice, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_units(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    with_tiles(TileChoice::Count(UNITS), f);
}

#[cfg(feature = "silicon")]
fn with_tiles(tiles: TileChoice, f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            tiles,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn words(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        })
        .collect()
}

/// The host's scatter, in index order.
fn scattered(table: &[u32], cols: usize, index: &[u32], values: &[u32]) -> Vec<u32> {
    let mut out = table.to_vec();
    for (i, &r) in index.iter().enumerate() {
        out[r as usize * cols..][..cols].copy_from_slice(&values[i * cols..][..cols]);
    }
    out
}

/// The first row where `got` is not `want`.
fn differs(got: &[u32], want: &[u32], cols: usize) -> Option<usize> {
    assert_eq!(got.len(), want.len());
    (0..got.len() / cols).find(|r| got[r * cols..][..cols] != want[r * cols..][..cols])
}

fn scatter<T: tt_device::Transport>(
    s: &mut Session<T>,
    [dst, index, values]: [&DramTensor; 3],
    repeats: Repeats,
) {
    s.scatter_rows_with(dst, index, BlockOperand::whole(values), false, repeats)
        .unwrap();
}

/// `0..32 b` in an order that puts rows `r` and `r + 1` in different batches.
fn neighbours_apart(b: usize) -> Vec<u32> {
    (0..32 * b).map(|i| (i % 32 * b + i / 32) as u32).collect()
}

#[test]
fn neighbouring_rows_from_different_units_all_land() {
    with_units(|s| {
        // Two columns are the route table's; 70 are three tile columns.
        for (b, cols) in [(4usize, 2usize), (32, 2), (32, 70)] {
            let n = 32 * b;
            let index = neighbours_apart(b);
            for round in 0..4 {
                let bits = words(round, n * cols);
                let values = words(100 + round, n * cols);
                let t = s.upload_bits(&bits, n, cols, Elem::I32).unwrap();
                let di = s.upload_bits(&index, 1, n, Elem::I32).unwrap();
                let dv = s.upload_bits(&values, n, cols, Elem::I32).unwrap();
                scatter(s, [&t, &di, &dv], Repeats::Unordered);
                let want = scattered(&bits, cols, &index, &values);
                let got = s.download_bits(&t).unwrap();
                assert_eq!(differs(&got, &want, cols), None, "{n} rows of {cols}");
                for x in [t, di, dv] {
                    s.free(x).unwrap();
                }
            }
        }
    });
}

/// `n` picks' slots among `rows`: distinct ones, every `off`-th pick on the last row, the spare.
fn slots(seed: u64, n: usize, rows: usize, off: usize) -> Vec<u32> {
    let spare = rows as u32 - 1;
    let mut free: Vec<u32> = (0..spare).collect();
    words(seed, n)
        .into_iter()
        .enumerate()
        .map(|(i, w)| match i % off == off - 1 {
            true => spare,
            false => free.swap_remove(w as usize % free.len()),
        })
        .collect()
}

#[test]
fn picks_land_in_their_slots_and_the_spare_row_is_restored() {
    with_units(|s| {
        // 4,096 picks are a 512-token chunk's, eight a token; `rows` as its pages would be.
        for (n, rows) in [
            (1usize, 64usize),
            (32, 96),
            (33, 96),
            (1024, 3072),
            (4096, 6144),
        ] {
            let spare = rows - 1;
            let bits = words(3, rows * 2);
            let values = words(5, n * 2);
            let dv = s.upload_bits(&values, n, 2, Elem::I32).unwrap();
            let empty = s.upload_bits(&bits[spare * 2..], 1, 2, Elem::I32).unwrap();
            let di = s.upload_bits(&vec![0; n], 1, n, Elem::I32).unwrap();
            let want = |index: &[u32]| {
                let mut want = scattered(&bits, 2, index, &values);
                want[spare * 2..].copy_from_slice(&bits[spare * 2..]);
                want
            };
            let mut kept = Vec::new();
            for repeats in [Repeats::Unordered, Repeats::LastWins] {
                let t = s.upload_bits(&bits, rows, 2, Elem::I32).unwrap();
                let first = slots(7, n, rows, 2);
                s.write_bits(&di, &first).unwrap();
                s.begin_trace().unwrap();
                scatter(s, [&t, &di, &dv], repeats);
                s.write_rows(&t, &empty, &[(spare, 0)]).unwrap();
                let id = s.end_trace().unwrap();
                let pruned = s.last_barrier_prune().transpose().unwrap();
                kept.push(pruned.is_none());
                let got = s.download_bits(&t).unwrap();
                let what = format!("{n} picks, {repeats:?}");
                assert_eq!(differs(&got, &want(&first), 2), None, "{what}: the capture");
                for (seed, off) in [(8, 2), (9, 3), (10, 8)] {
                    let next = slots(seed, n, rows, off);
                    s.write_bits(&di, &next).unwrap();
                    s.write_bits(&t, &bits).unwrap();
                    s.replay(id).unwrap();
                    let got = s.download_bits(&t).unwrap();
                    assert_eq!(
                        differs(&got, &want(&next), 2),
                        None,
                        "{what}: replay {seed}"
                    );
                }
                s.release_trace(id).unwrap();
                s.free(t).unwrap();
            }
            // Past one batch the split form needs the barrier; the ordered one never shares a row.
            if n > 32 {
                assert_eq!(
                    kept,
                    [true, false],
                    "{n} picks: the restore's barrier is kept"
                );
            }
            for x in [dv, empty, di] {
                s.free(x).unwrap();
            }
        }
    });
}

/// The comparison sees two units writing one real slot: the pick that should have had its own
/// slot leaves it as the table was.
#[test]
fn two_units_writing_one_real_slot_is_reported() {
    with_units(|s| {
        let (n, rows) = (1024, 3072);
        let good = slots(11, n, rows, 2);
        let mut bad = good.clone();
        // Picks 0 and 1,022 are in the first and the last batch, neither on the spare row.
        bad[1022] = bad[0];
        let (bits, values) = (words(3, rows * 2), words(5, n * 2));
        let t = s.upload_bits(&bits, rows, 2, Elem::I32).unwrap();
        let di = s.upload_bits(&bad, 1, n, Elem::I32).unwrap();
        let dv = s.upload_bits(&values, n, 2, Elem::I32).unwrap();
        scatter(s, [&t, &di, &dv], Repeats::Unordered);
        let got = s.download_bits(&t).unwrap();
        let want = scattered(&bits, 2, &good, &values);
        let lost = good[1022] as usize * 2;
        assert_eq!(
            got[lost..][..2],
            bits[lost..][..2],
            "its slot was not written"
        );
        let last = (rows - 1) * 2;
        assert!(differs(&got[..last], &want[..last], 2).is_some());
    });
}

/// The scatter and the spare row's restore, as `Session::route_pages` runs them, on every unit: the
/// ordered form (A) and the dealt one (B), each twice (A B B A), by the slope of a trace of five.
/// Every run's table is checked.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "benchmark"]
fn what_the_scatter_costs() {
    with_tiles(TileChoice::All, |s| {
        // Eight picks a token, and a card's pages at 64 experts.
        for tokens in [128usize, 512] {
            let n = 8 * tokens;
            let rows = 32 * (n / 32 + 64);
            let spare = rows - 1;
            let (bits, values) = (words(3, rows * 2), words(5, n * 2));
            let index = slots(7, n, rows, 2);
            let t = s.upload_bits(&bits, rows, 2, Elem::I32).unwrap();
            let dv = s.upload_bits(&values, n, 2, Elem::I32).unwrap();
            let di = s.upload_bits(&index, 1, n, Elem::I32).unwrap();
            let empty = s.upload_bits(&bits[spare * 2..], 1, 2, Elem::I32).unwrap();
            let mut want = scattered(&bits, 2, &index, &values);
            want[spare * 2..].copy_from_slice(&bits[spare * 2..]);
            let (a, b) = (Repeats::LastWins, Repeats::Unordered);
            for repeats in [a, b, b, a] {
                s.write_bits(&t, &bits).unwrap();
                let us = tt_tests::bench::trace_slope_us(s, 5, 3, 15, |s| {
                    scatter(s, [&t, &di, &dv], repeats);
                    s.write_rows(&t, &empty, &[(spare, 0)]).unwrap();
                });
                let got = s.download_bits(&t).unwrap();
                assert_eq!(
                    differs(&got, &want, 2),
                    None,
                    "{tokens} tokens, {repeats:?}"
                );
                println!(
                    "MEASURE step387 {tokens} tokens, {n} picks, {repeats:?}: {us:.1} us a scatter and restore"
                );
            }
            for x in [t, dv, di, empty] {
                s.free(x).unwrap();
            }
        }
    });
}
