//! A row select through a dense copy of its table: `Session::select_rows_dense`.
//!
//! A mixture of experts' dispatch picks each of a chunk's few rows many times over, and by face
//! rows each pick costs two 64-byte reads a tile column. Here the table is first copied with its
//! rows laid dense (1,024 datums a slot), and B reads a pick's datums in pieces of up to 2 KB
//! (`SelectRowsWord::dense`) into a row-major block that it lays out as tiles (`TILIZE`).
//!
//! Card 0 (2026-12-22): the isolated probe of the copy kernel and every arm passed (runs `1797947860`-`1797947938`).
//!
//! The claims, each against the host indexing a `Vec` (a raw copy: bit for bit):
//! - every datum comes through unchanged (signed zero, subnormals, NaN payloads, infinities),
//!   with rows and columns ragged against the tile, a table wider than one dense slot (32 tile
//!   columns), repeated, first and last rows, on one unit and on 16;
//! - the output's padding is zero, as `Session::select_face_rows`' is;
//! - `Session::select_rows` takes this path where `index::dense_pays`, with the same bits;
//! - a trace replays it with the indices and the table it finds;
//! - an index at the row count, or negative, stops the mover with `DOMAIN`;
//! - Inkling's dispatch at its own shapes (a 128-row chunk of `[128, 2304]`, 8 picks a token,
//!   and the pick weights' `[1025, 1]` table by the route table's 5,120 slots) is the host's.
//!
//! **The copy** (`Session::dense_rows`, `index::dense_rows_jobs`) reads each source tile once and
//! writes each row's piece of a slot (up to 2 KB) in one write; the tiles are laid out as rows on
//! the unit (`index::DenseBuild`): on ttsim by B's `UNTILIZE` (`Mover`: ttsim refuses the packer
//! untilize, divergence rows 111 and 112), on the card by a copy kernel, T0 unpacking each tile
//! into `Dst` and T2 packing it untilized (`Packer`). Its table is today's layout datum for datum
//! (the host's: slot `(r, s)` holds row `r`'s datums `1024 s..` of its whole tile columns), on
//! each build; the negative control: a block's tiles shifted a column (`probe_dense_rows`) do not
//! match.
//!
//! **Silicon** (card 0): first contact alone, nothing checked
//! (`silicon_probe_dense_rows_packer_isolated`); then `the_dense_table_is_today_s_layout`,
//! `silicon_both_builds_are_today_s_table`, `a_shifted_column_mismatches` and every arm above.
//!
//! `cargo test --release -p tt-tests --test step368_dense_select`

use tt_device::Transport;
use tt_kernels::index::{probe_dense_rows, DenseBuild, DenseRowsProbe};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{Elem, Pad};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Link<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Link<'a> = tt_kmd::Kmd;

fn with_units(units: usize, f: impl FnOnce(&mut Session<Link<'_>>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            tt_device::Device::open(sim.transport()).unwrap(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

/// `n` datums of raw bits, every fifth one of a pattern a copy must not touch.
fn raw_bits(seed: u64, n: usize) -> Vec<u32> {
    const SPECIAL: [u32; 8] = [
        0x8000_0000, // -0.0
        0x0000_0001, // the least subnormal
        0x7fc1_2345, // a quiet NaN with a payload
        0xff81_0000, // a negative signalling NaN
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7f7f_ffff, // f32::MAX
        0x007f_ffff, // the greatest subnormal
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 5 {
                0 => SPECIAL[(i / 5) % SPECIAL.len()],
                _ => (s >> 32) as u32,
            }
        })
        .collect()
}

/// `n` indices into `rows` rows: the first, the last, then a scramble with repeats.
fn indices(rows: usize, n: usize, seed: usize) -> Vec<u32> {
    (0..n)
        .map(|i| match i {
            0 => 0,
            1 => rows as u32 - 1,
            _ => ((i * 37 + 11 * seed + i / 5) % rows) as u32,
        })
        .collect()
}

/// The select's whole tiles as the host makes them: each index's row, zero past `cols` and `n`.
fn expected(table: &[u32], cols: usize, idx: &[u32]) -> Vec<u32> {
    let pc = cols.next_multiple_of(32);
    let mut out = vec![0; idx.len().next_multiple_of(32) * pc];
    for (row, &r) in out.chunks_mut(pc).zip(idx) {
        row[..cols].copy_from_slice(&table[r as usize * cols..][..cols]);
    }
    out
}

fn padded<T: Transport>(s: &mut Session<T>, t: &tt_kernels::tensor::DramTensor) -> Vec<u32> {
    let v = s.download_padded(t).unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

fn same(got: &[u32], want: &[u32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!("{what}: datum {i}: {:#010x} vs {:#010x}", got[i], want[i]);
    }
}

fn picks_are_the_host_s<T: Transport>(s: &mut Session<T>, units: usize) {
    for (rows, cols, n) in [
        (4usize, 70usize, 33usize), // ragged both ways, two output tile rows
        (33, 64, 5),                // a second tile row of the table, one ragged output tile row
        (3, 1100, 64),              // 35 tile columns: two dense slots a row, the last ragged
        (2, 2048, 40),              // two whole dense slots a row
        (1, 5, 1),
    ] {
        let what = format!("{n} of the rows of [{rows}, {cols}] on {units} units");
        let bits = raw_bits((rows * 1000 + cols) as u64, rows * cols);
        let table = s.upload_bits(&bits, rows, cols, Elem::F32).unwrap();
        let idx = indices(rows, n, 1);
        let want = expected(&bits, cols, &idx);
        let di = s.upload_bits(&idx, 1, n, Elem::I32).unwrap();
        let dense = s.select_rows_dense(&table, &di).unwrap();
        let faces = s.select_face_rows(&table, &di).unwrap();
        let chosen = s.select_rows(&table, &di).unwrap();
        for (out, how) in [(dense, "dense"), (faces, "face rows"), (chosen, "chosen")] {
            assert_eq!([out.rows, out.cols], [n, cols], "{what}");
            assert_eq!(out.pad(), Pad::Zero, "{what}");
            same(&padded(s, &out), &want, &format!("{what}, {how}"));
            s.free(out).unwrap();
        }
        // The table is unchanged.
        same(&s.download_bits(&table).unwrap(), &bits, &what);
        s.free(di).unwrap();
        s.free(table).unwrap();
    }
}

#[test]
fn dense_picks_are_the_host_s_indexing_bit_for_bit() {
    with_units(1, |s| picks_are_the_host_s(s, 1));
}

#[test]
fn dense_picks_over_many_units_are_the_host_s_indexing() {
    with_units(16, |s| picks_are_the_host_s(s, 16));
}

/// The capture runs the copy and the gather; each replay finds another table and other indices.
#[test]
fn a_trace_replays_dense_picks_with_what_it_finds() {
    with_units(4, |s| {
        let (rows, cols, n) = (5, 200, 64);
        let first = raw_bits(1, rows * cols);
        let table = s.upload_bits(&first, rows, cols, Elem::F32).unwrap();
        let idx = indices(rows, n, 1);
        let di = s.upload_bits(&idx, 1, n, Elem::I32).unwrap();
        s.begin_trace().unwrap();
        let out = s.select_rows(&table, &di).unwrap();
        let t = s.end_trace().unwrap();
        same(&padded(s, &out), &expected(&first, cols, &idx), "captured");
        for seed in 2..5 {
            let bits = raw_bits(seed as u64 * 99, rows * cols);
            let idx = indices(rows, n, seed);
            s.write_bits(&table, &bits).unwrap();
            s.write_bits(&di, &idx).unwrap();
            s.replay(t).unwrap();
            let what = format!("replay {seed}");
            same(&padded(s, &out), &expected(&bits, cols, &idx), &what);
        }
        s.release_trace(t).unwrap();
    });
}

/// Negative controls: an index at the row count, or negative, is `DOMAIN` from the mover (code
/// 11), though row 5 of a 5-row table is a place in its last tile.
#[test]
fn an_index_outside_the_table_is_domain() {
    for invalid in [5u32, u32::MAX] {
        with_units(1, |s| {
            let table = s
                .upload_bits(&raw_bits(5, 5 * 40), 5, 40, Elem::F32)
                .unwrap();
            let bad = s.upload_bits(&[0, invalid, 4], 1, 3, Elem::I32).unwrap();
            let _pending = s.select_rows_dense(&table, &bad).unwrap();
            let err = s.sync().unwrap_err().to_string();
            assert!(err.contains("code 11"), "index {invalid:#x}: {err}");
        });
    }
}

/// [`an_index_outside_the_table_is_domain`] over eight units: the unit whose picks hold the bad
/// index refuses, every other unit finishes or waits at the op's barrier for it, and the sync
/// reports `DOMAIN` (code 11), where it reported the first waiting unit's time-out, after ttsim's
/// whole budget (`DataMover::drain_watching`). The session goes on.
#[test]
fn an_index_outside_the_table_over_units_is_domain() {
    with_units(8, |s| {
        let (rows, cols, n) = (40, 2048, 256);
        let bits = raw_bits(5, rows * cols);
        let table = s.upload_bits(&bits, rows, cols, Elem::F32).unwrap();
        let mut idx: Vec<u32> = (0..n as u32).map(|i| i % rows as u32).collect();
        idx[200] = rows as u32;
        let bad = s.upload_bits(&idx, 1, n, Elem::I32).unwrap();
        let _pending = s.select_rows_dense(&table, &bad).unwrap();
        let err = s.sync().unwrap_err().to_string();
        assert!(err.contains("code 11"), "{err}");
        idx[200] = 0;
        s.write_bits(&bad, &idx).unwrap();
        let out = s.select_rows_dense(&table, &bad).unwrap();
        same(
            &padded(s, &out),
            &expected(&bits, cols, &idx),
            "after the refusal",
        );
    });
}

/// One chunk's dispatch, us, on 120 units: `t` rows of 2,048 columns picked into the pages a route
/// table makes (8 picks a token, 256 experts, `ceil(8 t / 32) + 256` pages of 32 slots, the used
/// slots first), by face rows and through the dense copy, with an unused slot naming token 0 and
/// naming the tokens in turn. Each a trace of one select, the median of nine synced replays.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_dispatch_takes() {
    with_units(120, |s| {
        for t in [256usize, 512, 1024] {
            let cols = 2048;
            let bits = raw_bits(t as u64, t * cols);
            let table = s.upload_bits(&bits, t, cols, Elem::F32).unwrap();
            let n = 32 * ((8 * t).div_ceil(32) + 256);
            for in_turn in [false, true] {
                let idx: Vec<u32> = (0..n)
                    .map(|i| match i < 8 * t {
                        true => (i * 37 % t) as u32,
                        false if in_turn => (i % t) as u32,
                        false => 0,
                    })
                    .collect();
                let di = s.upload_bits(&idx, 1, n, Elem::I32).unwrap();
                for dense in [false, true] {
                    s.begin_trace().unwrap();
                    let out = match dense {
                        true => s.select_rows_dense(&table, &di),
                        false => s.select_face_rows(&table, &di),
                    }
                    .unwrap();
                    let id = s.end_trace().unwrap();
                    let mut us: Vec<f64> = (0..12)
                        .map(|_| {
                            let start = std::time::Instant::now();
                            s.replay(id).unwrap();
                            s.sync().unwrap();
                            start.elapsed().as_secs_f64() * 1e6
                        })
                        .skip(3)
                        .collect();
                    us.sort_by(f64::total_cmp);
                    println!(
                        "MEASURE [host] dispatch, {t} rows, {}, unused slots name {}: {:.1} us ({:.1} to {:.1})",
                        if dense { "dense copy and gather" } else { "face rows" },
                        if in_turn { "the tokens in turn" } else { "token 0" },
                        us[4], us[0], us[8]
                    );
                    same(&padded(s, &out), &expected(&bits, cols, &idx), "timed");
                    s.release_trace(id).unwrap();
                    s.free(out).unwrap();
                }
                s.free(di).unwrap();
            }
            s.free(table).unwrap();
        }
    });
}

/// Today's dense table of a `[rows, cols]` table whose whole tiles are `whole` (`[32 rt, 32 ct]`,
/// row-major, its padding as the card holds it), as `download_padded` returns its slots (`[32
/// rows, 32 s]`): slot `(r, s)`'s datum `p` (tile row `i`, column `c`: `p = face_index(i, c)`) is
/// row `r`'s datum `1024 s + p`, or `None` past the table's last tile column (never written).
fn todays_table(whole: &[u32], rows: usize, cols: usize) -> Vec<Option<u32>> {
    let ct = cols.div_ceil(32);
    let slots = ct.div_ceil(32);
    let width = 32 * slots;
    let mut out = vec![None; 32 * rows * width];
    for r in 0..rows {
        for sl in 0..slots {
            for i in 0..32 {
                for c in 0..32 {
                    let q = 1024 * sl + tt_isa::dm::face_index(i, c);
                    if q < 32 * ct {
                        out[(32 * r + i) * width + 32 * sl + c] = Some(whole[r * 32 * ct + q]);
                    }
                }
            }
        }
    }
    out
}

/// The datums of `rows x cols` raw bits' dense copy, made as `how` says (the transport's own for
/// `None`), that differ from today's table: the copy's slots downloaded whole against
/// [`todays_table`].
fn dense_table_misses<T: Transport>(
    s: &mut Session<T>,
    rows: usize,
    cols: usize,
    how: Option<DenseBuild>,
) -> usize {
    let bits = raw_bits((rows * 7 + cols) as u64, rows * cols);
    let table = s.upload_bits(&bits, rows, cols, Elem::F32).unwrap();
    let whole = padded(s, &table);
    s.set_dense_build(how);
    let dense = s.dense_rows(&table).unwrap();
    s.set_dense_build(None);
    let got = padded(s, dense.slots());
    let want = todays_table(&whole, rows, cols);
    assert_eq!(got.len(), want.len(), "[{rows}, {cols}]: the slots' size");
    let misses = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| w.is_some_and(|w| w != **g))
        .count();
    s.free_dense(dense).unwrap();
    s.free(table).unwrap();
    misses
}

/// The shapes the copy's table is checked at: ragged rows and columns, a second tile row, two
/// slots a row (the last ragged), one tile column of a ragged 33 tile rows (a pick weights'
/// table), Inkling's 128-row chunk (`[128, 2304]`: three slots, the last of 8 tile columns), and on
/// the card Qwen4's 1,024-row chunk (`[1024, 2048]`).
fn table_shapes() -> Vec<(usize, usize)> {
    let mut v = vec![(4, 70), (33, 64), (3, 1100), (1025, 1), (128, 2304)];
    if cfg!(feature = "silicon") {
        v.push((1024, 2048));
    }
    v
}

/// The copy's table is today's layout, datum for datum, by the transport's own build, on one unit
/// and on 16 (and 120 on the card).
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step368_dense_select::the_dense_table_is_today_s_layout"
)]
fn the_dense_table_is_today_s_layout() {
    let mut counts = vec![1, 16];
    if cfg!(feature = "silicon") {
        counts.push(120);
    }
    for units in counts {
        with_units(units, |s| {
            let own = s.dense_build();
            let want = if s.is_simulated() {
                DenseBuild::Mover
            } else {
                DenseBuild::Packer
            };
            assert_eq!(own, want, "the transport's own build");
            for (rows, cols) in table_shapes() {
                let misses = dense_table_misses(s, rows, cols, None);
                assert_eq!(misses, 0, "[{rows}, {cols}] on {units} units by {own:?}");
            }
        });
    }
}

/// On the card, both builds (B's `UNTILIZE` and the copy kernel's packer untilize) give today's
/// table, datum for datum.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
            --include-ignored --filter step368_dense_select::silicon_both_builds_are_today_s_table"]
fn silicon_both_builds_are_today_s_table() {
    for how in [DenseBuild::Mover, DenseBuild::Packer] {
        with_units(120, |s| {
            for (rows, cols) in table_shapes() {
                let misses = dense_table_misses(s, rows, cols, Some(how));
                assert_eq!(misses, 0, "[{rows}, {cols}] by {how:?}");
            }
        });
    }
}

/// Negative control: a block's tiles each shifted a column of the block (the last to the first)
/// put datums where today's table has others, by every build the transport runs; and the same
/// copy unshifted matches.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step368_dense_select::a_shifted_column_mismatches"
)]
fn a_shifted_column_mismatches() {
    let builds: &[DenseBuild] = if cfg!(feature = "silicon") {
        &[DenseBuild::Mover, DenseBuild::Packer]
    } else {
        &[DenseBuild::Mover]
    };
    for &how in builds {
        with_units(4, |s| {
            probe_dense_rows(DenseRowsProbe::ColumnShifted);
            let misses = dense_table_misses(s, 33, 1100, Some(how));
            probe_dense_rows(DenseRowsProbe::Off);
            assert!(
                misses > 0,
                "{how:?}: the shifted copy matched today's table"
            );
            assert_eq!(dense_table_misses(s, 33, 1100, Some(how)), 0, "{how:?}");
        });
    }
}

/// First contact, alone: the copy kernel (T0 unpacking tiles into `Dst`, T2 packing them
/// untilized into a block at a 2 KB pitch) and its row writes, on one unit, synced. Nothing
/// checked.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
            --include-ignored --filter step368_dense_select::silicon_probe_dense_rows_packer_isolated"]
fn silicon_probe_dense_rows_packer_isolated() {
    with_units(1, |s| {
        let table = s
            .upload_bits(&raw_bits(3, 33 * 64), 33, 64, Elem::F32)
            .unwrap();
        s.set_dense_build(Some(DenseBuild::Packer));
        let dense = s.dense_rows(&table).unwrap();
        s.sync().unwrap();
        s.free_dense(dense).unwrap();
        s.free(table).unwrap();
    });
}

/// Inkling's dispatch at its own shapes (`tt_models::inkling::INKLING_2_MINI`: hidden 2,304, 8
/// picks a token, 128 experts; prefill in 128-row chunks): a chunk's rows of `x` (`[128, 2304]`)
/// picked by its 1,024 picks, and the pick weights (`[128 * 8 + 1, 1]`, the appended zero) by the
/// route table's `32 (ceil(1024 / 32) + 128)` = 5,120 slots, the unused ones naming the zero.
/// Both through `Session::select_rows`, which takes the dense copy for each (`dense_pays`), bit
/// for bit the host's indexing.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step368_dense_select::inkling_s_dispatch_is_the_host_s_indexing"
)]
fn inkling_s_dispatch_is_the_host_s_indexing() {
    let (t, h, k, experts) = (128usize, 2304usize, 8usize, 128usize);
    let slots = 32 * ((t * k).div_ceil(32) + experts);
    with_units(16, |s| {
        // `x`'s rows, each token's picks in turn.
        let bits = raw_bits(11, t * h);
        let table = s.upload_bits(&bits, t, h, Elem::F32).unwrap();
        let idx: Vec<u32> = (0..t * k).map(|i| ((i * 37) % t) as u32).collect();
        assert!(tt_kernels::index::dense_pays(idx.len(), t));
        let di = s.upload_bits(&idx, 1, idx.len(), Elem::I32).unwrap();
        let out = s.select_rows(&table, &di).unwrap();
        same(&padded(s, &out), &expected(&bits, h, &idx), "x's picks");
        for x in [out, di, table] {
            s.free(x).unwrap();
        }
        // The pick weights' table and the route table's slots.
        let rows = t * k + 1;
        let w = raw_bits(13, rows);
        let table = s.upload_bits(&w, rows, 1, Elem::F32).unwrap();
        let idx: Vec<u32> = (0..slots)
            .map(|i| match i < t * k {
                true => ((i * 61) % (t * k)) as u32,
                false => (t * k) as u32,
            })
            .collect();
        assert!(tt_kernels::index::dense_pays(idx.len(), rows));
        let di = s.upload_bits(&idx, 1, idx.len(), Elem::I32).unwrap();
        let out = s.select_rows(&table, &di).unwrap();
        same(
            &padded(s, &out),
            &expected(&w, 1, &idx),
            "the weights' picks",
        );
        for x in [out, di, table] {
            s.free(x).unwrap();
        }
    });
}

/// Stage 2's probe P2: the gather alone from a table already dense (as a producer that wrote its rows
/// dense would leave it: the copy is made before the trace), against face rows, us on 120 units: `t`
/// rows of 2,048 columns, each row picked once and eight times, in a scattered order. Each a trace
/// of one select, the median of nine synced replays; every output checked.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_gather_from_dense_rows_takes() {
    with_units(120, |s| {
        for t in [256usize, 1024] {
            let cols = 2048;
            let bits = raw_bits(t as u64 + 7, t * cols);
            let table = s.upload_bits(&bits, t, cols, Elem::F32).unwrap();
            let dense = s.dense_rows(&table).unwrap();
            for picks in [1usize, 8] {
                let n = picks * t;
                let idx: Vec<u32> = (0..n).map(|i| (i * 37 % t) as u32).collect();
                let di = s.upload_bits(&idx, 1, n, Elem::I32).unwrap();
                for from_dense in [false, true] {
                    s.begin_trace().unwrap();
                    let out = match from_dense {
                        true => s.select_dense(&dense, &di),
                        false => s.select_face_rows(&table, &di),
                    }
                    .unwrap();
                    let id = s.end_trace().unwrap();
                    let mut us: Vec<f64> = (0..12)
                        .map(|_| {
                            let start = std::time::Instant::now();
                            s.replay(id).unwrap();
                            s.sync().unwrap();
                            start.elapsed().as_secs_f64() * 1e6
                        })
                        .skip(3)
                        .collect();
                    us.sort_by(f64::total_cmp);
                    println!(
                        "MEASURE [host] row select, {t} rows, {picks} picks a row, {}: {:.1} us ({:.1} to {:.1})",
                        if from_dense { "gather from dense rows" } else { "face rows" },
                        us[4], us[0], us[8]
                    );
                    same(&padded(s, &out), &expected(&bits, cols, &idx), "timed");
                    s.release_trace(id).unwrap();
                    s.free(out).unwrap();
                }
                s.free(di).unwrap();
            }
            s.free_dense(dense).unwrap();
            s.free(table).unwrap();
        }
    });
}

/// A session starts each unit's movers from nothing a process before it left (L1 keeps every
/// mover word between processes; card 0, 2026-12-22: after this file's
/// `an_index_outside_the_table_is_domain`, the next process's mover found its stopped queue,
/// `[seq done error queue_head queue_done queue_error queue_error_at]` = `[0, 0, 0, 4, 3, 0xb, 4]`).
/// One unit refuses an index and the session ends on the refusal, as that arm does; a new
/// 8-unit session finds the refusal's words on that unit's mover (`DOMAIN` at the failed list),
/// and its select is the host's. Then every mover word a refusal or a queue leaves -- the single
/// descriptor's, the queue's head, completion, error and failed list, its slots -- is planted stale
/// on every tile (cores held, as the driver's cleanup write leaves them), and a third session's
/// select is the host's, its movers having found exactly the planted words.
///
/// Negative control: the same stale error under a running mover is the card's failure of
/// 2026-12-22 word for word (`queued list 0 failed (code 10, DIRECTION)`, run `1797954376`): a
/// `QUEUE_ERROR` with no failed list, which the mover's own refusal never writes (it writes the
/// list, from 1).
#[cfg(not(feature = "silicon"))]
#[test]
fn a_new_session_starts_its_movers_from_nothing_left_behind() {
    use tt_device::tlb::WindowKind;
    use tt_isa::dm;
    let (rows, cols, n) = (40, 256, 64);
    let bits = raw_bits(5, rows * cols);
    let good: Vec<u32> = (0..n as u32).map(|i| (i * 7) % rows as u32).collect();
    let want = expected(&bits, cols, &good);
    // Stale: what a stopped queue and a finished descriptor leave, past anything a session
    // would number.
    let planted = [3u32, 2, 10, 7, 5, 10, 0];
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let open = |dev, units| {
            let mut s = Session::open(
                dev,
                tt_firmware_images::ROLES,
                TileChoice::Count(units),
                |_, _| Ok(None),
            )
            .unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s
        };
        let select = |s: &mut Session<Link<'_>>, idx: &[u32]| {
            let table = s.upload_bits(&bits, rows, cols, Elem::F32).unwrap();
            let di = s.upload_bits(idx, 1, n, Elem::I32).unwrap();
            let out = s.select_rows_dense(&table, &di);
            let got = out.and_then(|o| {
                s.sync()?;
                Ok(padded(s, &o))
            });
            got.map_err(|e| e.to_string())
        };
        // One unit refuses, and its session ends there.
        let mut a = open(tt_device::Device::open(sim.transport()).unwrap(), 1);
        let mut bad = good.clone();
        bad[50] = rows as u32;
        let err = select(&mut a, &bad).expect_err("an index past the table");
        assert!(err.contains("code 11"), "{err}");
        let mut b = open(a.into_device(), 8);
        same(&select(&mut b, &good).unwrap(), &want, "after a refusal");
        let left = b.movers_found()[0].expect("unit 0's mover started");
        assert!(
            left[5] == dm::MoverError::DOMAIN.word() && left[6] != 0 && left[6] == left[3],
            "unit 0's mover found the refusal's stopped queue: {left:x?}"
        );
        // Every word stale, on every tile.
        let tiles = b.tiles();
        let mut dev = b.into_device();
        let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
        for &tile in &tiles {
            dev.write32(
                &w,
                tile,
                tt_isa::tensix::SOFT_RESET_0,
                tt_kernels::session::ALL_BABIES_HELD,
            )
            .unwrap();
            for mover in [dm::Mover::B, dm::Mover::NC] {
                for (&word, &v) in tt_kernels::dm::FOUND_WORDS.iter().zip(&planted) {
                    dev.write32(&w, tile, mover.at(word), v).unwrap();
                }
                for i in 0..u64::from(dm::QUEUE_LEN) {
                    dev.write32(&w, tile, mover.at(dm::QUEUE_SLOTS + 4 * i), 0xdead_beef)
                        .unwrap();
                }
            }
        }
        drop(w);
        let mut c = open(dev, 8);
        same(&select(&mut c, &good).unwrap(), &want, "a new session");
        for (u, found) in c.movers_found().iter().enumerate() {
            assert_eq!(
                *found,
                Some(planted),
                "unit {u}'s mover found the planted words"
            );
        }
        // The negative control: the stale error under a running mover.
        let tile = c.tile();
        let dev = c.device();
        let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
        dev.write32(&w, tile, dm::QUEUE_ERROR_AT, 0).unwrap();
        dev.write32(&w, tile, dm::QUEUE_ERROR, dm::MoverError::DIRECTION.word())
            .unwrap();
        drop(w);
        let err = select(&mut c, &good).expect_err("a stale queue error");
        assert!(
            err.contains("queued list 0 failed (code 10, DIRECTION)"),
            "the card's failure: {err}"
        );
    })
    .unwrap();
}

/// A plain select on eight units, the host's, that prints what each unit's mover found as it
/// started (`Session::movers_found`: the words a process before left). Run straight after a
/// refusal with no reset between (`card-carry.sh`): the refusal's process is the one before.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "a probe: cargo xtask silicon --release --profile --device 0 --include-ignored \
            --filter step368_dense_select::silicon_probe_what_a_session_finds"]
fn silicon_probe_what_a_session_finds() {
    with_units(8, |s| {
        let (rows, cols, n) = (40, 256, 64);
        let bits = raw_bits(5, rows * cols);
        let table = s.upload_bits(&bits, rows, cols, Elem::F32).unwrap();
        let idx: Vec<u32> = (0..n as u32).map(|i| (i * 7) % rows as u32).collect();
        let di = s.upload_bits(&idx, 1, n, Elem::I32).unwrap();
        let out = s.select_rows_dense(&table, &di);
        let tiles = s.tiles();
        for (u, found) in s.movers_found().iter().enumerate() {
            println!(
                "PROBE found unit {u} tile ({}, {}) [seq done error queue_head queue_done \
                 queue_error queue_error_at]: {found:x?}",
                tiles[u].x(),
                tiles[u].y()
            );
        }
        let out = out.unwrap_or_else(|e| panic!("{e}"));
        same(
            &padded(s, &out),
            &expected(&bits, cols, &idx),
            "a plain select",
        );
    });
}
