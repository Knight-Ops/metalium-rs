//! Step 357: where a gathered face row's time goes -- the mover's list entry, or the 64-byte read.
//!
//! `tensor::gather_rows` moves a row as one mover `READ` entry per 64-byte face row (two a tile
//! column), and on silicon costs ~316 cycles a face row on each unit: ~30-35 GB/s over 120 units.
//! That is either the B mover fetching, decoding and checking each entry, or the 64-byte NoC read
//! itself. Three paths move the same bytes:
//!
//! - **gather**: `Session::gather_rows`, one host-built `READ` entry per face row (since
//!   2026-12-22 a permutation of whole tile rows is read a tile at a time, so the gather's face-row
//!   cost is measured on the scattered rows);
//! - **select**: `Session::select_rows`, one `record::SELECT_ROWS` (two list entries) per staged
//!   group of up to 24 output tiles, which B expands on the card into the same 64-byte face-row
//!   reads, its indices in L1 (F32: 32-bit datums, so no aside region);
//! - **copy**: `Session::copy_blocks` of whole tile rows, `READ_RUN` of 4 KiB tiles: the same
//!   bytes at tile granularity, the bandwidth reference.
//!
//! If select's face row is much cheaper than gather's, the cost is per entry; if they are alike,
//! it is the read. The selection is a permutation of the table's tile rows (rows inside a tile
//! kept in order), which all three paths express identically, and a scattered permutation of
//! single rows for gather and select.
//!
//! On ttsim (`the_three_paths_move_the_same_rows_bit_for_bit`): every path's output is the host's
//! indexing bit for bit, and each path's lists are counted from a one-op trace (entries per face
//! row). Negative controls: the selection moves rows (the expectation is not the table), and an
//! index changed on the card (select) or a row changed in the list (gather) is caught by the
//! comparison, at that row.
//!
//! On silicon (`face_row_cost_by_path`, measurement, card 0):
//! `cargo xtask silicon --release --device 0 --filter step357_face_row_issue`. Every tile; for each
//! size and path, host-timed op + `sync` (eager, after warm-ups, median, the host's list building
//! included) and the slope of a trace of `TRACE_REPS` ops against a trace of one (the card's
//! time, the lists replayed from GDDR), each output validated bit for bit. A least-squares fit
//! over sizes, `time = fixed + face_rows x per_row`, separates an op's fixed cost.

use std::time::Instant;

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{BlockMove, DramTensor, Elem};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn with_session(choice: TileChoice, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, choice, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(choice: TileChoice, f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            choice,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// `n` datums of raw bits, NaN payloads and all: a copy must not touch any of them.
fn raw_bits(seed: u64, n: usize) -> Vec<u32> {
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

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The least odd stride from `from` that is coprime with `n`: `i -> (i x stride + c) % n` is then
/// a permutation of `0..n`.
fn stride(n: usize, from: usize) -> usize {
    let mut a = from | 1;
    while gcd(a, n) != 1 {
        a += 2;
    }
    a
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pick {
    /// Whole tile rows permuted, rows inside a tile in order: all three paths express it.
    TileRows,
    /// Single rows permuted across the table: gather and select only.
    Scattered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Gather,
    Select,
    Copy,
}

impl Path {
    fn name(self) -> &'static str {
        match self {
            Path::Gather => "gather (READ a face row)",
            Path::Select => "select (SELECT_ROWS record)",
            Path::Copy => "copy (READ_RUN whole tiles)",
        }
    }

    fn of(pick: Pick) -> &'static [Path] {
        match pick {
            Pick::TileRows => &[Path::Gather, Path::Select, Path::Copy],
            Pick::Scattered => &[Path::Gather, Path::Select],
        }
    }
}

/// A `[rows, cols]` F32 table on the card and one selection of its rows, in each path's form.
struct Case {
    rows: usize,
    cols: usize,
    pick: Pick,
    table_bits: Vec<u32>,
    table: DramTensor,
    /// Output row `i` is table row `src[i]`.
    src: Vec<usize>,
    /// `src` as a resident `[1, rows]` I32 index tensor (select).
    idx: DramTensor,
    /// `src` as a gather's rows (gather).
    gather: Vec<(usize, usize)>,
    /// `src` as whole-tile-row block moves (copy; `TileRows` only).
    moves: Vec<BlockMove>,
    want: Vec<u32>,
}

impl Case {
    /// The 64-byte face rows the selection moves: two a row a tile column.
    fn face_rows(&self) -> usize {
        self.rows * self.cols.div_ceil(32) * 2
    }

    fn bytes(&self) -> usize {
        self.rows * self.cols * 4
    }

    fn what(&self) -> String {
        format!(
            "[{}, {}] F32, {}",
            self.rows,
            self.cols,
            match self.pick {
                Pick::TileRows => "tile rows permuted",
                Pick::Scattered => "rows scattered",
            }
        )
    }
}

fn expected(table: &[u32], cols: usize, src: &[usize]) -> Vec<u32> {
    src.iter()
        .flat_map(|&r| table[r * cols..(r + 1) * cols].iter().copied())
        .collect()
}

fn case<T: tt_device::Transport>(s: &mut Session<T>, rows: usize, cols: usize, pick: Pick) -> Case {
    assert!(rows % 32 == 0 && cols % 32 == 0 && rows >= 64);
    let tile_rows = rows / 32;
    let perm: Vec<usize> = {
        let a = stride(tile_rows, 5);
        (0..tile_rows).map(|i| (i * a + 1) % tile_rows).collect()
    };
    let src: Vec<usize> = match pick {
        Pick::TileRows => (0..rows).map(|i| perm[i / 32] * 32 + i % 32).collect(),
        Pick::Scattered => {
            let a = stride(rows, 0x9e37 % rows);
            (0..rows).map(|i| (i * a + 7) % rows).collect()
        }
    };
    let table_bits = raw_bits((rows * 131 + cols) as u64, rows * cols);
    let table = s.upload_bits(&table_bits, rows, cols, Elem::F32).unwrap();
    let ids: Vec<u32> = src.iter().map(|&r| r as u32).collect();
    let idx = s.upload_bits(&ids, 1, rows, Elem::I32).unwrap();
    let moves = match pick {
        Pick::TileRows => perm
            .iter()
            .enumerate()
            .map(|(i, &p)| BlockMove {
                from: [p * 32, 0],
                to: [i * 32, 0],
                extent: [32, cols],
                transposed: false,
            })
            .collect(),
        Pick::Scattered => Vec::new(),
    };
    let want = expected(&table_bits, cols, &src);
    Case {
        rows,
        cols,
        pick,
        table_bits,
        table,
        gather: src.iter().map(|&r| (0, r)).collect(),
        src,
        idx,
        moves,
        want,
    }
}

fn free_case<T: tt_device::Transport>(s: &mut Session<T>, c: Case) {
    s.free(c.table).unwrap();
    s.free(c.idx).unwrap();
}

/// One path's op, queued (not synced).
fn run<T: tt_device::Transport>(s: &mut Session<T>, path: Path, c: &Case) -> DramTensor {
    match path {
        Path::Gather => s.gather_rows(&[&c.table], &c.gather, c.cols).unwrap(),
        Path::Select => s.select_rows(&c.table, &c.idx).unwrap(),
        Path::Copy => {
            assert_eq!(c.pick, Pick::TileRows, "a block copy moves whole tile rows");
            s.copy_blocks(&c.table, &c.moves, [c.rows, c.cols]).unwrap()
        }
    }
}

/// The first datum where `got` is not `want`, named by its row and column.
fn mismatch(got: &[u32], want: &[u32], cols: usize) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{} datums, not {}", got.len(), want.len()));
    }
    got.iter().zip(want).position(|(g, w)| g != w).map(|i| {
        format!(
            "row {} column {}: {:#010x}, not {:#010x}",
            i / cols,
            i % cols,
            got[i],
            want[i]
        )
    })
}

fn validate<T: tt_device::Transport>(s: &mut Session<T>, out: &DramTensor, c: &Case, path: Path) {
    assert_eq!([out.rows, out.cols], [c.rows, c.cols]);
    let got = s.download_bits(out).unwrap();
    if let Some(e) = mismatch(&got, &c.want, c.cols) {
        panic!("{} of {}: {e}", path.name(), c.what());
    }
}

/// A path's B (reader) lists, from a trace of one op as stored in GDDR (`Session::trace_sections`:
/// per unit, each packet's reader then writer section, chunk padding included): (units with
/// entries, reader entries in all, reader entries on the busiest unit).
fn list_shape<T: tt_device::Transport>(
    s: &mut Session<T>,
    path: Path,
    c: &Case,
) -> (usize, usize, usize) {
    s.begin_trace().unwrap();
    let out = run(s, path, c);
    let id = s.end_trace().unwrap();
    let reads: Vec<usize> = s
        .trace_sections(id)
        .unwrap()
        .iter()
        .map(|u| u.iter().step_by(2).map(|&n| n as usize).sum())
        .collect();
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    (
        reads.iter().filter(|&&n| n > 0).count(),
        reads.iter().sum(),
        reads.iter().copied().max().unwrap_or(0),
    )
}

#[test]
fn the_three_paths_move_the_same_rows_bit_for_bit() {
    // Four units: every case has at least four output tiles, so gather deals tiles (its
    // per-face-row path), not rows.
    with_session(TileChoice::Count(4), |s| {
        for (rows, cols, pick) in [
            (64usize, 64usize, Pick::TileRows),
            (128, 96, Pick::TileRows),
            (96, 64, Pick::Scattered),
        ] {
            let c = case(s, rows, cols, pick);
            // The selection moves rows: a path that copied the table straight would fail.
            assert_ne!(
                c.want,
                c.table_bits,
                "{}: the selection is the identity",
                c.what()
            );
            for &path in Path::of(pick) {
                let out = run(s, path, &c);
                validate(s, &out, &c, path);
                s.free(out).unwrap();
                let (units, entries, busiest) = list_shape(s, path, &c);
                println!(
                    "{} of {}: {} face rows, B lists of {entries} entries on {units} units \
                     ({busiest} on the busiest), {:.3} entries a face row",
                    path.name(),
                    c.what(),
                    c.face_rows(),
                    entries as f64 / c.face_rows() as f64
                );
                match path {
                    // At least one entry a face row; whole tile rows in order are read a tile at
                    // a time (the gather's whole-tile read, `step416_expand_once`).
                    Path::Gather if pick == Pick::TileRows => {
                        assert!(8 * entries <= c.face_rows(), "{entries} entries");
                    }
                    Path::Gather => assert!(entries >= c.face_rows(), "{entries} entries"),
                    // A record per tile group: far fewer entries than face rows (at these
                    // sizes, one tile a unit, its index read and chunk padding weigh most).
                    Path::Select => assert!(4 * entries <= c.face_rows(), "{entries} entries"),
                    Path::Copy => {}
                }
            }
            // Negative controls: one index changed on the card (select) and one row changed in the
            // list (gather) are each caught by the comparison, at that row.
            let wrong_row = rows / 2 + 3;
            let other = (c.src[wrong_row] + 1) % rows;
            let mut ids: Vec<u32> = c.src.iter().map(|&r| r as u32).collect();
            ids[wrong_row] = other as u32;
            let bad_idx = s.upload_bits(&ids, 1, rows, Elem::I32).unwrap();
            let out = s.select_rows(&c.table, &bad_idx).unwrap();
            let got = s.download_bits(&out).unwrap();
            let e = mismatch(&got, &c.want, cols).expect("select's changed index went unseen");
            assert!(e.starts_with(&format!("row {wrong_row} ")), "{e}");
            s.free(out).unwrap();
            s.free(bad_idx).unwrap();
            let mut bad_rows = c.gather.clone();
            bad_rows[wrong_row].1 = other;
            let out = s.gather_rows(&[&c.table], &bad_rows, cols).unwrap();
            let got = s.download_bits(&out).unwrap();
            let e = mismatch(&got, &c.want, cols).expect("gather's changed row went unseen");
            assert!(e.starts_with(&format!("row {wrong_row} ")), "{e}");
            s.free(out).unwrap();
            free_case(s, c);
        }
    });
}

/// The tile counter's rate, which the per-unit cycles are counted in: 1,350 MHz, as
/// `silicon_probe_read_loop` and `silicon_probe_nc_writes` convert host time (`bench::Conditions`
/// records the card's own).
const CYCLES_PER_US: f64 = 1350.0;
const WARMUPS: usize = 2;
const SAMPLES: usize = 9;
/// Copies of the op in the long trace of a slope.
const TRACE_REPS: usize = 4;

/// A path and how it was timed: 0 eager, 1 traced.
type Mode = (Path, usize);

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// `y = fixed + x * slope`, least squares.
fn fit(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |(a, b), &(x, y)| (a + x, b + y));
    let (mx, my) = (sx / n, sy / n);
    let sxy: f64 = points.iter().map(|&(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = points.iter().map(|&(x, _)| (x - mx) * (x - mx)).sum();
    let slope = sxy / sxx;
    (my - slope * mx, slope)
}

/// One path's measurements of one case: (eager queue us, eager total us, traced us).
fn measure<T: tt_device::Transport>(s: &mut Session<T>, path: Path, c: &Case) -> [f64; 3] {
    s.sync().unwrap();
    let (mut queued, mut total) = (Vec::new(), Vec::new());
    for k in 0..WARMUPS + SAMPLES {
        let t0 = Instant::now();
        let out = run(s, path, c);
        let q = t0.elapsed();
        s.sync().unwrap();
        let t = t0.elapsed();
        if k == WARMUPS || k == WARMUPS + SAMPLES - 1 {
            validate(s, &out, c, path);
        }
        s.free(out).unwrap();
        if k >= WARMUPS {
            queued.push(q.as_secs_f64() * 1e6);
            total.push(t.as_secs_f64() * 1e6);
        }
    }
    tt_tests::bench::report_rate(
        &format!("step357 {} eager {}", path.name(), c.what()),
        "host",
        c.bytes() as f64,
        tt_tests::bench::Stats::of(total.clone()),
        None,
    );
    let mut outs = Vec::new();
    let traced = tt_tests::bench::trace_slope_us(s, TRACE_REPS, WARMUPS, SAMPLES, |s| {
        outs.push(run(s, path, c));
    });
    // The replays wrote every copy's output: the last is checked.
    validate(s, outs.last().unwrap(), c, path);
    for o in outs {
        s.free(o).unwrap();
    }
    [median(queued), median(total), traced]
}

/// The same two paths with one unit reading: whether a face row costs its mover's work (the same
/// here as over the grid) or the card's GDDR under 120 units of 64-byte reads (dearer there).
/// `docs/learnings/performance-log.md`, "What one read costs the mover".
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "measurement, silicon only: the simulator's time is not the card's"
)]
fn face_row_cost_on_one_unit() {
    with_session(TileChoice::Count(1), |s| {
        assert_eq!(s.tiles().len(), 1);
        for pick in [Pick::TileRows, Pick::Scattered] {
            let c = case(s, 1024, 1024, pick);
            for path in [Path::Gather, Path::Select] {
                let [_, _, traced] = measure(s, path, &c);
                println!(
                    "MEASURE step357 one unit {}",
                    line(path, "traced", &c, traced, 1)
                );
            }
            free_case(s, c);
        }
    });
}

fn line(path: Path, mode: &str, c: &Case, us: f64, units: usize) -> String {
    let fr = c.face_rows() as f64;
    format!(
        "{:28} {mode:6} {:34} {us:9.1} us, {:8} face rows, {:6.3} ns/face row, \
         {:6.0} cycles/face row/unit on {units} units, {:6.2} GB/s",
        path.name(),
        c.what(),
        c.face_rows(),
        us * 1e3 / fr,
        us * CYCLES_PER_US * units as f64 / fr,
        c.bytes() as f64 / us / 1e3,
    )
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "measurement, silicon only: the simulator's time is not the card's"
)]
fn face_row_cost_by_path() {
    with_session(TileChoice::All, |s| {
        let tiles = s.tiles().len();
        println!(
            "MEASURE step357 conditions: {tiles} tiles, git {}, release {}, {WARMUPS} warm-ups, \
             {SAMPLES} samples (medians), trace slope {TRACE_REPS} ops less 1, cycles at \
             {CYCLES_PER_US} MHz",
            tt_tests::bench::git_sha(),
            !cfg!(debug_assertions)
        );
        // (path, mode) -> (face rows, us) over the tile-row sizes, for the fit.
        let mut points: Vec<(Mode, Vec<(f64, f64)>)> = Vec::new();
        let sizes = [
            (1024usize, 1024usize, Pick::TileRows),
            (2048, 1024, Pick::TileRows),
            (4096, 1024, Pick::TileRows),
            (8192, 1024, Pick::TileRows),
            (4096, 2048, Pick::TileRows),
            (4096, 1024, Pick::Scattered),
        ];
        for (rows, cols, pick) in sizes {
            let c = case(s, rows, cols, pick);
            for &path in Path::of(pick) {
                let (units, entries, busiest) = list_shape(s, path, &c);
                let [queued, total, traced] = measure(s, path, &c);
                println!(
                    "MEASURE step357 {} B lists: {entries} entries ({busiest} on the busiest \
                     of {units} units), {:.3} entries a face row; eager queue {queued:.1} us",
                    path.name(),
                    entries as f64 / c.face_rows() as f64
                );
                for (mode, us) in [(0usize, total), (1, traced)] {
                    let name = ["eager", "traced"][mode];
                    println!("MEASURE step357 {}", line(path, name, &c, us, units));
                    if pick == Pick::TileRows {
                        let x = c.face_rows() as f64;
                        match points.iter_mut().find(|(k, _)| *k == (path, mode)) {
                            Some((_, v)) => v.push((x, us)),
                            None => points.push(((path, mode), vec![(x, us)])),
                        }
                    }
                }
            }
            free_case(s, c);
        }
        for ((path, mode), v) in &points {
            let (fixed, per_row) = fit(v);
            println!(
                "MEASURE step357 fit {:28} {:6}: {fixed:8.1} us fixed + {:6.3} ns a face row \
                 ({:6.2} GB/s marginal), over {} sizes",
                path.name(),
                ["eager", "traced"][*mode],
                per_row * 1e3,
                64.0 / (per_row * 1e3),
                v.len()
            );
        }
    });
}
