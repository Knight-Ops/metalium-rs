//! Shifting a tile's rows by `s` on the card without one mover entry a face row: the shift a
//! causal depthwise convolution's taps need (`out[i] = sum_j w[j] * x[i + j*d - (k-1)*d]`), done by
//! unpacker 0 into `Dst` from whole tiles already in L1 (`docs/plans/l1-dataflow`, track 3B).
//!
//! A tile row of the window shifted down by `s` rows is, in each of its four 16x16 output faces, at
//! most two runs of whole face rows of the source tiles: face rows are contiguous in a tile's
//! image (`tt_layout`'s face order), so a run is one flat range of datums. Unpacker 0 moves such a
//! range into `Dst` starting at any row (`UNPACR_Regular.md`: `FirstDatum` and the output address
//! are both row-granular), FP32 into 32-bit `Dst`, bit for bit -- the same unpack the element-wise
//! ops use, so the convolution's arithmetic then reads its taps' shifted tiles from `Dst` exactly
//! as it would read them from a materialized slice. No `Src` register (19 bits) is on the path.
//!
//! Two ways to aim each run, both here:
//! * **config**: `datapath::unpack_datums_to_dst` per run (the input base and the `Dst`
//!   destination rewritten through the configuration unit, drained between runs);
//! * **adc**: the base fixed at the window's tiles, each run aimed by address counters only --
//!   `SETADCXX` (channel 0's `X`, the first datum; channel 1's, the last), `SETADC` channel 0 `Z`
//!   (which source tile: `FirstDatum = Z * XDim + X` for a flat 1024-datum descriptor) and
//!   `SETADC` channel 1 `Y` (the `Dst` row, `Ystride` one 64-byte row). Four words a run, no
//!   configuration write, no drain.
//!
//! Gates (ttsim and card): every shift 0..=32 covers each output row once in at most eight runs;
//! both paths match a raw-bit oracle over specials (signed zeros, subnormals, infinities, NaN
//! payloads) for dilation 1 and 3 shifts, from a tile pair and from a carried state's rows; the
//! negative controls (a neighbouring shift's oracle, runs aimed with `Z` ignored) are rejected.
//! The card's cost a tile is `silicon_shift_cost` (`--profile`, `--include-ignored`).
#![cfg_attr(not(feature = "silicon"), allow(dead_code))]
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::{thcon, unpack1};
use tt_isa::isa::{generated::encode, Instruction};
use tt_kernels::datapath::{
    clear_unpacker0_adcs, config_program, flat_descriptor, pack_tile_from_dst, set_adc_x_unpack,
    state_id, thread_config, tile_unpack_config, unpack_config, unpack_datums_to_dst,
    unpack_instruction, DST_BASE, OUT, TILE_DATUMS,
};
use tt_tests::harness::{self, Roles, Run};

/// Where the window's tiles are staged: one 16-byte header, then tile 0 (the previous tile row),
/// tile 1 (the current one), tile 2 (a carried state's rows), contiguous.
const WINDOW_AT: u64 = 0x4_0000;
const TILE_BYTES: u64 = 4 * TILE_DATUMS as u64;
/// `Dst` rows a tile fills; eight such slots are the 512 rows of 32-bit `Dst`.
const SLOT_ROWS: u32 = 64;

/// One unpack: `count` datums of source tile `z` from datum `first` into `Dst` from `dst_row`
/// (relative to the output tile's slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RunSpec {
    z: u32,
    first: u32,
    count: u32,
    dst_row: u32,
}

/// Datum `(r, c)`'s index in a tile image: four 16x16 faces, row-major inside each.
fn at(r: usize, c: usize) -> usize {
    ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16
}

/// Window time row `u` (`32..64` is the current tile row) as `(tile, row)`.
type Source<'a> = &'a dyn Fn(usize) -> (u32, usize);

/// The previous tile row then the current one.
fn pair(u: usize) -> (u32, usize) {
    if u < 32 {
        (0, u)
    } else {
        (1, u - 32)
    }
}

/// A sequence's first tile row: the `past` carried rows (rows `0..past` of tile 2) then the
/// current tile. Rows before the carried ones are never read for `s <= past`.
fn carried(past: usize) -> impl Fn(usize) -> (u32, usize) {
    move |u| {
        if u >= 32 {
            (1, u - 32)
        } else {
            assert!(u >= 32 - past, "row {u} is before the {past} carried rows");
            (2, u - (32 - past))
        }
    }
}

/// The unpacks that lay the current tile row shifted down by `s` (`out[r] = window[32 + r - s]`)
/// into one `Dst` slot, in output order: each output face's rows split where the source crosses
/// a face, adjacent runs merged where both source and destination continue.
fn runs(s: usize, src: Source<'_>) -> Vec<RunSpec> {
    assert!(s <= 32);
    let mut out: Vec<RunSpec> = Vec::new();
    for f in 0..4 {
        let (half_r, half_c) = (f / 2, f % 2);
        for i in 0..16 {
            let (z, r) = src(32 + 16 * half_r + i - s);
            let first = (((r / 16) * 2 + half_c) * 256 + (r % 16) * 16) as u32;
            let dst_row = (f * 16 + i) as u32;
            if let Some(last) = out.last_mut() {
                if last.z == z
                    && last.first + last.count == first
                    && last.dst_row + last.count / 16 == dst_row
                {
                    last.count += 16;
                    continue;
                }
            }
            out.push(RunSpec {
                z,
                first,
                count: 16,
                dst_row,
            });
        }
    }
    out
}

/// Raw FP32 patterns for the window's tiles: specials every few datums (both zeros, subnormals,
/// infinities, quiet and signalling NaN payloads of both signs, the extremes), distinct normals
/// elsewhere, so any misplaced row shows.
fn tiles() -> Vec<Vec<u32>> {
    const SPECIALS: [u32; 12] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0xffc1_2345,
        0x7f80_0001,
        0x7f7f_ffff,
        0x0080_0000,
        0xff7f_ffff,
    ];
    (0..3u32)
        .map(|z| {
            (0..TILE_DATUMS)
                .map(|i| {
                    if (i + z) % 7 == 0 {
                        SPECIALS[((i / 7 + z) % 12) as usize]
                    } else {
                        0x3f80_0000 + z * 0x10_0000 + i * 3 + 1
                    }
                })
                .collect()
        })
        .collect()
}

fn window_image(tiles: &[Vec<u32>]) -> Vec<u8> {
    let mut bytes = vec![0u8; 16];
    for t in tiles {
        for w in t {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    bytes
}

/// The oracle: the output tile of shift `s`, datum by datum, from the window as rows.
fn expected(tiles: &[Vec<u32>], s: usize, src: Source<'_>) -> Vec<u32> {
    let mut out = vec![0u32; TILE_DATUMS as usize];
    for r in 0..32 {
        let (z, sr) = src(32 + r - s);
        for c in 0..32 {
            out[at(r, c)] = tiles[z as usize][at(sr, c)];
        }
    }
    out
}

/// How a program aims its runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    /// `unpack_datums_to_dst` per run.
    Config,
    /// Address counters only, back to back.
    Adc,
    /// Address counters, each unpack retired before the counters change (`adc_copy`'s rule).
    AdcRetired,
    /// A mutant: address counters with `Z` never set, every run read from tile 0.
    AdcNoZ,
}

/// Unpacker 0 set up for `path`: a flat 1024-datum descriptor based at the window's first tile,
/// and for the counter paths a 64-byte `Dst` row stride (channel 1's `Y` is the `Dst` row).
fn setup(path: Path) -> Vec<Instruction> {
    let mut p = thread_config();
    let mut words = ConfigWords::new();
    if path == Path::Config {
        tile_unpack_config(&mut words, WINDOW_AT);
    } else {
        unpack_config(&mut words, flat_descriptor(TILE_DATUMS), WINDOW_AT);
        words
            .set(unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 64)
            .unwrap()
            .set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, DST_BASE)
            .unwrap();
    }
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.extend(clear_unpacker0_adcs());
    p
}

/// `SETADC` of one unpacker-0 counter: `channel`, `xyzw` 0..4 for X, Y, Z, W.
fn set_adc(channel: u32, xyzw: u32, value: u32) -> Instruction {
    encode::Setadc::ZERO
        .u0(1)
        .channel(channel)
        .xyzw(xyzw)
        .new_value(value)
        .encode()
        .unwrap()
}

/// The words of one run into the slot at `Dst` row `slot`.
fn run_words(path: Path, run: RunSpec, slot: u32) -> Vec<Instruction> {
    match path {
        Path::Config => unpack_datums_to_dst(
            WINDOW_AT + run.z as u64 * TILE_BYTES,
            run.first,
            run.count,
            slot + run.dst_row,
        ),
        Path::Adc | Path::AdcRetired | Path::AdcNoZ => {
            let mut p = vec![
                set_adc_x_unpack(run.first, run.first + run.count - 1),
                set_adc(1, 1, slot + run.dst_row),
            ];
            if path != Path::AdcNoZ {
                p.push(set_adc(0, 2, run.z));
            }
            p.push(unpack_instruction());
            if path == Path::AdcRetired {
                p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
            }
            p
        }
    }
}

/// Unpack every run of `slots` (each `(slot index, runs)`) then retire and leave the counters at
/// zero for whatever runs next on this thread.
fn unpack_program(path: Path, slots: &[(u32, Vec<RunSpec>)]) -> Vec<Instruction> {
    let mut p = setup(path);
    for (slot, rs) in slots {
        for &r in rs {
            p.extend(run_words(path, r, slot * SLOT_ROWS));
        }
    }
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    p.extend(clear_unpacker0_adcs());
    p
}

/// Pack slots `0..n` to `OUT`, one tile each.
fn pack_program(n: u32) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    for i in 0..n {
        p.extend(pack_tile_from_dst(
            OUT + i as u64 * TILE_BYTES,
            i * SLOT_ROWS,
        ));
    }
    p.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    p
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Run `path`'s unpacks for each `(shift, source)` into its own slot, pack them, return the
/// packed tiles.
fn shifted_on(
    dev: &mut harness::Dev<'_>,
    path: Path,
    cases: &[(usize, Source<'_>)],
    image: &[u8],
) -> Vec<Vec<u32>> {
    assert!(cases.len() <= 8);
    let slots: Vec<(u32, Vec<RunSpec>)> = cases
        .iter()
        .enumerate()
        .map(|(i, &(s, src))| (i as u32, runs(s, src)))
        .collect();
    let unpack = unpack_program(path, &slots);
    let pack = pack_program(cases.len() as u32);
    let sentinel = vec![0xA5u8; cases.len() * TILE_BYTES as usize];
    let out = harness::run(
        dev,
        &Run::roles(Roles {
            unpack: &unpack,
            math: &[],
            pack: &pack,
        })
        .stage(&[(WINDOW_AT, image), (OUT, &sentinel)])
        .read_back(&[(OUT, cases.len() * TILE_BYTES as usize)]),
    );
    words(&out.l1[0])
        .chunks_exact(TILE_DATUMS as usize)
        .map(<[u32]>::to_vec)
        .collect()
}

fn first_mismatch(got: &[u32], want: &[u32]) -> Option<(usize, u32, u32)> {
    got.iter()
        .zip(want)
        .enumerate()
        .find(|(_, (g, w))| g != w)
        .map(|(i, (&g, &w))| (i, g, w))
}

/// Dilation 1 (kernel 4: 1, 2, 3), dilation 3 (3, 6, 9), and the face and tile edges.
const SHIFTS: [usize; 8] = [0, 1, 2, 3, 6, 9, 16, 17];

fn check_path(path: Path) {
    let t = tiles();
    let image = window_image(&t);
    let cases: Vec<(usize, Source<'_>)> = SHIFTS.iter().map(|&s| (s, &pair as Source)).collect();
    harness::in_device(|dev| {
        let got = shifted_on(dev, path, &cases, &image);
        for (i, &(s, src)) in cases.iter().enumerate() {
            let want = expected(&t, s, src);
            if let Some((d, g, w)) = first_mismatch(&got[i], &want) {
                panic!("{path:?}, shift {s}: datum {d} is {g:#010x}, want {w:#010x}");
            }
        }
    });
}

#[test]
fn every_shift_covers_each_row_once_in_at_most_eight_runs() {
    for s in 0..=32 {
        let rs = runs(s, &pair);
        let mut rows = [0u32; 64];
        for r in &rs {
            assert!(r.first % 16 == 0 && r.count % 16 == 0 && r.first + r.count <= TILE_DATUMS);
            for k in 0..r.count / 16 {
                rows[(r.dst_row + k) as usize] += 1;
            }
        }
        assert!(rows.iter().all(|&n| n == 1), "shift {s}: {rows:?}");
        assert!(rs.len() <= 8, "shift {s}: {} runs", rs.len());
        let whole = matches!(s, 0 | 32);
        assert_eq!(rs.len() == 1, whole, "shift {s}: {rs:?}");
    }
    assert_eq!(runs(16, &pair).len(), 2);
    assert_eq!(runs(1, &pair).len(), 8);
}

/// The oracle tells every pair of shifts apart, so a pass below is not a near-miss.
#[test]
fn the_oracle_tells_shifts_apart() {
    let t = tiles();
    for a in 0..=32 {
        for b in 0..a {
            assert_ne!(expected(&t, a, &pair), expected(&t, b, &pair), "{a} vs {b}");
        }
    }
}

#[test]
fn config_runs_shift_rows_exactly() {
    check_path(Path::Config);
}

#[test]
fn counter_runs_shift_rows_exactly() {
    check_path(Path::Adc);
}

#[test]
fn retired_counter_runs_shift_rows_exactly() {
    check_path(Path::AdcRetired);
}

/// A sequence's first tile row reads the carried state's rows: kernel 4 at dilation 1 carries 3,
/// at dilation 3 carries 9.
#[test]
fn carried_state_rows_lead_the_first_tile() {
    let t = tiles();
    let image = window_image(&t);
    let (c3, c9) = (carried(3), carried(9));
    let cases: Vec<(usize, Source<'_>)> =
        vec![(1, &c3), (2, &c3), (3, &c3), (3, &c9), (6, &c9), (9, &c9)];
    for path in [Path::Config, Path::Adc] {
        harness::in_device(|dev| {
            let got = shifted_on(dev, path, &cases, &image);
            for (i, &(s, src)) in cases.iter().enumerate() {
                let want = expected(&t, s, src);
                if let Some((d, g, w)) = first_mismatch(&got[i], &want) {
                    panic!("{path:?}, carried, shift {s}: datum {d} is {g:#010x}, want {w:#010x}");
                }
            }
        });
    }
}

/// Negative controls: the result of shift `s` fails the oracle of `s + 1` and of a stale (zero)
/// shift, and runs aimed without `Z` (every run from the previous tile) fail their own oracle.
#[test]
fn wrong_shifts_and_unaimed_runs_are_caught() {
    let t = tiles();
    let image = window_image(&t);
    let cases: Vec<(usize, Source<'_>)> = vec![(1, &pair), (3, &pair), (9, &pair)];
    harness::in_device(|dev| {
        let got = shifted_on(dev, Path::Adc, &cases, &image);
        for (i, &(s, src)) in cases.iter().enumerate() {
            assert_eq!(got[i], expected(&t, s, src));
            assert_ne!(
                got[i],
                expected(&t, s + 1, src),
                "shift {s} passes {}",
                s + 1
            );
            assert_ne!(got[i], expected(&t, 0, src), "shift {s} passes a stale 0");
        }
        let mutant = shifted_on(dev, Path::AdcNoZ, &cases, &image);
        for (i, &(s, src)) in cases.iter().enumerate() {
            assert_ne!(
                mutant[i],
                expected(&t, s, src),
                "Z ignored still passes {s}"
            );
        }
    });
}

/// What a shift costs unpacker 0 on the card, a tile, against a plain whole-tile unpack:
/// `MEASURE conv_shift <variant>` lines with words, push and retire cycles, and cycles a tile.
/// Each variant's last tiles are packed and checked bit for bit, so a fast wrong path fails (after
/// every variant has been timed).
#[cfg(all(feature = "silicon", feature = "profile"))]
#[test]
#[ignore = "card timing probe: cargo xtask silicon --profile --include-ignored"]
fn silicon_shift_cost() {
    use tt_isa::mailbox::trace as ev;
    const N: u32 = 16;
    let t = tiles();
    let image = window_image(&t);
    let span = |trace: &[tt_device::trace::TraceEvent]| {
        let mut s = [0u64; 3];
        for e in trace {
            let (src, what) = ev::split(e.token);
            if src == 0 && (1..=3).contains(&what) {
                s[what as usize - 1] = e.cycles;
            }
        }
        (s[1].saturating_sub(s[0]), s[2].saturating_sub(s[1]))
    };
    // (name, path, shifts a tile, replayed): each tile's taps go to slots 0..taps.
    let variants: [(&str, Path, &[usize], bool); 9] = [
        ("whole", Path::Config, &[0], false),
        ("whole_adc", Path::Adc, &[0], false),
        ("cfg_s1", Path::Config, &[1], false),
        ("adc_s1", Path::Adc, &[1], false),
        ("adc_s1_retired", Path::AdcRetired, &[1], false),
        ("adc_s1_replay", Path::Adc, &[1], true),
        ("cfg_k4_d1", Path::Config, &[0, 1, 2, 3], false),
        ("adc_k4_d1", Path::Adc, &[0, 1, 2, 3], false),
        ("adc_k4_d3", Path::Adc, &[0, 3, 6, 9], false),
    ];
    harness::in_device(|dev| {
        let mut wrong = Vec::new();
        for (name, path, shifts, replayed) in variants {
            let taps: Vec<(u32, Vec<RunSpec>)> = shifts
                .iter()
                .enumerate()
                .map(|(j, &s)| (j as u32, runs(s, &pair)))
                .collect();
            let mut unpack = setup(path);
            let body: Vec<Instruction> = taps
                .iter()
                .flat_map(|(slot, rs)| {
                    rs.iter()
                        .flat_map(|&r| run_words(path, r, slot * SLOT_ROWS))
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut pushed = 0;
            if replayed {
                tt_isa::frontend::record(0, &body, true, &mut unpack).unwrap();
                for _ in 1..N {
                    unpack.push(tt_isa::frontend::replay(0, body.len()).unwrap());
                }
                pushed += 1 + body.len() + (N as usize - 1);
            } else {
                for _ in 0..N {
                    unpack.extend(body.iter().copied());
                }
                pushed += body.len() * N as usize;
            }
            unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
            unpack.extend(clear_unpacker0_adcs());
            let pack = pack_program(taps.len() as u32);
            let bytes = taps.len() * TILE_BYTES as usize;
            let sentinel = vec![0xA5u8; bytes];
            let out = harness::run(
                dev,
                &Run::roles(Roles {
                    unpack: &unpack,
                    math: &[],
                    pack: &pack,
                })
                .stage(&[(WINDOW_AT, &image), (OUT, &sentinel)])
                .read_back(&[(OUT, bytes)])
                .dump_rows(0)
                .traced(),
            );
            let got = words(&out.l1[0]);
            let mut bits = "bits exact";
            for (j, &s) in shifts.iter().enumerate() {
                let want = expected(&t, s, &pair);
                let tile = &got[j * TILE_DATUMS as usize..][..TILE_DATUMS as usize];
                if let Some((d, g, w)) = first_mismatch(tile, &want) {
                    bits = "BITS WRONG";
                    wrong.push(format!(
                        "{name}: shift {s}: datum {d} is {g:#010x}, want {w:#010x}"
                    ));
                }
            }
            let (push, retire) = span(&out.trace);
            let runs_a_tile: usize = taps.iter().map(|(_, rs)| rs.len()).sum();
            println!(
                "MEASURE conv_shift {name}: {N} output tiles, {runs_a_tile} runs and {} words a tile \
                 ({pushed} pushed), push {push} cycles, retire +{retire}, {:.1} cycles a tile, {bits}",
                body.len(),
                (push + retire) as f64 / N as f64
            );
        }
        // Every variant is timed before a wrong one fails the test.
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}
