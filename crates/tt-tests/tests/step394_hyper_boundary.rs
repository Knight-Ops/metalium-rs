//! A hyper-connection boundary as one launch a unit (`tt_kernels::hyper_boundary`,
//! `Session::hyper_boundary`; L1 dataflow plan Phase 4.0): groups of `k` units down the grid's
//! columns, each unit a tile row's column block of every stream, the norm's statistic handed down
//! the group.
//!
//! The claims, so far the write and the norm (`x' = x + cat_s(y w_s)`, `xn = norm_s(x') (1 + g)`):
//! - **Bit for bit the composition:** the device's own separate ops -- each stream's `y * w_s`
//!   and `x_s + y w_s` (`Session::eltwise`), then the grouped norm (`rms_norm_grouped_as`) --
//!   over inputs with signed zeros, subnormals, infinities and NaNs in their first rows; whole
//!   and ragged tile rows; groups of 3, 4 and 5 (blocks of a stream unequal at 3 and 5).
//! - **The grid is the session's:** a session whose columns are shorter than `k` places nothing
//!   (`None`: the caller composes), a shorter one fewer groups.
//!
//! **Negative control:** the statistic handed down a group in reverse order
//! (`hyper_boundary::probe_reverse_chain`) sums in another order: the norm then differs.
use tt_kernels::{
    hyper_boundary::Boundary,
    kind,
    session::{Session, TileChoice},
    tensor::{Elem, Eltwise},
};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_session(tiles: usize, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    if let Err(e) = fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(tiles),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(tiles),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Raw FP32 patterns: the specials every few datums, distinct normals of both signs elsewhere.
fn data(seed: u64, n: usize, specials: bool) -> Vec<u32> {
    const SPECIALS: [u32; 14] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0xffc5_4321,
        0x7f81_2345,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x0080_0000,
        0x3f80_0000,
        0xbf80_0000,
    ];
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if specials && i % 13 == 5 {
                SPECIALS[(x % SPECIALS.len() as u64) as usize]
            } else {
                // Magnitudes 2^-4..2^4, so sums and sigmoids see every regime.
                let sign = ((x >> 40) & 1) as u32;
                let exp = 123 + (x >> 41) as u32 % 9;
                (sign << 31) | (exp << 23) | (x as u32 & 0x7f_ffff)
            }
        })
        .collect()
}

fn floats(b: &[u32]) -> Vec<f32> {
    b.iter().map(|&w| f32::from_bits(w)).collect()
}

const S: usize = 4;
const H: usize = 256;
const EPS: f32 = 1e-6;

fn eltwise(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

struct Inputs {
    rows: usize,
    x: Vec<u32>,
    y: Vec<u32>,
    w: Vec<u32>,
    scale: Vec<u32>,
}

/// Specials only in the first rows of `x` and `y`: a row with an infinity or a NaN has a
/// statistic that hides every other datum's (and the order of its sums).
const SPECIAL_ROWS: usize = 3;

fn with_specials(seed: u64, rows: usize, cols: usize) -> Vec<u32> {
    let mut v = data(seed, rows * cols, false);
    let n = SPECIAL_ROWS.min(rows) * cols;
    v[..n].copy_from_slice(&data(seed + 100, n, true));
    v
}

fn inputs(rows: usize, seed: u64) -> Inputs {
    Inputs {
        rows,
        x: with_specials(seed, rows, S * H),
        y: with_specials(seed + 1, rows, H),
        w: data(seed + 2, rows * S, false),
        scale: data(seed + 3, S * H, false),
    }
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

/// The composition on the device: `(x', xn)`.
fn composed(s: &mut Session<Transport<'_>>, i: &Inputs) -> (Vec<u32>, Vec<u32>) {
    let r = i.rows;
    let y = s.upload(&floats(&i.y), r, H).unwrap();
    let mut written = vec![0u32; r * S * H];
    for st in 0..S {
        let col: Vec<u32> = (0..r).map(|row| i.w[row * S + st]).collect();
        let ws = s.upload(&floats(&col), r, 1).unwrap();
        let xs: Vec<u32> = (0..r)
            .flat_map(|row| i.x[row * S * H + st * H..][..H].to_vec())
            .collect();
        let xs = s.upload(&floats(&xs), r, H).unwrap();
        let inj = s.eltwise(eltwise(kind::MUL), &y, Some(&ws)).unwrap();
        let sum = s.eltwise(eltwise(kind::ADD), &xs, Some(&inj)).unwrap();
        let sum = bits(s.download(&sum).unwrap());
        for row in 0..r {
            written[row * S * H + st * H..][..H].copy_from_slice(&sum[row * H..][..H]);
        }
    }
    let x = s.upload(&floats(&written), r, S * H).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * H).unwrap();
    let xn = s
        .rms_norm_grouped_as(&x, Some(&scale), H, EPS, Elem::F32)
        .unwrap();
    (written, bits(s.download(&xn).unwrap()))
}

/// The boundary as one op, `None` where the session holds no group of `k`.
fn fused(s: &mut Session<Transport<'_>>, i: &Inputs, k: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let r = i.rows;
    let x = s.upload(&floats(&i.x), r, S * H).unwrap();
    let y = s.upload(&floats(&i.y), r, H).unwrap();
    let w = s.upload(&floats(&i.w), r, S).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * H).unwrap();
    let b = Boundary {
        x: &x,
        y: &y,
        w: &w,
        scale: &scale,
        eps: EPS,
    };
    let out = s.hyper_boundary(&b, k).unwrap()?;
    Some((
        bits(s.download(&out.x).unwrap()),
        bits(s.download(&out.xn).unwrap()),
    ))
}

fn first_difference(a: &[u32], b: &[u32]) -> Option<(usize, u32, u32)> {
    a.iter()
        .zip(b)
        .enumerate()
        .find(|(_, (p, q))| p != q)
        .map(|(n, (p, q))| (n, *p, *q))
}

#[test]
fn the_write_and_the_norm_are_the_compositions_bits() {
    with_session(120, |s| {
        for (rows, k, seed) in [(64, 4, 1), (40, 3, 2), (32, 5, 3)] {
            let i = inputs(rows, seed);
            let (x, xn) = composed(s, &i);
            let (fx, fxn) = fused(s, &i, k).expect("a group of k on the full grid");
            assert_eq!(first_difference(&fx, &x), None, "x' at {rows} rows, k {k}");
            assert_eq!(
                first_difference(&fxn, &xn),
                None,
                "xn at {rows} rows, k {k}"
            );
        }
    });
}

/// A session whose units make shorter columns: one row of units has no column of 2, three rows
/// none of 4 but every column 3.
#[test]
fn a_shorter_grid_places_fewer_groups_or_none() {
    with_session(14, |s| {
        let i = inputs(32, 4);
        assert!(fused(s, &i, 2).is_none(), "one unit a column");
    });
    with_session(36, |s| {
        let i = inputs(64, 5);
        assert!(fused(s, &i, 4).is_none(), "three units a column");
        let (x, xn) = composed(s, &i);
        let (fx, fxn) = fused(s, &i, 3).expect("a column of 3");
        assert_eq!(first_difference(&fx, &x), None);
        assert_eq!(first_difference(&fxn, &xn), None);
    });
}

/// Negative control: the statistic handed down the group in reverse order sums the squares in
/// another order, so the norm is not the composition's (the write is).
#[test]
fn a_reversed_chain_is_not_the_composition() {
    with_session(120, |s| {
        let i = inputs(64, 6);
        let (x, xn) = composed(s, &i);
        tt_kernels::hyper_boundary::probe_reverse_chain(true);
        let fusedv = fused(s, &i, 4);
        tt_kernels::hyper_boundary::probe_reverse_chain(false);
        let (fx, fxn) = fusedv.unwrap();
        assert_eq!(first_difference(&fx, &x), None);
        assert!(
            first_difference(&fxn, &xn).is_some(),
            "a reversed chain's norm"
        );
    });
}
