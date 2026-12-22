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
    bfp::BfpFormat,
    hyper_boundary::{Boundary, MixAsk},
    kind,
    matmul::{Fidelity, SrcRoute},
    session::{Session, TileChoice},
    tensor::BlockStream,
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
    /// A stream's columns.
    h: usize,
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
    inputs_of(rows, H, seed)
}

fn inputs_of(rows: usize, h: usize, seed: u64) -> Inputs {
    Inputs {
        rows,
        h,
        x: with_specials(seed, rows, S * h),
        y: with_specials(seed + 1, rows, h),
        w: data(seed + 2, rows * S, false),
        scale: data(seed + 3, S * h, false),
    }
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

/// The composition on the device: `(x', xn)`.
fn composed(s: &mut Session<Transport<'_>>, i: &Inputs) -> (Vec<u32>, Vec<u32>) {
    let (r, h) = (i.rows, i.h);
    let y = s.upload(&floats(&i.y), r, h).unwrap();
    let mut written = vec![0u32; r * S * h];
    for st in 0..S {
        let col: Vec<u32> = (0..r).map(|row| i.w[row * S + st]).collect();
        let ws = s.upload(&floats(&col), r, 1).unwrap();
        let xs: Vec<u32> = (0..r)
            .flat_map(|row| i.x[row * S * h + st * h..][..h].to_vec())
            .collect();
        let xs = s.upload(&floats(&xs), r, h).unwrap();
        let inj = s.eltwise(eltwise(kind::MUL), &y, Some(&ws)).unwrap();
        let sum = s.eltwise(eltwise(kind::ADD), &xs, Some(&inj)).unwrap();
        let sum = bits(s.download(&sum).unwrap());
        for row in 0..r {
            written[row * S * h + st * h..][..h].copy_from_slice(&sum[row * h..][..h]);
        }
    }
    let x = s.upload(&floats(&written), r, S * h).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * h).unwrap();
    let xn = s
        .rms_norm_grouped_as(&x, Some(&scale), h, EPS, Elem::F32)
        .unwrap();
    (written, bits(s.download(&xn).unwrap()))
}

/// The boundary as one op, `None` where the session holds no group of `k`.
fn fused(s: &mut Session<Transport<'_>>, i: &Inputs, k: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let (r, h) = (i.rows, i.h);
    let x = s.upload(&floats(&i.x), r, S * h).unwrap();
    let y = s.upload(&floats(&i.y), r, h).unwrap();
    let w = s.upload(&floats(&i.w), r, S).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * h).unwrap();
    let b = Boundary {
        x: &x,
        y: &y,
        w: &w,
        scale: &scale,
        eps: EPS,
    };
    let out = s.hyper_boundary(&b, k, None).unwrap()?;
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

/// The most units any grid column of the session holds: the largest group it can place.
fn tallest_column(s: &Session<Transport<'_>>) -> usize {
    let mut by: std::collections::BTreeMap<u8, usize> = Default::default();
    for t in s.tiles() {
        *by.entry(t.x()).or_default() += 1;
    }
    by.into_values().max().unwrap_or(0)
}

/// A session of fewer units makes shorter columns (which units a count picks is the session's:
/// ttsim and a card pick differently, so the expectation is read from the session's own units):
/// a group one unit taller than its tallest column places nothing (`None`: the caller composes),
/// and a group as tall as it places and keeps the composition's bits.
#[test]
fn a_shorter_grid_places_fewer_groups_or_none() {
    for (units, rows, seed) in [(14, 32, 4), (36, 64, 5)] {
        with_session(units, |s| {
            let i = inputs(rows, seed);
            let tall = tallest_column(s);
            assert!(
                tall < 10,
                "{units} units: a column of {tall} is the whole grid's"
            );
            assert!(
                fused(s, &i, tall + 1).is_none(),
                "{units} units, no column of {}",
                tall + 1
            );
            if tall >= 2 {
                let (x, xn) = composed(s, &i);
                let (fx, fxn) = fused(s, &i, tall).expect("a column of `tall`");
                assert_eq!(first_difference(&fx, &x), None, "{units} units, k {tall}");
                assert_eq!(first_difference(&fxn, &xn), None, "{units} units, k {tall}");
            }
        });
    }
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

/// What a traced boundary was timed at.
struct Timed {
    /// The median replay, host-timed, us.
    host_us: f64,
    /// Per op of the trace: its median span on the card, us; and per unit its median work and the
    /// math role's pushing in it, us (the profile mode; empty without the `profile` feature).
    spans: Vec<f64>,
    units: Vec<Vec<(usize, f64, f64)>>,
    whats: Vec<String>,
}

/// Capture `ops` as a trace, replay it, and time it: the median of `replays` host-timed replays,
/// then (with the `profile` feature, on silicon) the profile mode over as many again.
fn time_trace<O>(
    s: &mut Session<Transport<'_>>,
    replays: usize,
    ops: impl FnOnce(&mut Session<Transport<'_>>) -> O,
) -> (O, Timed) {
    s.begin_trace().unwrap();
    let out = ops(s);
    let id = s.end_trace().unwrap();
    for _ in 0..2 {
        s.replay(id).unwrap();
    }
    s.sync().unwrap();
    let mut host = Vec::new();
    for _ in 0..replays {
        let t = std::time::Instant::now();
        s.replay(id).unwrap();
        s.sync().unwrap();
        host.push(t.elapsed().as_secs_f64() * 1e6);
    }
    host.sort_by(f64::total_cmp);
    #[cfg_attr(not(all(feature = "silicon", feature = "profile")), allow(unused_mut))]
    let mut timed = Timed {
        host_us: host[host.len() / 2],
        spans: Vec::new(),
        units: Vec::new(),
        whats: Vec::new(),
    };
    #[cfg(all(feature = "silicon", feature = "profile"))]
    {
        use tt_kernels::profile_mode::ProfileOptions;
        s.profile_mode(Some(ProfileOptions::default())).unwrap();
        for _ in 0..replays {
            s.replay(id).unwrap();
        }
        let report = s.profile_mode(None).unwrap().expect("a report");
        let t = &report.traces[&id.raw()];
        let us = |c: u64| c as f64 / report.ticks_per_us;
        for (k, samples) in t.samples.iter().enumerate() {
            let mut spans: Vec<u64> = samples.iter().map(|o| o.span).collect();
            spans.sort_unstable();
            timed
                .spans
                .push(spans.get(spans.len() / 2).map_or(f64::NAN, |&c| us(c)));
            timed.whats.push(t.ops[k].what.to_string());
        }
        for per_op in t.unit_medians() {
            timed.units.push(
                per_op
                    .iter()
                    .map(|m| (m.unit as usize, us(m.work), us(m.push)))
                    .collect(),
            );
        }
    }
    // Leave the trace's outputs to the caller: the trace itself is let go.
    s.release_trace(id).unwrap();
    (out, timed)
}

/// The boundary traced and replayed: bits as the eager composition's after the replays; timed.
fn traced_boundary(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    k: usize,
    want: &(Vec<u32>, Vec<u32>),
    replays: usize,
) -> Option<Timed> {
    let (r, h) = (i.rows, i.h);
    let x = s.upload(&floats(&i.x), r, S * h).unwrap();
    let y = s.upload(&floats(&i.y), r, h).unwrap();
    let w = s.upload(&floats(&i.w), r, S).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * h).unwrap();
    let b = Boundary {
        x: &x,
        y: &y,
        w: &w,
        scale: &scale,
        eps: EPS,
    };
    let (out, timed) = time_trace(s, replays, |s| s.hyper_boundary(&b, k, None).unwrap());
    let out = out?;
    let (fx, fxn) = (
        bits(s.download(&out.x).unwrap()),
        bits(s.download(&out.xn).unwrap()),
    );
    assert_eq!(first_difference(&fx, &want.0), None, "x' replayed, k {k}");
    assert_eq!(first_difference(&fxn, &want.1), None, "xn replayed, k {k}");
    for t in [x, y, w, scale, out.x, out.xn] {
        s.free(t).unwrap();
    }
    Some(timed)
}

/// The composition's separate ops for the same rows, traced: each stream's `y w_s` and
/// `x_s + y w_s`, then the grouped norm of `x'` (as uploaded: the composition's `cat` is not
/// timed here).
fn traced_composition(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    written: &[u32],
    replays: usize,
) -> Timed {
    let (r, h) = (i.rows, i.h);
    let y = s.upload(&floats(&i.y), r, h).unwrap();
    let mut held = Vec::new();
    for st in 0..S {
        let col: Vec<u32> = (0..r).map(|row| i.w[row * S + st]).collect();
        let xs: Vec<u32> = (0..r)
            .flat_map(|row| i.x[row * S * h + st * h..][..h].to_vec())
            .collect();
        held.push((
            s.upload(&floats(&col), r, 1).unwrap(),
            s.upload(&floats(&xs), r, h).unwrap(),
        ));
    }
    let x = s.upload(&floats(written), r, S * h).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * h).unwrap();
    let (outs, timed) = time_trace(s, replays, |s| {
        let mut outs = Vec::new();
        for (ws, xs) in &held {
            let inj = s.eltwise(eltwise(kind::MUL), &y, Some(ws)).unwrap();
            outs.push(s.eltwise(eltwise(kind::ADD), xs, Some(&inj)).unwrap());
            outs.push(inj);
        }
        outs.push(
            s.rms_norm_grouped_as(&x, Some(&scale), h, EPS, Elem::F32)
                .unwrap(),
        );
        outs
    });
    for t in outs.into_iter().chain([y, x, scale]) {
        s.free(t).unwrap();
    }
    for (a, b) in held {
        s.free(a).unwrap();
        s.free(b).unwrap();
    }
    timed
}

/// Replayed from a trace, the boundary keeps the composition's bits (the credit words it uses
/// come back to zero each replay), at k 3, 4 and 5.
#[test]
fn a_traced_boundary_replays_the_compositions_bits() {
    with_session(120, |s| {
        let i = inputs(64, 7);
        let want = composed(s, &i);
        for k in [3, 4, 5] {
            traced_boundary(s, &i, k, &want, 3).expect("a group of k on the full grid");
        }
    });
}

/// M2 (the write and the norm) at the model's width and a 1,024-row chunk, k 3, 4 and 5, against
/// the composition's separate ops for the same rows: each wave's span and each member's work on
/// the card (the profile mode, `--profile`), so the SFPU's rate a tile is measured before the
/// products are built (prediction and stop line: the session's hyper-boundary notes).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing at the model's width: silicon, under --profile"
)]
fn timing_the_write_and_the_norm_at_the_models_width() {
    const ROWS: usize = 1024;
    const WIDTH: usize = 2048;
    const REPLAYS: usize = 7;
    with_session(120, |s| {
        let i = inputs_of(ROWS, WIDTH, 11);
        let want = composed(s, &i);
        let base = traced_composition(s, &i, &want.0, REPLAYS);
        println!(
            "MEASURE step394 composition: host {:.1} us a replay; device spans {:.1} us summed",
            base.host_us,
            base.spans.iter().sum::<f64>()
        );
        for (n, span) in base.spans.iter().enumerate() {
            let busiest = base.units.get(n).and_then(|u| {
                u.iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|&(_, w, p)| (w, p))
            });
            println!(
                "MEASURE step394 composition op {n} ({}): span {span:.1} us, busiest unit work / push {busiest:?} us",
                base.whats[n]
            );
        }
        let tiles: Vec<(u8, u8)> = s.tiles().iter().map(|t| (t.x(), t.y())).collect();
        let tps = WIDTH / 32;
        for k in [3, 4, 5] {
            let p = tt_kernels::hyper_boundary::place(&tiles, k, ROWS / 32).expect("placed");
            let bl = tt_kernels::hyper_boundary::blocks(tps, k);
            let t = traced_boundary(s, &i, k, &want, REPLAYS).expect("placed");
            println!(
                "MEASURE step394 k {k}: {} groups, {} waves; host {:.1} us a replay; device spans {:.1} us summed",
                p.groups.len(),
                p.waves(),
                t.host_us,
                t.spans.iter().sum::<f64>()
            );
            let member = |u: usize| p.groups.iter().find_map(|g| g.iter().position(|&v| v == u));
            for (wave, span) in t.spans.iter().enumerate() {
                println!("MEASURE step394 k {k} wave {wave}: span {span:.1} us");
                for (c, blk) in bl.iter().enumerate() {
                    let of: Vec<(f64, f64)> = t.units[wave]
                        .iter()
                        .filter(|&&(u, _, _)| member(u) == Some(c))
                        .map(|&(_, w, p)| (w, p))
                        .collect();
                    if of.is_empty() {
                        continue;
                    }
                    let most = of.iter().map(|o| o.0).fold(0.0, f64::max);
                    let mean = of.iter().map(|o| o.0).sum::<f64>() / of.len() as f64;
                    let push = of.iter().map(|o| o.1).fold(0.0, f64::max);
                    let n = S * blk.len();
                    println!(
                        "MEASURE step394 k {k} wave {wave} member {c}: {} units, {n} tiles; work max {most:.1} mean {mean:.1} us, push max {push:.1} us; {:.0} ns a tile of work",
                        of.len(),
                        most * 1e3 / n as f64
                    );
                }
            }
            let device: f64 = t.spans.iter().sum();
            // The stop line (filed before the run): the region's SFPU ~1.7x M2's, plus products
            // and syncs ~0.12 ms.
            if k == 3 && !t.spans.is_empty() {
                let region = 1.7 * device / 1e3 + 0.12;
                println!(
                    "VERDICT step394 k 3: M2 {device:.1} us -> region ~{region:.2} ms against the 1.46 ms kill: {}",
                    if region > 1.46 { "STOP before M3-M4" } else { "go" }
                );
            }
        }
    });
}

/// The read's low rank and its injection's columns at the gate's width.
const R: usize = 256;

/// `down` (`[S H, R]`) and `inject` (`[S H, S]`) as stored BFP8 weights, and their values.
fn mix_weights(
    s: &mut Session<Transport<'_>>,
    h: usize,
    seed: u64,
) -> [tt_kernels::tensor::DramTensor; 2] {
    let small = |seed, n| -> Vec<f32> {
        floats(&data(seed, n, false))
            .into_iter()
            .map(|v| v / 64.0)
            .collect()
    };
    [
        s.upload_bfp(&small(seed, S * h * R), S * h, R, BfpFormat::Bfp8)
            .unwrap(),
        s.upload_bfp(&small(seed + 1, S * h * S), S * h, S, BfpFormat::Bfp8)
            .unwrap(),
    ]
}

/// The composition's products over its `xn`: `(xn @ down, xn @ inject)`.
fn composed_products(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    xn: &[u32],
    w: &[tt_kernels::tensor::DramTensor; 2],
) -> (Vec<u32>, Vec<u32>) {
    let xn = s.upload(&floats(xn), i.rows, S * i.h).unwrap();
    let mut out = Vec::new();
    for w in w {
        let p = s
            .matmul_dram(
                &xn,
                false,
                w,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET,
            )
            .unwrap();
        out.push(bits(s.download(&p).unwrap()));
    }
    let inj = out.pop().unwrap();
    (out.pop().unwrap(), inj)
}

const BUDGET: u64 = 400_000_000;

/// The boundary with its products: `(x', xn, low, injected)`.
fn fused_products(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    k: usize,
    w: &[tt_kernels::tensor::DramTensor; 2],
) -> Option<[Vec<u32>; 4]> {
    let (r, h) = (i.rows, i.h);
    let x = s.upload(&floats(&i.x), r, S * h).unwrap();
    let y = s.upload(&floats(&i.y), r, h).unwrap();
    let wt = s.upload(&floats(&i.w), r, S).unwrap();
    let scale = s.upload(&floats(&i.scale), 1, S * h).unwrap();
    let b = Boundary {
        x: &x,
        y: &y,
        w: &wt,
        scale: &scale,
        eps: EPS,
    };
    let mix = MixAsk {
        down: &w[0],
        inject: Some(&w[1]),
        route: SrcRoute::Tf32FromFp32,
        fidelity: Fidelity::HiFi4,
    };
    let out = s.hyper_boundary(&b, k, Some(mix)).unwrap()?;
    let mut get = |t: &tt_kernels::tensor::DramTensor| bits(s.download(t).unwrap());
    Some([
        get(&out.x),
        get(&out.xn),
        get(out.low.as_ref().unwrap()),
        get(out.injected.as_ref().unwrap()),
    ])
}

/// `xn @ down` and `xn @ inject` with each member's `A` read from its group's L1 are the
/// session's own products' bits, at the `K` chunk the session's product takes: two chunks (a
/// block fixed at `K` 8 and at 16 tiles), groups of 3 and 5, whole and ragged tile rows.
/// Negative control: the members' products in chunks of another `K` differ.
#[test]
fn the_products_are_the_compositions_bits() {
    with_session(120, |s| {
        let w = mix_weights(s, H, 21);
        for (rows, k, kq, seed) in [(64, 3, 8, 22), (40, 3, 16, 23), (64, 5, 8, 24)] {
            s.set_block_stream(BlockStream::Fixed([2, kq, 4]));
            let i = inputs(rows, seed);
            let (x, xn) = composed(s, &i);
            let (low, inj) = composed_products(s, &i, &xn, &w);
            let [fx, fxn, flow, finj] = fused_products(s, &i, k, &w).expect("placed");
            assert_eq!(first_difference(&fx, &x), None, "x' at {rows} rows, k {k}");
            assert_eq!(
                first_difference(&fxn, &xn),
                None,
                "xn at {rows} rows, k {k}"
            );
            assert_eq!(
                first_difference(&flow, &low),
                None,
                "xn @ down at {rows} rows, k {k}, K chunk {kq}"
            );
            assert_eq!(
                first_difference(&finj, &inj),
                None,
                "xn @ inject at {rows} rows, k {k}, K chunk {kq}"
            );
        }
        // Negative control: each member's copies of `A` from the wrong holder.
        s.set_block_stream(BlockStream::Fixed([2, 8, 4]));
        let i = inputs(64, 25);
        let (_, xn) = composed(s, &i);
        let (low, inj) = composed_products(s, &i, &xn, &w);
        tt_kernels::hyper_boundary::probe_swap_holders(true);
        let swapped = fused_products(s, &i, 3, &w);
        tt_kernels::hyper_boundary::probe_swap_holders(false);
        let [_, _, flow, finj] = swapped.unwrap();
        assert!(
            first_difference(&flow, &low).is_some() && first_difference(&finj, &inj).is_some(),
            "copies of `A` from the wrong holders"
        );
        // What a `K` chunk other than the product's does: printed, not asserted (on ttsim the
        // FP32 partials reload exactly and chunks of 16 give chunks of 8's bits).
        tt_kernels::hyper_boundary::probe_k_chunk(16);
        let other = fused_products(s, &i, 3, &w);
        tt_kernels::hyper_boundary::probe_k_chunk(0);
        let [_, _, flow, _] = other.unwrap();
        println!(
            "MEASURE step394 products in K chunks of 16 against the product's 8: first difference {:?}",
            first_difference(&flow, &low)
        );
        s.set_block_stream(BlockStream::Auto);
    });
}
