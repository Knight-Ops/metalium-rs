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
        bits(s.download(out.xn.as_ref().unwrap()).unwrap()),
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
        bits(s.download(out.xn.as_ref().unwrap()).unwrap()),
    );
    assert_eq!(first_difference(&fx, &want.0), None, "x' replayed, k {k}");
    assert_eq!(first_difference(&fxn, &want.1), None, "xn replayed, k {k}");
    for t in [x, y, w, scale, out.x, out.xn.unwrap()] {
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
        up: None,
        route: SrcRoute::Tf32FromFp32,
        fidelity: Fidelity::HiFi4,
    };
    let out = s.hyper_boundary(&b, k, Some(mix)).unwrap()?;
    let mut get = |t: &tt_kernels::tensor::DramTensor| bits(s.download(t).unwrap());
    Some([
        get(&out.x),
        get(out.xn.as_ref().unwrap()),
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

/// The read's low rank in its gate: `low`'s row (`R_READ / 32` tiles) is held where the write's
/// `y` was, a block of a stream (3 tiles at `H` 256 in groups of 3, 2 in groups of 5).
const R_READ: usize = 64;

/// `down` (`[S H, R_READ]`), `inject` (`[S H, S]`) and `up` (`[R_READ, S H]`) as stored BFP8
/// weights.
fn read_weights(s: &mut Session<Transport<'_>>, seed: u64) -> [tt_kernels::tensor::DramTensor; 3] {
    weights_of(s, seed, H, R_READ)
}

/// `down` (`[S h, r]`), `inject` (`[S h, S]`) and `up` (`[r, S h]`), BFP8.
fn weights_of(
    s: &mut Session<Transport<'_>>,
    seed: u64,
    h: usize,
    r: usize,
) -> [tt_kernels::tensor::DramTensor; 3] {
    let small = |seed, n, by: f32| -> Vec<f32> {
        floats(&data(seed, n, false))
            .into_iter()
            .map(|v| v / by)
            .collect()
    };
    let w = S * h;
    [
        s.upload_bfp(&small(seed, w * r, 64.0), w, r, BfpFormat::Bfp8)
            .unwrap(),
        s.upload_bfp(&small(seed + 1, w * S, 64.0), w, S, BfpFormat::Bfp8)
            .unwrap(),
        s.upload_bfp(&small(seed + 2, r * w, 16.0), r, w, BfpFormat::Bfp8)
            .unwrap(),
    ]
}

fn op(kind: u32, scalar: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    }
}

/// The model's read (`qwen4::hyper::HyperConnection::read` from `SLICED_ROWS` rows) as the
/// device's separate ops over the composition's `xn`: `(mixed, weights)`.
fn composed_read(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    xn: &[u32],
    w: &[tt_kernels::tensor::DramTensor; 3],
) -> (Vec<u32>, Vec<u32>) {
    use tt_kernels::sfpu::ops::kind_sfpu;
    let (r, h) = (i.rows, i.h);
    let xn = s.upload(&floats(xn), r, S * h).unwrap();
    let product = |s: &mut Session<Transport<'_>>, a, b| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET,
        )
        .unwrap()
    };
    let low = product(s, &xn, &w[0]);
    // silu(low / S) as Burn's default composes it: x * sigmoid(x).
    let t = s
        .eltwise(op(kind_sfpu::DIV_SCALAR, S as f32), &low, None)
        .unwrap();
    let g = s.eltwise(op(kind_sfpu::SIGMOID, 0.0), &t, None).unwrap();
    let silu = s.eltwise(op(kind::MUL, 0.0), &t, Some(&g)).unwrap();
    let m = product(s, &silu, &w[2]);
    let m = s.eltwise(op(kind_sfpu::SIGMOID, 0.0), &m, None).unwrap();
    let gated = s.eltwise(op(kind::MUL, 0.0), &m, Some(&xn)).unwrap();
    // The fold of the streams' narrow slices (a narrow moves words: the host's copy is exact).
    let gated = bits(s.download(&gated).unwrap());
    let slice = |st: usize| -> Vec<u32> {
        (0..r)
            .flat_map(|row| gated[row * S * h + st * h..][..h].to_vec())
            .collect()
    };
    let mut sum = s.upload(&floats(&slice(0)), r, h).unwrap();
    for st in 1..S {
        let next = s.upload(&floats(&slice(st)), r, h).unwrap();
        sum = s.eltwise(op(kind::ADD, 0.0), &sum, Some(&next)).unwrap();
    }
    let mixed = s
        .eltwise(op(kind_sfpu::DIV_SCALAR, S as f32), &sum, None)
        .unwrap();
    let inj = product(s, &xn, &w[1]);
    let inj = s
        .eltwise(op(kind_sfpu::DIV_SCALAR, S as f32), &inj, None)
        .unwrap();
    let inj = s.eltwise(op(kind_sfpu::SIGMOID, 0.0), &inj, None).unwrap();
    let weights = s.eltwise(op(kind::MUL_SCALAR, 2.0), &inj, None).unwrap();
    (
        bits(s.download(&mixed).unwrap()),
        bits(s.download(&weights).unwrap()),
    )
}

/// The boundary with the whole read: `(x', mixed, weights)`, and whether it wrote `xn`.
fn fused_read(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    k: usize,
    w: &[tt_kernels::tensor::DramTensor; 3],
) -> Option<([Vec<u32>; 3], bool)> {
    fused_read_as(s, i, k, w, false)
}

/// [`fused_read`], `traced`: captured in a trace and replayed.
fn fused_read_as(
    s: &mut Session<Transport<'_>>,
    i: &Inputs,
    k: usize,
    w: &[tt_kernels::tensor::DramTensor; 3],
    traced: bool,
) -> Option<([Vec<u32>; 3], bool)> {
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
        up: Some(&w[2]),
        route: SrcRoute::Tf32FromFp32,
        fidelity: Fidelity::HiFi4,
    };
    let out = if traced {
        // Captured, replayed twice, and read after the replays (`time_trace`).
        time_trace(s, 2, |s| s.hyper_boundary(&b, k, Some(mix)).unwrap()).0?
    } else {
        s.hyper_boundary(&b, k, Some(mix)).unwrap()?
    };
    assert!(
        out.low.is_none() && out.injected.is_none() && out.gated.is_none(),
        "the read's intermediates given back"
    );
    let mut get = |t: &tt_kernels::tensor::DramTensor| bits(s.download(t).unwrap());
    Some((
        [
            get(&out.x),
            get(out.mixed.as_ref().unwrap()),
            get(out.weights.as_ref().unwrap()),
        ],
        out.xn.is_some(),
    ))
}

/// The boundary computing the read whole (`xn` kept in L1, `low` exchanged, `silu`, `up` a
/// member's blocks, the gate, the streams' mean in their order, the injection's weights) has the
/// composition's bits: `x'`, `mixed` and `weights`, groups of 3 and 5, whole and ragged rows,
/// with `xn` never written. Negative control: the streams summed last first differ.
#[test]
fn the_read_is_the_compositions_bits() {
    with_session(120, |s| {
        // A 2-D block for every product (at the gate's sizes `Auto` takes none, and the boundary
        // then composes): `K` in chunks of 2 tiles.
        s.set_block_stream(BlockStream::Fixed([2, 2, 4]));
        let w = read_weights(s, 31);
        for (rows, k, seed) in [(64, 3, 32), (40, 5, 33), (96, 3, 34)] {
            let i = inputs(rows, seed);
            let (x, xn) = composed(s, &i);
            let (mixed, weights) = composed_read(s, &i, &xn, &w);
            let ([fx, fmixed, fweights], wrote_xn) = fused_read(s, &i, k, &w).expect("placed");
            assert!(!wrote_xn, "xn stays in L1");
            assert_eq!(first_difference(&fx, &x), None, "x' at {rows} rows, k {k}");
            assert_eq!(
                first_difference(&fmixed, &mixed),
                None,
                "mixed at {rows} rows, k {k}"
            );
            assert_eq!(
                first_difference(&fweights, &weights),
                None,
                "weights at {rows} rows, k {k}"
            );
        }
        // A member's block in up's products of at most 2 columns (blocks of 3, 3 and 2 at
        // groups of 3), as the model's 22 are split where L1 holds no more: the same bits.
        let i = inputs(64, 36);
        let (x, xn) = composed(s, &i);
        let (mixed, weights) = composed_read(s, &i, &xn, &w);
        tt_kernels::hyper_boundary::probe_up_width(2);
        let split = fused_read(s, &i, 3, &w);
        tt_kernels::hyper_boundary::probe_up_width(0);
        let ([fx, fmixed, fweights], _) = split.expect("placed");
        assert_eq!(first_difference(&fx, &x), None, "x', up split");
        assert_eq!(first_difference(&fmixed, &mixed), None, "mixed, up split");
        assert_eq!(
            first_difference(&fweights, &weights),
            None,
            "weights, up split"
        );
        let i = inputs(64, 35);
        let (_, xn) = composed(s, &i);
        let (mixed, _) = composed_read(s, &i, &xn, &w);
        tt_kernels::hyper_boundary::probe_reverse_fold(true);
        let reversed = fused_read(s, &i, 3, &w);
        tt_kernels::hyper_boundary::probe_reverse_fold(false);
        let ([_, fmixed, _], _) = reversed.unwrap();
        assert!(
            first_difference(&fmixed, &mixed).is_some(),
            "the streams summed in another order"
        );
        s.set_block_stream(BlockStream::Auto);
    });
}

/// Qwen4-35B-A3B's boundary at a 1,024-row prefill chunk (4 streams of 2,048, a rank of 256,
/// BFP8 weights) with the `K` chunks the card chose for its products (run `1797950419`'s pinned
/// blocks: down's 16 tiles, up's 2), every wave lowered and none run: the op the card refused
/// ("matmul out, set 1 (91520 bytes) does not fit the 297664-byte L1 arena") lowers, groups of 3
/// and 5, and the session takes it. The claim behind it: at groups of 3 a member's whole block
/// of 22 columns does not fit up's output sets below the boundary's blocks, so up runs narrower
/// products (`hyper_boundary::up_width`).
#[test]
fn the_models_footprint_lowers() {
    const ROWS: usize = 1024;
    const H_MODEL: usize = 2048;
    const R_MODEL: usize = 256;
    with_session(120, |s| {
        let bfp8 = Elem::Packed(tt_isa::format::TileFormat::BFP8);
        let w = S * H_MODEL;
        let x = s.empty(ROWS, w, Elem::F32).unwrap();
        let y = s.empty(ROWS, H_MODEL, Elem::F32).unwrap();
        let wt = s.empty(ROWS, S, Elem::F32).unwrap();
        let scale = s.empty(1, w, Elem::F32).unwrap();
        let down = s.empty(w, R_MODEL, bfp8).unwrap();
        let inject = s.empty(w, S, bfp8).unwrap();
        let up = s.empty(R_MODEL, w, bfp8).unwrap();
        let low = s.empty(ROWS, R_MODEL, Elem::F32).unwrap();
        let b = Boundary {
            x: &x,
            y: &y,
            w: &wt,
            scale: &scale,
            eps: EPS,
        };
        let mix = || MixAsk {
            down: &down,
            inject: Some(&inject),
            up: Some(&up),
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
        };
        // Down's `K` chunk 16 (up's clamped to its 8 tiles), then up's 2: the card's two.
        for block in [[2, 16, 5], [9, 2, 9]] {
            s.set_block_stream(BlockStream::Fixed(block));
            for k in [3, 5] {
                let refused = s.hyper_boundary_refusal(&b, k, Some(&mix())).unwrap();
                assert_eq!(refused, None, "taken, groups of {k}, block {block:?}");
                let lowered = s.hyper_boundary_lowers(&b, k, Some(mix())).unwrap();
                assert_eq!(lowered, None, "lowered, groups of {k}, block {block:?}");
            }
        }
        // The card's refusal, on the host: a member's 22 columns at groups of 3 do not fit.
        let route = SrcRoute::edges(low.format(), up.format()).expect("a route");
        let width =
            tt_kernels::hyper_boundary::up_fits(&b, 3, &low, &up, 2, route, Fidelity::HiFi4)
                .unwrap()
                .expect("a width");
        eprintln!("up's products at groups of 3, K chunk 2: {width} of 22 columns");
        assert!(width < 22, "the whole block of 22 fits after all");
        s.set_block_stream(BlockStream::Auto);
    });
}

/// The read against its composition (`x'`, `mixed`, `weights`), eager and traced, at `rows` rows
/// of `h` a stream, a rank of `r`, groups of `k`, under each block of `blocks`.
fn read_agrees(rows: usize, h: usize, r: usize, ks: &[usize], blocks: &[[usize; 3]], seed: u64) {
    with_session(120, |s| {
        let w = weights_of(s, seed, h, r);
        let i = inputs_of(rows, h, seed + 1);
        for &block in blocks {
            s.set_block_stream(BlockStream::Fixed(block));
            let (x, xn) = composed(s, &i);
            let (mixed, weights) = composed_read(s, &i, &xn, &w);
            for &k in ks {
                for traced in [false, true] {
                    let what = format!(
                        "{rows} rows, h {h}, r {r}, k {k}, block {block:?}, traced {traced}"
                    );
                    let ([fx, fmixed, fweights], _) =
                        fused_read_as(s, &i, k, &w, traced).expect("placed");
                    let d = [
                        first_difference(&fx, &x),
                        first_difference(&fmixed, &mixed),
                        first_difference(&fweights, &weights),
                    ];
                    eprintln!("{what}: first differences x', mixed, weights {d:?}");
                    assert_eq!(d, [None, None, None], "{what}");
                }
            }
        }
        s.set_block_stream(BlockStream::Auto);
    });
}

/// The whole read captured once (seed `seeds[0]`'s inputs) and replayed on each seed's inputs,
/// copied into the captured inputs, against the eager composition of that seed: whether each
/// replay agrees (`x'`, `mixed`, `weights`). With `cut`, every unit's program cache is first cut
/// to that fraction (in hundredths) of the most program bytes the trace takes on a unit, so the
/// capture begins program segments and its replays copy programs back (as Qwen4's 4-layer
/// 1,024-row chunk trace does on the card).
fn read_replays(
    s: &mut Session<Transport<'_>>,
    seeds: &[u64],
    cut: Option<u64>,
) -> Vec<[Option<(usize, u32, u32)>; 3]> {
    s.set_block_stream(BlockStream::Fixed([2, 2, 4]));
    let w = read_weights(s, 31);
    let mut want = Vec::new();
    for &seed in seeds {
        let i = inputs(64, seed);
        let (x, xn) = composed(s, &i);
        let (mixed, weights) = composed_read(s, &i, &xn, &w);
        want.push([x, mixed, weights]);
    }
    let i0 = inputs(64, seeds[0]);
    let (r, h) = (i0.rows, i0.h);
    let up = |s: &mut Session<Transport<'_>>, i: &Inputs| {
        [
            s.upload(&floats(&i.x), r, S * h).unwrap(),
            s.upload(&floats(&i.y), r, h).unwrap(),
            s.upload(&floats(&i.w), r, S).unwrap(),
            s.upload(&floats(&i.scale), 1, S * h).unwrap(),
        ]
    };
    let ins = up(s, &i0);
    let capture = |s: &mut Session<Transport<'_>>| {
        let b = Boundary {
            x: &ins[0],
            y: &ins[1],
            w: &ins[2],
            scale: &ins[3],
            eps: EPS,
        };
        let mix = MixAsk {
            down: &w[0],
            inject: Some(&w[1]),
            up: Some(&w[2]),
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
        };
        s.begin_trace().unwrap();
        let out = s.hyper_boundary(&b, 3, Some(mix));
        let id = s.end_trace().unwrap();
        match out {
            Ok(out) => Ok((out.expect("placed"), id)),
            Err(e) => {
                s.release_trace(id).unwrap();
                Err(e)
            }
        }
    };
    if let Some(cut) = cut {
        let (out, id) = capture(s).unwrap();
        let most = s
            .trace_footprint(id)
            .unwrap()
            .into_iter()
            .flatten()
            .map(|f| f.program_bytes)
            .max()
            .unwrap();
        s.release_trace(id).unwrap();
        for t in out.tensors() {
            s.free(t.clone()).unwrap();
        }
        let bytes = (most * cut / 100).next_multiple_of(16);
        eprintln!("the trace's programs: at most {most} bytes a unit; the cache cut to {bytes}");
        s.limit_program_cache(bytes).unwrap();
    }
    let (out, id) = match capture(s) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("captured in the cut cache: refused, {e:?}");
            s.limit_program_cache(tt_isa::l1::PROGRAM_CACHE.len())
                .unwrap();
            s.set_block_stream(BlockStream::Auto);
            return Vec::new();
        }
    };
    let restores: u32 = s
        .trace_footprint(id)
        .unwrap()
        .into_iter()
        .flatten()
        .map(|f| f.stream_restores)
        .sum();
    eprintln!("the trace's stream copies programs {restores} times a replay");
    if cut.is_some() {
        assert!(restores > 0, "the cut cache's trace copies no program");
    }
    let mut got = Vec::new();
    for (n, &seed) in seeds.iter().enumerate() {
        // The first replay straight after the capture, on its inputs: nothing run between, so
        // the op that stored the trace may still be running on other units.
        if n > 0 {
            let fresh = up(s, &inputs(64, seed));
            for (from, to) in fresh.iter().zip(&ins) {
                s.copy_into(from, to).unwrap();
            }
        }
        s.replay(id).unwrap();
        let mut get = |t: &tt_kernels::tensor::DramTensor| bits(s.download(t).unwrap());
        let have = [
            get(&out.x),
            get(out.mixed.as_ref().unwrap()),
            get(out.weights.as_ref().unwrap()),
        ];
        got.push([0, 1, 2].map(|k| first_difference(&have[k], &want[n][k])));
    }
    s.release_trace(id).unwrap();
    s.limit_program_cache(tt_isa::l1::PROGRAM_CACHE.len())
        .unwrap();
    s.set_block_stream(BlockStream::Auto);
    got
}

/// Captured once and replayed on new inputs each time, the read keeps each input's composition's
/// bits: in the whole program cache, and in a cache cut to 60% of the trace's programs (program
/// segments, programs copied back during each replay).
#[test]
fn a_traced_read_replays_new_inputs_and_copied_programs() {
    with_session(120, |s| {
        let seeds = [101, 102, 103, 101];
        let whole = read_replays(s, &seeds, None);
        eprintln!("whole cache, replays against eager: {whole:?}");
        assert!(
            whole.iter().all(|d| d == &[None, None, None]),
            "whole cache"
        );
        let cut = read_replays(s, &seeds, Some(95));
        eprintln!("cache cut to 95%, replays against eager: {cut:?}");
        assert!(!cut.is_empty(), "the cut cache refused the capture");
        assert!(cut.iter().all(|d| d == &[None, None, None]), "cut to 95%");
    });
}

/// The negative control: the first replay's program copies queued before their units are ordered
/// after the op that stored the trace (`probe_unfenced_store`, the code before 2026-12-22) copy
/// back a program store not yet written, and a role runs words of zeros: the simulator stops the
/// child (`UndefinedBehavior: tensix_decode_and_execute: opcode=0x0`, measured), which exits with
/// status 1; a panic in it (a refusal) is not the expected failure.
#[test]
#[should_panic(expected = "the forked child exited with status 1")]
fn the_first_replay_unfenced_runs_programs_not_yet_stored() {
    with_session(120, |s| {
        tt_kernels::session::probe_unfenced_store(true);
        let cut = read_replays(s, &[101], Some(95));
        assert!(!cut.is_empty(), "the cut cache refused the capture");
        // Agreeing, it did not fail as the control expects: not the child's failure either.
        if cut.iter().all(|d| d == &[None, None, None]) {
            eprintln!("the unfenced first replay agreed: the control did not fail");
            std::process::exit(0);
        }
    });
}

/// The whole read, captured and replayed, keeps the composition's bits (the gate's sizes).
#[test]
fn a_traced_read_replays_the_compositions_bits() {
    read_agrees(64, H, R_READ, &[3, 5], &[[2, 2, 4]], 51);
}

/// The whole read over a 1,024-row chunk, every group of the grid busy at once (the gate's
/// width), eager and traced: the composition's bits.
#[test]
fn the_read_over_a_whole_chunk_is_the_compositions_bits() {
    read_agrees(1024, H, R_READ, &[3], &[[2, 2, 4]], 81);
}

/// The whole read at Qwen4's width (4 streams of 2,048, a rank of 256, BFP8) with the card's
/// `K` chunks (down's 16, up's 2: run `1797950419`'s pinned blocks), eager and traced: the
/// composition's bits.
#[test]
fn the_read_at_the_models_width_is_the_compositions_bits() {
    read_agrees(64, 2048, 256, &[3], &[[9, 2, 9], [2, 16, 5]], 61);
}

/// The model's write then read (`qwen4::hyper::write`, `HyperConnection::read` from 32 rows), as
/// Burn ops: `[x', mixed, weights]`.
#[allow(clippy::too_many_arguments)]
fn model_boundary<B: burn::tensor::backend::Backend>(
    x: burn::tensor::Tensor<B, 3>,
    y: burn::tensor::Tensor<B, 3>,
    w: burn::tensor::Tensor<B, 3>,
    scale: burn::tensor::Tensor<B, 1>,
    down: burn::tensor::Tensor<B, 2>,
    up: burn::tensor::Tensor<B, 2>,
    inject: burn::tensor::Tensor<B, 2>,
) -> [burn::tensor::Tensor<B, 3>; 3] {
    use burn::tensor::activation::{sigmoid, silu};
    use burn::tensor::Tensor;
    let streams = w.dims()[2];
    let hidden = x.dims()[2] / streams;
    let injection = (0..streams)
        .map(|i| y.clone() * w.clone().narrow(2, i, 1))
        .collect();
    let x = x + Tensor::cat(injection, 2);
    let xn = burn_tt::rms_norm_grouped(&x, &scale, hidden, EPS as f64).expect("the grouped norm");
    let m = silu(
        xn.clone()
            .matmul(down.unsqueeze())
            .div_scalar(streams as f64),
    );
    let m = sigmoid(m.matmul(up.unsqueeze()));
    let gated = m * xn.clone();
    let mixed = (1..streams)
        .fold(gated.clone().narrow(2, 0, hidden), |sum, i| {
            sum + gated.clone().narrow(2, i * hidden, hidden)
        })
        .div_scalar(streams as f64);
    let weights = sigmoid(xn.matmul(inject.unsqueeze()).div_scalar(streams as f64)).mul_scalar(2.0);
    [x, mixed, weights]
}

/// The boundary through Burn on `B`: `[x', mixed, weights]` bits, and whether it ran as one op.
fn burn_boundary<B>(
    d: &burn_tt::TtDevice,
    i: &Inputs,
    w: &[Vec<u32>; 3],
    k: usize,
    stored: burn_tt::storage::StorageFormat,
) -> ([Vec<u32>; 3], bool)
where
    B: burn::tensor::backend::Backend<Device = burn_tt::TtDevice>
        + burn_tt::storage::StorageBackend,
{
    use burn::tensor::{DType, Tensor, TensorData};
    use burn_tt::storage::TensorStorageExt;
    let t3 = |v: &[u32], shape: [usize; 3]| {
        Tensor::<B, 3>::from_data(TensorData::new(floats(v), shape), (d, DType::F32))
    };
    // The weights as the model stores them under its contract (BFP8 under the performance one).
    let t2 = |v: &[u32], shape: [usize; 2]| {
        Tensor::<B, 2>::from_data(TensorData::new(floats(v), shape), (d, DType::F32))
            .with_storage(stored)
    };
    let (r, h) = (i.rows, i.h);
    // The rank, from `down`'s length.
    let rank = w[0].len() / (S * h);
    let x = t3(&i.x, [1, r, S * h]);
    let y = t3(&i.y, [1, r, h]);
    let wt = t3(&i.w, [1, r, S]);
    let scale =
        Tensor::<B, 1>::from_data(TensorData::new(floats(&i.scale), [S * h]), (d, DType::F32));
    let down = t2(&w[0], [S * h, rank]);
    let inject = t2(&w[1], [S * h, S]);
    let up = t2(&w[2], [rank, S * h]);
    burn_tt::set_hyper_boundary(k);
    let before = burn_tt::hyper_boundary_count();
    let traffic = burn_tt::tensor_traffic();
    let out = match burn_tt::hyper_boundary(&x, &y, &wt, &scale, &down, &up, &inject, EPS as f64) {
        Some(out) => out,
        None => model_boundary(x, y, wt, scale, down, up, inject),
    };
    // Nothing between the host and the card but the inputs' first uploads (made lazily, at their
    // first use): no staged intermediate, nothing read back (on `Tt` the stream runs at the first
    // read, so this sees `TtBackend`'s).
    let moved = burn_tt::tensor_traffic() - traffic;
    let inputs = 4 * (r * S * h + r * h + r * S + S * h + 2 * S * h * rank + S * h * S) as u64;
    assert!(
        moved.downloads == 0 && moved.uploaded <= inputs,
        "the boundary moved {moved:?} (its inputs are {inputs} bytes)"
    );
    let get = |t: Tensor<B, 3>| {
        t.into_data()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<u32>>()
    };
    let [a, b, c] = out;
    let bits = [get(a), get(b), get(c)];
    // Counted where the op runs: on `Tt`, when the stream is read.
    let native = burn_tt::hyper_boundary_count() > before;
    burn_tt::set_hyper_boundary(0);
    (bits, native)
}

/// Through Burn (`burn_tt::hyper_boundary`, Qwen4's `HyperConnection::boundary`), on `TtBackend`
/// and on `Tt`'s fusion stream: one native op, the model's composition's bits (`x'`, `mixed`,
/// `weights`; F32 weights here). Off (`set_hyper_boundary(0)`) it is not taken.
#[test]
fn through_burn_the_boundary_is_the_models_composition() {
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(120)),
        budget: 1 << 40,
        ..tt_tests::burn_device::Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        // A 2-D block for every product, as the session gates pin it (`Auto` takes none here).
        burn_tt::set_block_stream(d, BlockStream::Fixed([2, 2, 4])).unwrap();
        let small = |seed, n, by: f32| -> Vec<u32> {
            floats(&data(seed, n, false))
                .into_iter()
                .map(|v| (v / by).to_bits())
                .collect()
        };
        let wd = S * H;
        let w = [
            small(41, wd * R_READ, 64.0),
            small(42, wd * S, 64.0),
            small(43, R_READ * wd, 16.0),
        ];
        use burn_tt::storage::StorageFormat;
        for (rows, seed, stored) in [
            (64, 44, StorageFormat::F32),
            (40, 45, StorageFormat::F32),
            // Qwen4's hyper matrices under the performance contract (`qwen4::storage_plan`).
            (64, 46, StorageFormat::Bfp8),
        ] {
            let i = inputs(rows, seed);
            let (want, composed) = burn_boundary::<burn_tt::TtBackend>(&d, &i, &w, 0, stored);
            assert!(!composed, "off: composed");
            let (plain, native) = burn_boundary::<burn_tt::TtBackend>(&d, &i, &w, 3, stored);
            println!("MEASURE step394 {}", burn_tt::hyper_boundary_report());
            assert!(
                native,
                "TtBackend at {rows} rows, {stored:?} weights: one op"
            );
            let (fused, native_fused) = burn_boundary::<burn_tt::Tt>(&d, &i, &w, 3, stored);
            assert!(
                native_fused,
                "Tt at {rows} rows, {stored:?} weights: one op"
            );
            for (n, what) in ["x'", "mixed", "weights"].iter().enumerate() {
                assert_eq!(
                    first_difference(&plain[n], &want[n]),
                    None,
                    "TtBackend {what} at {rows} rows"
                );
                assert_eq!(
                    first_difference(&fused[n], &want[n]),
                    None,
                    "Tt {what} at {rows} rows"
                );
            }
        }
    });
}

/// Through Burn at Qwen4's width (4 streams of 2,048, a rank of 256, BFP8-stored weights) with
/// the card's `K` chunks (up's 2, then down's 16), groups of 3: one op, the Burn composition's
/// bits, on `TtBackend` and on `Tt`'s fusion stream.
#[test]
fn through_burn_at_the_models_width() {
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(120)),
        budget: 1 << 40,
        ..tt_tests::burn_device::Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let (h, r) = (2048, 256);
        let small = |seed, n, by: f32| -> Vec<u32> {
            floats(&data(seed, n, false))
                .into_iter()
                .map(|v| (v / by).to_bits())
                .collect()
        };
        let wd = S * h;
        let w = [
            small(71, wd * r, 64.0),
            small(72, wd * S, 64.0),
            small(73, r * wd, 16.0),
        ];
        let stored = burn_tt::storage::StorageFormat::Bfp8;
        let i = inputs_of(64, h, 74);
        for block in [[9, 2, 9], [2, 16, 5]] {
            burn_tt::set_block_stream(d, BlockStream::Fixed(block)).unwrap();
            let (want, composed) = burn_boundary::<burn_tt::TtBackend>(&d, &i, &w, 0, stored);
            assert!(!composed, "off: composed");
            let (plain, native) = burn_boundary::<burn_tt::TtBackend>(&d, &i, &w, 3, stored);
            let (fused, native_fused) = burn_boundary::<burn_tt::Tt>(&d, &i, &w, 3, stored);
            let d_plain: Vec<_> = (0..3)
                .map(|n| first_difference(&plain[n], &want[n]))
                .collect();
            let d_fused: Vec<_> = (0..3)
                .map(|n| first_difference(&fused[n], &want[n]))
                .collect();
            eprintln!(
                "block {block:?}: native {native}/{native_fused}; TtBackend {d_plain:?}, Tt {d_fused:?}; {}",
                burn_tt::hyper_boundary_report()
            );
            assert!(native && native_fused, "one op, block {block:?}");
            assert_eq!(d_plain, [None, None, None], "TtBackend, block {block:?}");
            assert_eq!(d_fused, [None, None, None], "Tt, block {block:?}");
        }
        burn_tt::set_block_stream(d, BlockStream::Auto).unwrap();
    });
}

/// A group whose first member withholds a credit (`probe_withhold_credit`: the next member waits
/// for stream 0's statistic, which never comes) fails by its deadline, by name, instead of hanging.
/// On silicon the session then runs the boundary again: the composition's bits, every credit
/// word back at zero (ttsim does not model recovering a stalled tile: divergence row 16).
#[test]
fn a_withheld_credit_fails_by_name() {
    with_session(120, |s| {
        let i = inputs(64, 51);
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
        let t0 = std::time::Instant::now();
        tt_kernels::hyper_boundary::probe_withhold_credit(true);
        let stalled = s
            .hyper_boundary(&b, 3, None)
            .and_then(|out| s.sync().map(|_| out));
        tt_kernels::hyper_boundary::probe_withhold_credit(false);
        let e = match stalled {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a member waiting on a withheld credit ran to the end"),
        };
        println!(
            "MEASURE step394 a withheld credit failed in {:.1} s: {}",
            t0.elapsed().as_secs_f64(),
            e.chars().take(300).collect::<String>()
        );
        assert!(e.contains("hyper"), "the stall names the op: {e}");
        #[cfg(feature = "silicon")]
        {
            // The first work since: a round trip through GDDR. Either the session recovered and
            // the boundary is the composition's bits again, every credit word at zero, or it says
            // by name that it did not, and refuses everything after at once (`Session::broken`):
            // never a later op waiting out its deadline. Run `1797922223` waited out the upload.
            let t1 = std::time::Instant::now();
            let probe: Vec<f32> = (0..64 * 64).map(|k| k as f32).collect();
            let round = s
                .upload(&probe, 64, 64)
                .and_then(|t| s.download(&t))
                .map(|got| got == probe);
            match round {
                Ok(same) => {
                    assert!(same, "the round trip after a stall changed the data");
                    println!(
                        "VERDICT step394 the session recovered from a withheld credit ({:.1} s)",
                        t1.elapsed().as_secs_f64()
                    );
                    assert_eq!(s.broken(), None);
                    let (want_x, want_xn) = composed(s, &i);
                    let (fx, fxn) = fused(s, &i, 3).expect("placed");
                    assert_eq!(first_difference(&fx, &want_x), None, "x' after a stall");
                    assert_eq!(first_difference(&fxn, &want_xn), None, "xn after a stall");
                    assert!(
                        credit_words(s).iter().all(|w| w.iter().all(|&c| c == 0)),
                        "a credit word left counted after recovery"
                    );
                }
                Err(e) => {
                    let e = e.to_string();
                    println!(
                        "VERDICT step394 the session did not recover from a withheld credit and \
                         says so ({:.1} s): {}",
                        t1.elapsed().as_secs_f64(),
                        e.chars().take(400).collect::<String>()
                    );
                    assert!(
                        e.contains("did not recover") && e.contains("card-reset"),
                        "a recovery that did not take, by name: {e}"
                    );
                    assert!(s.broken().is_some());
                    let t2 = std::time::Instant::now();
                    let again = s.upload(&probe, 64, 64).map(|_| ());
                    assert!(
                        again.is_err_and(|e| e.to_string().contains("did not recover")),
                        "work after a recovery that did not take is refused by name"
                    );
                    assert!(
                        t2.elapsed().as_secs_f64() < 0.5,
                        "refused at once, not waited out"
                    );
                }
            }
        }
    });
}

#[cfg(feature = "silicon")]
fn credit_words(s: &mut Session<Transport<'_>>) -> Vec<[u32; tt_isa::dm::CREDIT_WORDS as usize]> {
    s.sync().unwrap();
    let tiles = s.tiles();
    let d = s.device();
    let w = d.alloc_window(tt_device::tlb::WindowKind::TwoMib).unwrap();
    let words = tiles
        .iter()
        .map(|&t| {
            std::array::from_fn(|i| {
                d.read32(&w, t, tt_isa::dm::credit_word(i as u32) as u64)
                    .unwrap()
            })
        })
        .collect();
    d.free_window(w);
    words
}
