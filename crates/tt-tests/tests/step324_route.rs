//! A mixture-of-experts router's joined ops
//! (`docs/guide/mixture-of-experts.md`): **a MoE visit's router as one joined op**,
//! the micro-harness. A router (`tt_models::moe::sigmoid_routing`, Inkling's; `softmax_routing`,
//! Qwen4's) captured on `Tt` at its real shape on ttsim, its trace's entries counted.

#[cfg(not(feature = "silicon"))]
use burn::tensor::{Tensor, TensorData};
#[cfg(not(feature = "silicon"))]
use tt_kernels::session::TileChoice;

/// Inkling's router: hidden 2,304, 128 experts, `k` 8, `route_scale` 8.
const H: usize = 2304;
const EXPERTS: usize = 128;
#[cfg(not(feature = "silicon"))]
const K: usize = 8;
#[cfg(not(feature = "silicon"))]
const SCALE: f64 = 8.0;

#[cfg(not(feature = "silicon"))]
fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

#[cfg(not(feature = "silicon"))]
fn param<B: burn::tensor::backend::Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(tt_tests::tp::fractions(seed, n), shape), d)
}

/// Which router: Inkling's (sigmoid scores from `x`, a selection bias) or the second workload's,
/// a softmax router's renormalised picks (Qwen4's, `x` its logits).
#[cfg(not(feature = "silicon"))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Router {
    Sigmoid,
    Softmax,
}

/// The router's two outputs, ids and weights, as one row of words.
#[cfg(not(feature = "silicon"))]
fn route_as<B: burn::tensor::backend::Backend>(
    router: Router,
    x: Tensor<B, 2>,
    d: &B::Device,
) -> Vec<Tensor<B, 2>> {
    let r = match router {
        Router::Sigmoid => tt_models::moe::sigmoid_routing(
            x,
            param::<B, 2>(120, [H, EXPERTS], d),
            param::<B, 1>(130, [EXPERTS], d),
            K,
            SCALE,
        ),
        Router::Softmax => tt_models::moe::softmax_routing(x, K, true),
    };
    vec![r.weights, r.ids.float()]
}

/// Inkling's router.
#[cfg(not(feature = "silicon"))]
fn route<B: burn::tensor::backend::Backend>(x: Tensor<B, 2>, d: &B::Device) -> Vec<Tensor<B, 2>> {
    route_as(Router::Sigmoid, x, d)
}

/// The router captured on `Tt` over `t` tokens: each entry's description.
#[cfg(not(feature = "silicon"))]
fn traced(d: &burn_tt::TtDevice, t: usize) -> Vec<String> {
    type B = burn_tt::Tt;
    let x = param::<B, 2>(150, [t, H], d);
    for y in route(x.clone(), d) {
        let _ = y.into_data();
    }
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, _) = burn_tt::TracedInference::capture(&[&input], || {
        route(x.clone(), d)
            .into_iter()
            .map(|y| burn_tt::resolve_float_tensor(&y.into_primitive().tensor()))
            .collect()
    })
    .unwrap();
    trace
        .ops()
        .unwrap()
        .iter()
        .map(|o| {
            let units = o.entries.iter().filter(|r| !r.is_empty()).count();
            let bytes = |d: &[tt_kernels::graph::Declared]| -> Vec<u64> {
                d.iter().map(|d| d.gddr.iter().map(|e| e.2).sum()).collect()
            };
            format!(
                "{} | {} | {} | {units} units{} | reads {:?} writes {:?}",
                o.label,
                o.what,
                o.desc.name,
                if o.barrier { " | barrier" } else { "" },
                bytes(&o.desc.reads),
                bytes(&o.desc.writes)
            )
        })
        .collect()
}

#[cfg(not(feature = "silicon"))]
#[test]
#[ignore = "probe: prints today's lowering of the router"]
fn probe_the_router_s_entries() {
    tt_tests::burn_device::with_device(device_config(), |d| {
        let entries = traced(&d, 1);
        for e in &entries {
            println!("  {e}");
        }
        println!("MEASURE router entries at t 1: {}", entries.len());
    });
}

mod products {
    //! L1: the scores' producer, `x * W` (`x` a column broadcast across `W`) summed over rows, as
    //! one op ([`Session::sum_products_rows`]), held bit for bit to the two ops it replaces on
    //! ttsim, over NaNs, infinities, signed zeros, subnormals and overflow, at the router's shape
    //! and a ragged one.

    use tt_kernels::session::{Session, TileChoice};
    use tt_kernels::tensor::Eltwise;
    use tt_ttsim::fork_scope;

    #[cfg(not(feature = "silicon"))]
    pub(super) type Card<'a> = tt_ttsim::LibTtsim<'a>;
    #[cfg(feature = "silicon")]
    pub(super) type Card<'a> = tt_kmd::Kmd;

    #[cfg(not(feature = "silicon"))]
    pub(super) fn with_session(f: impl FnOnce(&mut Session<Card<'_>>)) {
        if let Err(e) = fork_scope(|| {
            let mut sim = tt_ttsim::Simulator::open().unwrap();
            let dev = tt_device::Device::open(sim.transport()).unwrap();
            let mut s = Session::open(
                dev,
                tt_firmware_images::ROLES,
                TileChoice::Count(8),
                |_, _| Ok(None),
            )
            .unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            f(&mut s);
        }) {
            panic!("{e}");
        }
    }

    #[cfg(feature = "silicon")]
    pub(super) fn with_session(f: impl FnOnce(&mut Session<Card<'_>>)) {
        if let Err(e) = fork_scope(|| {
            let mut s = Session::open_card(
                tt_tests::backend::device_index(),
                tt_firmware_images::ROLES,
                TileChoice::Count(8),
            )
            .unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            f(&mut s);
        }) {
            panic!("{e}");
        }
    }

    pub(super) fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// `n` values of `pattern`: fractions of both signs (0), a NaN in seven (1), infinities (2),
    /// subnormals and signed zeros (3), large values whose sums overflow (4).
    fn values(pattern: usize, n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|i| {
                let u = lcg(&mut s) as f32 / (1u64 << 31) as f32 - 0.5;
                match pattern {
                    1 if i % 7 == 3 => f32::from_bits(0x7fc1_2345),
                    2 if i % 11 == 0 => f32::INFINITY,
                    2 if i % 11 == 5 => f32::NEG_INFINITY,
                    3 => match i % 4 {
                        0 => f32::from_bits(0x0000_0042),
                        1 => -f32::from_bits(0x0070_0000),
                        2 => -0.0,
                        _ => u * 1.0e-36,
                    },
                    4 => 3.0e37 * (u + 0.75),
                    _ => u,
                }
            })
            .collect()
    }

    const H: usize = super::H;
    const EXPERTS: usize = super::EXPERTS;

    pub(super) fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// `W [rows, cols]` and `x [rows, 1]` of the patterns, the composition's bits and the one
    /// op's.
    fn both(
        s: &mut Session<Card<'_>>,
        rows: usize,
        cols: usize,
        wp: usize,
        xp: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        let w = s
            .upload(&values(wp, rows * cols, 7 + wp as u64), rows, cols)
            .unwrap();
        let x = s
            .upload(&values(xp, rows, 31 + xp as u64), rows, 1)
            .unwrap();
        let mul = Eltwise {
            kind: tt_kernels::kind::MUL,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let p = s.eltwise(mul, &w, Some(&x)).unwrap();
        let composed = s.sum_rows(&p).unwrap();
        let joined = s.sum_products_rows(&w, &x).unwrap();
        let got = (
            bits(&s.download(&composed).unwrap()),
            bits(&s.download(&joined).unwrap()),
        );
        for t in [w, x, p, composed, joined] {
            s.free(t).unwrap();
        }
        got
    }

    #[test]
    fn the_scores_are_the_composition_bit_for_bit() {
        with_session(|s| {
            // The router's shape: 72 tile rows, 4 tile columns.
            for (wp, xp) in [(0, 0), (1, 0), (2, 3), (3, 2), (4, 4), (0, 1)] {
                let (composed, joined) = both(s, H, EXPERTS, wp, xp);
                assert_eq!(joined, composed, "patterns {wp} {xp} at the router's shape");
            }
            // Ragged: a last tile row of 4, padding columns (one chunk); a last tile row of 8 in
            // the third of three chunks, a last tile column of 8; more tile columns than the
            // grid has units, so a unit's job runs on to a second column (its chunks' halves
            // alternating across the two).
            for (rows, cols, patterns) in [
                (100, 40, [(0, 0), (3, 2)]),
                (1000, 72, [(0, 0), (2, 3)]),
                (96, 32 * 150, [(1, 0), (4, 4)]),
            ] {
                for (wp, xp) in patterns {
                    let (composed, joined) = both(s, rows, cols, wp, xp);
                    assert_eq!(
                        joined[..cols],
                        composed[..cols],
                        "patterns {wp} {xp}, [{rows}, {cols}]"
                    );
                }
            }
        });
    }

    #[test]
    fn a_reordered_sum_is_caught() {
        with_session(|s| {
            tt_kernels::sfpu::reduce::probe_products_reversed(true);
            let (composed, joined) = both(s, H, EXPERTS, 0, 0);
            tt_kernels::sfpu::reduce::probe_products_reversed(false);
            let differ = joined.iter().zip(&composed).filter(|(a, b)| a != b).count();
            println!(
                "MEASURE reversed groups: {differ} of {} sums differ",
                composed.len()
            );
            assert!(differ > 0, "the reordering went unseen");
        });
    }

    /// `W [rows, cols]` and `x [rows, n]`, each column of `x` of pattern `j % 5`: for each column
    /// the composition's sums (`x`'s column alone, `MUL` then `sum_rows`), and the many-column op's
    /// result whole (`[32 n, cols]`, or `[1, cols]` for one column).
    fn columns(
        s: &mut Session<Card<'_>>,
        rows: usize,
        cols: usize,
        n: usize,
        wp: usize,
    ) -> (Vec<Vec<u32>>, Vec<u32>) {
        let w = s
            .upload(&values(wp, rows * cols, 7 + wp as u64), rows, cols)
            .unwrap();
        let xs: Vec<Vec<f32>> = (0..n).map(|j| values(j % 5, rows, 31 + j as u64)).collect();
        let mul = Eltwise {
            kind: tt_kernels::kind::MUL,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let composed: Vec<Vec<u32>> = xs
            .iter()
            .map(|xj| {
                let x = s.upload(xj, rows, 1).unwrap();
                let p = s.eltwise(mul, &w, Some(&x)).unwrap();
                let c = s.sum_rows(&p).unwrap();
                let got = bits(&s.download(&c).unwrap());
                for t in [x, p, c] {
                    s.free(t).unwrap();
                }
                got
            })
            .collect();
        // `x` as `[rows, n]`, row-major: column `j` holds `xs[j]`.
        let flat: Vec<f32> = (0..rows)
            .flat_map(|r| xs.iter().map(move |xj| xj[r]))
            .collect();
        let x = s.upload(&flat, rows, n).unwrap();
        let joined = s.sum_products_columns(&w, &x).unwrap();
        let got = bits(&s.download(&joined).unwrap());
        for t in [w, x, joined] {
            s.free(t).unwrap();
        }
        (composed, got)
    }

    /// Row `32 j` of the many-column result is column `j`'s composition, bit for bit, and every
    /// other row is zero.
    fn check_columns(composed: &[Vec<u32>], joined: &[u32], cols: usize, what: &str) {
        let n = composed.len();
        let rows = if n == 1 { 1 } else { 32 * n };
        assert_eq!(joined.len(), rows * cols, "{what}: the result's shape");
        for (j, want) in composed.iter().enumerate() {
            let r = if n == 1 { 0 } else { 32 * j };
            assert_eq!(
                joined[r * cols..(r + 1) * cols],
                want[..cols],
                "{what}: column {j}"
            );
        }
        for r in (0..rows).filter(|r| n > 1 && r % 32 != 0) {
            assert!(
                joined[r * cols..(r + 1) * cols].iter().all(|&b| b == 0),
                "{what}: row {r} is not zero"
            );
        }
    }

    /// `docs/guide/mixture-of-experts.md`: a router's `t` rows of scores as one op
    /// ([`Session::sum_products_columns`], `x` the hidden rows transposed), each column's sums bit
    /// for bit its own composition: Qwen4's router (`[2048, 256]`, a chunk's 16 rows) and
    /// Inkling's shape, then ragged ones, one column, and more columns than a tile holds (column
    /// 32 on, `x`'s second tile column). `[800, 40]` by 70 takes the many-column jobs
    /// (`tensor::sum_products_lanes`) with two chunks, three `x` tile columns (the last ragged) and
    /// more jobs than units, so a unit's queue runs several of them in one stream.
    #[test]
    fn each_column_s_scores_are_the_composition_bit_for_bit() {
        with_session(|s| {
            for (rows, cols, n, wp) in [
                (2048, 256, 16, 0),
                (H, EXPERTS, 8, 1),
                (100, 40, 5, 3),
                (1000, 72, 34, 2),
                (800, 40, 70, 1),
                (2048, 256, 1, 4),
            ] {
                let (composed, joined) = columns(s, rows, cols, n, wp);
                check_columns(
                    &composed,
                    &joined,
                    cols,
                    &format!("[{rows}, {cols}] by {n}"),
                );
            }
        });
    }

    /// The negative control: lane 0 of the column's load held whatever the column, so the columns
    /// not at lane 0 broadcast another column's bits.
    #[test]
    fn a_lost_lane_is_caught() {
        with_session(|s| {
            tt_kernels::sfpu::reduce::probe_products_lane_zero(true);
            let (composed, joined) = columns(s, 256, 64, 6, 0);
            tt_kernels::sfpu::reduce::probe_products_lane_zero(false);
            let wrong = (0..6)
                .filter(|&j| joined[32 * j * 64..(32 * j + 1) * 64] != composed[j][..64])
                .count();
            println!("MEASURE lane 0 held: {wrong} of 6 columns wrong");
            // Columns 0 and 1 are lane 0 of their loads (even, odd); 2 to 5 are not.
            assert_eq!(wrong, 4, "the lost lane went unseen");
        });
    }

    /// Each way's host time at the router's shape, median of 25 after 5 warmups (MEASURE): the
    /// composition (two ops, the product through GDDR) against the one op.
    #[test]
    fn the_one_op_s_time() {
        with_session(|s| {
            // On silicon under `--profile` (`TT_PROFILE=<dir>`), each op's device time, by its
            // units: the device's side of the host times below.
            #[cfg(feature = "silicon")]
            let profile = std::env::var_os("TT_PROFILE").map(std::path::PathBuf::from);
            #[cfg(feature = "silicon")]
            if profile.is_some() {
                s.profile_mode(Some(burn_tt::profile::options_from_env().unwrap()))
                    .unwrap();
            }
            let w = s.upload(&values(0, H * EXPERTS, 7), H, EXPERTS).unwrap();
            let x = s.upload(&values(0, H, 31), H, 1).unwrap();
            let mul = Eltwise {
                kind: tt_kernels::kind::MUL,
                scalar: 0.0,
                scalar2: 0.0,
            };
            let median = |s: &mut Session<Card<'_>>, joined: bool| {
                let mut t: Vec<f64> = (0..30)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        let out = if joined {
                            s.sum_products_rows(&w, &x).unwrap()
                        } else {
                            let p = s.eltwise(mul, &w, Some(&x)).unwrap();
                            let o = s.sum_rows(&p).unwrap();
                            s.free(p).unwrap();
                            o
                        };
                        let us = start.elapsed().as_secs_f64() * 1e6;
                        s.free(out).unwrap();
                        us
                    })
                    .skip(5)
                    .collect();
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            };
            let c = median(s, false);
            let j = median(s, true);
            println!("MEASURE scores host us: composed {c:.1}, one op {j:.1}");
            #[cfg(feature = "silicon")]
            if let Some(dir) = profile {
                let r = s.profile_mode(None).unwrap().unwrap();
                let name = |id: u64| format!("op{id}");
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("ops.tsv"), r.tsv(&name)).unwrap();
                std::fs::write(dir.join("skew.tsv"), r.skew_tsv(&name)).unwrap();
            }
        });
    }
}

// L0: Inkling's router on `Tt`'s fusion stream, its scores one op, against the composition.

#[cfg(not(feature = "silicon"))]
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The router captured on `Tt` over `t` tokens: its outputs' bits (weights, then ids), and its
/// trace's parts (kernels and lists: each entry's `what` lists its parts').
#[cfg(not(feature = "silicon"))]
/// The router traced on `Tt`: its outputs' bits, the trace's parts (each joined op's parts
/// counted) and its row products (parts `row_products` that gather products: the scores of all
/// `t` rows in one op, `burn_tt::row_products`).
fn traced_bits(d: &burn_tt::TtDevice, router: Router, t: usize) -> (Vec<u32>, usize, usize) {
    type B = burn_tt::Tt;
    let x = param::<B, 2>(150, [t, width(router)], d);
    for y in route_as(router, x.clone(), d) {
        let _ = y.into_data();
    }
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        route_as(router, x.clone(), d)
            .into_iter()
            .map(|y| burn_tt::resolve_float_tensor(&y.into_primitive().tensor()))
            .collect()
    })
    .unwrap();
    let words = out.iter().flat_map(|o| bits(o.as_f32().unwrap())).collect();
    let ops = trace.ops().unwrap();
    let parts = ops.iter().map(|o| o.what.matches(" + ").count() + 1).sum();
    let products = ops
        .iter()
        .flat_map(|o| o.label.split(" + ").zip(o.what.split(" + ")))
        .filter(|&(label, what)| label == "row_products" && what == "products gather")
        .count();
    (words, parts, products)
}

/// The router's input width: the hidden size, or the experts' logits.
#[cfg(not(feature = "silicon"))]
fn width(router: Router) -> usize {
    match router {
        Router::Sigmoid => H,
        Router::Softmax => EXPERTS,
    }
}

/// A file the forked children write and the test reads, named by the test's own process.
#[cfg(not(feature = "silicon"))]
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step324_{name}_{parent}.bin"))
}

#[cfg(not(feature = "silicon"))]
fn save(name: &str, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(saved(name), bytes).unwrap();
}

#[cfg(not(feature = "silicon"))]
fn load(name: &str) -> Vec<u32> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    b.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The router traced joined (its scores one op, its top-k and normalised pick one op) is the
/// router traced as the separate ops (`burn_tt::set_route_joined(false)`) and the eager
/// composition on `TtBackend` (no fusion stream), bit for bit, its weights and ids, at a decode
/// step's token and a few: Inkling's sigmoid router, and a softmax router's renormalised picks
/// (Qwen4's, the second workload: only the tail is joined). The trace has fewer parts, and the
/// sigmoid router's scores are one op for all its rows (`burn_tt::row_products`), none apart.
#[cfg(not(feature = "silicon"))]
#[test]
fn the_traced_router_is_joined_bit_for_bit() {
    let _ = saved("");
    for (router, t) in [
        (Router::Sigmoid, 1),
        (Router::Sigmoid, 3),
        (Router::Softmax, 1),
        (Router::Softmax, 3),
    ] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_route_joined(false);
            let (got, parts, products) = traced_bits(&d, router, t);
            assert_eq!(products, 0, "{router:?} t {t}: row products apart");
            let mut words = vec![parts as u32];
            words.extend(got);
            save("off", &words);
        });
        let off = load("off");
        let (old_parts, off_bits) = (off[0] as usize, off[1..].to_vec());
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_route_joined(true);
            let want: Vec<u32> = {
                type B = burn_tt::TtBackend;
                route_as(router, param::<B, 2>(150, [t, width(router)], &d), &d)
                    .into_iter()
                    .flat_map(|y| bits(&y.into_data().to_vec::<f32>().unwrap()))
                    .collect()
            };
            let (got, parts, products) = traced_bits(&d, router, t);
            println!(
                "MEASURE router: {router:?} t {t}: {parts} parts traced joined ({old_parts} as \
                 the separate ops); {products} row-products op(s); bit for bit TtBackend and the \
                 separate ops"
            );
            assert_eq!(got, want, "{router:?} t {t}: traced against TtBackend");
            assert_eq!(
                off_bits, want,
                "{router:?} t {t}: traced as the separate ops"
            );
            // The scores of all `t` rows in one op (`burn_tt::row_products`, PR #72): not one a
            // token, as the fused chain it replaced ran.
            let want_products = usize::from(router == Router::Sigmoid);
            assert_eq!(
                products, want_products,
                "{router:?} t {t}: the scores as one op"
            );
            assert!(parts < old_parts, "{router:?} t {t}: fewer parts");
        });
    }
}

/// On two cards (`burn_tt::tp::TpEngine`, ttsim's two-card mesh): the replicated joined ops
/// (the scores; the top-k with the pick) are the replicated compositions, bit for bit.
#[cfg(not(feature = "silicon"))]
#[test]
fn two_cards_run_the_router_as_the_composition() {
    use burn_tt::engine::{BufferOps, EltwiseOps, ReduceOps, TopKOps};
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::session::Session;
    use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
    use tt_ttsim::{fork_scope, LibTtsim, Simulator};
    /// `bh_x2`'s two links, card 0 at `a` (`step291`).
    const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = tt_device::Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(12),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions = sessions.try_into().ok().unwrap();
        let tile = |x| tt_isa::eth::Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| tt_kernels::link::Link {
            a: tile(a),
            b: tile(b),
        });
        let mesh =
            tt_kernels::mesh::Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
        let mut e = burn_tt::tp::TpEngine::new(
            mesh,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            1024,
        )
        .unwrap();
        let w = e
            .upload(&tt_tests::tp::fractions(120, H * EXPERTS), H, EXPERTS)
            .unwrap();
        let x = e.upload(&tt_tests::tp::fractions(150, H), H, 1).unwrap();
        let mul = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::MUL,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let p = e.eltwise_op(mul, w, Some(x), None).unwrap().0;
        let want = e
            .reduce(p, ReduceOp::Sum, Axis::Rows, None, false)
            .unwrap()
            .0;
        let got = e.sum_products(w, x).unwrap().0;
        let (wb, gb) = (e.download(want).unwrap(), e.download(got).unwrap());
        assert_eq!(bits(&gb), bits(&wb), "two cards, the composition's bits");
        println!("MEASURE router scores: two cards: bit for bit the composition");
        // The tail: the top-k of the scores and the normalised pick, against the two ops.
        let scores = e
            .upload(&tt_tests::tp::fractions(160, 2 * EXPERTS), 2, EXPERTS)
            .unwrap();
        let ids = e.top_k_ids(scores, K).unwrap().0;
        let w = e
            .pick_normalize(scores, ids, Some(1e-20), Some(2.5))
            .unwrap()
            .0;
        let [jids, jw] = e
            .top_k_pick_normalize(scores, scores, K, Some(1e-20), Some(2.5))
            .unwrap()
            .map(|r| r.0);
        assert_eq!(
            e.download_bits(jids).unwrap(),
            e.download_bits(ids).unwrap(),
            "two cards, the top-k's ids"
        );
        assert_eq!(
            bits(&e.download(jw).unwrap()),
            bits(&e.download(w).unwrap()),
            "two cards, the weights"
        );
        println!("MEASURE router tail: two cards: bit for bit the composition");
    }) {
        panic!("{e}");
    }
}

mod tail {
    //! L3: the router's tail, the top-k of `select` and the pick of `source` at those ids
    //! normalised, as one op on one unit ([`Session::top_k_pick_normalize`]), held bit for bit to
    //! `top_k_ids` then `pick_normalize` on ttsim: a sigmoid router's (`select` its scores plus a
    //! bias) and a softmax router's (`select` is `source`), over ties, NaNs, infinities and signed
    //! zeros; the pick's reordering (C2u's scale first) caught.

    use super::products::{bits, lcg, with_session, Card};
    use tt_kernels::session::Session;

    /// `[rows, cols]` scores of `pattern`: fractions (0), ties in steps of 1/8 (1), a NaN and
    /// both infinities among fractions (2), signed zeros and subnormals among fractions (3).
    fn scores(pattern: usize, rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..rows * cols)
            .map(|i| {
                let u = lcg(&mut s) as f32 / (1u64 << 31) as f32;
                match pattern {
                    1 => (u * 8.0).floor() / 8.0,
                    2 if i % 37 == 5 => f32::from_bits(0x7fc0_0001),
                    2 if i % 41 == 7 => f32::INFINITY,
                    2 if i % 43 == 9 => f32::NEG_INFINITY,
                    3 if i % 5 == 1 => -0.0,
                    3 if i % 5 == 2 => f32::from_bits(0x0000_0100),
                    _ => u,
                }
            })
            .collect()
    }

    type Pair = (Vec<u32>, Vec<u32>);

    /// The composition's and the one op's `(ids, weights)` bits.
    #[allow(clippy::too_many_arguments)]
    fn both(
        s: &mut Session<Card<'_>>,
        rows: usize,
        cols: usize,
        k: usize,
        pattern: usize,
        biased: bool,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> (Pair, Pair) {
        let src = scores(pattern, rows, cols, 11 + pattern as u64);
        let source = s.upload(&src, rows, cols).unwrap();
        let select = if biased {
            let bias = scores(0, 1, cols, 5);
            let sel: Vec<f32> = src
                .iter()
                .enumerate()
                .map(|(i, v)| v + bias[i % cols] * 0.25)
                .collect();
            Some(s.upload(&sel, rows, cols).unwrap())
        } else {
            None
        };
        let sel = select.as_ref().unwrap_or(&source);
        let ids = s.top_k_ids(sel, k).unwrap();
        let w = s.pick_normalize(&source, &ids, eps, scale).unwrap();
        let composed = (
            s.download_bits(&ids).unwrap(),
            bits(&s.download(&w).unwrap()),
        );
        let (jids, jw) = s.top_k_pick_normalize(sel, &source, k, eps, scale).unwrap();
        let joined = (
            s.download_bits(&jids).unwrap(),
            bits(&s.download(&jw).unwrap()),
        );
        for t in [ids, w, jids, jw, source].into_iter().chain(select) {
            s.free(t).unwrap();
        }
        (composed, joined)
    }

    #[test]
    fn the_tail_is_the_composition_bit_for_bit() {
        with_session(|s| {
            for (rows, cols, k, pattern, biased, eps, scale) in [
                (1, 128, 8, 0, true, Some(1e-20), Some(8.0)),
                (1, 128, 8, 1, true, Some(1e-20), Some(8.0)),
                (1, 128, 8, 2, true, Some(1e-20), Some(8.0)),
                (1, 128, 8, 3, false, None, None),
                (3, 128, 8, 0, false, None, None),
                (3, 100, 4, 1, true, Some(1e-6), None),
                (1, 64, 2, 2, false, None, Some(2.5)),
            ] {
                let (composed, joined) = both(s, rows, cols, k, pattern, biased, eps, scale);
                let case = (rows, cols, k, pattern, biased, eps, scale);
                assert_eq!(joined.0, composed.0, "{case:?}: the ids");
                assert_eq!(joined.1, composed.1, "{case:?}: the weights");
            }
        });
    }

    /// The tail's device time at Inkling's shape (`[1, 128]`, k 8), under `--profile` on silicon:
    /// the top-k alone, the pick alone, then the one op, 30 of each (MEASURE: host medians).
    #[test]
    fn the_tail_s_time() {
        with_session(|s| {
            #[cfg(feature = "silicon")]
            let profile = std::env::var_os("TT_PROFILE").map(std::path::PathBuf::from);
            #[cfg(feature = "silicon")]
            if profile.is_some() {
                s.profile_mode(Some(burn_tt::profile::options_from_env().unwrap()))
                    .unwrap();
            }
            let source = s.upload(&scores(0, 1, 128, 3), 1, 128).unwrap();
            let ids = s.top_k_ids(&source, 8).unwrap();
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            for _ in 0..30 {
                let t = std::time::Instant::now();
                let i = s.top_k_ids(&source, 8).unwrap();
                times[0].push(t.elapsed().as_secs_f64() * 1e6);
                s.free(i).unwrap();
            }
            for _ in 0..30 {
                let t = std::time::Instant::now();
                let w = s
                    .pick_normalize(&source, &ids, Some(1e-20), Some(2.5))
                    .unwrap();
                times[1].push(t.elapsed().as_secs_f64() * 1e6);
                s.free(w).unwrap();
            }
            for _ in 0..30 {
                let t = std::time::Instant::now();
                let (i, w) = s
                    .top_k_pick_normalize(&source, &source, 8, Some(1e-20), Some(2.5))
                    .unwrap();
                times[2].push(t.elapsed().as_secs_f64() * 1e6);
                s.free(i).unwrap();
                s.free(w).unwrap();
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let [a, b, c] = &mut times;
            println!(
                "MEASURE tail host us: top-k {:.1} pick {:.1} joined {:.1}",
                median(a),
                median(b),
                median(c)
            );
            s.free(ids).unwrap();
            s.free(source).unwrap();
            #[cfg(feature = "silicon")]
            if let Some(dir) = profile {
                let r = s.profile_mode(None).unwrap().unwrap();
                let name = |id: u64| format!("op{id}");
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("ops.tsv"), r.tsv(&name)).unwrap();
                std::fs::write(dir.join("skew.tsv"), r.skew_tsv(&name)).unwrap();
            }
        });
    }

    /// The pick's reordering (`tensor::probe_pick_normalize_scale_first`) in the one op is
    /// caught against the composition without it (a scale not a power of two: a power of two
    /// commutes with the division).
    #[test]
    fn a_reordered_pick_is_caught() {
        with_session(|s| {
            let src = scores(0, 1, 128, 3);
            let source = s.upload(&src, 1, 128).unwrap();
            let ids = s.top_k_ids(&source, 8).unwrap();
            let w = s
                .pick_normalize(&source, &ids, Some(1e-20), Some(2.5))
                .unwrap();
            let want = bits(&s.download(&w).unwrap());
            tt_kernels::tensor::probe_pick_normalize_scale_first(true);
            let (jids, jw) = s
                .top_k_pick_normalize(&source, &source, 8, Some(1e-20), Some(2.5))
                .unwrap();
            tt_kernels::tensor::probe_pick_normalize_scale_first(false);
            let got = bits(&s.download(&jw).unwrap());
            let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!(
                "MEASURE reordered pick: {differ} of {} weights differ",
                want.len()
            );
            assert!(differ > 0, "the reordering went unseen");
            for t in [ids, w, jids, jw, source] {
                s.free(t).unwrap();
            }
        });
    }
}

/// `docs/guide/mixture-of-experts.md`: a router's `t` rows of logits as one op through Burn
/// (`burn_tt::row_products`, Qwen4's `moe`), against the composition it replaces, a row at a time
/// (`(x_i.reshape([h, 1]) * w).sum_dim(0)`, then `cat`) on `TtBackend`, bit for bit: Qwen4's
/// router shape (`[2048, 256]`), a chunk's 16 rows and a step's one, on `TtBackend` and through
/// `Tt`'s fusion stream (the op as a custom op), the logits never read back on the way.
#[cfg(not(feature = "silicon"))]
#[test]
fn a_router_s_rows_are_one_op_bit_for_bit() {
    use burn::tensor::Tensor;
    const QH: usize = 2048;
    const QE: usize = 256;
    fn composed<B: burn::tensor::backend::Backend>(x: Tensor<B, 2>, w: Tensor<B, 2>) -> Vec<u32> {
        let [t, h] = x.dims();
        let rows: Vec<Tensor<B, 2>> = (0..t)
            .map(|i| (x.clone().narrow(0, i, 1).reshape([h, 1]) * w.clone()).sum_dim(0))
            .collect();
        bits(&Tensor::cat(rows, 0).into_data().to_vec::<f32>().unwrap())
    }
    fn joined<B: burn::tensor::backend::Backend>(x: Tensor<B, 2>, w: Tensor<B, 2>) -> Vec<u32> {
        let y = burn_tt::row_products(&x, &w).expect("the one op takes a router's rows");
        assert_eq!(y.dims(), [x.dims()[0], w.dims()[1]]);
        bits(&y.into_data().to_vec::<f32>().unwrap())
    }
    for t in [16, 1] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            type B = burn_tt::TtBackend;
            let x = param::<B, 2>(160 + t as u64, [t, QH], &d);
            let w = param::<B, 2>(170, [QH, QE], &d);
            let want = composed(x.clone(), w.clone());
            let (got, report) = burn_tt::with_report(|| joined(x.clone(), w.clone()));
            for s in &report.0 {
                assert_eq!(s.staged, 0, "{} staged", s.op);
            }
            assert_eq!(got, want, "TtBackend, {t} rows");
            type T = burn_tt::Tt;
            let xt: Tensor<T, 2> = param::<T, 2>(160 + t as u64, [t, QH], &d);
            let wt: Tensor<T, 2> = param::<T, 2>(170, [QH, QE], &d);
            assert_eq!(joined(xt, wt), want, "Tt, {t} rows");
            println!("MEASURE row_products: {t} rows bit for bit on TtBackend and Tt");
        });
    }
}
