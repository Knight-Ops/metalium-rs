//! Slice 1 of `docs/plans/inkling-codesign-loop.md` (spec
//! `docs/plans/inkling-codesign-loop/slice-1-router.md`): **a MoE visit's router as one joined op**,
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

/// The router's two outputs, ids and weights, as one row of words.
#[cfg(not(feature = "silicon"))]
fn route<B: burn::tensor::backend::Backend>(x: Tensor<B, 2>, d: &B::Device) -> Vec<Tensor<B, 2>> {
    let r = tt_models::moe::sigmoid_routing(
        x,
        param::<B, 2>(120, [H, EXPERTS], d),
        param::<B, 1>(130, [EXPERTS], d),
        K,
        SCALE,
    );
    vec![r.weights, r.ids.float()]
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
    type Card<'a> = tt_ttsim::LibTtsim<'a>;
    #[cfg(feature = "silicon")]
    type Card<'a> = tt_kmd::Kmd;

    #[cfg(not(feature = "silicon"))]
    fn with_session(f: impl FnOnce(&mut Session<Card<'_>>)) {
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
    fn with_session(f: impl FnOnce(&mut Session<Card<'_>>)) {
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

    fn lcg(s: &mut u64) -> u64 {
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

    fn bits(v: &[f32]) -> Vec<u32> {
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
            // Ragged: a last tile row of 4, padding columns.
            for (wp, xp) in [(0, 0), (3, 2)] {
                let (composed, joined) = both(s, 100, 40, wp, xp);
                let cols = 40;
                assert_eq!(
                    joined[..cols],
                    composed[..cols],
                    "patterns {wp} {xp}, ragged"
                );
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

    /// Each way's host time at the router's shape, median of 25 after 5 warmups (MEASURE): the
    /// composition (two ops, the product through GDDR) against the one op.
    #[test]
    fn the_one_op_s_time() {
        with_session(|s| {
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
            let (c, j) = (median(s, false), median(s, true));
            println!("MEASURE scores host us: composed {c:.1} joined {j:.1}");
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
fn traced_bits(d: &burn_tt::TtDevice, t: usize) -> (Vec<u32>, usize) {
    type B = burn_tt::Tt;
    let x = param::<B, 2>(150, [t, H], d);
    for y in route(x.clone(), d) {
        let _ = y.into_data();
    }
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        route(x.clone(), d)
            .into_iter()
            .map(|y| burn_tt::resolve_float_tensor(&y.into_primitive().tensor()))
            .collect()
    })
    .unwrap();
    let words = out.iter().flat_map(|o| bits(o.as_f32().unwrap())).collect();
    let parts = trace
        .ops()
        .unwrap()
        .iter()
        .map(|o| o.what.matches(" + ").count() + 1)
        .sum();
    (words, parts)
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

/// The router traced with its scores as one op is the router traced with them as two
/// (`burn_tt::set_sum_products(false)`) and the eager composition on `TtBackend` (no fusion
/// stream), bit for bit, its weights and ids, at a decode step's token and a few; the pattern
/// ran, and the trace has fewer parts.
#[cfg(not(feature = "silicon"))]
#[test]
fn the_traced_router_s_scores_are_one_op_bit_for_bit() {
    let _ = saved("");
    for t in [1, 3] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_sum_products(false);
            let (got, entries) = traced_bits(&d, t);
            let mut words = vec![entries as u32];
            words.extend(got);
            save("off", &words);
        });
        let off = load("off");
        let (old_entries, off_bits) = (off[0] as usize, off[1..].to_vec());
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_sum_products(true);
            burn_tt::reset_fusion_counters();
            let want: Vec<u32> = {
                type B = burn_tt::TtBackend;
                route(param::<B, 2>(150, [t, H], &d), &d)
                    .into_iter()
                    .flat_map(|y| bits(&y.into_data().to_vec::<f32>().unwrap()))
                    .collect()
            };
            let (got, entries) = traced_bits(&d, t);
            let fused = burn_tt::fused_count("tt_sum_products");
            println!(
                "MEASURE router scores: t {t}: {entries} parts traced ({old_entries} as two \
                 ops); tt_sum_products ran {fused} times; bit for bit TtBackend and two ops"
            );
            assert_eq!(got, want, "t {t}: traced against TtBackend");
            assert_eq!(off_bits, want, "t {t}: traced as two ops");
            assert!(fused >= t, "t {t}: the pattern ran for each token");
            assert!(entries < old_entries, "t {t}: fewer parts");
        });
    }
}

/// On two cards (`burn_tt::tp::TpEngine`, ttsim's two-card mesh): the replicated one op is the
/// replicated composition, bit for bit.
#[cfg(not(feature = "silicon"))]
#[test]
fn two_cards_run_the_scores_as_the_composition() {
    use burn_tt::Engine;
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
        let want = e.reduce(p, ReduceOp::Sum, Axis::Rows, None).unwrap().0;
        let got = e.sum_products(w, x).unwrap().0;
        let (wb, gb) = (e.download(want).unwrap(), e.download(got).unwrap());
        assert_eq!(bits(&gb), bits(&wb), "two cards, the composition's bits");
        println!("MEASURE router scores: two cards: bit for bit the composition");
    }) {
        panic!("{e}");
    }
}
