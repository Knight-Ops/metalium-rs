//! A prompt chunk's routed experts grouped by expert (slice 9, `tt_models::moe::grouped_experts`;
//! `docs/plans/inkling-codesign-loop/slice-9-grouped-experts.md`, ADR 0008's performance
//! contract): the route table (`burn_tt::route_pages`), each page's tokens gathered, `gate`, `up`
//! and `down` streamed once a page (`burn_tt::matmul_grouped`), and each token's picks' partials
//! added in ascending id.
//!
//! The claims, on ttsim:
//! - **One card.** Its combine reads each pick from a `down` written as dense rows
//!   (`step361_rows_combine`), the face-row combine's bits. The grouped layer is, bit for bit, the sum over a token's picks in order
//!   (ascending id, from the first) of the routed layer of that one pick (`routed_experts` with
//!   `k` = 1: the pick's `gate`, `up`, activation, weight and `down`, its `K` chain within its
//!   expert from zero), at 37 tokens (two tile rows of pages' sources, a ragged last), plain
//!   layout. The routed layer of all `k` picks (one `down` chain over the token's blocks) has
//!   other bits, which shows the grouped form ran.
//! - **Two cards.** With the experts dealt by expert over ttsim's two chips (`burn_tt::tp`, the
//!   halves' layout), the grouped layer is one card's grouped layer over the halves' layout bit for
//!   bit: each card sums its own picks in order (the other card's picks its zero row), then the
//!   cards' sums, card 0's first.
//!
//! - **Traced.** On `Tt`, captured as a trace and replayed over other tokens, the grouped layer is
//!   the eager layer's bits, on one card and on two (the route plan's constants kept for the
//!   replays).
//!
//! Negative control: the oracle with the picks added in reverse order differs, so the order is
//! what the gate pins.

#![cfg(not(feature = "silicon"))]

use burn::tensor::activation::silu;
use burn::tensor::{Int, Tensor, TensorData};
use tt_kernels::session::{Session, TileChoice};
use tt_models::moe::{
    probe_dense_combine, probe_dense_combines, probe_skip_from, routed_experts, set_grouped_rows,
    DenseExperts, ExpertLayout, Routing,
};
use tt_tests::tp::fractions;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const EXPERTS: usize = 8;
const K: usize = 4;
const FF: usize = 64;
const HIDDEN: usize = 96;
const TOKENS: usize = 37;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Each token's `K` distinct experts, ascending, from a fixed pseudo-random draw.
fn chosen() -> Vec<i32> {
    let mut s: u64 = 0x9e37_79b9;
    let mut out = Vec::new();
    for _ in 0..TOKENS {
        let mut row: Vec<i32> = Vec::new();
        while row.len() < K {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let e = ((s >> 33) % EXPERTS as u64) as i32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        row.sort();
        out.extend(row);
    }
    out
}

/// The experts' matrices, `[HIDDEN, blocks FF]` (`gate`, `up`) and `[blocks FF, HIDDEN]`
/// (`down`); with `halves` each half closed by a zero block (`[E0..h, Z, Eh..E, Z]`).
fn matrices(halves: bool) -> [(Vec<f32>, [usize; 2]); 3] {
    let blocks = EXPERTS + if halves { 2 } else { 0 };
    let expert_of = |b: usize| -> Option<usize> {
        if !halves {
            return Some(b);
        }
        let h = EXPERTS / 2;
        match b {
            b if b < h => Some(b),
            b if b == h || b == EXPERTS + 1 => None,
            b => Some(b - 1),
        }
    };
    let cols = |seed: u64| {
        let v = fractions(seed, HIDDEN * EXPERTS * FF);
        let mut out = vec![0.0f32; HIDDEN * blocks * FF];
        for r in 0..HIDDEN {
            for b in 0..blocks {
                if let Some(e) = expert_of(b) {
                    for c in 0..FF {
                        out[r * blocks * FF + b * FF + c] = v[r * EXPERTS * FF + e * FF + c];
                    }
                }
            }
        }
        (out, [HIDDEN, blocks * FF])
    };
    let down = {
        let v = fractions(33, EXPERTS * FF * HIDDEN);
        let mut out = vec![0.0f32; blocks * FF * HIDDEN];
        for b in 0..blocks {
            if let Some(e) = expert_of(b) {
                for r in 0..FF {
                    for c in 0..HIDDEN {
                        out[(b * FF + r) * HIDDEN + c] = v[(e * FF + r) * HIDDEN + c];
                    }
                }
            }
        }
        (out, [blocks * FF, HIDDEN])
    };
    [cols(31), cols(32), down]
}

fn experts<B: burn::tensor::backend::Backend>(halves: bool, d: &B::Device) -> DenseExperts<B> {
    let [g, u, w] =
        matrices(halves).map(|(v, dims)| Tensor::<B, 2>::from_data(TensorData::new(v, dims), d));
    DenseExperts::new(g, u, w)
}

fn layout(halves: bool) -> ExpertLayout {
    ExpertLayout {
        experts: EXPERTS,
        ff: FF,
        zeros: match halves {
            true => burn_tt::Zeros::Halves,
            false => burn_tt::Zeros::None,
        },
    }
}

fn routing<B: burn::tensor::backend::Backend>(d: &B::Device) -> Routing<B> {
    Routing {
        ids: Tensor::<B, 2, Int>::from_data(TensorData::new(chosen(), [TOKENS, K]), d),
        weights: Tensor::<B, 2>::from_data(
            TensorData::new(fractions(34, TOKENS * K), [TOKENS, K]),
            d,
        ),
        experts: EXPERTS,
    }
}

fn x_in<B: burn::tensor::backend::Backend>(d: &B::Device) -> Tensor<B, 2> {
    x_seeded::<B>(35, d)
}

fn x_seeded<B: burn::tensor::backend::Backend>(seed: u64, d: &B::Device) -> Tensor<B, 2> {
    Tensor::<B, 2>::from_data(
        TensorData::new(fractions(seed, TOKENS * HIDDEN), [TOKENS, HIDDEN]),
        d,
    )
}

fn act<B: burn::tensor::backend::Backend>(g: Tensor<B, 2>, u: Tensor<B, 2>) -> Tensor<B, 2> {
    silu(g) * u
}

/// The layer grouped by expert.
fn grouped<B: burn::tensor::backend::Backend>(
    e: &DenseExperts<B>,
    halves: bool,
    d: &B::Device,
) -> Vec<f32> {
    grouped_on::<B>(e, halves, x_in::<B>(d), d)
}

/// The layer grouped by expert over the tokens `x`.
fn grouped_on<B: burn::tensor::backend::Backend>(
    e: &DenseExperts<B>,
    halves: bool,
    x: Tensor<B, 2>,
    d: &B::Device,
) -> Vec<f32> {
    grouped_over::<B>(e, layout(halves), x, d)
}

/// The layer grouped by expert over the tokens `x`, its experts in `layout`.
fn grouped_over<B: burn::tensor::backend::Backend>(
    e: &DenseExperts<B>,
    layout: ExpertLayout,
    x: Tensor<B, 2>,
    d: &B::Device,
) -> Vec<f32> {
    set_grouped_rows(1);
    let y = routed_experts(layout, e, x, &routing::<B>(d), &act::<B>)
        .expect("the card takes the grouped layer");
    set_grouped_rows(usize::MAX);
    y.try_into_data()
        .unwrap_or_else(|e| panic!("{e:?}"))
        .to_vec::<f32>()
        .unwrap()
}

/// The oracle: the routed layer of each pick alone, added in `order`.
fn per_pick<B: burn::tensor::backend::Backend>(
    e: &DenseExperts<B>,
    order: &[usize],
    d: &B::Device,
) -> Vec<f32> {
    set_grouped_rows(usize::MAX);
    let r = routing::<B>(d);
    let mut y: Option<Tensor<B, 2>> = None;
    for &j in order {
        let one = Routing {
            ids: r.ids.clone().narrow(1, j, 1),
            weights: r.weights.clone().narrow(1, j, 1),
            experts: EXPERTS,
        };
        let p = routed_experts(layout(false), e, x_in::<B>(d), &one, &act::<B>)
            .expect("the routed layer");
        y = Some(match y {
            None => p,
            Some(s) => s + p,
        });
    }
    y.unwrap().into_data().to_vec::<f32>().unwrap()
}

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

/// A file the forked children hand results back through, named by the parent's process (the
/// first call, made in the parent, fixes it).
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step352_{name}_{parent}.bin"))
}

fn save(name: &str, v: &[u32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<u32> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    b.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn on_one_card_the_grouped_layer_is_each_picks_routed_layer_added_in_order() {
    tt_tests::burn_device::with_device(device_config(), |d| {
        type B = burn_tt::TtBackend;
        let e = experts::<B>(false, &d);
        let dense_before = probe_dense_combines();
        let got = grouped::<B>(&e, false, &d);
        assert!(got.iter().any(|&v| v != 0.0), "a result");
        // One card's experts combine from a `down` written as dense rows (`step361_rows_combine`),
        // the face-row combine's bits.
        assert_eq!(
            probe_dense_combines(),
            dense_before + 1,
            "the dense combine ran"
        );
        probe_dense_combine(false);
        let faces = grouped::<B>(&e, false, &d);
        probe_dense_combine(true);
        assert_eq!(
            probe_dense_combines(),
            dense_before + 1,
            "the face-row combine ran"
        );
        assert_eq!(
            bits(&got),
            bits(&faces),
            "the dense combine is the face rows'"
        );
        let order: Vec<usize> = (0..K).collect();
        let want = per_pick::<B>(&e, &order, &d);
        assert_eq!(
            bits(&got),
            bits(&want),
            "the picks' partials added in order"
        );
        // Negative control: the picks added in reverse order differ somewhere.
        let reversed: Vec<usize> = (0..K).rev().collect();
        let other = per_pick::<B>(&e, &reversed, &d);
        assert_ne!(bits(&got), bits(&other), "the order is pinned");
        // The grouped form ran: the routed layer of all `k` picks (`routed_experts`' other form,
        // one `down` chain over a token's blocks) has other bits.
        set_grouped_rows(usize::MAX);
        let routed = routed_experts(
            layout(false),
            &e,
            x_in::<B>(&d),
            &routing::<B>(&d),
            &act::<B>,
        )
        .expect("the routed layer")
        .into_data()
        .to_vec::<f32>()
        .unwrap();
        assert_ne!(bits(&got), bits(&routed), "the grouped form ran");
        println!("MEASURE grouped experts: {TOKENS} tokens, {K} picks, one card, bit for bit");
    });
}

/// Experts whole on one card with one zero block past the last (a pipeline's stage): unused pages
/// name it and read nothing, and the layer is the plain layout's bit for bit, every page read. The
/// control: pages from the last chosen expert on taken as unused give other bits.
#[test]
fn one_zero_block_past_the_experts_changes_no_bit() {
    tt_tests::burn_device::with_device(device_config(), |d| {
        type B = burn_tt::TtBackend;
        let plain = experts::<B>(false, &d);
        let want = bits(&grouped::<B>(&plain, false, &d));
        let last = ExpertLayout {
            zeros: burn_tt::Zeros::Last,
            ..layout(false)
        };
        assert_eq!(last.blocks(), EXPERTS + 1);
        let n = last.blocks() * FF;
        let [g, u, w] = matrices(false);
        let on = |v: Vec<f32>, [r, c]: [usize; 2], dim: usize| {
            let dims = if dim == 1 { [r, n] } else { [n, c] };
            Tensor::<B, 2>::from_data(TensorData::new(last.lay_out(v, r, c, dim), dims), &d)
        };
        let e = DenseExperts::new(on(g.0, g.1, 1), on(u.0, u.1, 1), on(w.0, w.1, 0));
        // Large values left where a skipped page's rows would be.
        let huge = Tensor::<B, 2>::full([TOKENS, HIDDEN], 1e30, &d);
        let stale = grouped_over::<B>(&e, last, huge, &d);
        assert!(
            stale.iter().any(|v| v.is_nan() || v.abs() >= 1e20),
            "the poison took"
        );
        assert_eq!(
            bits(&grouped_over::<B>(&e, last, x_in::<B>(&d), &d)),
            want,
            "a zero block past the experts"
        );
        let chosen = *chosen().iter().max().expect("a pick") as usize;
        probe_skip_from(Some(chosen));
        let skipped = bits(&grouped_over::<B>(&e, last, x_in::<B>(&d), &d));
        probe_skip_from(None);
        assert_ne!(skipped, want, "expert {chosen}'s pages skipped");
    });
}

#[test]
fn on_two_cards_the_grouped_layer_is_one_cards_halves_layer() {
    let _ = saved("");
    tt_tests::burn_device::with_device(device_config(), |d| {
        type B = burn_tt::TtBackend;
        let e = experts::<B>(true, &d);
        // Every page read: the two cards skip their unused pages (`docs/plans/operand-reuse.md`
        // R1), and must give these bits.
        probe_skip_from(Some(usize::MAX));
        save("one_card", &bits(&grouped::<B>(&e, true, &d)));
        probe_skip_from(None);
    });
    let oracle = load("one_card");
    if let Err(err) = fork_scope(|| {
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        type B = burn_tt::Tt;
        let e = experts::<B>(true, &d);
        for m in e.matrices() {
            let dim = if std::ptr::eq(m, e.matrices()[2]) {
                0
            } else {
                1
            };
            burn_tt::tp::place_experts(&m.val(), dim, EXPERTS).expect("dealt");
        }
        // Large values left in both cards' L1 slots and freed GDDR: a skipped page's rows, were
        // anything to read them.
        let huge = Tensor::<B, 2>::full([TOKENS, HIDDEN], 1e30, &d);
        let stale = grouped_on::<B>(&e, true, huge, &d);
        assert!(
            stale.iter().any(|v| v.is_nan() || v.abs() >= 1e20),
            "the poison took"
        );
        let got = bits(&grouped::<B>(&e, true, &d));
        assert_eq!(got, oracle, "two cards: one card's halves layer");
    }) {
        panic!("{err}");
    }
}

/// The grouped layer on `Tt` captured as a trace over its tokens (seed 35), then replayed over
/// other tokens (seed 36): the capture's bits and the replay's.
fn traced(e: &DenseExperts<burn_tt::Tt>, halves: bool, d: &burn_tt::TtDevice) -> [Vec<u32>; 2] {
    type B = burn_tt::Tt;
    let x = x_seeded::<B>(35, d);
    let r = routing::<B>(d);
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    set_grouped_rows(1);
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        let y = routed_experts(layout(halves), e, x.clone(), &r, &act::<B>)
            .expect("the card takes the grouped layer");
        vec![burn_tt::resolve_float_tensor(&y.into_primitive().tensor())]
    })
    .unwrap();
    set_grouped_rows(usize::MAX);
    let again = trace
        .run(vec![burn_tt::InputPayload::F32(fractions(
            36,
            TOKENS * HIDDEN,
        ))])
        .unwrap();
    [
        bits(out[0].as_f32().unwrap()),
        bits(again[0].as_f32().unwrap()),
    ]
}

#[test]
fn traced_the_grouped_layer_is_its_eager_layer() {
    tt_tests::burn_device::with_device(device_config(), |d| {
        let plain = experts::<burn_tt::TtBackend>(false, &d);
        let want = [35, 36].map(|seed| {
            bits(&grouped_on::<burn_tt::TtBackend>(
                &plain,
                false,
                x_seeded::<burn_tt::TtBackend>(seed, &d),
                &d,
            ))
        });
        assert_ne!(want[0], want[1], "the replay's tokens are other tokens");
        let fused = experts::<burn_tt::Tt>(false, &d);
        let [captured, replayed] = traced(&fused, false, &d);
        assert_eq!(captured, want[0], "one card: the capture");
        assert_eq!(replayed, want[1], "one card: a replay over other tokens");
    });
}

#[test]
fn traced_on_two_cards_the_grouped_layer_is_one_cards_halves_layer() {
    let _ = saved("");
    tt_tests::burn_device::with_device(device_config(), |d| {
        type B = burn_tt::TtBackend;
        let e = experts::<B>(true, &d);
        probe_skip_from(Some(usize::MAX));
        for seed in [35, 36] {
            let y = grouped_on::<B>(&e, true, x_seeded::<B>(seed, &d), &d);
            save(&format!("halves_{seed}"), &bits(&y));
        }
        probe_skip_from(None);
    });
    let want = [load("halves_35"), load("halves_36")];
    if let Err(err) = fork_scope(|| {
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        let e = experts::<burn_tt::Tt>(true, &d);
        for (n, m) in e.matrices().into_iter().enumerate() {
            burn_tt::tp::place_experts(&m.val(), if n == 2 { 0 } else { 1 }, EXPERTS)
                .expect("dealt");
        }
        let [captured, replayed] = traced(&e, true, &d);
        assert_eq!(captured, want[0], "two cards: the capture");
        assert_eq!(replayed, want[1], "two cards: a replay over other tokens");
    }) {
        panic!("{err}");
    }
}

/// A capture whose exchange is refused (S9.4: a chunk's exchanges past a sender's descriptors,
/// forced here by `mesh::probe_list_pieces`) is refused as an error naming the exchange, even
/// with a state written in place after it (a decode cache's scatter), and the device goes on: the
/// same capture without the probe is the oracle's bits. (Before: the in-place write panicked on
/// the earlier failure, and burn-fusion's stream after it, "Should have handle for tensor".)
#[test]
fn a_capture_refused_by_its_exchange_is_an_error_and_the_device_goes_on() {
    let _ = saved("");
    tt_tests::burn_device::with_device(device_config(), |d| {
        type B = burn_tt::TtBackend;
        let e = experts::<B>(true, &d);
        save("refused", &bits(&grouped::<B>(&e, true, &d)));
    });
    let want = load("refused");
    if let Err(err) = fork_scope(|| {
        type B = burn_tt::Tt;
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        let e = experts::<B>(true, &d);
        for (n, m) in e.matrices().into_iter().enumerate() {
            burn_tt::tp::place_experts(&m.val(), if n == 2 { 0 } else { 1 }, EXPERTS)
                .expect("dealt");
        }
        let x = x_in::<B>(&d);
        let r = routing::<B>(&d);
        let rows: Vec<i32> = (0..TOKENS as i32).collect();
        let rows = Tensor::<B, 2, Int>::from_data(TensorData::new(rows, [TOKENS, 1]), &d);
        let capture = |state: &Tensor<B, 2>| {
            let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
            let held = burn_tt::resolve_float_tensor(&state.clone().into_primitive().tensor());
            set_grouped_rows(1);
            let got = burn_tt::TracedInference::capture_with_state(&[&input], || {
                let y = routed_experts(layout(true), &e, x.clone(), &r, &act::<B>)
                    .expect("the card takes the grouped layer");
                let new = state.clone().scatter_nd(
                    rows.clone(),
                    y.clone(),
                    burn::tensor::IndexingUpdateOp::Assign,
                );
                (
                    vec![burn_tt::resolve_float_tensor(&y.into_primitive().tensor())],
                    vec![(
                        burn_tt::resolve_float_tensor(&new.into_primitive().tensor()),
                        held.clone(),
                    )],
                )
            });
            set_grouped_rows(usize::MAX);
            got
        };
        let state = Tensor::<B, 2>::zeros([64, HIDDEN], &d);
        tt_kernels::mesh::probe_list_pieces(Some(0));
        let refused = capture(&state);
        tt_kernels::mesh::probe_list_pieces(None);
        match refused {
            Ok(_) => panic!("a capture past its exchange's room was kept"),
            Err(e) => assert!(
                e.to_string().contains("outgrow one loaded list"),
                "refused for the exchange: {e}"
            ),
        }
        let state = Tensor::<B, 2>::zeros([64, HIDDEN], &d);
        let (_trace, out) = capture(&state).expect("the same capture, the probe off");
        assert_eq!(
            bits(out[0].as_f32().unwrap()),
            want,
            "after a refusal: the oracle's bits"
        );
    }) {
        panic!("{err}");
    }
}

/// The tensor-parallel engine over ttsim's two chips, attached as Burn device 0 (`step302`'s).
fn attach_tp() -> burn_tt::AttachGuard {
    use burn_tt::tp::TpEngine;
    use tt_device::Device;
    use tt_isa::eth::Ethernet;
    use tt_kernels::link::Link;
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::mesh::Mesh;
    const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];
    burn_tt::attach(burn_tt::TtDevice::new(0), |serve| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path())
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let mut s = Session::open(
                    Device::open(t).unwrap(),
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
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1)
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let mut engine =
            TpEngine::new(mesh, SrcRoute::Tf32FromFp32, Fidelity::HiFi4, 1 << 40, 1024)?;
        serve.serve(&mut engine);
        Ok(())
    })
    .unwrap()
}
