//! T5 of `docs/plans/tensor-parallelism.md` (design v2): a mixture-of-experts layer's experts dealt
//! by expert over two cards (`burn_tt::tp::TpEngine`, `Engine::place_experts`), on ttsim's two
//! chips (`bh_x2`).
//!
//! The claims, the engine driven directly (the model's own route is `step278`'s toy on two cards):
//! * **bit for bit the one-card oracle**: `gate` and `up` routed over each card's experts (an id the
//!   card does not hold reads its zero block), an element-wise op on each card's own values, and
//!   `down` routed over each card's experts as the halves of one sum (card 0's first) equal the
//!   oracle's two halves on replicated weights (each half's ids remapped on the host to its half
//!   of `[E0..h, Z, Eh..2h, Z]`, then `y0 + y1`), for ids all on card 0, all on card 1, and split;
//!   one exchange (the halves' sum), none for the ids or `gate`/`up`;
//! * **negative control**: card 1's local ids one expert off (`tp::probe_expert_ids_one_off`)
//!   changes the result where card 1 holds a chosen expert;
//! * **refusals by name**: each card's own values read back or read as a product's `A`, and an
//!   expert matrix read by a plain product.

#![cfg(not(feature = "silicon"))]

use burn_tt::tp::TpEngine;
use burn_tt::{BufferId, Engine};
use tt_device::Device;
use tt_isa::eth::Ethernet;
use tt_kernels::link::Link;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{Elem, Eltwise, Routed};
use tt_tests::tp::fractions;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

type E<'a> = TpEngine<LibTtsim<'a>>;

fn with_engine(f: impl FnOnce(&mut E<'_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = Device::open(t).unwrap();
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
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
        let mut engine =
            TpEngine::new(mesh, SrcRoute::Tf32FromFp32, Fidelity::HiFi4, 1 << 40, 1024).unwrap();
        f(&mut engine);
    }) {
        panic!("{e}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A small layer: `HIDDEN` wide, `EXPERTS` experts of `FF` columns (`FF / 32` tiles a block), `K`
/// chosen a token.
const HIDDEN: usize = 64;
const FF: usize = 64;
const EXPERTS: usize = 4;
const HELD: usize = EXPERTS / 2;
const K: usize = 2;
const BLOCK: usize = FF / 32;
const BLOCKS: usize = EXPERTS + 2;

/// `[E0..h, Z, Eh..2h, Z]`'s block of expert `e`.
fn block_of(e: usize) -> usize {
    e + e / HELD
}

/// A `[rows, cols]` matrix whose expert blocks along `dim` are random and whose zero blocks are
/// zero.
fn experts_matrix(seed: u64, rows: usize, cols: usize, dim: usize) -> Vec<f32> {
    let mut v = fractions(seed, rows * cols);
    let zero = [block_of(HELD - 1) + 1, block_of(EXPERTS - 1) + 1];
    for r in 0..rows {
        for c in 0..cols {
            let at = if dim == 1 { c } else { r } / FF;
            if zero.contains(&at) {
                v[r * cols + c] = 0.0;
            }
        }
    }
    v
}

struct Layer {
    x: BufferId,
    gate: [BufferId; 2],
    up: [BufferId; 2],
    down: [BufferId; 2],
}

/// The layer's weights twice: replicated (`[0]`, the oracle's) and dealt by expert (`[1]`), stored
/// in `format` (`None` F32; a BFP format laid out for the products after each card's half is dealt,
/// as a model's are).
fn layer_in(e: &mut E<'_>, format: Option<tt_kernels::bfp::BfpFormat>) -> Layer {
    layer_made(e, format, false)
}

/// [`layer_in`], the dealt weights made as the host stores them (`host`): each card sent only its
/// half, packed on the host where `format` is a block format (`Engine::store_experts`), rather
/// than the whole matrix uploaded to both, dealt and stored on the cards.
fn layer_made(e: &mut E<'_>, format: Option<tt_kernels::bfp::BfpFormat>, host: bool) -> Layer {
    let x = e.upload(&fractions(1, HIDDEN), 1, HIDDEN).unwrap();
    let mut two = |seed, rows, cols, dim| {
        let v = experts_matrix(seed, rows, cols, dim);
        let stored = |e: &mut E<'_>, id: BufferId| match format {
            None => id,
            Some(f) => {
                let (s, _) = e.cast_bfp(id, Some(f)).unwrap();
                e.free(id);
                s
            }
        };
        let rep = e.upload(&v, rows, cols).unwrap();
        let rep = stored(e, rep);
        let split = if host {
            e.store_experts(&v, [rows, cols], dim, EXPERTS, format)
                .unwrap()
        } else {
            let split = e.upload(&v, rows, cols).unwrap();
            e.place_experts(split, dim, EXPERTS).unwrap();
            stored(e, split)
        };
        [rep, split]
    };
    Layer {
        x,
        gate: two(2, HIDDEN, BLOCKS * FF, 1),
        up: two(3, HIDDEN, BLOCKS * FF, 1),
        down: two(4, BLOCKS * FF, HIDDEN, 0),
    }
}

fn layer(e: &mut E<'_>) -> Layer {
    layer_in(e, None)
}

fn ids(e: &mut E<'_>, v: &[u32]) -> BufferId {
    e.upload_bits(v, 1, v.len(), Elem::I32).unwrap()
}

fn mul() -> Eltwise {
    Eltwise {
        kind: tt_kernels::kind::MUL,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// One token's experts: `gate`, `up`, `gate * up`, `down`, on the weights `w` (0 replicated, 1
/// dealt) with `ids`.
fn experts(e: &mut E<'_>, l: &Layer, w: usize, ids: BufferId) -> BufferId {
    let routed = |e: &mut E<'_>, a, b, mode| {
        e.matmul_routed(a, b, ids, [0, K], BLOCK, mode, None)
            .unwrap()
            .0
    };
    let g = routed(e, l.x, l.gate[w], Routed::Columns);
    let u = routed(e, l.x, l.up[w], Routed::Columns);
    let a = e.eltwise_op(mul(), g, Some(u), None).unwrap().0;
    let y = routed(e, a, l.down[w], Routed::Rows);
    for b in [g, u, a] {
        e.free(b);
    }
    y
}

/// The one-card oracle on the replicated weights: each card's half in turn (its ids remapped on
/// the host to its half of the layout, an id it does not hold to its zero block), then
/// `y0 + y1`.
fn oracle(e: &mut E<'_>, l: &Layer, chosen: &[usize]) -> Vec<f32> {
    let mut halves = Vec::new();
    for h in 0..2 {
        let local: Vec<u32> = chosen
            .iter()
            .map(|&id| match id / HELD == h {
                true => block_of(id) as u32,
                false => (h * (HELD + 1) + HELD) as u32,
            })
            .collect();
        let i = ids(e, &local);
        halves.push(experts(e, l, 0, i));
        e.free(i);
    }
    let add = Eltwise {
        kind: tt_kernels::kind::ADD,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let y = e
        .eltwise_op(add, halves[0], Some(halves[1]), None)
        .unwrap()
        .0;
    let v = e.download(y).unwrap();
    for b in [y, halves[0], halves[1]] {
        e.free(b);
    }
    v
}

/// Two cards: the global ids, each card over its own experts.
fn two_cards(e: &mut E<'_>, l: &Layer, chosen: &[usize]) -> (Vec<f32>, u64) {
    let global: Vec<u32> = chosen.iter().map(|&id| id as u32).collect();
    let i = ids(e, &global);
    let x0 = e.exchanges();
    let y = experts(e, l, 1, i);
    let v = e.download(y).unwrap();
    let crossed = e.exchanges() - x0;
    e.free(y);
    e.free(i);
    (v, crossed)
}

#[test]
fn experts_dealt_by_expert_are_the_one_card_oracles_bit_for_bit() {
    with_engine(|e| {
        let l = layer(e);
        for chosen in [[0, 1], [2, 3], [1, 2], [0, 3]] {
            let want = oracle(e, &l, &chosen);
            let (got, crossed) = two_cards(e, &l, &chosen);
            assert_eq!(bits(&got), bits(&want), "experts {chosen:?}");
            assert_eq!(
                crossed, 1,
                "experts {chosen:?}: one exchange, the halves' sum"
            );
            assert!(
                want.iter().any(|&v| v != 0.0),
                "experts {chosen:?}: a result"
            );
        }
        // Negative control: card 1's local ids one expert off.
        let chosen = [1, 3];
        let want = oracle(e, &l, &chosen);
        burn_tt::tp::probe_expert_ids_one_off(true);
        let (got, _) = two_cards(e, &l, &chosen);
        burn_tt::tp::probe_expert_ids_one_off(false);
        assert_ne!(bits(&got), bits(&want), "card 1's ids one off went unseen");
        // And off again, the oracle's.
        let (got, _) = two_cards(e, &l, &chosen);
        assert_eq!(bits(&got), bits(&want));
        println!("MEASURE tp experts: 4 routings bit for bit the oracle, one exchange each");
    });
}

/// The same with the experts stored BFP8 (the performance contract's): each card's half dealt as
/// F32, then cast and laid out for the products on its card (`Engine::cast_bfp` of experts dealt
/// by expert), against the oracle's weights cast whole.
#[test]
fn bfp8_experts_dealt_then_stored_are_the_one_card_oracles_bit_for_bit() {
    with_engine(|e| {
        let l = layer_in(e, Some(tt_kernels::bfp::BfpFormat::Bfp8));
        for chosen in [[0, 1], [2, 3], [1, 2]] {
            let want = oracle(e, &l, &chosen);
            let (got, _) = two_cards(e, &l, &chosen);
            assert_eq!(bits(&got), bits(&want), "BFP8 experts {chosen:?}");
        }
        println!("MEASURE tp experts: BFP8, dealt then stored, 3 routings bit for bit the oracle");
    });
}

/// Experts dealt on the host as they go up (`Engine::store_experts`, what a model's host-only
/// expert matrices take: each card sent its half only, packed there for BFP8), F32 and BFP8,
/// against the oracle's weights stored whole on each card.
#[test]
fn experts_dealt_on_the_host_are_the_one_card_oracles_bit_for_bit() {
    with_engine(|e| {
        for format in [None, Some(tt_kernels::bfp::BfpFormat::Bfp8)] {
            let l = layer_made(e, format, true);
            for chosen in [[0, 1], [2, 3], [1, 2]] {
                let want = oracle(e, &l, &chosen);
                let (got, crossed) = two_cards(e, &l, &chosen);
                assert_eq!(bits(&got), bits(&want), "{format:?} experts {chosen:?}");
                assert_eq!(crossed, 1, "{format:?} experts {chosen:?}: one exchange");
            }
        }
        // Refused by name as `place_experts` refuses: an odd count of experts.
        let v = vec![0f32; HIDDEN * BLOCKS * FF];
        let bad = e
            .store_experts(&v, [HIDDEN, BLOCKS * FF], 1, EXPERTS - 1, None)
            .unwrap_err()
            .to_string();
        assert!(bad.contains("an even count"), "{bad}");
        println!("MEASURE tp experts: dealt on the host, F32 and BFP8, bit for bit the oracle");
    });
}

#[test]
fn each_cards_own_values_and_dealt_experts_are_refused_elsewhere_by_name() {
    with_engine(|e| {
        let l = layer(e);
        let i = ids(e, &[0, 3]);
        let g = e
            .matmul_routed(l.x, l.gate[1], i, [0, K], BLOCK, Routed::Columns, None)
            .unwrap()
            .0;
        let read = e.download(g).unwrap_err().to_string();
        assert!(read.contains("differ per card"), "{read}");
        let w = e
            .upload(&fractions(9, K * FF * HIDDEN), K * FF, HIDDEN)
            .unwrap();
        let product = e.matmul_dram(g, false, w, false).unwrap_err().to_string();
        assert!(product.contains("differ per card"), "{product}");
        let plain = e
            .matmul_dram(l.x, false, l.gate[1], false)
            .unwrap_err()
            .to_string();
        assert!(plain.contains("dealt by expert"), "{plain}");
        // Not a layout of two halves each closed by a zero block.
        let odd = e
            .upload(&fractions(10, HIDDEN * 5 * FF), HIDDEN, 5 * FF)
            .unwrap();
        let bad = e.place_experts(odd, 1, EXPERTS).unwrap_err().to_string();
        assert!(bad.contains("closed by a zero"), "{bad}");
        println!("MEASURE tp experts: refusals named: {read} / {plain} / {bad}");
    });
}

/// The model's own MoE layer (`tt_models::inkling::moe_experts`, the routed form) on a one-layer
/// toy with the halves' layout (`InklingConfig::expert_halves`): on two cards, its experts dealt
/// by expert (`Inkling::place_experts`), bit for bit the one-card oracle (the same layout on one
/// chip: each half in turn, then their sum), for routings on card 0's experts, card 1's and both.
/// Where a token's experts are all one card's, the oracle is one card's single chain over the same
/// blocks bit for bit (the other half adds `+0`), an oracle for the oracle. **Negative control:**
/// card 1's local ids one off changes the result where card 1 holds a chosen expert.
#[test]
fn the_models_moe_layer_dealt_by_expert_is_the_one_card_oracles_bit_for_bit() {
    use burn::tensor::{Int, Tensor, TensorData};
    use burn_flex::{Flex, FlexDevice};
    use tt_models::inkling::{moe_experts, Inkling, InklingConfig, Routing, TOY};
    type B = burn_tt::TtBackend;
    let cfg = InklingConfig {
        experts: 8,
        top_k: 2,
        expert_ff: 64,
        expert_halves: true,
        ..TOY
    }
    .prelude(1);
    let host = Inkling::<Flex>::new(&cfg, &FlexDevice);
    // Experts 0..4 are card 0's, 4..8 card 1's.
    const ROUTINGS: [[i32; 2]; 3] = [[0, 3], [5, 6], [1, 6]];
    let x_host = fractions(21, cfg.hidden);
    let run = |d: &burn_tt::TtDevice, model: &Inkling<B>, chosen: [i32; 2], cfg: &InklingConfig| {
        let x = Tensor::<B, 2>::from_data(TensorData::new(x_host.clone(), [1, cfg.hidden]), d);
        let routing = Routing {
            ids: Tensor::<B, 2, Int>::from_data(TensorData::new(chosen.to_vec(), [1, 2]), d),
            weights: Tensor::<B, 2>::from_data(TensorData::new(vec![0.75f32, 0.5], [1, 2]), d),
            experts: cfg.experts,
        };
        let y = moe_experts(cfg, model.moe(0), None, x, &routing);
        bits(&y.into_data().to_vec::<f32>().unwrap())
    };
    let parent = std::process::id();
    let file = |name: &str| {
        std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("step302_moe_{name}_{parent}.bin"))
    };
    let save = |name: &str, rows: &[Vec<u32>]| {
        let words: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        std::fs::write(file(name), words).unwrap();
    };
    let load = |name: &str| -> Vec<Vec<u32>> {
        let b = std::fs::read(file(name)).unwrap();
        let _ = std::fs::remove_file(file(name));
        let words: Vec<u32> = b
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        words.chunks(cfg.hidden).map(|c| c.to_vec()).collect()
    };
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let model = host.copied_to::<B>(&d);
        let oracle: Vec<Vec<u32>> = ROUTINGS.iter().map(|&r| run(&d, &model, r, &cfg)).collect();
        // One chain over the same blocks (the layout's: card 1's expert `e` at block `e + 1`).
        let chain_cfg = InklingConfig {
            expert_halves: false,
            ..cfg
        };
        let block = |e: i32| e + e / 4;
        let chain: Vec<Vec<u32>> = ROUTINGS
            .iter()
            .map(|r| run(&d, &model, r.map(block), &chain_cfg))
            .collect();
        save("oracle", &oracle);
        save("chain", &chain);
    });
    let (oracle, chain) = (load("oracle"), load("chain"));
    for (i, r) in ROUTINGS.iter().enumerate() {
        let one_card = r.iter().all(|&e| e < 4) || r.iter().all(|&e| e >= 4);
        if one_card {
            assert_eq!(
                oracle[i], chain[i],
                "experts {r:?}: the oracle against one chain"
            );
        }
        assert!(oracle[i].iter().any(|&w| w != 0), "experts {r:?}: a result");
    }
    if let Err(e) = fork_scope(|| {
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        let model = host.copied_to::<B>(&d).place_experts().expect("dealt");
        for (i, &r) in ROUTINGS.iter().enumerate() {
            assert_eq!(
                run(&d, &model, r, &cfg),
                oracle[i],
                "experts {r:?}: two cards"
            );
        }
        burn_tt::tp::probe_expert_ids_one_off(true);
        let wrong = run(&d, &model, ROUTINGS[2], &cfg);
        burn_tt::tp::probe_expert_ids_one_off(false);
        assert_ne!(wrong, oracle[2], "card 1's ids one off went unseen");
        println!("MEASURE tp experts: the model's MoE layer on two cards, 3 routings bit for bit");
    }) {
        panic!("{e}");
    }
}

/// The tensor-parallel engine over ttsim's two chips, attached as Burn device 0 (`step292`'s).
fn attach_tp() -> burn_tt::AttachGuard {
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
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(
            sessions.try_into().ok().unwrap(),
            links,
            tt_firmware_images::ETH_E1,
        )
        .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let mut engine =
            TpEngine::new(mesh, SrcRoute::Tf32FromFp32, Fidelity::HiFi4, 1 << 40, 1024)?;
        serve.serve(&mut engine);
        Ok(())
    })
    .unwrap()
}
