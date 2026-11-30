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

/// The layer's weights twice: replicated (`[0]`, the oracle's) and dealt by expert (`[1]`).
fn layer(e: &mut E<'_>) -> Layer {
    let x = e.upload(&fractions(1, HIDDEN), 1, HIDDEN).unwrap();
    let mut two = |seed, rows, cols, dim| {
        let v = experts_matrix(seed, rows, cols, dim);
        let rep = e.upload(&v, rows, cols).unwrap();
        let split = e.upload(&v, rows, cols).unwrap();
        e.place_experts(split, dim, EXPERTS).unwrap();
        [rep, split]
    };
    Layer {
        x,
        gate: two(2, HIDDEN, BLOCKS * FF, 1),
        up: two(3, HIDDEN, BLOCKS * FF, 1),
        down: two(4, BLOCKS * FF, HIDDEN, 0),
    }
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
