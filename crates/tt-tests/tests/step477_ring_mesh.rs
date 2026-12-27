//! A mesh of more than two cards (`docs/guide/multi-card.md`, "Two cards, or a ring"), on the
//! four-chip simulator, whose chips are a ring 0-1-2-3-0 with two links between neighbours:
//!
//! * a gather over the whole ring, over two and three of its cards in a line, and a move
//!   between neighbours bring every part bit for bit, ragged shapes and several tensors too;
//! * the parts gathered and added in card order on each card are, bit for bit, the sum one card
//!   makes of the four;
//! * a trace of such steps, each from what the last gathered, its GDDR reused, replays with new
//!   inputs as one card computes them, in step and with each card in turn running behind;
//! * refused by name: a move between cards that are not neighbours, a group out of order, and
//!   tensors of the wrong shape;
//! * negative controls: with one card's receivers parked only the parts that reach or pass it are
//!   missing, reported and not hung.

#![cfg(not(feature = "silicon"))]
// `c` names a card: it indexes the mesh and each card's tensors alike.
#![allow(clippy::needless_range_loop)]

use tt_device::Device;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::{Mesh, Move, RingTopology};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Eltwise};
use tt_tests::harness::BUDGET;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const N: usize = 4;
type M<'a, 'b> = &'a mut Mesh<LibTtsim<'b>>;

fn topology() -> RingTopology {
    let cables = tt_tests::topology::links(&tt_tests::topology::BH_X4_CABLES);
    RingTopology::new(&[0, 1, 2, 3], &cables).unwrap()
}

fn with_ring(tiles: usize, f: impl FnOnce(M<'_, '_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x4_lib_path()).unwrap();
        let sessions = sim.transports().into_iter().map(|t| {
            let dev = Device::open(t).unwrap();
            let roles = tt_firmware_images::ROLES;
            let mut s =
                Session::open(dev, roles, TileChoice::Count(tiles), |_, _| Ok(None)).unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s
        });
        let sessions = sessions.collect();
        let mut mesh = Mesh::new_ring(sessions, &topology(), tt_firmware_images::ETH_E1).unwrap();
        f(&mut mesh);
    }) {
        panic!("{e}");
    }
}

fn fractions(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const ADD: Eltwise = Eltwise {
    kind: tt_kernels::kind::ADD,
    scalar: 0.0,
    scalar2: 0.0,
};

/// `parts` added in order on `s`, each partial sum freed.
fn sum(s: &mut Session<LibTtsim<'_>>, parts: &[&DramTensor]) -> DramTensor {
    let mut acc = s.eltwise(ADD, parts[0], Some(parts[1])).unwrap();
    for p in &parts[2..] {
        let next = s.eltwise(ADD, &acc, Some(p)).unwrap();
        s.free(std::mem::replace(&mut acc, next)).unwrap();
    }
    acc
}

#[test]
fn a_gather_brings_every_part_to_every_card_bit_for_bit() {
    with_ring(2, |mesh| {
        assert_eq!(mesh.len(), N);
        assert_eq!(mesh.link_proofs().len(), 2 * N);
        assert_eq!(mesh.neighbours(0), [1, 3]);
        // Card c holds a [32 (c + 1), 40] part, wider than a tile and ragged, and a row.
        let shape = |c: usize, i: usize| [(32 * (c + 1), 40), (1, 64)][i];
        let data: Vec<Vec<Vec<f32>>> = (0..N)
            .map(|c| {
                let of = |i| fractions((10 * c + i) as u64 + 5, shape(c, i).0 * shape(c, i).1);
                (0..2).map(of).collect()
            })
            .collect();
        let held: Vec<Vec<DramTensor>> = (0..N)
            .map(|c| {
                let up = |i| {
                    let (rows, cols) = shape(c, i);
                    mesh.card(c).upload(&data[c][i], rows, cols).unwrap()
                };
                (0..2).map(up).collect()
            })
            .collect();
        let refs: Vec<Vec<&DramTensor>> = held.iter().map(|h| h.iter().collect()).collect();
        // The whole ring from either end and turned, then lines of two and three, one of them
        // across the wrap, and a card alone.
        let groups: [&[usize]; 7] = [
            &[0, 1, 2, 3],
            &[2, 3, 0, 1],
            &[3, 2, 1, 0],
            &[1, 2],
            &[3, 2],
            &[2, 3, 0],
            &[1],
        ];
        for group in groups {
            let parts: Vec<&[&DramTensor]> = group.iter().map(|&c| refs[c].as_slice()).collect();
            let got = mesh.all_gather(group, &parts).unwrap();
            mesh.settle().unwrap();
            for (i, of) in got.into_iter().enumerate() {
                let c = group[i];
                assert_eq!(of.len(), group.len());
                for (j, ts) in of.into_iter().enumerate() {
                    assert_eq!(ts.len(), if i == j { 0 } else { 2 }, "{group:?}");
                    for (t, want) in ts.into_iter().zip(&data[group[j]]) {
                        let got = mesh.card(c).download(&t).unwrap();
                        assert_eq!(bits(&got), bits(want), "{group:?}: card {c}, part {j}");
                        mesh.card(c).free(t).unwrap();
                    }
                }
            }
        }
        // One tensor between two neighbours, over the wrap, nothing sent back.
        let got = mesh.moved(&[(3, 0, &[&held[3][0]])]).unwrap();
        let got = mesh.card(0).download(&got[0][0]).unwrap();
        assert_eq!(bits(&got), bits(&data[3][0]));
    });
}

#[test]
fn what_a_ring_cannot_do_is_refused_by_name() {
    with_ring(2, |mesh| {
        let x: Vec<DramTensor> = (0..N)
            .map(|c| mesh.card(c).upload(&[1.0; 64], 1, 64).unwrap())
            .collect();
        let short = mesh.card(1).empty(1, 32, Elem::F32).unwrap();
        let refused = |r: Result<(), tt_kernels::mesh::MeshError>, what: &str| {
            let e = r.unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
        };
        let far = mesh.moved(&[(0, 2, &[&x[0]])]).map(drop);
        refused(far, "card 0 has no link to card 2");
        let wrong = Move {
            from: 0,
            to: 1,
            sent: &[&x[0]],
            into: &[&short],
        };
        refused(
            mesh.move_into(&[wrong]),
            "card 1's destination 0 is [1, 32]",
        );
        let parts: [&[&DramTensor]; 3] = [&[&x[0]], &[&x[2]], &[&x[1]]];
        let apart = mesh.all_gather(&[0, 2, 1], &parts).map(drop);
        refused(apart, "each a neighbour of the one before");
        let twice = mesh.all_gather(&[0, 1, 0], &parts).map(drop);
        refused(twice, "each once");
        let pair = mesh.exchange([&x[0], &x[1]]).map(drop);
        refused(pair, "a mesh of 4 cards");
        // None of them queued anything: the ring still exchanges.
        let parts: Vec<[&DramTensor; 1]> = x.iter().map(|t| [t]).collect();
        let parts: Vec<&[&DramTensor]> = parts.iter().map(|p| p.as_slice()).collect();
        mesh.all_gather(&[0, 1, 2, 3], &parts).unwrap();
        mesh.sync().unwrap();
    });
}

/// `rounds` replays of a trace of three steps, each card adding every card's part in card order
/// and scaling the sum by its own weight for the next, against one card doing all four's. `behind`
/// runs a long product before each replay, and one in each step between a gather's end and the sum
/// that reads what it brought: its neighbours go on to their next sends meanwhile, which must not
/// land there (`Session::landing`).
fn traced_steps(mesh: M<'_, '_>, behind: Option<usize>) {
    const STEPS: usize = 3;
    let (rows, cols) = (64, 96);
    let len = rows * cols;
    let mul = Eltwise {
        kind: tt_kernels::kind::MUL,
        ..ADD
    };
    let weights: Vec<Vec<f32>> = (0..N).map(|c| fractions(90 + c as u64, len)).collect();
    let up = |mesh: M<'_, '_>, c: usize, v: &[f32]| mesh.card(c).upload(v, rows, cols).unwrap();
    let x: Vec<_> = (0..N).map(|c| up(mesh, c, &vec![0.0; len])).collect();
    let w: Vec<_> = (0..N).map(|c| up(mesh, c, &weights[c])).collect();
    // One card's copy of all four's.
    let xs: Vec<_> = (0..N).map(|_| up(mesh, 0, &vec![0.0; len])).collect();
    let ws: Vec<_> = (0..N).map(|c| up(mesh, 0, &weights[c])).collect();
    let long = behind.map(|c| {
        let s = mesh.card(c);
        let a = s.upload(&fractions(7, 64 * 1024), 64, 1024).unwrap();
        let b = s.upload(&fractions(8, 1024 * 256), 1024, 256).unwrap();
        (a, b)
    });
    let run_long = |mesh: M<'_, '_>| {
        if let (Some(c), Some((a, b))) = (behind, &long) {
            let route = SrcRoute::Tf32FromFp32;
            let s = mesh.card(c);
            let p = s.matmul_dram(a, false, b, false, route, Fidelity::HiFi4, BUDGET);
            s.free(p.unwrap()).unwrap();
        }
    };
    for c in 0..N {
        mesh.card(c).set_capture_reuse(true);
    }
    mesh.sync().unwrap();
    mesh.begin_trace().unwrap();
    let mut cur: Vec<DramTensor> = x.clone();
    let mut sums = Vec::new();
    for step in 0..STEPS {
        let parts: Vec<[&DramTensor; 1]> = cur.iter().map(|t| [t]).collect();
        let parts: Vec<&[&DramTensor]> = parts.iter().map(|p| p.as_slice()).collect();
        let got = mesh.all_gather(&[0, 1, 2, 3], &parts).unwrap();
        run_long(mesh);
        let mut next = Vec::new();
        for (c, of) in got.into_iter().enumerate() {
            let all: Vec<&DramTensor> = (0..N)
                .map(|r| if r == c { &cur[c] } else { &of[r][0] })
                .collect();
            let s = mesh.card(c);
            let total = sum(s, &all);
            next.push(s.eltwise(mul, &total, Some(&w[c])).unwrap());
            for t in of.into_iter().flatten() {
                s.free(t).unwrap();
            }
            match step + 1 == STEPS {
                true => sums.push(total),
                false => s.free(total).unwrap(),
            }
        }
        for (c, t) in std::mem::replace(&mut cur, next).into_iter().enumerate() {
            if step > 0 {
                mesh.card(c).free(t).unwrap();
            }
        }
    }
    let trace = mesh.end_trace().unwrap();
    mesh.sync().unwrap();
    for round in 0..3u64 {
        let input: Vec<Vec<f32>> = (0..N)
            .map(|c| fractions(200 + 10 * round + c as u64, len))
            .collect();
        for c in 0..N {
            mesh.card(c).write(&x[c], &input[c]).unwrap();
            mesh.card(0).write(&xs[c], &input[c]).unwrap();
        }
        let s = mesh.card(0);
        let mut one: Vec<DramTensor> = xs.clone();
        let mut want = Vec::new();
        for _ in 0..STEPS {
            let total = sum(s, &one.iter().collect::<Vec<_>>());
            want = bits(&s.download(&total).unwrap());
            let scaled = ws.iter().map(|w| s.eltwise(mul, &total, Some(w)).unwrap());
            one = scaled.collect();
        }
        run_long(mesh);
        mesh.replay(&trace).unwrap();
        mesh.sync().unwrap();
        for c in 0..N {
            let got = mesh.card(c).download(&sums[c]).unwrap();
            assert_eq!(
                bits(&got),
                want,
                "round {round}, card {c}, behind {behind:?}"
            );
        }
    }
    mesh.release(trace).unwrap();
}

#[test]
fn traced_gathers_and_sums_replay_as_one_card_computes_them() {
    with_ring(4, |mesh| traced_steps(mesh, None));
}

#[test]
fn a_card_behind_the_others_changes_no_traced_sum() {
    for c in 0..N {
        with_ring(4, |mesh| traced_steps(mesh, Some(c)));
    }
}

#[test]
fn a_card_that_receives_nothing_is_reported_not_hung() {
    with_ring(2, |mesh| {
        let data: Vec<Vec<f32>> = (0..N).map(|c| fractions(40 + c as u64, 64)).collect();
        let x: Vec<DramTensor> = (0..N)
            .map(|c| mesh.card(c).upload(&data[c], 1, 64).unwrap())
            .collect();
        mesh.sync().unwrap();
        mesh.park_receiver(1).unwrap();
        let moves: [(usize, usize, &[&DramTensor]); 4] = [
            (0, 1, &[&x[0]]),
            (1, 2, &[&x[1]]),
            (2, 3, &[&x[2]]),
            (3, 0, &[&x[3]]),
        ];
        let got = mesh.moved(&moves).unwrap();
        let why = mesh.card(1).sync().unwrap_err().to_string();
        assert!(
            why.contains("WAIT_CREDIT")
                && why.contains(&format!("credit {}", tt_kernels::mesh::ARRIVED)),
            "{why}"
        );
        let diagnosis = mesh.diagnose();
        assert!(
            diagnosis.contains("card 1's unit 1 BELL") && diagnosis.contains("sender to card 3"),
            "{diagnosis}"
        );
        // The others' receivers run: what was sent to them came.
        for (to, from, t) in [(2, 1, &got[1]), (3, 2, &got[2]), (0, 3, &got[3])] {
            let got = mesh.card(to).download(&t[0]).unwrap();
            assert_eq!(bits(&got), bits(&data[from]), "card {from} to card {to}");
        }
    });
}

#[test]
fn a_cut_ring_is_refused_by_the_hop_it_lacks() {
    let mut cables = tt_tests::topology::links(&tt_tests::topology::BH_X4_CABLES);
    let cut = cables.iter().position(|c| (c.0, c.1) == (0, 3)).unwrap();
    cables.remove(cut);
    let e = RingTopology::new(&[0, 1, 2, 3], &cables).unwrap_err();
    assert!(
        e.to_string()
            .contains("cards 3 and 0 have 1 of the 2 links"),
        "{e}"
    );
}
