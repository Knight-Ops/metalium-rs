//! The checks against programs that are right and ones broken on purpose, without a card.

use super::*;
use crate::matmul::weight_stream::Shape;
use crate::tensor::{DramAlloc, Elem, TensorError};
use tt_isa::dram::Dram;

/// A card's columns and `rows` of its rows.
fn units(rows: u8) -> Vec<At> {
    let columns = (1..=7).chain(10..=14);
    (2..2 + rows)
        .flat_map(|y| columns.clone().map(move |x| (x, y)))
        .collect()
}

fn card(tiles: &[At]) -> Card<'_> {
    Card {
        tiles,
        channels: 0xFF,
        arena: crate::l1::arena(),
    }
}

/// `[m, k, n]` tiles on the units at `tiles`, cut as `cut`.
fn program([m, k, n]: [usize; 3], tiles: &[At], cut: Option<Shape>) -> CompiledProgram {
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let mut tensor = |r: usize, c: usize| {
        DramTensor::alloc_elem(&mut alloc, r * 32, c * 32, Elem::BF16).unwrap()
    };
    let (a, b) = (tensor(m, k), tensor(k, n));
    let gemm = Gemm {
        a: &a,
        b: &b,
        fidelity: Fidelity::HiFi2,
        out: Elem::F32,
        cut,
    };
    gemm.compile(&mut alloc, tiles).unwrap()
}

const CUT: Shape = Shape {
    rows: 2,
    kq: 2,
    parts: 2,
    groups: 1,
    ring: 3,
};

#[test]
fn a_program_passes_and_each_broken_one_is_refused_by_its_own_check() {
    let tiles = units(4);
    let made = || program([7, 14, 23], &tiles, Some(CUT));
    made().check(&card(&tiles)).unwrap();
    let broken = |how| {
        let mut program = made();
        assert!(program.forge(how), "{how:?}: nothing to break");
        program.check(&card(&tiles))
    };
    // What only the product shows: the gate on the device holds these two to it.
    assert_eq!(broken(Forgery::SwappedStrips), Ok(()));
    assert_eq!(broken(Forgery::WrongStride), Ok(()));
    let refused = |how| broken(how).unwrap_err();
    assert!(matches!(
        refused(Forgery::DroppedCredit),
        CompiledError::Stalls { .. }
    ));
    assert!(matches!(
        refused(Forgery::KeptCount),
        CompiledError::Uncleared { .. }
    ));
    assert!(matches!(
        refused(Forgery::StrayMulticast),
        CompiledError::Stranger { .. }
    ));
    assert!(matches!(
        refused(Forgery::UndeclaredResult),
        CompiledError::Undeclared { writes: true, .. }
    ));
}

/// Jobs laid out for tiles the card does not have in that order, one of them fused off.
#[test]
fn a_program_for_another_cards_tiles_is_refused() {
    let tiles = units(4);
    let made = program([7, 14, 23], &tiles, Some(CUT));
    let mut harvested = tiles;
    harvested.remove(3);
    let refused = made.check(&card(&harvested));
    assert!(matches!(refused, Err(CompiledError::OtherTiles { .. })));
}

/// A plan made for an arena that a capture has since made smaller.
#[test]
fn a_plan_outside_the_arena_is_refused() {
    let tiles = units(4);
    let made = program([7, 14, 23], &tiles, Some(CUT));
    let mut card = card(&tiles);
    card.arena.end = card.arena.base + 4096;
    assert!(matches!(made.check(&card), Err(CompiledError::Plan(_))));
}

/// Two senders side by side above two rectangles, the second's tree through the first's.
#[test]
fn multicasts_that_cross_are_refused() {
    let tiles = units(4);
    let mut made = program([8, 12, 16], &tiles, Some(Shape { parts: 1, ..CUT }));
    made.check(&card(&tiles)).unwrap();
    // The sender's job on a second tile in the same column, its words its own.
    let sends = |job: &Vec<_>| matches!(job[..], [crate::tensor::Step::Transfer { .. }]);
    let sender = made.work.jobs.iter().position(sends).unwrap();
    let idle = made.work.jobs.iter().position(Vec::is_empty).unwrap();
    made.work.jobs[idle] = made.work.jobs[sender].clone();
    let refused = made.check(&card(&tiles));
    assert!(matches!(
        refused,
        Err(CompiledError::CrossedMulticasts { .. })
    ));
}

/// Every cut chosen on a card's 120 units passes the checks, over products of few and many rows and both
/// formats of `B`, and none is where no sender has a seat.
#[test]
fn the_cuts_chosen_pass() {
    let tiles = units(10);
    for (m, k, n) in [4, 8, 30, 64].into_iter().flat_map(|m| {
        let ends = [(64, 386), (256, 64), (64, 512), (208, 136)];
        ends.map(|(k, n)| (m, k, n))
    }) {
        for (b, fidelity) in [(Elem::BFP8, Fidelity::Lo), (Elem::BF16, Fidelity::HiFi2)] {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let mut tensor = |r: usize, c: usize, elem| {
                DramTensor::alloc_elem(&mut alloc, r * 32, c * 32, elem).unwrap()
            };
            let (a, b) = (tensor(m, k, Elem::BF16), tensor(k, n, b));
            let gemm = Gemm {
                a: &a,
                b: &b,
                fidelity,
                out: Elem::BF16,
                cut: None,
            };
            let cut = gemm.quickest(&tiles);
            let made = gemm.compile(&mut alloc, &tiles);
            let made = made.unwrap_or_else(|e| panic!("[{m}, {k}, {n}] {fidelity:?}: {e}"));
            println!("[{m}, {k}, {n}] {fidelity:?}: {cut:?}");
            let passed = made.check(&card(&tiles));
            passed.unwrap_or_else(|e| panic!("[{m}, {k}, {n}] {cut:?}: {e}"));
        }
    }
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let of = [(2, 4), (4, 4)]
        .map(|(r, c)| DramTensor::alloc_elem(&mut alloc, r * 32, c * 32, Elem::BF16).unwrap());
    let gemm = Gemm {
        a: &of[0],
        b: &of[1],
        fidelity: Fidelity::Lo,
        out: Elem::BF16,
        cut: None,
    };
    let none = gemm.compile(&mut alloc, &tiles[..1]);
    assert!(matches!(none, Err(TensorError::Shape(_))));
}
