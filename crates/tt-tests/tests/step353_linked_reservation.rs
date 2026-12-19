//! A linked op's programs stay placed until every unit's lists are queued (`Session::place_linked`,
//! `ProgramCache::set_reserving`).
//!
//! A pulled product (`Reuse::Pull`) is a linked op: a holder's gathers wait on credits from its
//! readers' copies. `place_linked` placed every unit's lists' programs before queueing any, but only
//! pinned them; a later list's placement on a full cache, and the queueing's own drains, unpin
//! everything and evict what no trace holds, so an earlier list's programs of the same op were
//! evicted and placed again while its partners' lists were already queued. On a near-full,
//! fragmented cache that second placement can be refused, and the partners then wait on the refused
//! unit's credits until the run times out: main's 256-row 40-layer Qwen4 runs on two cards
//! (`1797664296`, `1797680788`: B in `CREDIT_WAIT` on (7,4), a measured Pull{4} candidate refused
//! "scattered" on (6,5)).
//!
//! The scenario: eight units, one unit's cache cut (the refusal comes after the lists of the units
//! before it in a round were queued), three fixed-block traces captured first and held (other
//! traces' programs, fragmenting it), then a capture whose own products come first (protected), then
//! the pulled product. Its program log is read: within one linked op (`Reserving(true)` to
//! `UnreserveAll`) no program is uploaded twice on a unit. Main: 6-17 re-uploads at 7-9 KiB, 3-5 at
//! 12-16 KiB. Negative control: remove `!r.reserved` from `ProgramCache::clear_unheld` and the
//! 8 KiB case re-uploads. Each case also replays every trace and compares the product bit for bit
//! with the eager one, with no unit recovered.
//!
//! `cargo test --release -p tt-tests --test step353_linked_reservation`

use std::collections::HashMap;

use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::program_cache::{Event, Outcome};
use tt_kernels::session::Session;
use tt_kernels::tensor::{BlockStream, DramTensor, Reuse};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 8;
/// The unit whose cache is cut.
const CUT: usize = 5;
/// `[m, k, n]`: 64 rows, so every unit shares A and the pulled product links them.
const SHAPE: [usize; 3] = [64, 4096, 768];
/// The pulled product's block.
const BLOCK: [usize; 3] = [2, 2, 3];
/// The capture's own products ahead of it.
const INSIDE: [[usize; 3]; 3] = [[2, 4, 4], [2, 5, 2], [2, 2, 2]];

fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            tt_kernels::session::TileChoice::Count(UNITS),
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

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn product<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    block: [usize; 3],
    reuse: Reuse,
) -> Result<DramTensor, String> {
    s.set_block_stream(BlockStream::Fixed(block));
    s.set_operand_reuse(reuse).map_err(|e| e.to_string())?;
    s.matmul_dram(
        a,
        false,
        b,
        false,
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        BUDGET * 40,
    )
    .map_err(|e| e.to_string())
}

/// Programs uploaded again on a unit within one linked op: placed (a hit or an upload) after
/// `Reserving(true)`, then uploaded again before `UnreserveAll`. `(unit, programs)`, and the
/// number of linked-op windows seen.
fn uploaded_again(logs: &[Vec<Event>]) -> (Vec<(usize, usize)>, usize) {
    let (mut again, mut windows) = (Vec::new(), 0);
    for (u, log) in logs.iter().enumerate() {
        let mut op: Option<HashMap<u64, ()>> = None;
        let mut twice = 0;
        for e in log {
            match e {
                Event::Reserving(true) if op.is_none() => {
                    op = Some(HashMap::new());
                    windows += 1;
                }
                Event::UnreserveAll => op = None,
                Event::Place { hash, result, .. } => {
                    if let Some(seen) = op.as_mut() {
                        // A program refused (`full`) and placed later, after a segment break,
                        // was never evicted: only resident ones count.
                        if matches!(result, Outcome::Hit(_) | Outcome::Upload(_)) {
                            let before = seen.insert(*hash, ()).is_some();
                            if before && matches!(result, Outcome::Upload(_)) {
                                twice += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if twice > 0 {
            again.push((u, twice));
        }
    }
    (again, windows)
}

/// One case at `cache` bytes on the cut unit, the pulled product captured or not as `captures`
/// says (checked in the simulator's child: `fork_scope`).
fn case(cache: u64, captures: bool) {
    let pull = Reuse::Pull {
        holders: 4,
        b_holders: None,
    };
    with_session(|s| {
        let [m, k, n] = SHAPE;
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        let o = product(s, &a, &b, BLOCK, Reuse::Off).unwrap();
        let want = bits(&s.download(&o).unwrap());
        s.free(o).unwrap();
        s.limit_unit_program_cache(CUT, cache).unwrap();
        // Other traces' programs, held: they fragment the cut unit's cache.
        let mut fills = Vec::new();
        for blk in [[4, 4, 4], [2, 2, 2], [3, 5, 2]] {
            s.begin_trace().unwrap();
            let o = product(s, &a, &b, blk, Reuse::Off);
            match (o, s.end_trace()) {
                (Ok(o), Ok(id)) => fills.push((id, o)),
                (Ok(o), Err(_)) => s.free(o).unwrap(),
                (Err(_), _) => {}
            }
        }
        s.begin_trace().unwrap();
        // The capture's own programs first, protected: what the linked product must fit beside.
        let mut inside = Vec::new();
        for blk in INSIDE {
            if let Ok(o) = product(s, &a, &b, blk, Reuse::Off) {
                inside.push(o);
            }
        }
        s.set_program_log(true);
        let _ = s.take_program_log();
        let o = product(s, &a, &b, BLOCK, pull);
        let (again, windows) = uploaded_again(&s.take_program_log());
        s.set_program_log(false);
        let id = s.end_trace();
        assert!(
            windows > 0,
            "cache {cache}: the pulled product placed no linked op (nothing reserved): the scenario \
             no longer reaches `place_linked`"
        );
        assert!(
            again.is_empty(),
            "cache {cache}: a linked op's programs uploaded again before it was queued \
             (unit, programs): {again:?}"
        );
        assert_eq!(
            o.is_ok() && id.is_ok(),
            captures,
            "cache {cache}: the linked product captured; refused: {:?} {:?}",
            o.as_ref().err(),
            id.as_ref().err()
        );
        if let (Ok(o), Ok(id)) = (&o, &id) {
            for (fid, _) in &fills {
                s.replay(*fid).unwrap();
            }
            s.replay(*id).unwrap();
            assert!(
                bits(&s.download(o).unwrap()) == want,
                "cache {cache}: the replayed pulled product differs from the eager one"
            );
        }
        assert_eq!(
            s.probe_recoveries(),
            0,
            "cache {cache}: a unit was recovered"
        );
    });
}

/// At 8 KiB the cut unit cannot hold the linked op's lists together: refused before anything of it
/// is queued (main re-uploaded 17 programs within the op there). At 12 KiB it fits: captured, and
/// replayed bit for bit (main re-uploaded 3).
#[test]
fn a_linked_products_programs_stay_placed_until_it_is_queued() {
    case(8 << 10, false);
    case(12 << 10, true);
}
