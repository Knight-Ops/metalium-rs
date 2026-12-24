//! Traces that share their scratch (`docs/plans/traced-execution.md`, "Traces share their
//! scratch"; `tt_kernels::session::Session::set_shared_scratch`): a planned capture lays the
//! tensors that die in it in the GDDR earlier live traces keep only for theirs.
//!
//! The claims, on a session of four units, three traces of different chains:
//! - **Same bits.** Replayed in every order and at random, queued behind one another with no sync
//!   between, each trace's output is its chain's run eagerly, bit for bit, after the others have
//!   replayed; as with sharing off.
//! - **Less GDDR.** The three hold less than without sharing, and every byte comes back, whichever
//!   order they are released in, the ones left still replaying right.
//! - **Nothing that outlives a capture is shared.** A planned capture whose tensor does not die as
//!   it did in the plan pass is refused, and the session shares no more.
//!
//! The negative control (`probe_share_outputs`): outputs laid in shared slots too are written over
//! by another trace's replay.

use tt_kernels::kind;
use tt_kernels::session::{probe_share_outputs, Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_kernels::trace::TraceId;
use tt_ttsim::fork_scope;

/// A `[32, N]` tensor: eight tiles a unit.
const N: usize = 1024;
const UNITS: usize = 4;
/// Room for one of the chains' tensors a unit, not for two: the rest stay in GDDR.
const REGION: u64 = 40 << 10;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut r = Rng(seed | 1);
    (0..n)
        .map(|_| (r.next() % (1 << 20)) as f32 / (1 << 20) as f32 * 3.0 + 0.25)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn open(f: impl FnOnce(&mut Session<Transport<'_>>)) {
    let r = fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            tt_device::Device::open(sim.transport()).unwrap(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_residency(REGION);
        s.set_capture_reuse(true);
        f(&mut s);
    });
    if let Err(e) = r {
        panic!("{e}");
    }
}

type S<'a> = Session<Transport<'a>>;

/// The chains' ops.
const CHAINS: [&[u32]; 3] = [
    &[
        kind_sfpu::EXP,
        kind_sfpu::RECIP,
        kind::MUL,
        kind_sfpu::ABS,
        kind_sfpu::LOG,
        kind::ADD,
    ],
    &[
        kind::ADD,
        kind_sfpu::LOG,
        kind_sfpu::EXP,
        kind::MUL,
        kind_sfpu::RECIP,
        kind_sfpu::ABS,
        kind_sfpu::EXP,
        kind::MUL,
    ],
    &[
        kind::MUL,
        kind_sfpu::RECIP,
        kind::ADD,
        kind_sfpu::LOG,
        kind::MUL,
    ],
];

/// How many of each chain's tensors are alive beside the one being made: the first's scratch holds
/// all the others need.
const LIVE: [usize; 3] = [5, 3, 3];

/// Chain `c` of `x`: each op takes the last one's output, one of two inputs the oldest tensor still
/// alive too, which is freed once [`LIVE`] younger ones are. That of op `leak` is not: it comes back
/// beside the output.
fn chain(s: &mut S<'_>, c: usize, x: &DramTensor, leak: Option<usize>) -> Vec<DramTensor> {
    let mut alive: Vec<(usize, DramTensor)> = Vec::new();
    let mut out = Vec::new();
    let mut drop = |s: &mut S<'_>, (k, t): (usize, DramTensor)| match leak == Some(k) {
        true => out.push(t),
        false => s.free(t).unwrap(),
    };
    for (k, &kind) in CHAINS[c].iter().enumerate() {
        let two = kind == kind::MUL || kind == kind::ADD;
        let last = alive.last().map_or(x, |l| &l.1);
        let oldest = alive.first().map_or(x, |l| &l.1);
        let y = s.eltwise(op(kind), last, two.then_some(oldest)).unwrap();
        alive.push((k, y));
        if alive.len() > LIVE[c] {
            let t = alive.remove(0);
            drop(s, t);
        }
    }
    let (_, y) = alive.pop().expect("a chain has ops");
    for t in alive {
        drop(s, t);
    }
    out.insert(0, y);
    out
}

fn eager(s: &mut S<'_>, c: usize, seed: u64) -> Vec<u32> {
    let x = s.upload(&values(seed, 32 * N), 32, N).unwrap();
    let y = chain(s, c, &x, None).remove(0);
    let out = bits(&s.download(&y).unwrap());
    s.free(y).unwrap();
    s.free(x).unwrap();
    out
}

fn free_total(s: &S<'_>) -> u64 {
    s.dram_free_bytes_by_channel().unwrap().1
}

struct Traced {
    id: TraceId,
    x: DramTensor,
    y: DramTensor,
}

/// Chain `c` captured as Burn captures: a plan pass, released, then the capture applying its plan.
fn capture(s: &mut S<'_>, c: usize) -> Traced {
    let x = s.upload(&values(1, 32 * N), 32, N).unwrap();
    s.begin_trace_planning().unwrap();
    let y = chain(s, c, &x, None).remove(0);
    let id = s.end_trace().unwrap();
    s.free(y).unwrap();
    s.release_trace(id).unwrap();
    let plan = s.probe_last_plan().expect("the chain is planned");
    let resident = plan.plan.resident().count();
    // Some of its scratch is in GDDR, or there is nothing here to get wrong.
    assert!(
        resident + 2 < CHAINS[c].len(),
        "chain {c}: {resident} resident"
    );
    assert!(s.begin_trace_planned().unwrap());
    let y = chain(s, c, &x, None).remove(0);
    let id = s.end_trace().unwrap();
    Traced { id, x, y }
}

fn write(s: &mut S<'_>, t: &Traced, seed: u64) {
    let fresh = s.upload(&values(seed, 32 * N), 32, N).unwrap();
    s.copy_into(&fresh, &t.x).unwrap();
    s.free(fresh).unwrap();
}

/// The three traces captured with sharing `on`, replayed in each of the six orders after a few
/// at random, released in `order`: the GDDR they hold beside their inputs, and how many outputs were
/// wrong.
fn run(s: &mut S<'_>, on: bool, order: [usize; 3]) -> (u64, usize) {
    const SEEDS: u64 = 3;
    let want: Vec<Vec<Vec<u32>>> = (0..3)
        .map(|c| (0..SEEDS).map(|k| eager(s, c, 10 + k)).collect())
        .collect();
    s.sync().unwrap();
    let before = free_total(s);
    s.set_shared_scratch(on);
    let traces: Vec<Traced> = (0..3).map(|c| capture(s, c)).collect();
    assert_eq!(s.shared_scratch(), on, "no capture was refused");
    s.sync().unwrap();
    let held = before - free_total(s);
    let mut wrong = 0;
    let mut r = Rng(77);
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut last = [0u64; 3];
    for order in orders {
        // Every input first, then the replays back to back.
        for (c, t) in traces.iter().enumerate() {
            last[c] = r.next() % SEEDS;
            write(s, t, 10 + last[c]);
        }
        // A few in any order, then each once, `order`'s last trace over what the others left.
        let some: Vec<usize> = (0..4).map(|_| r.next() as usize % 3).collect();
        for c in some.into_iter().chain(order) {
            s.replay(traces[c].id).unwrap();
        }
        for (c, t) in traces.iter().enumerate() {
            let got = bits(&s.download(&t.y).unwrap());
            wrong += usize::from(got != want[c][last[c] as usize]);
        }
    }
    let mut left: Vec<Option<Traced>> = traces.into_iter().map(Some).collect();
    for c in order {
        let t = left[c].take().unwrap();
        s.free(t.y).unwrap();
        s.release_trace(t.id).unwrap();
        s.free(t.x).unwrap();
        // New tensors take what came back, and the traces left replay as before.
        let fill: Vec<DramTensor> = (0..4)
            .map(|k| s.upload(&values(90 + k, 32 * N), 32, N).unwrap())
            .collect();
        for t in left.iter().flatten() {
            write(s, t, 10);
            s.replay(t.id).unwrap();
        }
        for (t, want) in left.iter().zip(&want) {
            let Some(t) = t else { continue };
            wrong += usize::from(bits(&s.download(&t.y).unwrap()) != want[0]);
        }
        for (k, f) in fill.into_iter().enumerate() {
            let got = bits(&s.download(&f).unwrap());
            wrong += usize::from(got != bits(&values(90 + k as u64, 32 * N)));
            s.free(f).unwrap();
        }
    }
    s.sync().unwrap();
    assert_eq!(free_total(s), before, "sharing {on}: every byte back");
    assert_eq!(s.shared_scratch_bytes(), 0);
    (held, wrong)
}

#[test]
fn traces_that_share_their_scratch_replay_in_any_order() {
    open(|s| {
        let (apart, wrong) = run(s, false, [0, 1, 2]);
        assert_eq!(wrong, 0, "without sharing");
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let (shared, wrong) = run(s, true, order);
            eprintln!("three traces hold {apart} B apart, {shared} shared");
            assert_eq!(wrong, 0, "released in order {order:?}");
            assert!(shared < apart, "{shared} B, not under {apart}");
        }
    });
}

/// The negative control.
#[test]
fn an_output_in_shared_scratch_is_written_over() {
    open(|s| {
        probe_share_outputs(true);
        let (_, wrong) = run(s, true, [0, 1, 2]);
        probe_share_outputs(false);
        eprintln!("{wrong} outputs wrong");
        assert!(wrong > 0, "the gate would not see an output written over");
    });
}

#[test]
fn a_capture_whose_tensor_does_not_die_is_refused_and_shares_no_more() {
    open(|s| {
        let want = eager(s, 1, 10);
        let first = capture(s, 0);
        let want0 = eager(s, 0, 10);
        assert!(s.shared_scratch_bytes() > 0);
        s.sync().unwrap();
        let before = free_total(s);
        let x = s.upload(&values(1, 32 * N), 32, N).unwrap();
        s.begin_trace_planning().unwrap();
        let y = chain(s, 1, &x, None).remove(0);
        let id = s.end_trace().unwrap();
        s.free(y).unwrap();
        s.release_trace(id).unwrap();
        let resident: Vec<usize> = s.probe_last_plan().unwrap().plan.resident().collect();
        // A tensor in GDDR: one the plan keeps in L1 is refused for that already.
        let leak = (0..CHAINS[1].len() - 1)
            .find(|k| !resident.contains(k))
            .unwrap();
        assert!(s.begin_trace_planned().unwrap());
        let made = chain(s, 1, &x, Some(leak));
        let refused = s.end_trace().unwrap_err().to_string();
        assert!(refused.contains("outlives the capture"), "{refused}");
        assert!(!s.shared_scratch());
        for t in made {
            s.free(t).unwrap();
        }
        // Captured plainly, as Burn does then: right, and the first trace with it.
        s.begin_trace().unwrap();
        let y = chain(s, 1, &x, None).remove(0);
        let id = s.end_trace().unwrap();
        let second = Traced { id, x, y };
        for t in [&first, &second] {
            write(s, t, 10);
        }
        for t in [&second, &first] {
            s.replay(t.id).unwrap();
        }
        assert!(bits(&s.download(&second.y).unwrap()) == want);
        assert!(bits(&s.download(&first.y).unwrap()) == want0);
        s.free(second.y).unwrap();
        s.release_trace(second.id).unwrap();
        s.free(second.x).unwrap();
        s.sync().unwrap();
        // What the refused capture left went back but for what waits on the first trace.
        s.free(first.y).unwrap();
        s.release_trace(first.id).unwrap();
        s.free(first.x).unwrap();
        s.sync().unwrap();
        assert!(free_total(s) > before);
        assert_eq!(s.shared_scratch_bytes(), 0);
    });
}
