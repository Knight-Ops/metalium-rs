//! A trace's stream in pieces (`docs/plans/trace-records.md` T-S, `Session::place_pieces`): where a
//! unit's stream and sections do not fit one region on its own channel (Qwen4's 1,024-row chunk was
//! refused with 2.8x its size free on channel 0), they are stored in pieces on whichever channels
//! have room, the stream cut between 64-entry chunks and no section cut, and a replay queues a
//! `CALL` list for each piece in order, each with the trace's generation and barrier bases.
//!
//! The claims, on four units, for a layer's forward pass forty times over (products and element-wise ops, so the
//! streams hold `PAIR_CALL`s, whose sections may land in another piece than the call):
//! - **It is stored in pieces**: forced (`Session::set_trace_piece_bytes`) to pieces of a third of
//!   the busiest unit's stream, some unit's stream is three or more `CALL`s, on two channels or
//!   more, and their entries add up to the unpieced trace's.
//! - **Its replays are the unpieced trace's and the eager pass**, bit for bit, twice each, the two
//!   traces replayed alternately.
//!
//! Watched failing (ttsim, 2026-12-19): with every `CALL` after a unit's first given the first's
//! offset (each piece's entries read from the first piece), the replay stalls and is refused
//! ("descriptor 810 did not finish"): a piece's `CALL` runs the entries at its own address.
//!
//! `cargo test --release -p tt-tests --test step391_segmented_streams`

use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_tiles(count: usize, test: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut session = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// A layer's forward pass: matmul, add a row, relu, matmul.
fn forward<T: tt_device::Transport>(s: &mut Session<T>, w: &[DramTensor; 4]) -> DramTensor {
    let [x, w1, b1, w2] = w;
    let mm = |s: &mut Session<T>, a, b| {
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
    let ew = |s: &mut Session<T>, kind, a, b| {
        s.eltwise(
            Eltwise {
                scalar2: 0.0,
                kind,
                scalar: 0.0,
            },
            a,
            b,
        )
        .unwrap()
    };
    let h = mm(s, x, w1);
    let hb = ew(s, kind::ADD_ROW, &h, Some(b1));
    let r = ew(s, kind::RELU, &hb, None);
    let y = mm(s, &r, w2);
    for t in [h, hb, r] {
        s.free(t).unwrap();
    }
    y
}

/// The pass `REPS` times over (each on the same inputs, so the last output is the pass's): a stream
/// of several 64-entry chunks a unit, which a piece boundary can fall between.
const REPS: usize = 40;

fn passes<T: tt_device::Transport>(s: &mut Session<T>, w: &[DramTensor; 4]) -> DramTensor {
    let mut y = forward(s, w);
    for _ in 1..REPS {
        let next = forward(s, w);
        s.free(y).unwrap();
        y = next;
    }
    y
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_stream_in_pieces_replays_as_one_region() {
    with_tiles(4, |s| {
        let (m, k, n) = (64, 256, 128);
        let w = [
            s.upload(&values(1, m * k), m, k).unwrap(),
            s.upload(&values(2, k * n), k, n).unwrap(),
            s.upload(&values(3, n), 1, n).unwrap(),
            s.upload(&values(4, n * n), n, n).unwrap(),
        ];
        let y = passes(s, &w);
        let want = bits(&s.download(&y).unwrap());
        s.free(y).unwrap();
        // One region a unit, as before.
        s.begin_trace().unwrap();
        let ya = passes(s, &w);
        let a = s.end_trace().unwrap();
        let calls_a = s.probe_trace_calls(a).unwrap();
        let busiest: u64 = calls_a
            .iter()
            .flatten()
            .map(|(c, _)| c.iter().map(|c| u64::from(c[2])).sum::<u64>())
            .max()
            .unwrap();
        assert!(
            calls_a.iter().flatten().all(|(c, _)| c.len() == 1),
            "unforced, a stream that fits is one region"
        );
        // In pieces of a third of the busiest stream, whole chunks.
        let chunk = u64::from(tt_isa::dm::TRACE_CHUNK_ENTRIES) * tt_isa::dm::ENTRY_BYTES;
        let piece = (busiest * tt_isa::dm::ENTRY_BYTES / 3).next_multiple_of(chunk);
        s.set_trace_piece_bytes(Some(piece));
        s.begin_trace().unwrap();
        let yb = passes(s, &w);
        let b = s.end_trace().unwrap();
        s.set_trace_piece_bytes(None);
        let calls_b = s.probe_trace_calls(b).unwrap();
        for (u, (ca, cb)) in calls_a.iter().zip(&calls_b).enumerate() {
            let entries = |c: &Option<(Vec<[u32; 3]>, usize)>| {
                c.as_ref().map(|(c, _)| c.iter().map(|c| c[2]).sum::<u32>())
            };
            assert_eq!(entries(ca), entries(cb), "unit {u}: the pieces' entries");
        }
        let most = calls_b
            .iter()
            .flatten()
            .map(|(c, _)| c.len())
            .max()
            .unwrap();
        let channels = calls_b
            .iter()
            .flatten()
            .map(|(c, _)| {
                c.iter()
                    .map(|c| c[0])
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
            })
            .max()
            .unwrap();
        eprintln!(
            "busiest stream {busiest} entries; pieces of {piece} bytes: most {most} CALLs a unit, on {channels} channels"
        );
        assert!(most >= 3, "a stream in three pieces or more ({most})");
        assert!(channels >= 2, "pieces on two channels or more ({channels})");
        let mut same = Vec::new();
        for _ in 0..2 {
            s.replay(b).unwrap();
            same.push(bits(&s.download(&yb).unwrap()) == want);
            s.replay(a).unwrap();
            same.push(bits(&s.download(&ya).unwrap()) == want);
        }
        assert!(
            same.iter().all(|&x| x),
            "replays (pieces, one region) against eager: {same:?}"
        );
        s.release_trace(a).unwrap();
        s.release_trace(b).unwrap();
    });
}
