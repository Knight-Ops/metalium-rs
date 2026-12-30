//! Many tensors copied into others in one op (`Session::copy_all_into`): how a sequence's running state is
//! kept and put back (`burn_tt::trace::SharedStateTraces::save_state`).
//!
//! The claims, on four units, over tensors of one tile, of many and of ragged edges:
//! - **Each destination holds its own source, bit for bit**, with its padding claim; what lies between the
//!   destinations keeps its bits, and so do the sources.
//! - **One op**, however many pairs, eagerly and replayed; more tensors in one unit's share than one batch
//!   holds are right as well.
//! - **Padding that was asked for and found zero is left zero**, though the source's holds garbage, in the
//!   same one op; a destination nothing asked takes the garbage, and no longer claims zero.
//! - A pair of other sizes, and a destination that is another tensor of the call, are refused before anything
//!   is written.
//!
//! The control: every source has bits of its own, so a piece from the wrong pair or tile is seen.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise, Pad};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;
type S<'a> = Session<Transport<'a>>;

fn with_tiles(tiles: TileChoice, test: impl FnOnce(&mut S<'_>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut session =
            Session::open(device, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        #[cfg(feature = "silicon")]
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            tiles,
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

/// Bits no other `(seed, i)` has for 256 seeds in a row, infinities, NaNs and subnormals among them.
fn words(seed: usize, n: usize) -> Vec<f32> {
    let bits = (0..n).map(|i| ((seed * 0x0100_0000 + i) as u32).wrapping_mul(0x9e37_79b1));
    bits.map(f32::from_bits).collect()
}

fn bits(s: &mut S<'_>, t: &DramTensor) -> Vec<u32> {
    let v = s.download(t).unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

fn expect(seed: usize, t: &DramTensor) -> Vec<u32> {
    let v = words(seed, t.rows * t.cols);
    v.iter().map(|x| x.to_bits()).collect()
}

/// A tensor each of `shapes`, its bits from `seed` on.
fn made(s: &mut S<'_>, seed: usize, shapes: &[[usize; 2]]) -> Vec<DramTensor> {
    let each = shapes.iter().enumerate();
    each.map(|(i, &[r, c])| s.upload(&words(seed + i, r * c), r, c).unwrap())
        .collect()
}

fn copies(s: &S<'_>, id: tt_kernels::trace::TraceId) -> usize {
    let ops = s.trace_ops(id).unwrap();
    ops.iter().filter(|op| op.what == "copy_into list").count()
}

#[test]
fn each_destination_holds_its_own_source() {
    with_tiles(TileChoice::Count(4), |s| {
        // More tiles than four units hold in one share each, in tensors a share ends inside of.
        let shapes = [
            [32, 32],
            [3, 1000],
            [640, 480],
            [33, 65],
            [1, 1],
            [512, 128],
        ];
        let n = shapes.len();
        let from = made(s, 1, &shapes);
        // Destinations and the tensors between them, made in turn.
        let mut to = Vec::new();
        let mut between = Vec::new();
        for (i, &shape) in shapes.iter().enumerate() {
            to.extend(made(s, 20 + i, &[shape]));
            between.extend(made(s, 40 + i, &[[32, 64]]));
        }
        let pairs: Vec<_> = from.iter().zip(&to).collect();
        s.copy_all_into(&pairs).unwrap();
        for i in 0..n {
            assert!(bits(s, &to[i]) == expect(1 + i, &to[i]), "pair {i}");
            assert_eq!(to[i].pad(), from[i].pad(), "pair {i}'s padding");
            assert!(bits(s, &from[i]) == expect(1 + i, &from[i]), "source {i}");
            assert!(bits(s, &between[i]) == expect(40 + i, &between[i]), "{i}");
        }

        // The other way about in a trace, then replayed over sources written since.
        let back: Vec<_> = to.iter().zip(&from).collect();
        s.begin_trace().unwrap();
        s.copy_all_into(&back).unwrap();
        let id = s.end_trace().unwrap();
        assert_eq!(copies(s, id), 1, "one op for {n} pairs");
        let fresh = made(s, 60, &shapes);
        s.copy_all_into(&fresh.iter().zip(&to).collect::<Vec<_>>())
            .unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        for (i, t) in from.iter().enumerate() {
            assert!(bits(s, t) == expect(60 + i, t), "replayed pair {i}");
        }
        s.release_trace(id).unwrap();

        // Refused, and nothing written.
        let chain = [(&fresh[0], &from[0]), (&from[0], &to[0])];
        assert!(s.copy_all_into(&chain).is_err(), "a destination read");
        let twice = [(&fresh[0], &from[0]), (&to[0], &from[0])];
        assert!(s.copy_all_into(&twice).is_err(), "a destination twice");
        let other = [(&fresh[0], &from[0]), (&fresh[1], &from[2])];
        assert!(s.copy_all_into(&other).is_err(), "other sizes");
        assert!(bits(s, &from[0]) == expect(60, &from[0]), "as it was");
        s.copy_all_into(&[]).unwrap();
    });
}

/// Sources with a scalar in their padding (`x + 0.5` writes it there), of every kind of ragged edge.
#[test]
fn garbage_in_the_padding_is_not_copied() {
    with_tiles(TileChoice::Count(4), |s| {
        let shapes = [[1, 10], [3, 1000], [40, 8], [33, 65], [640, 70], [64, 64]];
        let half = Eltwise {
            kind: tt_kernels::kind::ADD_SCALAR,
            scalar: 0.5,
            scalar2: 0.0,
        };
        let (mut from, mut want) = (Vec::new(), Vec::new());
        for [r, c] in shapes {
            let v: Vec<f32> = (0..r * c).map(|i| (i % 1000) as f32).collect();
            let x = s.upload(&v, r, c).unwrap();
            from.push(s.eltwise(half, &x, None).unwrap());
            want.push(v.iter().map(|x| x + 0.5).collect::<Vec<_>>());
        }
        assert!(from[..5].iter().all(|t| t.pad() == Pad::Undefined));
        let held = s.download_padded(&from[2]).unwrap();
        assert_eq!(held[8], 0.5, "the control: garbage beside the first row");
        let to = made(s, 1, &shapes);
        s.copy_into(&from[2], &to[2]).unwrap();
        assert_eq!(to[2].pad(), Pad::Undefined, "the control: nothing asked");
        let held = s.download_padded(&to[2]).unwrap();
        assert_eq!(held[8], 0.5, "the control: the garbage is copied");

        let to = made(s, 1, &shapes);
        assert!(to.iter().all(|t| t.pad() == Pad::Zero));
        s.begin_trace().unwrap();
        s.copy_all_into(&from.iter().zip(&to).collect::<Vec<_>>())
            .unwrap();
        let id = s.end_trace().unwrap();
        assert_eq!(s.trace_ops(id).unwrap().len(), copies(s, id));
        assert_eq!(copies(s, id), 1);
        s.release_trace(id).unwrap();
        for ((t, want), [r, c]) in to.iter().zip(&want).zip(shapes) {
            assert_eq!(t.pad(), Pad::Zero);
            let held = s.download_padded(t).unwrap();
            let width = 32 * t.grid()[1];
            for (i, &x) in held.iter().enumerate() {
                let (row, col) = (i / width, i % width);
                let real = row < r && col < c;
                let want = if real { want[row * c + col] } else { 0.0 };
                assert_eq!(x, want, "[{r}, {c}] at ({row}, {col})");
            }
        }
    });
}

/// 200 tensors of a tile on one unit: more pieces than a batch's entries hold.
#[test]
fn more_tensors_than_a_batch_holds() {
    with_tiles(TileChoice::Count(1), |s| {
        let shapes = [[32, 32]; 200];
        let (from, to) = (made(s, 1, &shapes), made(s, 201, &shapes));
        s.copy_all_into(&from.iter().zip(&to).collect::<Vec<_>>())
            .unwrap();
        for (i, t) in to.iter().enumerate() {
            assert!(bits(s, t) == expect(1 + i, t), "tensor {i}");
        }
    });
}

/// What a decoder stage's running state costs to keep, a copy a tensor and all in one: not a pass or a
/// failure of its own.
#[cfg(feature = "silicon")]
#[test]
fn what_keeping_a_state_costs() {
    with_tiles(TileChoice::All, |s| {
        let shapes: Vec<_> = [[3, 8192], [4096, 128]]
            .into_iter()
            .cycle()
            .take(30)
            .collect();
        let (from, to) = (made(s, 1, &shapes), made(s, 40, &shapes));
        let pairs: Vec<_> = from.iter().zip(&to).collect();
        s.sync().unwrap();
        for round in 0..4 {
            for one in [false, true] {
                let t = std::time::Instant::now();
                match one {
                    true => s.copy_all_into(&pairs).unwrap(),
                    false => pairs.iter().for_each(|(a, b)| s.copy_into(a, b).unwrap()),
                }
                let queued = t.elapsed().as_secs_f64() * 1e3;
                s.sync().unwrap();
                let done = t.elapsed().as_secs_f64() * 1e3;
                println!(
                    "MEASURE state copies, round {round}, in one op {one}: queued {queued:.2} ms, \
                     done {done:.2} ms"
                );
            }
        }
        for (i, t) in to.iter().enumerate() {
            assert!(bits(s, t) == expect(1 + i, t), "tensor {i}");
        }
    });
}
