use tt_isa::dm::record;

use crate::codec::{Reader, Writer};
use crate::lease::Restored;

use super::super::{DramAlloc, DramTensor, Elem, Pad, Step};
use super::{copy_all_into, copy_zeroes_padding};

fn tensors(dims: [usize; 2]) -> [DramTensor; 2] {
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    [(); 2].map(|()| DramTensor::alloc_elem(&mut alloc, dims[0], dims[1], Elem::F32).unwrap())
}

/// The heads of a copy's records, reads beside their writes, the operands' references checked.
fn heads(src: &DramTensor, dst: &DramTensor, units: usize) -> Vec<[[u32; 8]; 2]> {
    let (jobs, _) = copy_all_into(&[(src, dst)], units).unwrap();
    let mut heads = Vec::new();
    for step in jobs.into_iter().flatten() {
        let Step::Transfer { batches, .. } = step else {
            panic!("not a transfer")
        };
        for b in batches {
            assert_eq!(b.read.len(), b.write.len());
            for (r, w) in b.read.chunks(3).zip(b.write.chunks(3)) {
                assert_eq!(r[1..], src.tensor_ref().encode());
                assert_eq!(w[1..], dst.tensor_ref().encode());
                heads.push([r[0], w[0]]);
            }
        }
    }
    heads
}

/// Where the destination's padding is taken to be zero and the source's is not known to be, every tile
/// is still written once, each of a ragged edge through the fill and no other.
#[test]
fn edge_tiles_are_filled_and_every_tile_is_written_once() {
    for dims in [
        [1, 10],
        [1, 512],
        [40, 8],
        [33, 65],
        [64, 70],
        [70, 64],
        [5, 5],
    ] {
        for units in [1, 3, 64] {
            let [src, dst] = tensors(dims);
            dst.set_pad(Pad::Zero);
            assert_eq!(dst.pad(), Pad::Zero);
            let [rt, ct] = src.grid();
            let edges = |i: usize, j: usize| {
                (i == rt - 1 && dims[0] % 32 != 0) || (j == ct - 1 && dims[1] % 32 != 0)
            };
            // `FILL_PAD`'s numbering of the edge tiles.
            let mut numbered: Vec<usize> = Vec::new();
            if dims[0] % 32 != 0 {
                numbered.extend((rt - 1) * ct..rt * ct);
            }
            let above = rt - usize::from(dims[0] % 32 != 0);
            if dims[1] % 32 != 0 {
                numbered.extend((0..above).map(|i| i * ct + ct - 1));
            }
            let mut written = vec![0; rt * ct];
            for [read, write] in heads(&src, &dst, units) {
                assert_eq!(read[0] == record::FILL_PAD, write[0] == record::PAD_WRITE);
                let edge = write[0] == record::PAD_WRITE;
                let (first, count) = match edge {
                    true => (write[2] as usize, write[3] as usize),
                    false => (write[1] as usize, write[2] as usize),
                };
                let tiles: Vec<usize> = match edge {
                    true => numbered[first..first + count].to_vec(),
                    false => (first..first + count).collect(),
                };
                for tile in tiles {
                    assert_eq!(edges(tile / ct, tile % ct), edge, "{dims:?} tile {tile}");
                    written[tile] += 1;
                }
            }
            assert!(written.iter().all(|&n| n == 1), "{dims:?}: {written:?}");
        }
    }
}

/// Nothing is filled but over padding that was asked for and found zero, from padding that is not
/// known to be.
#[test]
fn a_copy_fills_only_what_an_op_takes_to_be_zero() {
    let filled = |src: &DramTensor, dst: &DramTensor| {
        let filled = (heads(src, dst, 4).iter()).any(|[r, _]| r[0] == record::FILL_PAD);
        assert_eq!(filled, copy_zeroes_padding(src, dst));
        filled
    };
    let [src, dst] = tensors([40, 8]);
    dst.set_pad(Pad::Zero);
    let view = dst.rows_view(0, 40).unwrap();
    assert!(!filled(&src, &dst), "zero, and nothing has asked");
    assert_eq!(dst.pad(), Pad::Zero);
    assert!(filled(&src, &dst) && filled(&src, &view), "asked of either");
    src.set_pad(Pad::Zero);
    assert!(!filled(&src, &dst));

    let [src, dst] = tensors([64, 96]);
    assert_eq!(dst.pad(), Pad::Zero);
    assert!(!filled(&src, &dst), "whole tiles");
}

/// Padding a write in place may dirty at each replay is never zero again, through any handle.
#[test]
fn spoiled_padding_stays_unknown() {
    let [t, whole] = tensors([40, 8]);
    t.set_pad(Pad::Zero);
    let before = t.clone();
    t.spoil_padding();
    t.set_pad(Pad::Zero);
    for handle in [&t, &before, &t.rows_view(0, 32).unwrap()] {
        assert_eq!(handle.pad(), Pad::Undefined);
        assert!(!handle.keeps_zero_padding());
    }
    assert_eq!(whole.pad(), Pad::Undefined, "another tensor's is its own");
}

/// A snapshot keeps both, for a process whose traces an earlier one captured.
#[test]
fn a_snapshot_keeps_what_became_of_the_padding() {
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let mut made = || {
        let t = DramTensor::alloc_elem(&mut alloc, 40, 8, Elem::F32).unwrap();
        t.set_pad(Pad::Zero);
        t
    };
    let [fresh, asked, spoiled] = [(); 3].map(|()| made());
    assert_eq!(asked.pad(), Pad::Zero);
    spoiled.spoil_padding();
    let read = |t: &DramTensor| {
        let mut w = Writer::default();
        t.write_to(&mut w);
        let of = Restored::new(alloc.channels(), []);
        DramTensor::read_from(&mut Reader(&w.0), &of).unwrap()
    };
    let kept = [&fresh, &asked, &spoiled].map(|t| {
        let t = read(t);
        (t.keeps_zero_padding(), t.claimed_pad())
    });
    let want = [
        (false, Pad::Zero),
        (true, Pad::Zero),
        (false, Pad::Undefined),
    ];
    assert_eq!(kept, want);
}

/// Two tensors in one allocation, and one that follows another there, each have padding of their own:
/// a zero one of the first says nothing of what the next may write.
#[test]
fn tensors_that_share_an_allocation_do_not_share_padding() {
    let [chunk, _] = tensors([1, 32 * 8]);
    let run = |at: usize| chunk.run_view(at * 32, 1, 64).unwrap();
    let first = run(0);
    first.set_pad(Pad::Zero);
    assert_eq!(first.pad(), Pad::Zero);
    assert!(first.keeps_zero_padding());
    for other in [run(2), run(0)] {
        assert!(!other.keeps_zero_padding());
        other.spoil_padding();
    }
    assert_eq!(first.pad(), Pad::Zero);
}
