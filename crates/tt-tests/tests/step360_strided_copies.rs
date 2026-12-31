//! Step 360: a strided copy (`tt_isa::dm::op::COPY_WORDS` and `COPY_HALFWORDS`, words 4 and 5: the
//! source's and the destination's byte strides), as a repack's folded copies use them
//! (`tt_kernels::tensor::fold_copies`: single words a constant step apart on both sides, one
//! copy; `docs/learnings/performance-log.md`).
//!
//! - **A strided copy lands as its expansion**, on B: words and halfwords, a column of a tile's
//!   faces gathered, a row spread, the most datums one copy carries, beside a contiguous copy.
//!   The tile's bytes are compared with the host's expansion of the same entries over the same
//!   poisoned L1. The negative control: the expansion with every stride a datum wide is not what
//!   landed, so the comparison sees the strides.
//! - **The tile refuses a malformed copy by itself** (sent past the host's check, `enqueue_raw`):
//!   words 6 or 7 set, no datums or more than 1,024, a stride not a datum's multiple, the last
//!   datum past the listed arena; and NC refuses any copy (B's), before decoding it. It writes
//!   nothing for any of them. The host refuses each first.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::{self, op, Mover};
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev};

const POISON: u8 = 0xA5;
/// The source, in the gate tile's arena.
const SRC: u32 = tt_isa::l1::DATA.base as u32 + 0x1_0000;
const SRC_LEN: usize = 32 << 10;
/// The destination, poisoned before each list.
const DST: u32 = SRC + SRC_LEN as u32;
const DST_LEN: usize = 32 << 10;

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}

fn start(d: &mut Dev<'_>, w: &Window, mover: Mover) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let image = match mover {
        Mover::B => tt_firmware_images::DM_B.1,
        _ => tt_firmware_images::DM_NC.1,
    };
    DataMover::start_on(d, w, t, &dram, mover, image).unwrap()
}

/// The source written and the destination poisoned.
fn prepare(d: &mut Dev<'_>, w: &Window, source: &[u8]) {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    d.l1_write(w, t, u64::from(SRC), source).unwrap();
    d.l1_write(w, t, u64::from(DST), &[POISON; DST_LEN])
        .unwrap();
}

fn destination(d: &mut Dev<'_>, w: &Window) -> Vec<u8> {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let mut back = vec![0u8; DST_LEN];
    d.l1_read(w, t, u64::from(DST), &mut back).unwrap();
    back
}

/// The destination after `entries`, by the copy's definition: each datum `n` of `count`, from
/// `src + n src_stride` to `dst + n dst_stride`, in that order; with `contiguous`, every stride
/// a datum wide.
fn expand(source: &[u8], entries: &[[u32; 8]], contiguous: bool) -> Vec<u8> {
    let mut out = vec![POISON; DST_LEN];
    for e in entries {
        let width = if e[0] == op::COPY_HALFWORDS { 2 } else { 4 };
        let (src_stride, dst_stride) = if contiguous {
            (width, width)
        } else {
            (e[4], e[5])
        };
        for n in 0..e[3] {
            let from = (e[1] + n * src_stride - SRC) as usize;
            let to = (e[2] + n * dst_stride - DST) as usize;
            let datum = source[from..from + width as usize].to_vec();
            out[to..to + width as usize].copy_from_slice(&datum);
        }
    }
    out
}

#[test]
fn a_strided_copy_lands_as_its_expansion() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let source = pattern(SRC_LEN, 0x360);
        let entries = [
            // A column of a tile's faces: 16 words 64 bytes apart, to one row.
            [op::COPY_WORDS, SRC + 4, DST, 16, 64, 4, 0, 0],
            // A row spread: 16 words to 16 rows 128 bytes apart.
            [op::COPY_WORDS, SRC + 256, DST + 1024, 16, 4, 128, 0, 0],
            // Halfwords gathered by 4 bytes, spread by 6.
            [op::COPY_HALFWORDS, SRC + 2, DST + 4098, 32, 4, 6, 0, 0],
            // The most datums one copy carries, 8 bytes apart to 4.
            [op::COPY_WORDS, SRC + 8192, DST + 8192, 1024, 8, 4, 0, 0],
            // A contiguous copy beside them.
            [op::COPY_WORDS, SRC + 1024, DST + 16384, 64, 4, 4, 0, 0],
        ];
        let want = expand(&source, &entries, false);
        assert_ne!(
            want,
            expand(&source, &entries, true),
            "the negative control: contiguous, the copies would leave another destination"
        );
        let mut b = start(d, &w, Mover::B);
        prepare(d, &w, &source);
        b.run_list(d, &w, &entries).unwrap();
        let got = destination(d, &w);
        let first = got.iter().zip(&want).position(|(a, b)| a != b);
        assert_eq!(first, None, "the first byte that differs");
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn the_tile_refuses_a_malformed_copy_by_itself() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let source = pattern(SRC_LEN, 0x361);
        let end = tt_isa::l1::LISTED.end as u32;
        // The last datum one word past the listed arena; the first inside.
        let past = end - 15 * 64;
        let bad = [
            (
                "word 6 set to 1",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 1, 0],
                dm::MoverError::LENGTH.word(),
                Mover::B,
            ),
            (
                "word 7 set without repetitions",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 0, 64],
                dm::MoverError::OP.word(),
                Mover::B,
            ),
            (
                "no datums",
                [op::COPY_WORDS, SRC, DST, 0, 4, 4, 0, 0],
                dm::MoverError::LENGTH.word(),
                Mover::B,
            ),
            (
                "1,025 datums",
                [op::COPY_WORDS, SRC, DST, 1025, 4, 4, 0, 0],
                dm::MoverError::LENGTH.word(),
                Mover::B,
            ),
            (
                "a word stride of 2",
                [op::COPY_WORDS, SRC, DST, 8, 2, 4, 0, 0],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "a halfword stride of 1",
                [op::COPY_HALFWORDS, SRC, DST, 8, 2, 1, 0, 0],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "the last datum past the arena",
                [op::COPY_WORDS, past, DST, 16, 64, 4, 0, 0],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "a copy on NC",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 0, 0],
                dm::MoverError::DIRECTION.word(),
                Mover::NC,
            ),
        ];
        for (what, entry, code, mover) in bad {
            // A fresh mover each time: a refused list stops the one it was sent to.
            let mut m = start(d, &w, mover);
            prepare(d, &w, &source);
            assert!(
                matches!(m.run_list(d, &w, &[entry]), Err(DmError::Invalid(_))),
                "the host took {what}"
            );
            let n = m.enqueue_raw(d, &w, &[entry]).unwrap();
            let got = m.wait_for(d, &w, n);
            assert!(
                matches!(got, Err(DmError::Queued { code: c, .. }) if c == code),
                "the tile took {what}: {got:?}"
            );
            assert!(
                destination(d, &w).iter().all(|&b| b == POISON),
                "{what}: the destination was written"
            );
            m.stop(d, &w).unwrap();
        }
    });
}
