//! Step 429: a copy repeated (`tt_isa::dm::op::COPY_WORDS` and `COPY_HALFWORDS`, words 6 and 7:
//! `reps` and the two steps between repetitions; Slice 4A-1 of the prefill co-design plan).
//!
//! - **A repeated copy lands as its expansion**, on B: words and halfwords, contiguous and
//!   strided, a source step of 0 (one row to several), beside a plain copy. Each tile's bytes are
//!   compared with the host's expansion of the same entries over the same poisoned L1. The negative
//!   control: the expansion with each copy run once is not what landed, so the comparison sees the
//!   repetitions.
//! - **The tile refuses a malformed repeated copy by itself** (sent past the host's check,
//!   `enqueue_raw`): one repetition (`reps` 1), more than `COPY_REPS_MAX`, steps without
//!   repetitions, a step not a datum's multiple, the last repetition past the listed arena; and
//!   NC refuses any copy (B's). It writes nothing for any of them. The host refuses each first.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::words::RepSteps;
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

/// The destination after `entries`, by the copy's definition: each repetition `r` of `reps`
/// (1 for 0), each datum `n` of `count`, from `src + r src_rep + n src_stride` to
/// `dst + r dst_rep + n dst_stride`, in that order; with `once`, every copy run once.
fn expand(source: &[u8], entries: &[[u32; 8]], once: bool) -> Vec<u8> {
    let mut out = vec![POISON; DST_LEN];
    for e in entries {
        let width = if e[0] == op::COPY_HALFWORDS { 2 } else { 4 };
        let reps = if once { 1 } else { e[6].max(1) };
        let (src_rep, dst_rep) = (e[7] & 0xffff, e[7] >> 16);
        for r in 0..reps {
            for n in 0..e[3] {
                let from = (e[1] + r * src_rep + n * e[4] - SRC) as usize;
                let to = (e[2] + r * dst_rep + n * e[5] - DST) as usize;
                let datum = source[from..from + width].to_vec();
                out[to..to + width].copy_from_slice(&datum);
            }
        }
    }
    out
}

fn steps(src_rep: u16, dst_rep: u16) -> u32 {
    RepSteps {
        src: src_rep,
        dst: dst_rep,
    }
    .bits()
}

#[test]
fn a_repeated_copy_lands_as_its_expansion() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let source = pattern(SRC_LEN, 0x429);
        let entries = [
            // A block of 8 words a row, 16 rows: 256 bytes a source row, 64 a destination row.
            [op::COPY_WORDS, SRC, DST, 8, 4, 4, 16, steps(256, 64)],
            // A column of a tile's faces: 16 words 64 bytes apart, twice, 2,048 bytes apart.
            [
                op::COPY_WORDS,
                SRC + 4,
                DST + 2048,
                16,
                64,
                4,
                2,
                steps(2048, 64),
            ],
            // Halfwords: 16 a row, 8 rows.
            [
                op::COPY_HALFWORDS,
                SRC + 2,
                DST + 4096,
                16,
                2,
                2,
                8,
                steps(128, 32),
            ],
            // One source row to 4 destination rows (a source step of 0).
            [
                op::COPY_WORDS,
                SRC + 512,
                DST + 6144,
                4,
                4,
                4,
                4,
                steps(0, 16),
            ],
            // The most repetitions, a word each.
            [
                op::COPY_WORDS,
                SRC + 8192,
                DST + 8192,
                1,
                4,
                4,
                dm::op::COPY_REPS_MAX,
                steps(8, 4),
            ],
            // A plain copy beside them.
            [op::COPY_WORDS, SRC + 1024, DST + 16384, 64, 4, 4, 0, 0],
        ];
        let want = expand(&source, &entries, false);
        assert_ne!(
            want,
            expand(&source, &entries, true),
            "the negative control: run once, the copies would leave another destination"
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
fn the_tile_refuses_a_malformed_repeated_copy_by_itself() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let source = pattern(SRC_LEN, 0x42A);
        let end = tt_isa::l1::LISTED.end as u32;
        // The last repetition's last word one word past the listed arena; its first inside.
        let past = end - 15 * 64 - 60;
        let bad = [
            (
                "one repetition",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 1, steps(64, 64)],
                dm::MoverError::LENGTH.word(),
                Mover::B,
            ),
            (
                "more than COPY_REPS_MAX",
                [
                    op::COPY_WORDS,
                    SRC,
                    DST,
                    1,
                    4,
                    4,
                    dm::op::COPY_REPS_MAX + 1,
                    steps(4, 4),
                ],
                dm::MoverError::LENGTH.word(),
                Mover::B,
            ),
            (
                "steps without repetitions",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 0, steps(64, 64)],
                dm::MoverError::OP.word(),
                Mover::B,
            ),
            (
                "a word step of 2",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 2, steps(2, 64)],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "a halfword step of 1",
                [op::COPY_HALFWORDS, SRC, DST, 8, 2, 2, 2, steps(64, 1)],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "the last repetition past the arena",
                [op::COPY_WORDS, past, DST, 16, 4, 4, 16, steps(64, 64)],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "a copy on NC",
                [op::COPY_WORDS, SRC, DST, 8, 4, 4, 2, steps(64, 64)],
                dm::MoverError::DIRECTION.word(),
                Mover::NC,
            ),
        ];
        for (what, entry, code, mover) in bad {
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
