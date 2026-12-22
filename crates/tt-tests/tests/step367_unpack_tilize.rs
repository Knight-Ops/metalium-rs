//! Tiles from row-major rows on the core: the unpacker's tileize mode (row layout, Phase 0,
//! `docs/plans/row-layout.md` §3, §5.4).
//!
//! **What it proves.** One `UNPACR` with `Tileize_mode` (`UNPACR_Regular.md`'s
//! `DiscontiguousInputRows`, Blackhole branches) reads a 32x32 block of a row-major matrix
//! staged in L1 -- 32 datums from each of 32 input rows, `RowStride` bytes apart -- and writes
//! its 1,024 datums contiguously: input row `r` becomes destination rows `2r` and `2r + 1`, a
//! **row-major** block, not face order. The builders are `datapath::unpack_tileize_block_config`
//! with `unpack_tileize_block_to_dst` / `unpack_tileize_block_to_srca`, for FP32 and BF16 rows
//! into `Dst` and into `SrcA`, the row stride checked before any configuration word is written
//! (a multiple of 16 B, non-zero, at most 65,520 B).
//!
//! **Oracles**, raw integers from first principles, bit for bit (reference contract):
//! * the block model: datum `j` of a block whose first column is `s` is input row `j / 32`,
//!   column `s + j % 32` (step113's `tileize_model`, per block);
//! * FP32 into `Dst`: the FP32 bits (`DstEncodeFP32`), packed back as FP32;
//! * FP32 into `SrcA`: `FormatConversion` to TF32 (`WriteSrcTF32(bits >> 13)`), then
//!   `MOVA2D` to 32-bit `Dst` (Blackhole: `Fp32_enabled` makes the move TF32-wide, the low
//!   mantissa reattached; `Zero_Flag_disabled_src` keeps exponent-zero datums), i.e.
//!   `bits & 0xffff_e000`; NaN payloads below the cut become infinities, as the page says;
//! * BF16 into `SrcA`: `WriteSrcBF16`, then the same move: `h << 16` (`bf16::expand`'s widening);
//! * BF16 into `Dst` (`Dst16b`, `DstEncodeBF16`): the patterns themselves, as step114 reads
//!   them (FP32 dump view: `h << 16` in the high half of rows 0..8; 16-bit pack: normals exact),
//!   and the whole block equal to the plain BF16 unpack of the host-gathered block through the
//!   same pack (a permutation of an already-gated path).
//!
//! Every matrix carries signed zeros, subnormals, both infinities, NaN payloads of both signs
//! and extremes every fifth datum.
//!
//! **Negative controls.** The same program with `Tileize_mode` off (and its stride nibbles, which
//! without the mode would be a `ColShift`) reads 1,024 contiguous datums and the block model
//! rejects that (`tileize_off_is_a_contiguous_read`, `Dst` and `SrcA`). The row-major `SrcA`
//! result is asserted unequal to the face-order arrangement of the same block. Each builder
//! refuses a zero, misaligned or oversized stride, a misaligned first datum and a non-FP32/BF16
//! format, leaving the configuration words empty (no program can be built).
//!
//! **Pitches.** 4,608 B and 9,216 B (2,304 BF16 / FP32 datums, padded to 64 B as GDDR reads
//! need), and [`LARGEST_PITCH`]: the largest 16 B multiple whose 32 rows fit in the data arena
//! below the readback (28,272 B). 65,520 B x 32 rows (2,096,640 B) exceeds the 1,536 KiB L1, so
//! the largest stride is read live with an 8-row block instead
//! (`the_largest_stride_reads_rows_65520_bytes_apart`).
//!
//! **ttsim.** It models FP32 tileize into `Dst` and refuses BF16 `UnpackToDst` outright
//! (divergence row 31; `ttsim_refuses_bf16_tileize_into_dst`), so BF16 into `Dst` is
//! silicon-only. Tileize into `SrcA` (FP32 as TF32, BF16) runs on ttsim and matches the model; the
//! one-row `MOVA2D` that would reorder its row-major block to face order on the Matrix Unit is
//! refused (divergence row 37; `ttsim_refuses_the_one_row_reorder`), so that reorder is
//! silicon-only. No packer untilize probe: Blackhole's `PACR.md`
//! documents only the `Dst` read interfaces and points to the Wormhole tree for the output
//! address generator (`PCK0_ADDR_CTRL_XY_REG_1_Ystride`), so there is no Blackhole-applicable
//! row-stride configuration to probe; rows out of a row-major `Dst` block are a contiguous
//! 128 B-pitch pack, or one `PACR` a row with `L1_Dest_addr` retargeted.
//!
//! **Silicon** (every arm `#[ignore]`d with its command; one card, card 0), in this order:
//! 1. first contact, each alone, nothing checked:
//!    `silicon_probe_f32_dst_largest_stride_isolated`, `silicon_probe_bf16_dst_isolated`,
//!    `silicon_probe_f32_srca_isolated`, `silicon_probe_bf16_srca_isolated`;
//! 2. correctness, the ttsim gates on the card: `f32_rows_tileize_into_dst_match_the_model`,
//!    `the_largest_stride_reads_rows_65520_bytes_apart`, `tileize_off_is_a_contiguous_read`,
//!    `silicon_bf16_rows_tileize_into_dst_match_the_model`,
//!    `rows_tileize_into_srca_row_major_not_face_order`;
//! 3. `silicon_measure_tileize_rate` (`--profile`): unpack-role cycles for 8 and 64 tiles, plain
//!    tile unpack against tileize, per path, and the slope a tile.
#![cfg_attr(not(feature = "silicon"), allow(unused_imports, dead_code))]
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::{alu, thcon, thread};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;
use tt_isa::unpacker::{UnpackModeError, MAX_ROW_STRIDE_BYTES};
use tt_kernels::datapath::{
    config_program, pack_bf16_tile_from_dst16, pack_tile_from_dst, src_thread_config, state_id,
    thread_config, thread_entry, unpack_tileize_block_config, unpack_tileize_block_to_dst,
    unpack_tileize_block_to_srca, TileizeError, TileizeInto, TILEIZE_BLOCK_DATUMS,
};
use tt_tests::harness::{self, Roles, Run};

// ---- placement -----------------------------------------------------------------

/// Packed tiles land at the top of the data arena: three FP32 tiles.
const OUT_BYTES: usize = 3 * 4096;
const OUT_AT: u64 = tt_isa::l1::DATA.end - OUT_BYTES as u64;
/// The row-major matrix's image: one 16-byte header (the unpacker reads from
/// `(Base_address + 1) * 16`), then row 0 at [`FIRST`].
const MATRIX_AT: u64 = tt_isa::l1::DATA.base;
const FIRST: u64 = MATRIX_AT + 16;
/// The largest row pitch (a multiple of 16 B) whose 32 rows fit between [`FIRST`] and
/// [`OUT_AT`]: 28,272 B (7,068 FP32 or 14,136 BF16 datums).
const LARGEST_PITCH: u32 = (((OUT_AT - FIRST) / 32) & !15) as u32;
const _: () = assert!(LARGEST_PITCH == 28_272);
/// 32 rows at the largest stride the field holds do not fit in L1 at all.
const _: () = assert!(32 * MAX_ROW_STRIDE_BYTES as u64 > tt_isa::tensix::L1_SIZE);

/// 2,304 datums a row, padded to 64 B: BF16 and FP32.
const PITCHES: [u32; 3] = [4_608, 9_216, LARGEST_PITCH];

const BLOCK: usize = TILEIZE_BLOCK_DATUMS as usize;

fn datum_bytes(format: L1Format) -> usize {
    match format {
        L1Format::Fp32 => 4,
        L1Format::Bf16 => 2,
        other => panic!("rows are FP32 or BF16, not {other:?}"),
    }
}

/// Three 32-column strips of a row of `cols` datums: the first, one in the middle (its
/// first datum 16-byte aligned) and the last.
fn strips(cols: usize, format: L1Format) -> [usize; 3] {
    let align = 16 / datum_bytes(format);
    [0, (cols / 2) / align * align, cols - 32]
}

// ---- matrices and oracles -----------------------------------------------------

const F32_SPECIALS: [u32; 12] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x807f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc1_2345,
    0xffc1_2345,
    0x7f80_0001,
    0x7f7f_ffff,
    0x0080_0000,
    0xff7f_ffff,
];

const BF16_SPECIALS: [u16; 12] = [
    0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x7f81, 0x7f7f, 0x0080, 0xff7f,
];

/// Raw FP32 patterns, row-major: specials every fifth datum, otherwise distinct normals.
fn rows_f32(rows: usize, cols: usize) -> Vec<u32> {
    (0..rows * cols)
        .map(|i| {
            if i % 5 == 0 {
                F32_SPECIALS[(i / 5) % F32_SPECIALS.len()]
            } else {
                0x3f80_0000 + (i as u32) * 3 + 1
            }
        })
        .collect()
}

/// Raw BF16 patterns, row-major: specials every fifth datum, otherwise normals
/// (exponents 0x78..=0x87) varying along the row.
fn rows_bf16(rows: usize, cols: usize) -> Vec<u16> {
    (0..rows * cols)
        .map(|i| {
            if i % 5 == 0 {
                BF16_SPECIALS[(i / 5) % BF16_SPECIALS.len()]
            } else {
                0x3c00 + ((i * 7 + i / 4096) % 0x800) as u16
            }
        })
        .collect()
}

/// The L1 image of a row-major matrix: the header, then row `r` at `16 + r * pitch`.
fn image_of(bytes_per_datum: usize, pitch: u32, cols: usize, datums: &[u64]) -> Vec<u8> {
    let rows = datums.len() / cols;
    let mut out = vec![0u8; 16 + rows * pitch as usize];
    for (i, &d) in datums.iter().enumerate() {
        let at = 16 + (i / cols) * pitch as usize + (i % cols) * bytes_per_datum;
        out[at..at + bytes_per_datum].copy_from_slice(&d.to_le_bytes()[..bytes_per_datum]);
    }
    out
}

fn image_f32(pitch: u32, cols: usize, m: &[u32]) -> Vec<u8> {
    image_of(
        4,
        pitch,
        cols,
        &m.iter().map(|&d| d as u64).collect::<Vec<_>>(),
    )
}

fn image_bf16(pitch: u32, cols: usize, m: &[u16]) -> Vec<u8> {
    image_of(
        2,
        pitch,
        cols,
        &m.iter().map(|&d| d as u64).collect::<Vec<_>>(),
    )
}

/// The page's addressing, from first principles: datum `j` of the block whose first
/// column is `start` is input row `j / 32`, column `start + j % 32`, and the unpacker
/// writes the block's datums in that order (input row `r` to destination rows `2r`,
/// `2r + 1`).
fn block_model<T: Copy>(m: &[T], cols: usize, start: usize, datums: usize) -> Vec<T> {
    (0..datums)
        .map(|j| m[(j / 32) * cols + start + j % 32])
        .collect()
}

/// The same 32x32 block in a tile's face order: face `f = 2 (R / 16) + C / 16`, row
/// `R % 16`, column `C % 16` (`tt_layout`'s tile).
fn face_order<T: Copy>(row_major: &[T]) -> Vec<T> {
    let mut out = row_major.to_vec();
    for (i, &d) in row_major.iter().enumerate() {
        let (r, c) = (i / 32, i % 32);
        out[((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16] = d;
    }
    out
}

/// FP32 through `SrcA` as TF32 and back to 32-bit `Dst`: `WriteSrcTF32(bits >> 13)`,
/// then `MOVA2D`'s `(RemoveLowMantissa << 16) | LowMantissa`, no flush.
fn through_tf32(bits: u32) -> u32 {
    bits & 0xffff_e000
}

/// BF16 through `SrcA` and back to 32-bit `Dst`: the widening.
fn widened(h: u16) -> u32 {
    tt_isa::tile::bf16_to_fp32(h)
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn halves_of(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[track_caller]
fn same(what: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!(
            "{what}: datum {i} (block row {}, column {}): {:#010x} vs {:#010x}",
            i / 32,
            i % 32,
            got[i],
            want[i]
        );
    }
}

// ---- programs -----------------------------------------------------------------

/// Tileize off: the same words with `Tileize_mode` cleared and its stride nibbles
/// zeroed (without the mode `Shift_amount_cntx0` is a `ColShift`, which the page makes
/// `UnsupportedFunctionality`). Raw field writes on purpose: the negative control.
fn tileize_off(words: &mut ConfigWords) {
    words
        .set(thcon::THCON_SEC0_REG2_Tileize_mode, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Shift_amount_cntx0, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Shift_amount_cntx1, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Shift_amount_cntx2, 0)
        .unwrap();
}

/// Unpack role: `format` rows at `pitch` into `Dst`, one block per strip start, block
/// `k` to `Dst` rows `64k..`.
fn dst_unpack(format: L1Format, pitch: u32, starts: &[usize], tileize: bool) -> Vec<Instruction> {
    let bytes = datum_bytes(format) as u64;
    let mut p = thread_config();
    let mut words = ConfigWords::new();
    unpack_tileize_block_config(&mut words, format, TileizeInto::Dst, FIRST, pitch).unwrap();
    if !tileize {
        tileize_off(&mut words);
    }
    p.extend(config_program(&words));
    for (k, &s) in starts.iter().enumerate() {
        p.extend(unpack_tileize_block_to_dst(FIRST + s as u64 * bytes, 64 * k as u32).unwrap());
    }
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    p
}

/// Pack role: `Dst` rows `64k..` to `OUT_AT + 4096 k` as FP32, `blocks` of them.
fn pack_f32_blocks(blocks: usize) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    for k in 0..blocks {
        p.extend(pack_tile_from_dst(OUT_AT + 4096 * k as u64, 64 * k as u32));
    }
    p.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    p
}

fn run_roles_on(
    dev: &mut harness::Dev<'_>,
    unpack: &[Instruction],
    math: &[Instruction],
    pack: &[Instruction],
    image: &[u8],
    out_bytes: usize,
) -> Vec<u8> {
    let sentinel = vec![0xA5u8; out_bytes];
    let out = harness::run(
        dev,
        &Run::roles(Roles { unpack, math, pack })
            .stage(&[(MATRIX_AT, image), (OUT_AT, &sentinel)])
            .read_back(&[(OUT_AT, out_bytes)]),
    );
    out.l1[0].clone()
}

/// FP32 rows at `pitch` through tileize into `Dst`, three strips, packed back:
/// `check(matrix, cols, starts, words of the three blocks)`, run on the device's side
/// of the fork.
fn f32_dst_blocks(
    pitch: u32,
    tileize: bool,
    check: impl FnOnce(&[u32], usize, [usize; 3], &[u32]),
) {
    let cols = pitch as usize / 4;
    let m = rows_f32(32, cols);
    let starts = strips(cols, L1Format::Fp32);
    let unpack = dst_unpack(L1Format::Fp32, pitch, &starts, tileize);
    let pack = pack_f32_blocks(3);
    let image = image_f32(pitch, cols, &m);
    harness::in_device(|dev| {
        let got = words_of(&run_roles_on(dev, &unpack, &[], &pack, &image, OUT_BYTES));
        check(&m, cols, starts, &got);
    });
}

/// The math role's state for `MOVA2D`s at explicit rows: address modifier 0 steps
/// nothing and the `SrcA` and `Dst` counters start at zero (silicon keeps both
/// between programs).
fn math_prelude() -> Vec<Instruction> {
    vec![
        state_id(),
        thread_entry(thread::ADDR_MOD_AB_SEC0_SrcAIncr, 0),
        thread_entry(thread::ADDR_MOD_DST_SEC0_DestIncr, 0),
        encode::Setrwc::ZERO
            .src_a(1)
            .src_a_val(0)
            .dst(1)
            .dst_val(0)
            .encode()
            .unwrap(),
    ]
}

/// Math role: move the 64 `SrcA` rows to `Dst`. `face_order`: one row at a time, `SrcA`
/// row `s` (block row `s / 2`, half `s % 2`) to its face-ordered `Dst` row; otherwise in
/// place, eight rows a move. Then the bank goes back to the unpacker.
fn srca_to_dst(face_order: bool) -> Vec<Instruction> {
    use encode::{Mova2D, UnpacrRegular};
    let mut m = math_prelude();
    // The typestate of the unpack role's bank handover, for the moves and the release.
    let (_, mut banks) = tt_isa::matrix::Banks::after_reset()
        .unpack_a(UnpacrRegular::ZERO.multi_context_mode(1))
        .unwrap();
    let moves: Vec<Mova2D> = if face_order {
        (0..64u32)
            .map(|s| {
                let (r, half) = (s / 2, s % 2);
                let dst = ((r / 16) * 2 + half) * 16 + r % 16;
                Mova2D::ZERO.src_row(s).dst_row(dst)
            })
            .collect()
    } else {
        (0..8u32)
            .map(|g| Mova2D::ZERO.move8_rows(1).src_row(8 * g).dst_row(8 * g))
            .collect()
    };
    for mv in moves {
        let (i, b) = banks.mova2d(mv).unwrap();
        m.push(i);
        banks = b;
    }
    m.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    m.push(banks.release_a().unwrap().0);
    m
}

/// Unpack role: one block of `format` rows at `pitch`, first column `start`, into
/// `SrcA`, handed to the Matrix Unit. The `Dst` it is moved to is 32-bit and keeps
/// exponent-zero datums.
fn srca_unpack(format: L1Format, pitch: u32, start: usize, tileize: bool) -> Vec<Instruction> {
    let mut p = src_thread_config();
    let mut words = ConfigWords::new();
    unpack_tileize_block_config(&mut words, format, TileizeInto::SrcA, FIRST, pitch).unwrap();
    if !tileize {
        tileize_off(&mut words);
    }
    words
        .set(alu::ALU_ACC_CTRL_Fp32_enabled, 1)
        .unwrap()
        .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1)
        .unwrap();
    p.extend(config_program(&words));
    let first = FIRST + (start * datum_bytes(format)) as u64;
    p.extend(unpack_tileize_block_to_srca(first, true).unwrap());
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    p
}

/// One block through `SrcA`, moved to `Dst` and packed as FP32:
/// `check(its 1,024 words, the block model, the contiguous read)`, both oracles through
/// the `Src` conversion, run on the device's side of the fork.
fn srca_block(
    format: L1Format,
    pitch: u32,
    which: usize,
    tileize: bool,
    check: impl FnOnce(&[u32], &[u32], &[u32]),
) {
    let cols = pitch as usize / datum_bytes(format);
    let start = strips(cols, format)[which];
    let (image, converted): (Vec<u8>, Vec<u32>) = match format {
        L1Format::Fp32 => {
            let m = rows_f32(32, cols);
            let c = m.iter().map(|&b| through_tf32(b)).collect();
            (image_f32(pitch, cols, &m), c)
        }
        _ => {
            let m = rows_bf16(32, cols);
            let c = m.iter().map(|&h| widened(h)).collect();
            (image_bf16(pitch, cols, &m), c)
        }
    };
    let unpack = srca_unpack(format, pitch, start, tileize);
    let math = srca_to_dst(false);
    let pack = pack_f32_blocks(1);
    let model = block_model(&converted, cols, start, BLOCK);
    // The contiguous read a plain unpack makes, from the block's first datum.
    let contiguous = &converted[start..start + BLOCK];
    harness::in_device(|dev| {
        let got = words_of(&run_roles_on(dev, &unpack, &math, &pack, &image, 4096));
        check(&got, &model, contiguous);
    });
}

// ---- the builders' checks (host) -----------------------------------------------

/// Each builder refuses a zero, misaligned or oversized stride, a misaligned first datum
/// and a format other than FP32/BF16 -- before writing a configuration word, so no
/// program is built -- and takes every pitch the gate uses, up to the field's 65,520 B.
#[test]
fn builders_refuse_bad_strides_before_any_program() {
    for format in [L1Format::Fp32, L1Format::Bf16] {
        for into in [TileizeInto::Dst, TileizeInto::SrcA] {
            for (stride, want) in [
                (0, UnpackModeError::StrideOutOfRange { bytes: 0 }),
                (8, UnpackModeError::StrideNotAligned { bytes: 8 }),
                (4_600, UnpackModeError::StrideNotAligned { bytes: 4_600 }),
                (65_521, UnpackModeError::StrideOutOfRange { bytes: 65_521 }),
                (65_536, UnpackModeError::StrideOutOfRange { bytes: 65_536 }),
            ] {
                let mut words = ConfigWords::new();
                assert_eq!(
                    unpack_tileize_block_config(&mut words, format, into, FIRST, stride),
                    Err(TileizeError::Mode(want)),
                    "{format:?} into {into:?}, stride {stride}"
                );
                assert!(
                    words.words().is_empty(),
                    "{format:?} into {into:?}, stride {stride}: a refusal wrote words"
                );
            }
            for first in [0, 8, FIRST + 4, FIRST + 8] {
                let mut words = ConfigWords::new();
                assert_eq!(
                    unpack_tileize_block_config(&mut words, format, into, first, 4_608),
                    Err(TileizeError::NotAligned { first })
                );
                assert!(words.words().is_empty());
            }
            for stride in PITCHES.into_iter().chain([16, MAX_ROW_STRIDE_BYTES]) {
                let mut words = ConfigWords::new();
                unpack_tileize_block_config(&mut words, format, into, FIRST, stride)
                    .unwrap_or_else(|e| panic!("{format:?} into {into:?}, {stride}: {e:?}"));
                let mode = words
                    .words()
                    .iter()
                    .find(|&&(a, _)| a == thcon::THCON_SEC0_REG2_Tileize_mode.addr32())
                    .unwrap()
                    .1;
                assert_eq!(thcon::THCON_SEC0_REG2_Tileize_mode.extract(mode), 1);
                let units = thcon::THCON_SEC0_REG2_Shift_amount_cntx0.extract(mode)
                    | thcon::THCON_SEC0_REG2_Shift_amount_cntx1.extract(mode) << 4
                    | thcon::THCON_SEC0_REG2_Shift_amount_cntx2.extract(mode) << 8;
                assert_eq!(units * 16, stride, "the page's RowStride reads back");
            }
        }
    }
    for other in [
        L1Format::Bfp8,
        L1Format::Fp16,
        L1Format::Tf32,
        L1Format::Bfp4,
    ] {
        let mut words = ConfigWords::new();
        assert_eq!(
            unpack_tileize_block_config(&mut words, other, TileizeInto::Dst, FIRST, 4_608),
            Err(TileizeError::Format(other))
        );
        assert!(words.words().is_empty());
    }
    assert_eq!(
        unpack_tileize_block_to_dst(FIRST + 4, 0).err(),
        Some(TileizeError::NotAligned { first: FIRST + 4 })
    );
    assert_eq!(
        unpack_tileize_block_to_srca(FIRST + 8, true).err(),
        Some(TileizeError::NotAligned { first: FIRST + 8 })
    );
}

/// The oracles are what they claim: the block model is neither a contiguous read nor
/// face order, and every special class is in every strip the gates read.
#[test]
fn oracles_distinguish_the_layouts() {
    for pitch in PITCHES {
        let cols = pitch as usize / 4;
        let m = rows_f32(32, cols);
        for s in strips(cols, L1Format::Fp32) {
            let b = block_model(&m, cols, s, BLOCK);
            assert_ne!(b, m[s..s + BLOCK].to_vec(), "{pitch}: contiguous");
            assert_ne!(b, face_order(&b), "{pitch}: face order");
            for special in F32_SPECIALS {
                assert!(b.contains(&special), "{pitch} strip {s}: {special:#010x}");
            }
        }
        let cols = pitch as usize / 2;
        let m = rows_bf16(32, cols);
        for s in strips(cols, L1Format::Bf16) {
            let b = block_model(&m, cols, s, BLOCK);
            assert_ne!(b, m[s..s + BLOCK].to_vec());
            for special in BF16_SPECIALS {
                assert!(b.contains(&special), "{pitch} strip {s}: {special:#06x}");
            }
        }
    }
    // The TF32 cut does change specials: a NaN with a low payload becomes an infinity.
    assert_eq!(through_tf32(0x7f80_0001), 0x7f80_0000);
    assert_eq!(through_tf32(0x807f_ffff), 0x807f_e000);
}

// ---- FP32 rows into Dst --------------------------------------------------------

/// FP32 rows at 4,608, 9,216 and [`LARGEST_PITCH`] B: three blocks each (first, middle
/// and last strip), packed back, bit for bit against the block model.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::f32_rows_tileize_into_dst_match_the_model"
)]
fn f32_rows_tileize_into_dst_match_the_model() {
    for pitch in PITCHES {
        f32_dst_blocks(pitch, true, |m, cols, starts, got| {
            for (k, &s) in starts.iter().enumerate() {
                same(
                    &format!("FP32 pitch {pitch} B, strip at column {s}"),
                    &got[k * BLOCK..(k + 1) * BLOCK],
                    &block_model(m, cols, s, BLOCK),
                );
            }
        });
    }
}

/// The field's largest stride, 65,520 B, read live: 32 rows of it exceed L1, so an
/// 8-row block (256 datums) at the last strip of a 16,380-datum row.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::the_largest_stride_reads_rows_65520_bytes_apart"
)]
fn the_largest_stride_reads_rows_65520_bytes_apart() {
    let (rows, pitch) = (8usize, MAX_ROW_STRIDE_BYTES);
    let cols = pitch as usize / 4;
    let start = cols - 32;
    let m = rows_f32(rows, cols);
    let unpack = largest_stride_unpack(start);
    let pack = pack_f32_blocks(1);
    let image = image_f32(pitch, cols, &m);
    harness::in_device(|dev| {
        let got = words_of(&run_roles_on(dev, &unpack, &[], &pack, &image, 4096));
        same(
            "FP32 at 65,520 B, 8 rows",
            &got[..rows * 32],
            &block_model(&m, cols, start, rows * 32),
        );
    });
}

fn largest_stride_unpack(start: usize) -> Vec<Instruction> {
    let mut p = thread_config();
    let mut words = ConfigWords::new();
    unpack_tileize_block_config(
        &mut words,
        L1Format::Fp32,
        TileizeInto::Dst,
        FIRST,
        MAX_ROW_STRIDE_BYTES,
    )
    .unwrap();
    p.extend(config_program(&words));
    // 256 datums: eight input rows.
    p.extend(tt_kernels::datapath::unpack_datums_to_dst(
        FIRST + 4 * start as u64 - 16,
        0,
        256,
        0,
    ));
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    p
}

/// Negative control: the same programs with `Tileize_mode` off read 1,024 contiguous
/// datums from each block's first datum, and the block model rejects that -- into
/// `Dst` (FP32) and into `SrcA` (FP32 and BF16).
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::tileize_off_is_a_contiguous_read"
)]
fn tileize_off_is_a_contiguous_read() {
    let pitch = PITCHES[0];
    f32_dst_blocks(pitch, false, |m, cols, starts, got| {
        for (k, &s) in starts.iter().enumerate() {
            let got = &got[k * BLOCK..(k + 1) * BLOCK];
            // Every strip's contiguous run stays inside the 32-row matrix.
            same("Dst, mode off: contiguous", got, &m[s..s + BLOCK]);
            assert_ne!(
                got,
                &block_model(m, cols, s, BLOCK)[..],
                "Dst: mode off matched the strided model"
            );
        }
    });
    for format in [L1Format::Fp32, L1Format::Bf16] {
        srca_block(format, pitch, 0, false, |got, model, contiguous| {
            same(&format!("{format:?} SrcA, mode off"), got, contiguous);
            assert_ne!(got, model, "{format:?} SrcA: mode off matched the model");
        });
    }
}

// ---- BF16 rows into Dst (Dst16b) ---------------------------------------------------

/// ttsim refuses BF16 `UnpackToDst` whether or not the rows are tileized (divergence
/// row 31), and takes the FP32 tileize program of the same shape.
#[cfg(not(feature = "silicon"))]
#[test]
fn ttsim_refuses_bf16_tileize_into_dst() {
    let pitch = PITCHES[0];
    let run = |format: L1Format| {
        let cols = pitch as usize / datum_bytes(format);
        let image = match format {
            L1Format::Fp32 => image_f32(pitch, cols, &rows_f32(32, cols)),
            _ => image_bf16(pitch, cols, &rows_bf16(32, cols)),
        };
        let p = dst_unpack(format, pitch, &[0], true);
        harness::survives(|dev| {
            harness::run(
                dev,
                &Run::new(&p).stage(&[(MATRIX_AT, &image)]).dump_rows(8),
            );
        })
    };
    assert!(run(L1Format::Fp32), "FP32 tileize into Dst is the control");
    assert!(
        !run(L1Format::Bf16),
        "BF16 tileize into Dst: ttsim refuses BF16 UnpackToDst (`tensix_unpacr: unpack_to_dst=1 in_data_format=5`)"
    );
}

/// BF16 rows at the three pitches, three blocks each, into `Dst16b` rows `64k..`.
/// Checked three ways: the FP32 dump view's high halves of rows 0..8 (step114's
/// measured path) against the first four input rows of the last block; the 16-bit pack
/// of every block -- normal patterns exactly; and every block equal, bit for bit, to
/// the plain BF16 unpack of the host-gathered block through the same pack (specials
/// included, which that pack does not preserve).
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::silicon_bf16_rows_tileize_into_dst_match_the_model"]
fn silicon_bf16_rows_tileize_into_dst_match_the_model() {
    use tt_kernels::datapath::{bf16_flat_descriptor, staged_bf16_image, unpack_bf16_config};
    for pitch in PITCHES {
        let cols = pitch as usize / 2;
        let m = rows_bf16(32, cols);
        let starts = strips(cols, L1Format::Bf16);
        let image = image_bf16(pitch, cols, &m);
        let models: Vec<Vec<u16>> = starts
            .iter()
            .map(|&s| block_model(&m, cols, s, BLOCK))
            .collect();
        let pack = |blocks: usize| {
            let mut p = vec![state_id()];
            for k in 0..blocks {
                p.extend(pack_bf16_tile_from_dst16(
                    OUT_AT + 2048 * k as u64,
                    64 * k as u32,
                ));
            }
            p.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
            p
        };
        harness::in_device(|dev| {
            // The dump view: the last block alone at Dst row 0.
            let one = dst_unpack(L1Format::Bf16, pitch, &starts[2..], true);
            let out = harness::run(
                dev,
                &Run::new(&one).stage(&[(MATRIX_AT, &image)]).dump_rows(8),
            );
            for (i, &want) in models[2].iter().enumerate().take(128) {
                let got = out.dst_at(i / 16, i % 16) >> 16;
                assert_eq!(
                    got as u16,
                    want,
                    "pitch {pitch}: dump row {} column {}",
                    i / 16,
                    i % 16
                );
            }
            // Every block through the 16-bit pack.
            let unpack = dst_unpack(L1Format::Bf16, pitch, &starts, true);
            let got = halves_of(&run_roles_on(dev, &unpack, &[], &pack(3), &image, 3 * 2048));
            // The plain path: each model block staged contiguously as a tile image.
            let mut staged = vec![0u8; 3 * tt_isa::dm::BF16_TILE_SLOT as usize];
            for (k, b) in models.iter().enumerate() {
                let tile = staged_bf16_image(bf16_flat_descriptor(TILEIZE_BLOCK_DATUMS), b);
                staged[k * tt_isa::dm::BF16_TILE_SLOT as usize..][..tile.len()]
                    .copy_from_slice(&tile);
            }
            let mut plain = thread_config();
            let mut words = ConfigWords::new();
            unpack_bf16_config(
                &mut words,
                bf16_flat_descriptor(TILEIZE_BLOCK_DATUMS),
                MATRIX_AT,
            );
            plain.extend(config_program(&words));
            for k in 0..3u64 {
                plain.extend(tt_kernels::datapath::unpack_datums_to_dst(
                    MATRIX_AT + k * tt_isa::dm::BF16_TILE_SLOT,
                    0,
                    TILEIZE_BLOCK_DATUMS,
                    64 * k as u32,
                ));
            }
            plain.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
            let reference = halves_of(&run_roles_on(dev, &plain, &[], &pack(3), &staged, 3 * 2048));
            for (k, model) in models.iter().enumerate() {
                let got = &got[k * BLOCK..(k + 1) * BLOCK];
                for (i, &h) in model.iter().enumerate() {
                    let exp = (h >> 7) & 0xff;
                    if exp != 0 && exp != 0xff {
                        assert_eq!(got[i], h, "pitch {pitch} block {k} datum {i}: normal");
                    }
                }
                assert_eq!(
                    got,
                    &reference[k * BLOCK..(k + 1) * BLOCK],
                    "pitch {pitch} block {k}: tileize is not the plain path permuted"
                );
            }
        });
    }
}

// ---- rows into SrcA ------------------------------------------------------------

/// FP32 (as TF32) and BF16 rows into `SrcA`: the block lands **row-major** -- input row
/// `r` in `SrcA` rows `2r`, `2r + 1` -- not in face order. Read out through eight-row
/// `MOVA2D`s to 32-bit `Dst` and an FP32 pack; every strip and pitch, bit for bit.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::rows_tileize_into_srca_row_major_not_face_order"
)]
fn rows_tileize_into_srca_row_major_not_face_order() {
    for format in [L1Format::Fp32, L1Format::Bf16] {
        for pitch in PITCHES {
            for which in 0..3 {
                let what = format!("{format:?} into SrcA, pitch {pitch}, strip {which}");
                srca_block(format, pitch, which, true, |got, model, _| {
                    assert_ne!(
                        model,
                        &face_order(model)[..],
                        "{what}: the layouts coincide"
                    );
                    same(&what, got, model);
                });
            }
        }
    }
}

/// ttsim refuses the one-row `MOVA2D` a reorder of a tileized `SrcA` block into face order
/// would need (`UnsupportedFunctionality: tensix_mova2d: instr_mod=0`, divergence row 37), and
/// runs the same block read out eight rows a move. On silicon that reorder (64 one-row moves,
/// `SrcA` row `s` to face `2 (s / 32) + s % 2`, row `(s / 2) % 16`) put zeros from block row 4
/// on (run 1797901562); it was dropped, not diagnosed: a combine loads rows into `Dst`, where
/// tileize runs on silicon for FP32 and BF16.
#[cfg(not(feature = "silicon"))]
#[test]
fn ttsim_refuses_the_one_row_reorder() {
    let pitch = PITCHES[1];
    let cols = pitch as usize / 4;
    let image = image_f32(pitch, cols, &rows_f32(32, cols));
    let unpack = srca_unpack(L1Format::Fp32, pitch, 0, true);
    let run = |face: bool| {
        let math = srca_to_dst(face);
        harness::survives(|dev| {
            harness::run(
                dev,
                &Run::roles(Roles {
                    unpack: &unpack,
                    math: &math,
                    pack: &[],
                })
                .stage(&[(MATRIX_AT, &image)])
                .dump_rows(8),
            );
        })
    };
    assert!(run(false), "eight-row MOVA2D readout is the control");
    assert!(!run(true), "one-row MOVA2D: `tensix_mova2d: instr_mod=0`");
}

// ---- silicon: first contact -----------------------------------------------------

/// Run `unpack` (and `math`) once on silicon, nothing checked: did the card survive?
#[cfg(feature = "silicon")]
fn first_contact(unpack: &[Instruction], math: &[Instruction], image: &[u8]) {
    assert!(harness::survives(|dev| {
        harness::run(
            dev,
            &Run::roles(Roles {
                unpack,
                math,
                pack: &[],
            })
            .stage(&[(MATRIX_AT, image)])
            .dump_rows(8),
        );
    }));
}

/// Step113's verified path at the field's largest stride (65,520 B), 8 rows.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::silicon_probe_f32_dst_largest_stride_isolated"]
fn silicon_probe_f32_dst_largest_stride_isolated() {
    let cols = MAX_ROW_STRIDE_BYTES as usize / 4;
    let image = image_f32(MAX_ROW_STRIDE_BYTES, cols, &rows_f32(8, cols));
    first_contact(&largest_stride_unpack(cols - 32), &[], &image);
}

/// BF16 tileize into `Dst16b`: one block at 4,608 B.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::silicon_probe_bf16_dst_isolated"]
fn silicon_probe_bf16_dst_isolated() {
    let pitch = PITCHES[0];
    let cols = pitch as usize / 2;
    let image = image_bf16(pitch, cols, &rows_bf16(32, cols));
    first_contact(&dst_unpack(L1Format::Bf16, pitch, &[0], true), &[], &image);
}

/// FP32 (as TF32) tileize into `SrcA` (the Blackhole `Row &= 63` wrap), moved to `Dst`.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::silicon_probe_f32_srca_isolated"]
fn silicon_probe_f32_srca_isolated() {
    let pitch = PITCHES[1];
    let cols = pitch as usize / 4;
    let image = image_f32(pitch, cols, &rows_f32(32, cols));
    first_contact(
        &srca_unpack(L1Format::Fp32, pitch, 0, true),
        &srca_to_dst(false),
        &image,
    );
}

/// BF16 tileize into `SrcA`, moved to `Dst`.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::silicon_probe_bf16_srca_isolated"]
fn silicon_probe_bf16_srca_isolated() {
    let pitch = PITCHES[0];
    let cols = pitch as usize / 2;
    let image = image_bf16(pitch, cols, &rows_bf16(32, cols));
    first_contact(
        &srca_unpack(L1Format::Bf16, pitch, 0, true),
        &srca_to_dst(false),
        &image,
    );
}

// ---- silicon: the rate ----------------------------------------------------------

/// The unpack role's cycles, `START` to `RETIRED` (`tt_isa::mailbox::trace`), for one
/// traced run of `unpack` alone.
#[cfg(feature = "silicon")]
fn unpack_cycles(dev: &mut harness::Dev<'_>, unpack: &[Instruction], image: &[u8]) -> u64 {
    use tt_isa::mailbox::trace as ev;
    let out = harness::run(
        dev,
        &Run::roles(Roles {
            unpack,
            math: &[],
            pack: &[],
        })
        .stage(&[(MATRIX_AT, image)])
        .dump_rows(0)
        .traced(),
    );
    let (mut start, mut retired) = (None, None);
    for e in &out.trace {
        match ev::split(e.token) {
            (0, ev::START) => start = Some(e.cycles),
            (0, ev::RETIRED) => retired = Some(e.cycles),
            _ => {}
        }
    }
    retired.expect("RETIRED") - start.expect("START")
}

/// Unpack-role cycles for `n` blocks, plain tile unpack against tileize, per path:
/// FP32 and BF16 into `Dst`, FP32 (TF32) and BF16 into `SrcA` (the unpacker keeps the
/// bank, each block overwriting the last, so only the unpacker is timed). Plain blocks
/// are `n` contiguous tile images a slot apart; tileize blocks are `n` 32-column strips
/// of a 32-row matrix at 9,216 B (FP32) or 4,608 B (BF16) pitch: 2,304 datums, 72 strips.
/// The median of five runs after a warm-up, at 8 and 64 blocks, and the slope a block.
/// Outputs are not checked here: the correctness arms above are.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step367_unpack_tilize::silicon_measure_tileize_rate"]
fn silicon_measure_tileize_rate() {
    const NS: [usize; 2] = [8, 64];
    let program = |format: L1Format, into: TileizeInto, tileize: bool, n: usize| {
        let bytes = datum_bytes(format) as u64;
        let pitch = 2_304 * bytes as u32;
        let slot = match format {
            L1Format::Fp32 => tt_isa::dm::TILE_SLOT,
            _ => tt_isa::dm::BF16_TILE_SLOT,
        };
        let mut p = match into {
            TileizeInto::Dst => thread_config(),
            TileizeInto::SrcA => src_thread_config(),
        };
        let mut words = ConfigWords::new();
        unpack_tileize_block_config(&mut words, format, into, FIRST, pitch).unwrap();
        if !tileize {
            tileize_off(&mut words);
        }
        p.extend(config_program(&words));
        for k in 0..n as u64 {
            let first = if tileize {
                FIRST + 32 * bytes * k
            } else {
                FIRST + slot * k
            };
            p.extend(match into {
                TileizeInto::Dst => unpack_tileize_block_to_dst(first, 0).unwrap(),
                TileizeInto::SrcA => unpack_tileize_block_to_srca(first, false).unwrap(),
            });
        }
        p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
        p
    };
    let image = |format: L1Format, tileize: bool| {
        let bytes = datum_bytes(format);
        if tileize {
            let cols = 2_304;
            match format {
                L1Format::Fp32 => image_f32((cols * bytes) as u32, cols, &rows_f32(32, cols)),
                _ => image_bf16((cols * bytes) as u32, cols, &rows_bf16(32, cols)),
            }
        } else {
            // 64 tile images a slot apart, datum `i` of tile `k` the matrix's datum `1024k + i`.
            let slot = match format {
                L1Format::Fp32 => tt_isa::dm::TILE_SLOT,
                _ => tt_isa::dm::BF16_TILE_SLOT,
            } as usize;
            let mut out = vec![0u8; 64 * slot];
            let n = 64 * BLOCK;
            let raw: Vec<u64> = match format {
                L1Format::Fp32 => rows_f32(1, n).iter().map(|&d| d as u64).collect(),
                _ => rows_bf16(1, n).iter().map(|&d| d as u64).collect(),
            };
            for (i, d) in raw.iter().enumerate() {
                let at = (i / BLOCK) * slot + 16 + (i % BLOCK) * bytes;
                out[at..at + bytes].copy_from_slice(&d.to_le_bytes()[..bytes]);
            }
            out
        }
    };
    let median = |mut v: Vec<u64>| {
        v.sort_unstable();
        v[v.len() / 2]
    };
    harness::in_device(|dev| {
        for (name, format, into) in [
            ("f32->Dst", L1Format::Fp32, TileizeInto::Dst),
            ("bf16->Dst16b", L1Format::Bf16, TileizeInto::Dst),
            ("f32->SrcA(tf32)", L1Format::Fp32, TileizeInto::SrcA),
            ("bf16->SrcA", L1Format::Bf16, TileizeInto::SrcA),
        ] {
            let mut slopes = [0.0f64; 2];
            for (t, tileize) in [false, true].into_iter().enumerate() {
                let path = format!("{name} {}", if tileize { "tileize" } else { "plain" });
                let staged = image(format, tileize);
                let mut at = [0u64; 2];
                for (j, n) in NS.into_iter().enumerate() {
                    let p = program(format, into, tileize, n);
                    unpack_cycles(dev, &p, &staged);
                    at[j] = median((0..5).map(|_| unpack_cycles(dev, &p, &staged)).collect());
                    println!("MEASURE step367 {path} {n} tiles: {} cycles", at[j]);
                }
                slopes[t] = (at[1] as f64 - at[0] as f64) / (NS[1] - NS[0]) as f64;
                println!("MEASURE step367 {path} slope: {:.1} cycles/tile", slopes[t]);
            }
            println!(
                "MEASURE step367 {name} tileize/plain: {:.2}x a tile",
                slopes[1] / slopes[0]
            );
        }
    });
}
