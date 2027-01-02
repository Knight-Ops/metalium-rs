//! Rows out of `Dst` through the packer: face order from a tileized block, and the packer
//! untilize ("Dense rows" of `docs/guide/storage-formats.md`;
//! the sibling of `step367_unpack_tilize`).
//!
//! **What it proves.**
//! * **A, face order from a row-major block** (ttsim and silicon). `step367` showed that an
//!   unpack tileize lands a 32x32 block in `Dst` row-major (input row `r` in `Dst` rows `2r`,
//!   `2r + 1`). `PACR.md`'s read interfaces repack it in face order: interface `i` reads `Dst`
//!   row `(StartRow & ~3) | i`, so `ReadIntfSel` `0b0101` at `StartRow` 0, 4, ..., 28 reads
//!   rows 0, 2, ..., 30 (face 0), `0b1010` rows 1, 3, ..., 31 (face 1), and the same from row
//!   32 faces 2 and 3, appended contiguously. `datapath::pack_face_order_from_row_major`: 32
//!   `PACR`s a tile, input ADC Y stepping four rows, Z a block half (`Zstride` 2,048 B), output
//!   Y a tile (`PCK0_ADDR_CTRL_XY_REG_1_Ystride` = the tile stride); a chunk of three tiles in
//!   one call, and one tile from `Dst` row 128. Bit for bit on ttsim.
//! * **B, packer untilize** (silicon only: ttsim refuses its masks). A face-order tile in
//!   `Dst` (a plain tile unpack) packed to L1 as 32 row-major rows at a row pitch: tile row `r`
//!   is two single-interface `PACR`s (`Dst` rows `a = r + 16 (r / 16)` and `a + 16`, masks
//!   `1 << (r % 4)` at the aligned `StartRow`), the second appended and carrying `Last`, so
//!   each row takes a fresh output address `L1_Dest_addr + 1 + (Y * Ystride + Z * Zstride) >> 4`
//!   from ADC channel 1 (`Packers/OutputAddressGenerator.md`, its Blackhole branch: bytes,
//!   16 B aligned). Output Y steps a row through the `PACR`'s address modifier (`YdstIncr`)
//!   with `PCK0_ADDR_CTRL_XY_REG_1_Ystride` = the pitch; the chunk's next tile lands 128 B
//!   right through output Z (`PCK0_ADDR_CTRL_ZW_REG_1_Zstride` = 128, Z set per tile by
//!   `SETADCZW` after the previous tile drains), not a base change.
//!   `datapath::pack_rows_untilized`: a two-tile chunk into a `[32, 64]` block at 256 B, and
//!   one tile from `Dst` row 64 at 8,192 B (the model's hidden row).
//! * **D, a run of tiles as one replayed body** (ttsim and silicon). The packer is configured once;
//!   a tile is then the same sixteen `PACR`s (`datapath::pack_tile_body`), the last of which steps the
//!   output by a tile, so a tile is one pushed `REPLAY` with no configuration write and no drain.
//!   Eight tiles twice, a `TILE_SLOT` apart, the 16 bytes between two left alone.
//! * **C, `DstAccessMode`.** `PACR.md`: with it set the enabled interfaces read rows 16 apart,
//!   its interaction with `ReadIntfSel` undocumented. ttsim refuses the mode unless
//!   `DEST_ACCESS_CFG_swizzle_32b` and `remap_addrs` are both set; with both,
//!   `ReadIntfSel` `0b0011` at `StartRow` `r` reads rows `r` and `r + 16` at any `StartRow`,
//!   aligned or not -- a whole tile row of a face-order tile in one `PACR` -- and mode 0 reads
//!   as without them (`ttsim_dst_access_mode_reads_rows_16_apart`). Dropped, kept as a ttsim
//!   record only: on card 0 (run 1797907353, 2026-12-22) the first contact survived, but with
//!   both settings on, mode 0, `0b0011` at a `Dst` offset of 4 rows read rows 8 and 9 where
//!   ttsim reads 4 and 5 (divergence row 113), and B, at 1.18x a plain pack, does not need it.
//!
//! **Oracles**, raw integers from first principles, bit for bit (reference contract): A, the
//! host `face_order(block_model(..))` of each strip at `step367`'s pitches (4,608, 9,216 and
//! 28,272 B); B, the host row-major matrix written at the pitch into a sentinel-filled span,
//! every byte between rows still the sentinel; C, a tile whose `Dst` row `d` column `c` holds
//! `0x3f80_0000 + 16 d + c`, so every landed row is named. Every A and B matrix carries signed
//! zeros, subnormals, both infinities, NaN payloads of both signs and extremes every fifth
//! datum.
//!
//! **Negative controls.** A: the same tileized blocks through the plain `pack_rows(64)`
//! (`pack_tile_from_dst`) are row-major -- equal to the block model, unequal to face order.
//! B: the same program with `PCK0_ADDR_CTRL_XY_REG_1_Ystride` 0 gives every row of a tile the
//! same address, so the rows overwrite one another: only tile row 31 survives, at row 0's
//! place (tile `k` at `128 k`), and every other byte keeps the sentinel. D: the same field at 0
//! leaves only the last tile, at the first one's place. C: mode 0 at the same
//! `StartRow`s reads `r`, `r + 1`. The builders refuse a zero, misaligned, oversized or
//! overlapping stride, misaligned output, `Dst` rows that are not group-aligned or overrun
//! `Dst32b`, and output past L1 -- before any configuration word.
//!
//! **ttsim** evaluates the packer synchronously (divergence row 34), so the drain before each
//! untilize tile's `SETADC*` and the final packer waits are carried on documentation alone, as
//! for every pack gate. It refuses, each pinned with a surviving control of the same shape:
//! * `ReadIntfSel` other than `0b0001`, `0b0011`, `0b0101`, `0b0111`, `0b1010`, `0b1111`
//!   (`UnimplementedFunctionality: tensix_pacr: read_intf_sel=2`), so B's one-row `PACR`s
//!   (masks 2, 4, 8) are silicon-only (`ttsim_refuses_single_interface_masks_but_the_first`);
//! * a non-zero output Z (`tensix_pacr: ch1_z=1`), which B's tile step uses and A avoids
//!   (`ttsim_refuses_a_nonzero_output_z`);
//! * `DstAccessMode` 1 without both `DEST_ACCESS_CFG` bits (`tensix_pacr: dst_access_mode=1
//!   swizzle_32b=0`, `... remap_addrs=0`) and with masks 5, 7 or 10
//!   (`tensix_pacr: dst_access_mode=1 read_intf_sel=5`).
//!
//! It also reads a mask relative to an unaligned `StartRow` -- interface `i` at `StartRow + i`,
//! where the page has `(StartRow & ~3) | i` -- and calls `0b0011` at `StartRow` 3
//! `UndefinedBehavior` (`tensix_pacr: read_intf_sel=3 with pack_row=3`)
//! (`ttsim_reads_masks_relative_to_an_unaligned_start_row`). The builders keep `StartRow` a
//! multiple of four, where the two agree. Silicon reads them as ttsim does: `0b0001` at a `Dst`
//! offset of 1, 2 and 3 rows read rows 1, 2 and 3 on card 0, so the page's model is the one
//! that is wrong there (divergence row 114).
//!
//! **Silicon** (every arm `#[ignore]`d with its command; one card, card 0), in this order:
//! 1. first contact, each alone, nothing checked: `silicon_probe_face_order_isolated`,
//!    `silicon_probe_untilize_isolated`;
//! 2. correctness: `tileized_blocks_pack_to_face_order`,
//!    `plain_pack_of_a_tileized_block_is_row_major`, `face_order_tiles_untilize_to_rows`,
//!    `untilize_with_ystride_zero_collapses_the_rows`;
//! 3. `silicon_measure_pack_rate` (`--profile`): pack-role cycles for 8 and 64 tiles, plain
//!    `pack_rows(64)` a tile against face order and untilize (chunks of eight), and the slope
//!    a tile (`rate_programs_fit_the_program_slot` checks the programs' size on the host).
//!
//! **Card 0, 2026-12-22 (runs 1797907341-1797907352).** Every arm above passed: A and B bit for bit, their negative controls
//! as stated. Pack-role cycles a tile (slope of 8 and 64 tiles, median of 5): plain 186.0,
//! face order 109.2 (0.59x), untilize 218.6 (1.18x).
#![cfg_attr(not(feature = "silicon"), allow(unused_imports, dead_code))]
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::pack0;
#[cfg(not(feature = "silicon"))]
use tt_isa::cfg::generated::{global, thread};
#[cfg(not(feature = "silicon"))]
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;
use tt_kernels::datapath::{
    config_program, pack_face_order_config, pack_face_order_from_row_major, pack_rows_untilized,
    pack_rows_untilized_body, pack_rows_untilized_config, pack_run_tiles, pack_tile_body,
    pack_tile_from_dst, pack_tiles_config, pack_tiles_from_first_row, pack_tiles_setup,
    pack_with_config, state_id, thread_config, tile_unpack_config, unpack_tile_to_dst,
    unpack_tileize_block_config, unpack_tileize_block_to_dst, PackRowsError, TileizeInto,
    MAX_PACK_OUT_STRIDE_BYTES, PACK_CHUNK_MAX_TILES, PACK_OUT_REACH_BYTES, TILEIZE_BLOCK_DATUMS,
    TILE_BYTES, TILE_ROW_BYTES,
};
#[cfg(not(feature = "silicon"))]
use tt_kernels::datapath::{pack_config, set_adc_x_pack, thread_entry};
use tt_tests::data::words;
use tt_tests::harness::{self, Roles, Run};

// ---- placement -----------------------------------------------------------------

/// Packed tiles land at the top of the data arena: three FP32 tiles (`step367`'s place).
const OUT_BYTES: usize = 3 * 4096;
const OUT_AT: u64 = tt_isa::l1::DATA.end - OUT_BYTES as u64;
/// The row-major matrix's image (A), or the face-order tile images (B, C), from the arena's
/// start: for A one 16-byte header, then row 0 at [`FIRST`].
const MATRIX_AT: u64 = tt_isa::l1::DATA.base;
const FIRST: u64 = MATRIX_AT + 16;
/// `step367`'s largest pitch: 32 rows between [`FIRST`] and [`OUT_AT`].
const LARGEST_PITCH: u32 = (((OUT_AT - FIRST) / 32) & !15) as u32;
const _: () = assert!(LARGEST_PITCH == 28_272);
/// `step367`'s pitches: 2,304 datums a row (BF16 and FP32, padded to 64 B), and the largest.
const PITCHES: [u32; 3] = [4_608, 9_216, LARGEST_PITCH];

/// B's rows: 64 KiB into the arena, clear of the staged tiles below and the A output above.
const ROWS_OUT: u64 = tt_isa::l1::DATA.base + 0x1_0000;
/// B's cases: `(pitch, tiles, first Dst row)`. A two-tile chunk into a `[32, 64]` block at
/// 256 B (rows contiguous), and one tile from `Dst` row 64 at 8,192 B.
const UNTILIZE_CASES: [(u32, usize, u32); 2] = [(256, 2, 0), (8_192, 1, 64)];
const _: () = assert!(ROWS_OUT + 31 * 8_192 + 128 <= OUT_AT);
const _: () = assert!(MATRIX_AT + 2 * tt_isa::dm::TILE_SLOT <= ROWS_OUT);

/// Every staged output byte before a run, so a byte the packer never wrote shows.
const SENTINEL: u8 = 0xA5;
const SENTINEL_WORD: u32 = u32::from_le_bytes([SENTINEL; 4]);

const BLOCK: usize = TILEIZE_BLOCK_DATUMS as usize;

/// Three 32-column strips of an FP32 row of `cols` datums: the first, one in the middle (its
/// first datum 16-byte aligned) and the last (`step367`'s).
fn strips(cols: usize) -> [usize; 3] {
    [0, (cols / 2) / 4 * 4, cols - 32]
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

/// The L1 image of a row-major FP32 matrix: a 16-byte header, then row `r` at
/// `16 + r * pitch`.
fn image_f32(pitch: u32, cols: usize, m: &[u32]) -> Vec<u8> {
    let rows = m.len() / cols;
    let mut out = vec![0u8; 16 + rows * pitch as usize];
    for (i, &d) in m.iter().enumerate() {
        let at = 16 + (i / cols) * pitch as usize + (i % cols) * 4;
        out[at..at + 4].copy_from_slice(&d.to_le_bytes());
    }
    out
}

/// The 32x32 block whose first column is `start`, row-major: datum `j` is matrix row
/// `j / 32`, column `start + j % 32` -- what an unpack tileize leaves in `Dst` (`step367`).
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

/// `tiles` FP32 tile images a `TILE_SLOT` apart (16-byte header, then the datums): tile `t`
/// is the face-order tile of the `[32, cols]` matrix's columns `32 t..32 t + 32`.
fn tile_images(m: &[u32], cols: usize, tiles: usize) -> Vec<u8> {
    let slot = tt_isa::dm::TILE_SLOT as usize;
    let mut out = vec![0u8; tiles * slot];
    for t in 0..tiles {
        let tile = face_order(&block_model(m, cols, 32 * t, BLOCK));
        for (i, d) in tile.iter().enumerate() {
            let at = t * slot + 16 + 4 * i;
            out[at..at + 4].copy_from_slice(&d.to_le_bytes());
        }
    }
    out
}

/// What B writes: the `[32, cols]` matrix at `pitch` over a sentinel-filled span of
/// `31 * pitch + 4 * cols` bytes.
fn rows_image(m: &[u32], cols: usize, pitch: u32) -> Vec<u8> {
    let pitch = pitch as usize;
    let mut out = vec![SENTINEL; 31 * pitch + 4 * cols];
    for (i, &d) in m.iter().enumerate() {
        let at = (i / cols) * pitch + (i % cols) * 4;
        out[at..at + 4].copy_from_slice(&d.to_le_bytes());
    }
    out
}

/// What B writes with output `Ystride` 0: every row of tile `t` at `128 t`, so only its
/// row 31 remains -- matrix row 31, columns `32 t..32 t + 32` -- over the same span.
fn collapsed_image(m: &[u32], cols: usize, pitch: u32) -> Vec<u8> {
    let mut out = vec![SENTINEL; 31 * pitch as usize + 4 * cols];
    for (c, &d) in m[31 * cols..32 * cols].iter().enumerate() {
        out[4 * c..4 * c + 4].copy_from_slice(&d.to_le_bytes());
    }
    out
}

/// Two face-order or row-major 1,024-datum tiles, datum by datum.
#[track_caller]
fn same(what: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!(
            "{what}: datum {i} (face {}, face row {}, column {}): {:#010x} vs {:#010x}",
            i / 256,
            (i % 256) / 16,
            i % 16,
            got[i],
            want[i]
        );
    }
}

/// Two output spans of rows at `pitch`, word by word.
#[track_caller]
fn same_rows(what: &str, got: &[u8], want: &[u8], pitch: u32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let (got, want) = (words(got), words(want));
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        let at = 4 * i;
        panic!(
            "{what}: byte {at} (row {}, datum {}): {:#010x} vs {:#010x}",
            at / pitch as usize,
            (at % pitch as usize) / 4,
            got[i],
            want[i]
        );
    }
}

// ---- programs -----------------------------------------------------------------

/// Unpack role: FP32 rows at `pitch` into `Dst` by tileize, block `k` (first column
/// `starts[k]`) to `Dst` rows `64 k..` (`step367`'s `dst_unpack`).
fn tileize_unpack(pitch: u32, starts: &[usize]) -> Vec<Instruction> {
    let mut p = thread_config();
    let mut words = ConfigWords::new();
    unpack_tileize_block_config(&mut words, L1Format::Fp32, TileizeInto::Dst, FIRST, pitch)
        .unwrap();
    p.extend(config_program(&words));
    for (k, &s) in starts.iter().enumerate() {
        p.extend(unpack_tileize_block_to_dst(FIRST + 4 * s as u64, 64 * k as u32).unwrap());
    }
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    p
}

/// Unpack role: `tiles` FP32 tile images at [`MATRIX_AT`] ([`tile_images`]) into `Dst` in
/// face order, tile `k` to rows `dst_row + 64 k..`.
fn tiles_unpack(tiles: usize, dst_row: u32) -> Vec<Instruction> {
    let mut p = thread_config();
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, MATRIX_AT);
    p.extend(config_program(&words));
    for k in 0..tiles {
        p.extend(unpack_tile_to_dst(
            MATRIX_AT + k as u64 * tt_isa::dm::TILE_SLOT,
            dst_row + 64 * k as u32,
        ));
    }
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    p
}

/// Pack role, A: `tiles` row-major blocks from `Dst` row `dst_row` to [`OUT_AT`] in face
/// order, a tile every 4,096 B.
fn face_order_pack(dst_row: u32, tiles: u32) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    p.extend(pack_face_order_from_row_major(OUT_AT, dst_row, tiles, TILE_BYTES).unwrap());
    p.push(backend::wait_for_packer(Before::EVERYTHING));
    p
}

/// Pack role, the plain path: `Dst` rows `64 k..` to `OUT_AT + 4096 k` through
/// `pack_rows(64)`, `blocks` of them.
fn plain_pack(blocks: usize) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    for k in 0..blocks {
        p.extend(pack_tile_from_dst(OUT_AT + 4096 * k as u64, 64 * k as u32));
    }
    p.push(backend::wait_for_packer(Before::EVERYTHING));
    p
}

/// Pack role, B: `tiles` face-order tiles from `Dst` row `dst_row` to rows at `pitch` from
/// [`ROWS_OUT`]. `ystride` overrides `PCK0_ADDR_CTRL_XY_REG_1_Ystride` after the builder's
/// checks -- a raw field write on purpose: the negative control.
fn untilize_pack(pitch: u32, tiles: usize, dst_row: u32, ystride: Option<u32>) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    match ystride {
        None => p.extend(pack_rows_untilized(ROWS_OUT, pitch, dst_row, tiles as u32).unwrap()),
        Some(s) => {
            let mut words = ConfigWords::new();
            pack_rows_untilized_config(&mut words, ROWS_OUT, pitch, dst_row, tiles as u32).unwrap();
            words
                .set(pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride, s)
                .unwrap();
            p.extend(pack_with_config(
                &words,
                &pack_rows_untilized_body(tiles as u32),
            ));
        }
    }
    p.push(backend::wait_for_packer(Before::EVERYTHING));
    p
}

/// Run the unpack and pack roles with `image` at [`MATRIX_AT`] and `out_bytes` of sentinel
/// at `out_at`; the span read back.
fn run_pack(
    dev: &mut harness::Dev<'_>,
    unpack: &[Instruction],
    pack: &[Instruction],
    image: &[u8],
    out_at: u64,
    out_bytes: usize,
) -> Vec<u8> {
    let sentinel = vec![SENTINEL; out_bytes];
    let out = harness::run(
        dev,
        &Run::roles(Roles {
            unpack,
            math: &[],
            pack,
        })
        .stage(&[(MATRIX_AT, image), (out_at, &sentinel)])
        .read_back(&[(out_at, out_bytes)]),
    );
    out.l1[0].clone()
}

// ---- C: DstAccessMode ------------------------------------------------------------

/// `Dst` row `d`, column `c` of the probe tile holds `PROBE_BASE + 16 d + c`: every row
/// identifiable, every datum a normal.
const PROBE_BASE: u32 = 0x3f80_0000;
/// The `StartRow`s C probes (each its own `PACR`, through the `Dst` offset).
const PROBE_STARTS: [u32; 3] = [0, 4, 32];
/// L1 each probe `PACR` may write: sixteen `Dst` rows, so an unexpectedly long read stays
/// in its own place.
const PROBE_BYTES: usize = 1024;
const _: () = assert!(PROBE_STARTS.len() * PROBE_BYTES <= OUT_BYTES);

/// One FP32 tile image (header, then datum `i` = `PROBE_BASE + i`), unpacked plainly: `Dst`
/// row `d` is datums `16 d..16 d + 16`.
fn probe_image() -> Vec<u8> {
    let mut out = vec![0u8; 16 + 4096];
    for i in 0..1024u32 {
        let at = 16 + 4 * i as usize;
        out[at..at + 4].copy_from_slice(&(PROBE_BASE + i).to_le_bytes());
    }
    out
}

#[cfg(not(feature = "silicon"))]
/// Pack role, C: for each of `starts`, one `PACR` with `ReadIntfSel` `0b0011` and
/// `DstAccessMode` `mode` at that `StartRow` (the `Dst` offset; ADCs at zero), `Last`, to
/// `OUT_AT + PROBE_BYTES k`. `DEST_ACCESS_CFG_swizzle_32b` and `_remap_addrs`, which the page
/// says the mode is meant for, stay at their reset zero.
fn access_mode_pack(mode: u32, starts: &[u32]) -> Vec<Instruction> {
    probe_pack(0b0011, mode, STRIDED, starts)
}

#[cfg(not(feature = "silicon"))]
/// `DEST_ACCESS_CFG_swizzle_32b` and `DEST_ACCESS_CFG_remap_addrs`, written by a probe's
/// unpack and pack alike.
#[derive(Copy, Clone, Debug)]
struct DestAccess {
    swizzle_32b: bool,
    remap_addrs: bool,
}

#[cfg(not(feature = "silicon"))]
/// Both clear: their reset state, every other gate's.
const PLAIN: DestAccess = DestAccess {
    swizzle_32b: false,
    remap_addrs: false,
};
#[cfg(not(feature = "silicon"))]
/// Both set: what ttsim requires of `DstAccessMode` 1.
const STRIDED: DestAccess = DestAccess {
    swizzle_32b: true,
    remap_addrs: true,
};

#[cfg(not(feature = "silicon"))]
impl DestAccess {
    fn apply(self, words: &mut ConfigWords) {
        words
            .set(
                global::DEST_ACCESS_CFG_swizzle_32b,
                u32::from(self.swizzle_32b),
            )
            .unwrap()
            .set(
                global::DEST_ACCESS_CFG_remap_addrs,
                u32::from(self.remap_addrs),
            )
            .unwrap();
    }
}

#[cfg(not(feature = "silicon"))]
/// Pack role for the probes: for each of `starts`, one `PACR` with `ReadIntfSel` `mask` and
/// `DstAccessMode` `mode` at that `StartRow` (the `Dst` offset; ADCs at zero), `Last`, to
/// `OUT_AT + PROBE_BYTES k`, under `access`.
fn probe_pack(mask: u32, mode: u32, access: DestAccess, starts: &[u32]) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    for (k, &start) in starts.iter().enumerate() {
        let mut words = ConfigWords::new();
        pack_config(&mut words, OUT_AT + (PROBE_BYTES * k) as u64);
        words
            .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, start)
            .unwrap()
            .set(
                pack0::PACK_COUNTERS_SEC0_pack_reads_per_xy_plane,
                mask.count_ones(),
            )
            .unwrap();
        access.apply(&mut words);
        let body = [
            thread_entry(thread::ADDR_MOD_PACK_SEC0_YsrcIncr, 0),
            set_adc_x_pack(0, 15),
            encode::Setadcxy::ZERO.pk(1).y0(1).y1(1).encode().unwrap(),
            encode::Setadczw::ZERO
                .pk(1)
                .z0(1)
                .w0(1)
                .z1(1)
                .w1(1)
                .encode()
                .unwrap(),
            encode::Pacr::ZERO
                .read_intf_sel(mask)
                .dst_access_mode(mode)
                .last(1)
                .encode()
                .unwrap(),
        ];
        p.extend(pack_with_config(&words, &body));
    }
    p.push(backend::wait_for_packer(Before::EVERYTHING));
    p
}

#[cfg(not(feature = "silicon"))]
/// The probe tile unpacked into `Dst` rows 0..64 under `access`.
fn probe_unpack(access: DestAccess) -> Vec<Instruction> {
    let mut p = thread_config();
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, MATRIX_AT);
    access.apply(&mut words);
    p.extend(config_program(&words));
    p.extend(unpack_tile_to_dst(MATRIX_AT, 0));
    p.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    p
}

#[cfg(not(feature = "silicon"))]
/// Run probe `pack` after the probe tile's unpack under `access`; the probes' span read back.
fn run_probe(dev: &mut harness::Dev<'_>, access: DestAccess, pack: &[Instruction]) -> Vec<u8> {
    run_pack(
        dev,
        &probe_unpack(access),
        pack,
        &probe_image(),
        OUT_AT,
        PROBE_STARTS.len() * PROBE_BYTES,
    )
}

/// Does probe `pack` run on ttsim (after the probe tile's unpack under `access`)?
#[cfg(not(feature = "silicon"))]
fn probe_survives(access: DestAccess, pack: &[Instruction]) -> bool {
    harness::survives(|dev| {
        run_probe(dev, access, pack);
    })
}

/// What probe `k` wrote, a 16-datum row at a time: `row d` for a whole probe-tile row,
/// `?` with its first word for anything else, the sentinel rows after the last write dropped.
fn landed(out: &[u8], k: usize) -> Vec<String> {
    let words = words(&out[PROBE_BYTES * k..PROBE_BYTES * (k + 1)]);
    let mut rows: Vec<String> = words
        .chunks_exact(16)
        .map(|row| {
            if row.iter().all(|&w| w == SENTINEL_WORD) {
                return "-".to_string();
            }
            let d = row[0].wrapping_sub(PROBE_BASE);
            let whole = d % 16 == 0
                && d / 16 < 64
                && row
                    .iter()
                    .enumerate()
                    .all(|(c, &w)| w == PROBE_BASE + d + c as u32);
            if whole {
                format!("row {}", d / 16)
            } else {
                format!("? {:#010x}", row[0])
            }
        })
        .collect();
    while rows.last().is_some_and(|r| r == "-") {
        rows.pop();
    }
    rows
}

// ---- the builders' checks (host) -----------------------------------------------

/// Each builder refuses a zero, misaligned, oversized or overlapping stride, misaligned
/// output, `Dst` rows that are not group-aligned or overrun `Dst32b`, and output past L1,
/// before writing a configuration word; and takes every shape the gate uses, the pitch
/// reading back from `PCK0_ADDR_CTRL_XY_REG_1_Ystride`.
#[test]
fn builders_refuse_bad_arguments_before_any_word() {
    use PackRowsError::*;
    let l1_end = tt_isa::tensix::L1_SIZE;
    for (pitch, tiles, row, l1, want) in [
        (0, 1, 0, ROWS_OUT, Stride { bytes: 0 }),
        (8, 1, 0, ROWS_OUT, Stride { bytes: 8 }),
        (4_600, 1, 0, ROWS_OUT, Stride { bytes: 4_600 }),
        (65_536, 1, 0, ROWS_OUT, Stride { bytes: 65_536 }),
        (
            128,
            2,
            0,
            ROWS_OUT,
            Overlap {
                stride: 128,
                needs: 256,
            },
        ),
        (256, 0, 0, ROWS_OUT, Dst { row: 0, tiles: 0 }),
        (2_048, 9, 0, ROWS_OUT, Dst { row: 0, tiles: 9 }),
        (256, 1, 2, ROWS_OUT, Dst { row: 2, tiles: 1 }),
        (256, 2, 448, ROWS_OUT, Dst { row: 448, tiles: 2 }),
        (256, 1, 0, 0, NotAligned { l1: 0 }),
        (256, 1, 0, ROWS_OUT + 8, NotAligned { l1: ROWS_OUT + 8 }),
        // Row 31 of the widest pitch that the output's counters reach starts at 261,888.
        (8_464, 1, 0, ROWS_OUT, BeyondCounter { offset: 262_384 }),
        (
            MAX_PACK_OUT_STRIDE_BYTES,
            1,
            0,
            ROWS_OUT,
            BeyondL1 {
                end: ROWS_OUT + 31 * u64::from(MAX_PACK_OUT_STRIDE_BYTES) + 128,
            },
        ),
    ] {
        let mut words = ConfigWords::new();
        assert_eq!(
            pack_rows_untilized_config(&mut words, l1, pitch, row, tiles),
            Err(want),
            "untilize: pitch {pitch}, {tiles} tiles from Dst row {row}, at {l1:#x}"
        );
        assert!(words.words().is_empty(), "untilize: a refusal wrote words");
        assert_eq!(pack_rows_untilized(l1, pitch, row, tiles), Err(want));
    }
    for (stride, tiles, row, l1, want) in [
        (0, 1, 0, OUT_AT, Stride { bytes: 0 }),
        (4_100, 1, 0, OUT_AT, Stride { bytes: 4_100 }),
        (
            2_048,
            1,
            0,
            OUT_AT,
            Overlap {
                stride: 2_048,
                needs: 4_096,
            },
        ),
        (4_096, 0, 0, OUT_AT, Dst { row: 0, tiles: 0 }),
        (4_096, 1, 450, OUT_AT, Dst { row: 450, tiles: 1 }),
        (4_096, 1, 0, OUT_AT + 8, NotAligned { l1: OUT_AT + 8 }),
        (4_096, 1, 0, l1_end - 4_080, BeyondL1 { end: l1_end + 16 }),
    ] {
        let mut words = ConfigWords::new();
        assert_eq!(
            pack_face_order_config(&mut words, l1, row, tiles, stride),
            Err(want),
            "face order: stride {stride}, {tiles} tiles from Dst row {row}, at {l1:#x}"
        );
        assert!(
            words.words().is_empty(),
            "face order: a refusal wrote words"
        );
        assert_eq!(
            pack_face_order_from_row_major(l1, row, tiles, stride),
            Err(want)
        );
    }
    // The widest pitch whose last row the output's counters reach (8,448 B: `31 * 8_448` < 2^18) is taken too.
    for (pitch, tiles) in [
        (128, 1),
        (256, 2),
        (8_192, 1),
        (8_192, PACK_CHUNK_MAX_TILES),
        (8_448, 1),
    ] {
        let mut words = ConfigWords::new();
        pack_rows_untilized_config(&mut words, 16, pitch, 0, tiles)
            .unwrap_or_else(|e| panic!("pitch {pitch}, {tiles} tiles: {e:?}"));
        let field = pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride;
        let word = words
            .words()
            .iter()
            .find(|&&(a, _)| a == field.addr32())
            .unwrap()
            .1;
        assert_eq!(field.extract(word), pitch, "the pitch reads back");
    }
    for (row, tiles) in [(0, 3), (128, 1), (448, 1), (0, PACK_CHUNK_MAX_TILES)] {
        let p = pack_face_order_from_row_major(OUT_AT - 8 * 4096, row, tiles, TILE_BYTES)
            .unwrap_or_else(|e| panic!("face order from Dst row {row}, {tiles} tiles: {e:?}"));
        let pacrs = p.iter().filter(|i| i.def().mnemonic() == "PACR").count();
        assert_eq!(pacrs, 32 * tiles as usize, "32 PACRs a tile");
    }
    for tiles in [1, 2, PACK_CHUNK_MAX_TILES] {
        let p = pack_rows_untilized(16, 8_192, 0, tiles).unwrap();
        let pacrs = p.iter().filter(|i| i.def().mnemonic() == "PACR").count();
        assert_eq!(pacrs, 64 * tiles as usize, "64 PACRs a tile");
    }
}

/// The oracles are what they claim: face order is not the row-major block at any strip the
/// gates read, every special class is in every strip, the untilized rows are neither the
/// staged face-order tiles nor the collapsed negative control, and the probe tile's rows are
/// told apart.
#[test]
fn oracles_distinguish_the_layouts() {
    for pitch in PITCHES {
        let cols = pitch as usize / 4;
        let m = rows_f32(32, cols);
        for s in strips(cols) {
            let b = block_model(&m, cols, s, BLOCK);
            assert_ne!(b, face_order(&b), "{pitch} strip {s}: face order");
            for special in F32_SPECIALS {
                assert!(b.contains(&special), "{pitch} strip {s}: {special:#010x}");
            }
        }
    }
    for (pitch, tiles, _) in UNTILIZE_CASES {
        let cols = 32 * tiles;
        let m = rows_f32(32, cols);
        let rows = rows_image(&m, cols, pitch);
        assert_ne!(rows, collapsed_image(&m, cols, pitch), "{pitch}: collapsed");
        let staged = tile_images(&m, cols, tiles);
        assert_ne!(
            &rows[..4096],
            &staged[16..16 + 4096],
            "{pitch}: the rows are the staged tile"
        );
        for special in F32_SPECIALS {
            assert!(m.contains(&special), "{pitch}: {special:#010x}");
        }
    }
    let probe = words(&probe_image()[16..]);
    assert_eq!(
        landed(&[SENTINEL; 3 * PROBE_BYTES], 0),
        Vec::<String>::new()
    );
    let mut two = vec![SENTINEL; 3 * PROBE_BYTES];
    for (j, &w) in probe[16 * 16..16 * 18].iter().enumerate() {
        two[4 * j..4 * j + 4].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(landed(&two, 0), ["row 16", "row 17"]);
}

// ---- A: face order from a tileized block -----------------------------------------

/// FP32 rows at 4,608, 9,216 and 28,272 B tileized into `Dst` (three strips, `Dst` rows 0,
/// 64, 128), packed in face order: the three as one chunk, and the third alone from `Dst`
/// row 128 -- bit for bit against `face_order(block_model)`.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::tileized_blocks_pack_to_face_order"
)]
fn tileized_blocks_pack_to_face_order() {
    for pitch in PITCHES {
        let cols = pitch as usize / 4;
        let m = rows_f32(32, cols);
        let starts = strips(cols);
        let unpack = tileize_unpack(pitch, &starts);
        let image = image_f32(pitch, cols, &m);
        let chunk = face_order_pack(0, 3);
        let alone = face_order_pack(128, 1);
        harness::in_device(|dev| {
            let got = words(&run_pack(dev, &unpack, &chunk, &image, OUT_AT, OUT_BYTES));
            for (k, &s) in starts.iter().enumerate() {
                same(
                    &format!("pitch {pitch} B, strip at column {s}, chunk tile {k}"),
                    &got[k * BLOCK..(k + 1) * BLOCK],
                    &face_order(&block_model(&m, cols, s, BLOCK)),
                );
            }
            let got = words(&run_pack(dev, &unpack, &alone, &image, OUT_AT, 4096));
            same(
                &format!(
                    "pitch {pitch} B, strip at column {}, alone from Dst row 128",
                    starts[2]
                ),
                &got,
                &face_order(&block_model(&m, cols, starts[2], BLOCK)),
            );
        });
    }
}

/// Negative control: the same tileized blocks through the plain `pack_rows(64)` are
/// row-major -- the block model, not face order.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::plain_pack_of_a_tileized_block_is_row_major"
)]
fn plain_pack_of_a_tileized_block_is_row_major() {
    let pitch = PITCHES[0];
    let cols = pitch as usize / 4;
    let m = rows_f32(32, cols);
    let starts = strips(cols);
    let unpack = tileize_unpack(pitch, &starts);
    let image = image_f32(pitch, cols, &m);
    let pack = plain_pack(3);
    harness::in_device(|dev| {
        let got = words(&run_pack(dev, &unpack, &pack, &image, OUT_AT, OUT_BYTES));
        for (k, &s) in starts.iter().enumerate() {
            let got = &got[k * BLOCK..(k + 1) * BLOCK];
            let model = block_model(&m, cols, s, BLOCK);
            same(&format!("plain pack, strip at column {s}"), got, &model);
            assert_ne!(
                got,
                &face_order(&model)[..],
                "plain pack matched face order"
            );
        }
    });
}

// ---- B: packer untilize ------------------------------------------------------------

/// Face-order FP32 tiles unpacked plainly into `Dst`, packed as row-major rows: a two-tile
/// chunk into a `[32, 64]` block at 256 B, and one tile from `Dst` row 64 at 8,192 B --
/// every row bit for bit, every byte between rows still the sentinel.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::face_order_tiles_untilize_to_rows"]
fn face_order_tiles_untilize_to_rows() {
    for (pitch, tiles, dst_row) in UNTILIZE_CASES {
        let cols = 32 * tiles;
        let m = rows_f32(32, cols);
        let unpack = tiles_unpack(tiles, dst_row);
        let images = tile_images(&m, cols, tiles);
        let pack = untilize_pack(pitch, tiles, dst_row, None);
        let want = rows_image(&m, cols, pitch);
        harness::in_device(|dev| {
            let got = run_pack(dev, &unpack, &pack, &images, ROWS_OUT, want.len());
            same_rows(
                &format!("{tiles} tiles from Dst row {dst_row} at pitch {pitch} B"),
                &got,
                &want,
                pitch,
            );
        });
    }
}

/// Negative control: output `Ystride` 0 gives every row of a tile one address, so the rows
/// overwrite one another -- tile `k`'s row 31 at `128 k`, every other byte the sentinel --
/// and the row-major oracle rejects it.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::untilize_with_ystride_zero_collapses_the_rows"]
fn untilize_with_ystride_zero_collapses_the_rows() {
    let (pitch, tiles, dst_row) = UNTILIZE_CASES[0];
    let cols = 32 * tiles;
    let m = rows_f32(32, cols);
    let unpack = tiles_unpack(tiles, dst_row);
    let images = tile_images(&m, cols, tiles);
    let pack = untilize_pack(pitch, tiles, dst_row, Some(0));
    let want = collapsed_image(&m, cols, pitch);
    let rows = rows_image(&m, cols, pitch);
    harness::in_device(|dev| {
        let got = run_pack(dev, &unpack, &pack, &images, ROWS_OUT, want.len());
        assert_ne!(got, rows, "Ystride 0 still gave the rows");
        same_rows("Ystride 0", &got, &want, pitch);
    });
}

// ---- D: a run of tiles as one replayed body --------------------------------------

/// `chunks` runs of the `Dst`'s eight FP32 tiles to `at`, each tile `stride` bytes after the last and one
/// `REPLAY`. `ystride` overrides the output's stride after the builder's checks: the negative control.
fn replayed_pack(at: u64, chunks: u32, stride: u32, ystride: Option<u32>) -> Vec<Instruction> {
    use tt_kernels::loops::{lower_with, Item};
    let mut words = ConfigWords::new();
    let tiles = chunks * PACK_CHUNK_MAX_TILES;
    pack_tiles_config(&mut words, at, 0, tiles, stride, L1Format::Fp32).unwrap();
    if let Some(s) = ystride {
        words
            .set(pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride, s)
            .unwrap();
    }
    let run = || {
        [
            Item::I(pack_tiles_from_first_row()),
            Item::Repeat {
                times: PACK_CHUNK_MAX_TILES,
                body: pack_tile_body().into_iter().map(Item::I).collect(),
            },
        ]
    };
    let body: Vec<Item> = (0..chunks).flat_map(|_| run()).collect();
    let mut p = pack_with_config(&words, &pack_tiles_setup());
    p.extend(lower_with(&body, false).words);
    p.push(backend::wait_for_packer(Before::EVERYTHING));
    p
}

/// Eight tiles of specials and distinct datums packed twice by [`replayed_pack`], bit for bit, the
/// bytes between two tiles untouched; and with the output's stride zeroed, the last tile alone.
#[test]
fn a_run_of_tiles_packs_from_one_replayed_body() {
    const CHUNKS: usize = 2;
    let (tiles, slot) = (
        PACK_CHUNK_MAX_TILES as usize,
        tt_isa::dm::TILE_SLOT as usize,
    );
    let cols = 32 * tiles;
    let m = rows_f32(32, cols);
    let unpack = tiles_unpack(tiles, 0);
    let images = tile_images(&m, cols, tiles);
    let at = |ystride| replayed_pack(ROWS_OUT, CHUNKS as u32, slot as u32, ystride);
    let bytes = TILE_BYTES as usize;
    let tile = |t: usize| &images[t * slot + 16..][..bytes];
    let place = |tiles: &[(usize, usize)]| {
        let mut out = vec![SENTINEL; CHUNKS * tiles_bytes(slot)];
        for &(to, from) in tiles {
            out[to * slot..][..bytes].copy_from_slice(tile(from));
        }
        out
    };
    let every: Vec<(usize, usize)> = (0..CHUNKS * tiles).map(|k| (k, k % tiles)).collect();
    for (what, ystride, want) in [
        ("sixteen tiles", None, place(&every)),
        ("output stride 0", Some(0), place(&[(0, tiles - 1)])),
    ] {
        let pack = at(ystride);
        harness::in_device(|dev| {
            let got = run_pack(dev, &unpack, &pack, &images, ROWS_OUT, want.len());
            let wrong = got.iter().zip(&want).position(|(g, w)| g != w);
            assert_eq!(wrong, None, "{what}: first wrong byte");
        });
    }
}

/// Counter times stride wraps at [`PACK_OUT_REACH_BYTES`] on a card: of sixteen tiles 20,480 bytes apart, the
/// fourteenth on land that much before their places, between the first ones. ttsim's do not wrap (divergence
/// row 132). So [`pack_tiles_config`] takes no run that long.
#[test]
fn the_output_counters_wrap_at_eighteen_bits() {
    const STRIDE: usize = 20_480;
    const CHUNKS: usize = 2;
    let tiles = PACK_CHUNK_MAX_TILES as usize;
    let m = rows_f32(32, 32 * tiles);
    let (unpack, images) = (tiles_unpack(tiles, 0), tile_images(&m, 32 * tiles, tiles));
    let slot = tt_isa::dm::TILE_SLOT;
    let pack = replayed_pack(ROWS_OUT, CHUNKS as u32, slot as u32, Some(STRIDE as u32));
    let bytes = TILE_BYTES as usize;
    let place = |reach: usize| {
        let mut out = vec![SENTINEL; CHUNKS * tiles * STRIDE];
        for k in 0..CHUNKS * tiles {
            let from = k % tiles * slot as usize + 16;
            out[k * STRIDE % reach..][..bytes].copy_from_slice(&images[from..][..bytes]);
        }
        out
    };
    let (wrapped, straight) = (place(PACK_OUT_REACH_BYTES as usize), place(usize::MAX));
    assert_ne!(wrapped, straight, "the run does not reach the wrap");
    let want = match cfg!(feature = "silicon") {
        true => wrapped,
        false => straight,
    };
    harness::in_device(|dev| {
        let got = run_pack(dev, &unpack, &pack, &images, ROWS_OUT, want.len());
        let wrong = got.iter().zip(&want).position(|(g, w)| g != w);
        assert_eq!(wrong, None, "first wrong byte");
    });
    // The longest run of slots is taken, and one tile more is refused.
    let most = pack_run_tiles(slot as u32) as u32;
    assert_eq!(most, 64);
    for (tiles, want) in [
        (most, Ok(())),
        (
            most + 1,
            Err(PackRowsError::BeyondCounter {
                offset: u64::from(most) * slot,
            }),
        ),
    ] {
        let mut words = ConfigWords::new();
        let got = pack_tiles_config(&mut words, ROWS_OUT, 0, tiles, slot as u32, L1Format::Fp32);
        assert_eq!(got, want, "{tiles} tiles");
    }
}

/// Bytes of a `Dst` of FP32 tiles at `slot` apart.
fn tiles_bytes(slot: usize) -> usize {
    PACK_CHUNK_MAX_TILES as usize * slot
}

// ---- ttsim's refusals ------------------------------------------------------------

/// ttsim runs `ReadIntfSel` `0b0001`, `0b0011`, `0b0101`, `0b0111`, `0b1010` and `0b1111`
/// and refuses every other non-zero mask (`UnimplementedFunctionality: tensix_pacr:
/// read_intf_sel=2`, `=4`, `=6`, `=8`, `=9`, `=11`..`=14`). The packer untilize needs one row
/// a `PACR` from an aligned group -- masks 2, 4 and 8 -- so B is silicon-only; its program
/// is refused at its second row's mask (`read_intf_sel=2`), and A's program of the same
/// shape is the control.
#[cfg(not(feature = "silicon"))]
#[test]
fn ttsim_refuses_single_interface_masks_but_the_first() {
    let runs: Vec<u32> = (1..16u32)
        .filter(|&mask| probe_survives(PLAIN, &probe_pack(mask, 0, PLAIN, &[0])))
        .collect();
    assert_eq!(runs, [0b0001, 0b0011, 0b0101, 0b0111, 0b1010, 0b1111]);
    let (pitch, tiles, dst_row) = UNTILIZE_CASES[0];
    let m = rows_f32(32, 32 * tiles);
    let images = tile_images(&m, 32 * tiles, tiles);
    let unpack = tiles_unpack(tiles, dst_row);
    let run = |pack: &[Instruction]| {
        harness::survives(|dev| {
            run_pack(dev, &unpack, pack, &images, ROWS_OUT, 32 * pitch as usize);
        })
    };
    assert!(run(&face_order_pack(0, 1)), "A's pack is the control");
    assert!(
        !run(&untilize_pack(pitch, tiles, dst_row, None)),
        "B: `tensix_pacr: read_intf_sel=2`"
    );
}

/// ttsim refuses a non-zero output (channel 1) Z on a `PACR`
/// (`UnimplementedFunctionality: tensix_pacr: ch1_z=1`), which B's step to a chunk's next
/// tile uses (`PCK0_ADDR_CTRL_ZW_REG_1_Zstride`); A steps its tiles with output Y, which ttsim
/// runs. Output Z 0 is the control.
#[cfg(not(feature = "silicon"))]
#[test]
fn ttsim_refuses_a_nonzero_output_z() {
    let pack = |z1: u32| {
        let mut words = ConfigWords::new();
        pack_config(&mut words, OUT_AT);
        words
            .set(pack0::PCK0_ADDR_CTRL_ZW_REG_1_Zstride, 128)
            .unwrap();
        let body = [
            set_adc_x_pack(0, 15),
            encode::Setadcxy::ZERO.pk(1).y0(1).y1(1).encode().unwrap(),
            encode::Setadczw::ZERO
                .pk(1)
                .z0(1)
                .z1(1)
                .z1_val(z1)
                .encode()
                .unwrap(),
            encode::Pacr::ZERO
                .read_intf_sel(0b1111)
                .last(1)
                .encode()
                .unwrap(),
        ];
        let mut p = vec![state_id()];
        p.extend(pack_with_config(&words, &body));
        p.push(backend::wait_for_packer(Before::EVERYTHING));
        p
    };
    assert!(probe_survives(PLAIN, &pack(0)), "output Z 0 is the control");
    assert!(!probe_survives(PLAIN, &pack(1)), "`tensix_pacr: ch1_z=1`");
}

// ---- C: DstAccessMode ------------------------------------------------------------

#[cfg(not(feature = "silicon"))]
/// `StartRow`s the strided read is checked at on ttsim: aligned and not, both halves.
const STRIDED_STARTS: [u32; 12] = [0, 1, 2, 3, 4, 5, 14, 15, 17, 32, 33, 47];

/// What ttsim makes of `DstAccessMode` 1: it refuses the mode unless
/// `DEST_ACCESS_CFG_swizzle_32b` and `DEST_ACCESS_CFG_remap_addrs` are both set
/// (`UnimplementedFunctionality: tensix_pacr: dst_access_mode=1 swizzle_32b=0`, then
/// `... remap_addrs=0`); with both set, `ReadIntfSel` `0b0011` at `StartRow` `r` reads `Dst`
/// rows `r` and `r + 16` -- a whole tile row of a face-order tile, at any `StartRow`, aligned
/// or not -- `0b0001` row `r`, and `0b0101`, `0b0111` and `0b1010` are refused
/// (`tensix_pacr: dst_access_mode=1 read_intf_sel=5`). Mode 0 under both settings reads as
/// without them (`r`, `r + 1`), so the unpack and pack see one `Dst`.
#[cfg(not(feature = "silicon"))]
#[test]
fn ttsim_dst_access_mode_reads_rows_16_apart() {
    let strided = access_mode_pack(1, &PROBE_STARTS);
    assert!(
        !probe_survives(PLAIN, &probe_pack(0b0011, 1, PLAIN, &[0])),
        "`dst_access_mode=1 swizzle_32b=0`"
    );
    let swizzle_only = DestAccess {
        swizzle_32b: true,
        remap_addrs: false,
    };
    assert!(
        !probe_survives(swizzle_only, &probe_pack(0b0011, 1, swizzle_only, &[0])),
        "`dst_access_mode=1 remap_addrs=0`"
    );
    for mask in [0b0101, 0b0111, 0b1010] {
        assert!(
            !probe_survives(STRIDED, &probe_pack(mask, 1, STRIDED, &[0])),
            "`dst_access_mode=1 read_intf_sel={mask}`"
        );
    }
    harness::in_device(|dev| {
        for access in [PLAIN, STRIDED] {
            let got = run_probe(dev, access, &access_mode_pack(0, &PROBE_STARTS));
            for (k, &s) in PROBE_STARTS.iter().enumerate() {
                assert_eq!(
                    landed(&got, k),
                    [format!("row {s}"), format!("row {}", s + 1)],
                    "{access:?}, mode 0, StartRow {s}"
                );
            }
        }
        let got = run_probe(dev, STRIDED, &strided);
        for (k, &s) in PROBE_STARTS.iter().enumerate() {
            assert_eq!(
                landed(&got, k),
                [format!("row {s}"), format!("row {}", s + 16)],
                "mode 1, 0b0011, StartRow {s}"
            );
        }
        for chunk in STRIDED_STARTS.chunks(PROBE_STARTS.len()) {
            for (mask, want) in [(0b0011u32, vec![0u32, 16]), (0b0001, vec![0])] {
                let got = run_probe(dev, STRIDED, &probe_pack(mask, 1, STRIDED, chunk));
                for (k, &s) in chunk.iter().enumerate() {
                    let want: Vec<String> = want.iter().map(|d| format!("row {}", s + d)).collect();
                    assert_eq!(landed(&got, k), want, "mode 1, {mask:#06b}, StartRow {s}");
                }
            }
        }
    });
}

/// On ttsim a mask is relative to `StartRow` -- interface `i` reads `StartRow + i` -- where
/// `PACR.md` says `(StartRow & ~3) | i`: `0b0001` at `StartRow` 1, 2, 3, 5 reads that row,
/// not the group's first; and `0b0011` at `StartRow` 3, 15 or 47 is the page's
/// `UndefinedBehavior` (`tensix_pacr: read_intf_sel=3 with pack_row=3`). The builders keep
/// `StartRow` a multiple of four, where both readings agree.
#[cfg(not(feature = "silicon"))]
#[test]
fn ttsim_reads_masks_relative_to_an_unaligned_start_row() {
    harness::in_device(|dev| {
        let got = run_probe(dev, PLAIN, &probe_pack(0b0001, 0, PLAIN, &[1, 2, 3]));
        for (k, s) in [1, 2, 3].into_iter().enumerate() {
            assert_eq!(
                landed(&got, k),
                [format!("row {s}")],
                "0b0001 at StartRow {s}"
            );
        }
    });
    assert!(probe_survives(PLAIN, &probe_pack(0b0011, 0, PLAIN, &[2])));
    assert!(
        !probe_survives(PLAIN, &probe_pack(0b0011, 0, PLAIN, &[3])),
        "`read_intf_sel=3 with pack_row=3`"
    );
}

// ---- silicon: first contact -----------------------------------------------------

/// Run `unpack` then `pack` once on silicon, nothing checked: did the card survive?
#[cfg(feature = "silicon")]
fn first_contact(unpack: &[Instruction], pack: &[Instruction], image: &[u8]) {
    assert!(harness::survives(|dev| {
        harness::run(
            dev,
            &Run::roles(Roles {
                unpack,
                math: &[],
                pack,
            })
            .stage(&[(MATRIX_AT, image)])
            .dump_rows(8),
        );
    }));
}

/// A: one tileized block at 9,216 B packed in face order (input ADC Z, `ReadIntfSel`
/// `0b0101`/`0b1010`, four address modifiers).
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::silicon_probe_face_order_isolated"]
fn silicon_probe_face_order_isolated() {
    let pitch = PITCHES[1];
    let cols = pitch as usize / 4;
    let image = image_f32(pitch, cols, &rows_f32(32, cols));
    first_contact(&tileize_unpack(pitch, &[0]), &face_order_pack(0, 1), &image);
}

/// B: two face-order tiles untilized at 256 B (output `Ystride`/`Zstride`, `SETADC*`
/// between tiles).
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::silicon_probe_untilize_isolated"]
fn silicon_probe_untilize_isolated() {
    let (pitch, tiles, dst_row) = UNTILIZE_CASES[0];
    let m = rows_f32(32, 32 * tiles);
    first_contact(
        &tiles_unpack(tiles, dst_row),
        &untilize_pack(pitch, tiles, dst_row, None),
        &tile_images(&m, 32 * tiles, tiles),
    );
}

// ---- silicon: the rate ----------------------------------------------------------

/// The pack role's cycles, `START` to `RETIRED` (`tt_isa::mailbox::trace`, source 2), for
/// one traced run of `pack` alone (whatever `Dst` holds: nothing is checked).
#[cfg(feature = "silicon")]
fn pack_cycles(dev: &mut harness::Dev<'_>, pack: &[Instruction]) -> u64 {
    use tt_isa::mailbox::trace as ev;
    let out = harness::run(
        dev,
        &Run::roles(Roles {
            unpack: &[],
            math: &[],
            pack,
        })
        .dump_rows(0)
        .traced(),
    );
    let (mut start, mut retired) = (None, None);
    for e in &out.trace {
        match ev::split(e.token) {
            (2, ev::START) => start = Some(e.cycles),
            (2, ev::RETIRED) => retired = Some(e.cycles),
            _ => {}
        }
    }
    retired.expect("RETIRED") - start.expect("START")
}

/// Tile counts the rate arm times.
const RATE_NS: [u32; 2] = [8, 64];
/// Where the rate arm's packs write: 64 face-order tiles, or 32 rows at [`RATE_PITCH`].
const RATE_OUT: u64 = tt_isa::l1::DATA.base + 0x1_0000;
/// The untilize rows' pitch in the rate arm: 2,048 FP32 datums, the model's hidden row.
const RATE_PITCH: u32 = 8_192;
const RATE_CHUNK: u32 = PACK_CHUNK_MAX_TILES;
const _: () = assert!(RATE_OUT + 64 * 4096 <= tt_isa::l1::DATA.end);
const _: () = assert!(RATE_PITCH == 64 * TILE_ROW_BYTES);

/// The rate arm's paths.
#[derive(Copy, Clone, Debug, PartialEq)]
enum RatePath {
    /// `pack_tile_from_dst` (`pack_rows(64)` with its configuration), a tile a call, `Dst` rows
    /// `64 (k % 8)`, tile `k` to `RATE_OUT + 4096 k`.
    Plain,
    /// A: chunks of eight from `Dst` row 0, 4,096 B apart.
    FaceOrder,
    /// B: chunks of eight from `Dst` row 0 into one row-major `[32, 32 n]` matrix at
    /// [`RATE_PITCH`].
    Untilize,
    /// D: every tile one `REPLAY`, configured once, 4,096 B apart.
    Replayed,
}

/// The pack role the rate arm times: `n` tiles by `path`, then a packer drain.
fn rate_program(path: RatePath, n: u32) -> Vec<Instruction> {
    let mut p = vec![state_id()];
    match path {
        RatePath::Plain => {
            for k in 0..n {
                p.extend(pack_tile_from_dst(
                    RATE_OUT + 4096 * u64::from(k),
                    64 * (k % RATE_CHUNK),
                ));
            }
        }
        RatePath::FaceOrder => {
            for c in 0..n / RATE_CHUNK {
                p.extend(
                    pack_face_order_from_row_major(
                        RATE_OUT + u64::from(TILE_BYTES * RATE_CHUNK * c),
                        0,
                        RATE_CHUNK,
                        TILE_BYTES,
                    )
                    .unwrap(),
                );
            }
        }
        RatePath::Untilize => {
            for c in 0..n / RATE_CHUNK {
                p.extend(
                    pack_rows_untilized(
                        RATE_OUT + u64::from(TILE_ROW_BYTES * RATE_CHUNK * c),
                        RATE_PITCH,
                        0,
                        RATE_CHUNK,
                    )
                    .unwrap(),
                );
            }
        }
        RatePath::Replayed => p.extend(replayed_pack(RATE_OUT, n / RATE_CHUNK, TILE_BYTES, None)),
    }
    p.push(backend::wait_for_packer(Before::EVERYTHING));
    p
}

/// Every program the rate arm runs fits a role's program slot (`mailbox::PROGRAM_MAX`), so
/// the silicon arm cannot fail on size.
#[test]
fn rate_programs_fit_the_program_slot() {
    for path in [
        RatePath::Plain,
        RatePath::FaceOrder,
        RatePath::Untilize,
        RatePath::Replayed,
    ] {
        for n in RATE_NS {
            let len = rate_program(path, n).len();
            println!("{path:?} {n} tiles: {len} instructions");
            assert!(
                len as u32 <= tt_isa::mailbox::PROGRAM_MAX,
                "{path:?} {n} tiles: {len} instructions, the slot holds {}",
                tt_isa::mailbox::PROGRAM_MAX
            );
        }
    }
}

/// Pack-role cycles for 8 and 64 tiles by [`RatePath`]: the median of five runs after a
/// warm-up, the slope a tile and its ratio to plain. Outputs are not checked here: the
/// correctness arms above are.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 --include-ignored --filter step369_pack_rows::silicon_measure_pack_rate"]
fn silicon_measure_pack_rate() {
    let median = |mut v: Vec<u64>| {
        v.sort_unstable();
        v[v.len() / 2]
    };
    harness::in_device(|dev| {
        let mut plain_slope = 0.0f64;
        for (name, path) in [
            ("plain", RatePath::Plain),
            ("face-order", RatePath::FaceOrder),
            ("untilize", RatePath::Untilize),
            ("replayed", RatePath::Replayed),
        ] {
            let mut at = [0u64; 2];
            for (j, n) in RATE_NS.into_iter().enumerate() {
                let p = rate_program(path, n);
                pack_cycles(dev, &p);
                at[j] = median((0..5).map(|_| pack_cycles(dev, &p)).collect());
                println!("MEASURE step369 {name} {n} tiles: {} cycles", at[j]);
            }
            let slope = (at[1] as f64 - at[0] as f64) / f64::from(RATE_NS[1] - RATE_NS[0]);
            println!("MEASURE step369 {name} slope: {slope:.1} cycles/tile");
            if path == RatePath::Plain {
                plain_slope = slope;
            } else {
                println!(
                    "MEASURE step369 {name}/plain: {:.2}x a tile",
                    slope / plain_slope
                );
            }
        }
    });
}
