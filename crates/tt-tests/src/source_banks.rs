//! The two source registers' banks as the unpackers, the matrix unit and their owners leave them.

use tt_isa::matrix::ShiftBMode;
use tt_kernels::source_banks::{Clear, Selection};

// Src has Sign(1), Mantissa(10), Exponent(8), unlike F32. Model the physical
// arrays independently of the checked instruction helpers and kernel builder.
pub struct Physical {
    pub data: [[[[u32; 16]; 64]; 2]; 2],
    pub unpack: [usize; 2],
    pub matrix: [usize; 2],
    pub owned: [[bool; 2]; 2],
    pub staged: [[bool; 2]; 2],
    pub rwc_b: usize,
    pub implied: [[u32; 2]; 2],
    pub row: [usize; 2],
}

impl Default for Physical {
    fn default() -> Self {
        Self {
            data: [[[[0; 16]; 64]; 2]; 2],
            unpack: [0; 2],
            matrix: [0; 2],
            owned: [[false; 2]; 2],
            staged: [[false; 2]; 2],
            rwc_b: 0,
            implied: [[0; 2]; 2],
            row: [0; 2],
        }
    }
}

impl Physical {
    pub fn fill(&mut self, operand: usize, bits: &[u32], format: u32, flip: bool) {
        let bank = self.unpack[operand];
        assert!(!self.owned[operand][bank]);
        for (i, &bits) in bits.iter().enumerate() {
            let mantissa = (bits >> 13) & if format == 4 { 1023 } else { 1016 };
            self.data[operand][bank][i / 16][i % 16] =
                ((bits >> 31) << 18) | (mantissa << 8) | ((bits >> 23) & 255);
        }
        self.staged[operand][bank] = true;
        if flip {
            self.handover(operand, format, 0);
        }
    }
    // Pinned UNPACR_NOP_SETDVALID functional pseudocode, independent of
    // encodings: publish format, transfer ownership, flip unpack pointer,
    // reset this thread's source row to the configured base (in 16-row units).
    pub fn handover(&mut self, operand: usize, format: u32, base: usize) {
        let bank = self.unpack[operand];
        assert!(!self.owned[operand][bank]);
        assert!(self.staged[operand][bank]);
        self.owned[operand][bank] = true;
        self.staged[operand][bank] = false;
        self.implied[operand][bank] = format;
        self.unpack[operand] ^= 1;
        self.row[operand] = base << 4;
    }
    pub fn clear(&mut self, operand: usize, matrix: bool) {
        let bank = if matrix {
            self.matrix[operand]
        } else {
            self.unpack[operand]
        };
        assert_eq!(self.owned[operand][bank], matrix);
        self.data[operand][bank] = [[0; 16]; 64];
        if !matrix {
            self.staged[operand][bank] = false;
        }
    }
    pub fn shift(&mut self, immediate: usize, increment: usize, mode: ShiftBMode) {
        let bank = self.matrix[1];
        assert!(self.owned[1][bank]);
        let row = &mut self.data[1][bank][(immediate + self.rwc_b) & 63];
        let first = row[0];
        row.copy_within(1..16, 0);
        row[15] = if mode == ShiftBMode::Rotate { first } else { 0 };
        self.rwc_b = (self.rwc_b + increment) & 63;
    }
    pub fn read(&self, operand: usize, row: usize) -> Vec<u32> {
        let bank = self.matrix[operand];
        assert!(self.owned[operand][bank]);
        self.data[operand][bank][row]
            .iter()
            .map(|&v| {
                if v & 255 == 0 {
                    0
                } else {
                    ((v >> 18) << 31) | ((v & 255) << 23) | (((v >> 8) & 1023) << 13)
                }
            })
            .collect()
    }
    pub fn release(&mut self, operand: usize) {
        let bank = self.matrix[operand];
        assert!(self.owned[operand][bank]);
        self.owned[operand][bank] = false;
        self.matrix[operand] ^= 1;
        assert_eq!(self.matrix[operand], self.unpack[operand]);
    }
}
/// Two operands' worth of values: the special ones, then small integers.
pub fn data() -> Vec<u32> {
    let mut bits: Vec<_> = (0..512).map(|i| (i as f32 + 1.0).to_bits()).collect();
    bits[..16].copy_from_slice(&[
        0, 0x80000000, 1, 0x80010000, 0x7f800000, 0xff800000, 0x7fc12000, 0xffc12000, 0x7f7fffff,
        0xff7fffff, 0x00800000, 0x80800000, 0x3f801fff, 0xbf801fff, 0x3fffffff, 0xbfffffff,
    ]);
    bits
}
/// What the matrix unit reads of both source registers in four rounds of [`Physical`]: each fills both, clears
/// what `clear` and `selection` say in the first and the last, shifts B by `shift`, and releases them.
pub fn expected(
    bits: &[u32],
    clear: Clear,
    selection: Selection,
    formats: [u32; 4],
    shift: Option<(ShiftBMode, u32)>,
) -> Vec<u32> {
    let mut p = Physical::default();
    let mut out = vec![];
    for _ in 0..2 {
        for op in 0..2 {
            p.fill(op, bits, 4, true);
            p.release(op);
        }
    }
    for (round, format) in formats.into_iter().enumerate() {
        let clear = if matches!(round, 0 | 3) {
            clear
        } else {
            Clear::None
        };
        let bits_staged = if matches!(round, 1 | 2) {
            &bits[..16]
        } else {
            bits
        };
        for op in 0..2 {
            p.fill(op, bits_staged, format, false);
        }
        let selected = match selection {
            Selection::A => vec![0],
            Selection::B => vec![1],
            Selection::Both => vec![0, 1],
        };
        if matches!(clear, Clear::UnpackerMatrix | Clear::UnpackerNop) {
            for &op in &selected {
                p.clear(op, false);
            }
        }
        for op in 0..2 {
            p.fill(op, &bits[..16], format, true);
        }
        if clear == Clear::Matrix {
            for &op in &selected {
                p.clear(op, true);
            }
        }
        if let Some((mode, _)) = shift {
            p.rwc_b = 1;
            for _ in 0..2 {
                p.shift(63, 1, mode);
            }
            p.rwc_b = 0;
            for _ in 0..2 {
                p.shift(0, 0, mode);
            }
        }
        for op in 0..2 {
            for row in 0..64 {
                out.extend(p.read(op, row));
            }
        }
        for op in 0..2 {
            p.release(op);
        }
    }
    assert!(p.owned.iter().flatten().all(|&v| !v));
    assert_eq!(p.unpack, [0, 0]);
    assert_eq!(p.matrix, [0, 0]);
    out
}
