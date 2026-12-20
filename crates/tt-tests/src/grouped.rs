//! What the gates of a grouped product's operand reuse share (`docs/plans/operand-reuse.md`;
//! `step381`, `step383`, `step384`): its operands, its runs, and the poison that shows a skipped
//! page's undefined rows where something reads them.

use tt_device::Transport;
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::profile_mode::OpBytes;
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem, GroupedReads, Routed};

/// `n` reproducible values in `[-1, 1)`.
pub fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// A grouped product's shape: blocks of `block` tiles, `experts` of them and a zero block past
/// them; `Columns` is `[_, k] @ [k, block 32]` a page, `Rows` `[_, block 32] @ [block 32, n]`.
#[derive(Copy, Clone, Debug)]
pub struct Shape {
    pub mode: Routed,
    pub experts: usize,
    pub block: usize,
    /// `K` (`Columns`) or `N` (`Rows`), in elements.
    pub other: usize,
}

impl Shape {
    /// Columns of `A`.
    pub fn a_cols(&self) -> usize {
        match self.mode {
            Routed::Columns => self.other,
            Routed::Rows => self.block * 32,
        }
    }

    /// Columns of the result.
    pub fn out_cols(&self) -> usize {
        match self.mode {
            Routed::Columns => self.block * 32,
            Routed::Rows => self.other,
        }
    }

    /// `B`'s dimensions, the zero block included.
    pub fn b_dims(&self) -> [usize; 2] {
        let blocks = (self.experts + 1) * self.block * 32;
        match self.mode {
            Routed::Columns => [self.other, blocks],
            Routed::Rows => [blocks, self.other],
        }
    }

    /// Tiles of one block of `B`.
    pub fn block_tiles(&self) -> u64 {
        (self.block * self.other / 32) as u64
    }

    /// `B`'s values from `seed`, its last block zero.
    pub fn b_values(&self, seed: u64) -> Vec<f32> {
        let [rows, cols] = self.b_dims();
        let held = self.experts * self.block * 32;
        let mut v = values(seed, rows * cols);
        for (i, x) in v.iter_mut().enumerate() {
            let at = match self.mode {
                Routed::Columns => i % cols,
                Routed::Rows => i / cols,
            };
            if at >= held {
                *x = 0.0;
            }
        }
        v
    }
}

/// `v` stored as BFP8.
pub fn weight<T: Transport>(s: &mut Session<T>, v: &[f32], [rows, cols]: [usize; 2]) -> DramTensor {
    let f = s.upload(v, rows, cols).unwrap();
    let w = s.store_bfp(&f, BfpFormat::Bfp8).unwrap();
    s.free(f).unwrap();
    w
}

/// The grouped product of `a`'s rows by `pid`'s pages: its bits, or why it was refused.
pub fn product<T: Transport>(
    s: &mut Session<T>,
    shape: Shape,
    a: &DramTensor,
    b: &DramTensor,
    pid: &[u32],
    skip: Option<usize>,
) -> Result<Vec<u32>, String> {
    product_reading(s, shape, a, b, pid, skip, GroupedReads::default())
}

/// [`product`] with each unit reading its pages as `reads` says.
pub fn product_reading<T: Transport>(
    s: &mut Session<T>,
    shape: Shape,
    a: &DramTensor,
    b: &DramTensor,
    pid: &[u32],
    skip: Option<usize>,
    reads: GroupedReads,
) -> Result<Vec<u32>, String> {
    let ids = s.upload_bits(pid, pid.len(), 1, Elem::I32).unwrap();
    let (block, mode) = (shape.block, shape.mode);
    let f = Fidelity::HiFi2;
    let c = s
        .matmul_grouped_reading(a, b, &ids, block, mode, f, Elem::F32, skip, reads)
        .map_err(|e| e.to_string())?;
    let got = s.download(&c).map_err(|e| e.to_string())?;
    s.free(c).unwrap();
    s.free(ids).unwrap();
    Ok(got.iter().map(|x| x.to_bits()).collect())
}

/// What [`product`] reads, unit by unit, counted on the host with the pages' real ids.
pub fn bytes<T: Transport>(
    s: &mut Session<T>,
    shape: Shape,
    a: &DramTensor,
    b: &DramTensor,
    pid: &[u32],
    skip: Option<usize>,
) -> Vec<OpBytes> {
    bytes_reading(s, shape, a, b, pid, skip, GroupedReads::default())
}

/// [`bytes`] of [`product_reading`].
pub fn bytes_reading<T: Transport>(
    s: &mut Session<T>,
    shape: Shape,
    a: &DramTensor,
    b: &DramTensor,
    pid: &[u32],
    skip: Option<usize>,
    reads: GroupedReads,
) -> Vec<OpBytes> {
    let ids = s.upload_bits(pid, pid.len(), 1, Elem::I32).unwrap();
    let (block, mode) = (shape.block, shape.mode);
    let f = Fidelity::HiFi2;
    let n = s
        .matmul_grouped_reading_bytes(a, b, &ids, block, mode, f, skip, pid, reads)
        .unwrap();
    s.free(ids).unwrap();
    n
}

/// What [`poison`] leaves: far past any value these gates compute, and finite, since a BFP8 weight
/// holds no NaN (one stored is zero, and a NaN `A` against it comes out zero too).
pub const POISON: f32 = 1e30;

/// Leave [`POISON`] or more where a skipped page's rows could come from: in every unit's operand,
/// `Dst` and result slots (a product of the same shape over it, every page read), and in the GDDR
/// the next result takes (a tensor of its size, freed).
pub fn poison<T: Transport>(s: &mut Session<T>, shape: Shape, pages: usize) {
    poison_reading(s, shape, pages, GroupedReads::default())
}

/// [`poison`] in the slots a product reading as `reads` says uses.
pub fn poison_reading<T: Transport>(
    s: &mut Session<T>,
    shape: Shape,
    pages: usize,
    reads: GroupedReads,
) {
    let [rows, cols] = shape.b_dims();
    let (a_rows, a_cols) = (pages * 32, shape.a_cols());
    let a = s
        .upload(&vec![POISON; a_rows * a_cols], a_rows, a_cols)
        .unwrap();
    let ones = vec![1.0; rows * cols];
    let b = weight(s, &ones, [rows, cols]);
    let out = product_reading(s, shape, &a, &b, &vec![0; pages], None, reads).unwrap();
    assert!(
        out.iter().all(|&x| f32::from_bits(x) >= POISON),
        "the poison took"
    );
    let n = shape.out_cols();
    let stale = s.upload(&vec![POISON; a_rows * n], a_rows, n).unwrap();
    for t in [stale, a, b] {
        s.free(t).unwrap();
    }
}

/// `B`'s bytes a slot of BFP8.
pub fn bfp8_slot() -> u64 {
    TileFormat::BFP8.slot_bytes()
}
