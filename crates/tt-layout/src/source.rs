//! A matrix that is not in memory as F32 values: something that gives any block of them, decoded from a
//! checkpoint's own format as it is asked for.
//!
//! [`crate::bfp::pack_source`] packs one a strip of tiles at a time, so a stored weight goes from the file's bytes to
//! the tiles the card is sent with no F32 matrix between. The values and the packing are those of the way over a
//! whole matrix, so the tiles are too.

use std::ops::Range;

/// A `[rows, cols]` matrix of F32 values, given by the block.
pub trait RowSource: Send + Sync {
    /// Its `[rows, cols]`.
    fn shape(&self) -> [usize; 2];

    /// The block `rows` by `cols`: row `r`'s values at `out[(r - rows.start) * stride..]`. Every value of the block is
    /// written, and nothing else.
    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize);

    /// The whole matrix, row-major: for a store that takes no source.
    fn values(&self) -> Vec<f32> {
        let [rows, cols] = self.shape();
        let mut out = vec![0f32; rows * cols];
        if !out.is_empty() {
            self.fill(0..rows, 0..cols, &mut out, cols);
        }
        out
    }
}

/// Values that are in memory, row-major.
pub struct Rows<V> {
    values: V,
    shape: [usize; 2],
}

impl<V: AsRef<[f32]>> Rows<V> {
    /// `values` as a `shape` matrix.
    ///
    /// # Panics
    ///
    /// If there are not `shape[0] * shape[1]` of them.
    pub fn new(values: V, shape: [usize; 2]) -> Self {
        let n = values.as_ref().len();
        assert_eq!(n, shape[0] * shape[1], "the values of a {shape:?} matrix");
        Self { values, shape }
    }
}

impl<V: AsRef<[f32]> + Send + Sync> RowSource for Rows<V> {
    fn shape(&self) -> [usize; 2] {
        self.shape
    }

    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize) {
        let values = self.values.as_ref();
        for (k, r) in rows.enumerate() {
            out[k * stride..][..cols.len()]
                .copy_from_slice(&values[r * self.shape[1]..][cols.clone()]);
        }
    }
}
