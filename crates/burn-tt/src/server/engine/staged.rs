//! [`StagedOps`]: matrices computed on from host memory.

use crate::error::TtError;

/// Products and sums of matrices handed over and answered in host memory, staged through L1 where
/// the engine keeps no tensors: never host arithmetic.
pub trait StagedOps {
    /// `A[m, k] @ B[k, n]`, row-major.
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError>;
    /// A full F32 reduction computed by native kernels, staging through L1
    /// when this engine has no resident tensor storage. Never host arithmetic.
    fn full_reduce(
        &mut self,
        _values: &[f32],
        _dims: [usize; 2],
        _mean: bool,
    ) -> Result<f32, TtError> {
        Err(TtError::unsupported(
            "native full reduction is unsupported by this engine",
        ))
    }
}
