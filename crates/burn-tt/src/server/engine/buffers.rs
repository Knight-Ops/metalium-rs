//! [`BufferOps`]: resident tensors made, read and forgotten.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::PlacementOps;
use crate::server::{unsupported, BlockArg, BufferId, SessionBacked};
use tt_kernels::tensor::Elem;

/// Tensors made, read, converted between resident dtypes and forgotten.
pub trait BufferOps {
    /// Put a row-major `[rows, cols]` matrix on the device.
    fn upload(&mut self, _values: &[f32], _rows: usize, _cols: usize) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// Put a row-major `[rows, cols]` matrix on the device stored as `format`, packed on the host
    /// (`Session::upload_bfp`): [`BufferOps::upload`] then [`PlacementOps::cast_bfp`], the same
    /// bytes, with no F32 copy in GDDR.
    fn upload_bfp(
        &mut self,
        _values: &[f32],
        _rows: usize,
        _cols: usize,
        _format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// [`BufferOps::upload_bfp`] of a matrix given by the block (`Session::upload_bfp_source`): the
    /// same bytes. An engine without one takes the whole matrix.
    fn upload_bfp_source(
        &mut self,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let [rows, cols] = source.shape();
        self.upload_bfp(&source.values(), rows, cols, format)
    }
    /// Materialize operation geometry from replayable mover immediates.
    fn metadata(
        &mut self,
        _bits: &[u32],
        _dims: [usize; 2],
        _elem: Elem,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// Read one back, row-major.
    fn download(&mut self, _id: BufferId) -> Result<Vec<f32>, TtError> {
        Err(unsupported())
    }
    fn upload_bf16(
        &mut self,
        _bits: &[u16],
        _rows: usize,
        _cols: usize,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    fn download_bf16(&mut self, _id: BufferId) -> Result<Vec<u16>, TtError> {
        Err(unsupported())
    }
    /// Convert between resident F32 and physical BF16 storage on Tensix.
    fn cast_float(
        &mut self,
        _id: BufferId,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`BufferOps::cast_float`] of a block of a resident buffer: a new buffer of the block's dims
    /// (`Session::cast_block`).
    fn cast_block(&mut self, _a: BlockArg, _bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Put a row-major `[rows, cols]` matrix of `elem` datums on the device, as
    /// their bits (`isa-coverage.md` D3): an `I32`'s two's complement, a
    /// `Bool`'s `0` or `1`.
    fn upload_bits(
        &mut self,
        _bits: &[u32],
        _rows: usize,
        _cols: usize,
        _elem: Elem,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// Read any buffer back as its datums' bits, row-major.
    fn download_bits(&mut self, _id: BufferId) -> Result<Vec<u32>, TtError> {
        Err(unsupported())
    }
    /// Forget one.
    fn free(&mut self, _id: BufferId) {}
    fn zeros_dram(
        &mut self,
        _dims: [usize; 2],
        _elem: Elem,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A `dims` tensor drawn on the device by the seeded tile kernel
    /// (`tt_kernels::prng`), resident, with no upload.
    fn random_dram(
        &mut self,
        _dims: [usize; 2],
        _draw: crate::random::Draw,
        _base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Convert between resident F32 and physically packed IEEE binary16
    /// (`to_f16`), on Tensix. FP16 buffers share BF16's raw two-byte storage.
    fn cast_f16(
        &mut self,
        _id: BufferId,
        _to_f16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> BufferOps for E {
    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.upload(session, v, rows, cols)
    }
    fn upload_bfp(
        &mut self,
        v: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.upload_bfp(session, v, rows, cols, format)
    }
    fn upload_bfp_source(
        &mut self,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.upload_bfp_source(session, source, format)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.metadata(session, bits, dims, elem)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.download(session, id)
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.upload_bf16(session, bits, rows, cols)
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.download_bf16(session, id)
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.cast_float(session, id, bf16)
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.cast_block(session, a, bf16)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.upload_bits(session, v, rows, cols, elem)
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let (bufs, session) = self.resident()?;
        bufs.download_bits(session, id)
    }
    fn free(&mut self, id: BufferId) {
        if let Ok((bufs, session)) = self.resident() {
            bufs.free(session, id);
        }
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.zeros(session, dims, elem, bf16)
    }
    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.random(session, dims, draw, base)
    }
    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.cast_f16(session, id, to_f16)
    }
}
