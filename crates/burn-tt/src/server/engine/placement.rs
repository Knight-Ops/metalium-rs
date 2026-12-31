//! [`PlacementOps`]: where and how a tensor is stored.

use crate::error::TtError;
use crate::server::engine::BufferOps;
use crate::server::{unsupported, BufferId, HalfCast};

/// The storage format a tensor is kept in, and which cards of a tensor-parallel device hold what of
/// it.
pub trait PlacementOps: BufferOps {
    /// Explicit physical BFP storage conversion. None widens to F32.
    fn cast_bfp(
        &mut self,
        _id: BufferId,
        _format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A logical F32 buffer stored as BF16 ([`HalfCast::Narrow`]: `Session::store_bf16`, half the bytes, read
    /// by a product as its `B`) or such a buffer widened back to F32 (`Session::widen_bf16`).
    fn cast_bf16_storage(
        &mut self,
        _id: BufferId,
        _how: HalfCast,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Place weight `id` (`[K, N]`) split along `dim` over a tensor-parallel device's cards
    /// (`docs/guide/multi-card.md`): `segments`, `(width, unit)` of the matrices fused
    /// along `dim` (`[q, k, v]`, `[gate, up]`, or the whole), each dealt over the cards in whole
    /// units (32, a tile column; a head's or a key/value head's query heads' width, so that a
    /// head's columns stay on one card). One card holds everything: nothing to do.
    ///
    /// `dim` 0 names a row-parallel projection (`o`, `down`: `segments` its `K`, split where its
    /// `A`'s producer deals its columns): one card holds it whole, unless
    /// `TT_ROW_PARALLEL=halves` asks for the Megatron layout's arithmetic on one card
    /// (`DramBuffers::place_split`), which an engine without resident buffers refuses by name.
    fn place_split(
        &mut self,
        _id: BufferId,
        dim: usize,
        _segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        if dim == 0 && crate::tp::row_parallel_halves()? {
            return Err(TtError::unsupported(
                "TT_ROW_PARALLEL=halves on an engine that holds no weight as two `K` halves",
            ));
        }
        Ok(())
    }
    /// Place a model's state `id` (a KV cache's `[positions, kv_heads head_dim]` matrix) by its
    /// columns' `unit`s (a key/value head's `head_dim`) over a tensor-parallel device's cards:
    /// each card holds its heads' columns only (`docs/guide/multi-card.md`). One
    /// card holds everything: nothing to do.
    fn place_heads(&mut self, _id: BufferId, _unit: usize) -> Result<(), TtError> {
        Ok(())
    }
    /// Place a mixture-of-experts layer's expert matrix `id` by expert over a tensor-parallel
    /// device's cards (`docs/guide/multi-card.md`): `experts` experts of
    /// equal width along `dim` (1: `gate`/`up`, the experts' column blocks; 0: `down`, their row
    /// blocks), laid out as two halves `[E0..h, Z, Eh..2h, Z]` (`h = experts / 2`, `Z` one zero
    /// block), each card holding its half. Then read only by a routed product, each card over its
    /// own experts (an id the card does not hold reads its zero block). One card holds
    /// everything: nothing to do.
    fn place_experts(
        &mut self,
        _id: BufferId,
        _dim: usize,
        _experts: usize,
    ) -> Result<(), TtError> {
        Ok(())
    }
    /// A host matrix laid out as [`PlacementOps::place_experts`] deals, uploaded already dealt:
    /// each card its own half, stored as `format` (packed on the host) or F32. One card holds
    /// everything: the whole matrix, as [`BufferOps::upload_bfp`] or [`BufferOps::upload`].
    fn store_experts(
        &mut self,
        values: &[f32],
        [rows, cols]: [usize; 2],
        _dim: usize,
        _experts: usize,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<BufferId, TtError> {
        match format {
            Some(f) => self.upload_bfp(values, rows, cols, f),
            None => self.upload(values, rows, cols),
        }
    }
    /// Each card's own partial result (a tensor local to each card, the grouped experts' combine)
    /// summed over the cards, card 0's first: a tensor-parallel engine's. Other engines hold no
    /// card-local tensors.
    fn sum_cards(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}
