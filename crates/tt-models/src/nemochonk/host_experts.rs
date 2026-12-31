//! Host-resident expert weights for the NemoChonk card path.
//!
//! Every expert of a MoE layer's `gate` and `down` matrices is packed to BFP4 tile
//! slots in host memory pinned read-only for the card (`tt_device::HostMemory`,
//! `Transport::host_memory_read_only`). The card selects the expert by the routing id in
//! L1 and gathers its tiles directly from host memory (`record::GATHER_HOST`,
//! `burn_tt::matmul_routed_host`; ADR 0012).
//!
//! One segment holds all `n_experts` blocks of one matrix of one layer: `n_experts *
//! stride` bytes, where `stride` is the bytes of one expert's `gate` or `down` block
//! (`3,072` BFP4 slots of `576` bytes = `1,769,472` bytes; one layer's segment is 864 MiB,
//! 47.25 GiB in all).

use std::fmt;

use burn::tensor::backend::Backend;
use burn_tt::HostWeight;
use tt_device::HostMemory;

use super::moe::Experts;
use super::packed::bfp4_slot_bytes;
use super::runtime::Runtime;
use super::weights::Checkpoint;

/// One read-only host segment holding every expert of one MoE layer matrix (`gate` or
/// `down`).
pub struct HostSegment {
    /// Keeps the mapping pinned for as long as this segment lives.
    mem: Box<dyn HostMemory>,
    /// The card's host address of expert 0's first tile.
    base: u64,
    /// Bytes of one expert's block.
    stride: u32,
    /// Experts in the segment (`0..experts` are valid ids).
    experts: usize,
}

impl HostSegment {
    /// The host weight descriptor a routed product uses.
    pub fn weight(&self) -> HostWeight {
        HostWeight {
            base: self.base,
            stride: self.stride,
            experts: self.experts,
        }
    }

    /// The pinned bytes.
    pub fn bytes(&self) -> usize {
        self.mem.len()
    }
}

impl fmt::Debug for HostSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostSegment")
            .field("base", &format_args!("{:#x}", self.base))
            .field("stride", &self.stride)
            .field("experts", &self.experts)
            .field("bytes", &self.bytes())
            .finish()
    }
}

/// One MoE layer's host-resident expert segments: all experts of `gate` (each block laid
/// as `[latent, ff]` tiles row-major) and of `down` (each block `[ff, latent]`).
#[derive(Debug)]
pub struct HostLayer {
    pub gate: HostSegment,
    pub down: HostSegment,
}

impl HostLayer {
    /// Bytes of one expert's `gate` or `down` block: `(latent/32) * (hidden/32)` BFP4
    /// slots. Both matrices have the same tile count.
    pub fn expert_bytes(rt: &Runtime) -> usize {
        (rt.expert_latent / 32) * (rt.expert_hidden / 32) * bfp4_slot_bytes()
    }

    /// Total bytes of one matrix's segment: `n_experts` blocks.
    pub fn segment_bytes(rt: &Runtime) -> usize {
        Self::expert_bytes(rt) * rt.n_experts
    }

    /// Pin two read-only host segments and pack every expert of `experts` into them
    /// (gate at `e * stride`, down at `e * stride`). `pin(bytes, fill)` returns a
    /// read-only host buffer of at least `bytes` bytes, filled by `fill` before it is
    /// mapped for the card (e.g. `tt_kmd::Kmd::pin_host_read_only`). Returns `None`
    /// when the experts are not MXFP4-packed in the checkpoint.
    pub fn pack<B: Backend>(
        rt: &Runtime,
        experts: &Experts<B>,
        ckpt: Option<&Checkpoint>,
        mut pin: impl FnMut(usize, &mut dyn FnMut(&mut [u8])) -> Box<dyn HostMemory>,
    ) -> Option<Self> {
        let stride = Self::expert_bytes(rt);
        let total = stride.checked_mul(rt.n_experts)?;
        if stride == 0 || stride > u32::MAX as usize {
            return None;
        }
        // Pack the whole layer on the host first, so the memory can be filled
        // before the driver maps it for the card (the DMA mapping must be made
        // after the host writes; see `Transport::host_memory_read_only`).
        let mut gate_bytes_all = vec![0u8; total];
        let mut down_bytes_all = vec![0u8; total];
        // Pack a batch of experts at a time: `misses_packed_bytes` parallelises
        // across them, and a batch's temporary buffers stay a few hundred MiB.
        let slot = bfp4_slot_bytes();
        let gate_rows = rt.expert_latent / 32;
        let gate_cols = rt.expert_hidden / 32;
        let down_rows = rt.expert_hidden / 32;
        let down_cols = rt.expert_latent / 32;
        let put_by_column = |dst: &mut [u8], at: usize, src: &[u8], rows: usize, cols: usize| {
            // The packer writes tiles row-major; GATHER_HOST in the card's by-column
            // L1 order reads them column-major, a column contiguous.
            for r in 0..rows {
                for c in 0..cols {
                    let from = (r * cols + c) * slot;
                    let to = at + (c * rows + r) * slot;
                    dst[to..to + slot].copy_from_slice(&src[from..from + slot]);
                }
            }
        };
        const BATCH: usize = 32;
        for first in (0..rt.n_experts).step_by(BATCH) {
            let last = (first + BATCH).min(rt.n_experts);
            let picks: Vec<(usize, usize)> = (first..last).map(|e| (e, e)).collect();
            let packed = super::moe::misses_packed_bytes(rt, experts, ckpt, &picks)?;
            for (_, e, gate_bytes, down_bytes) in packed {
                let at = e * stride;
                put_by_column(&mut gate_bytes_all, at, &gate_bytes, gate_rows, gate_cols);
                put_by_column(&mut down_bytes_all, at, &down_bytes, down_rows, down_cols);
            }
        }
        let gate = pin(total, &mut |buf| {
            let n = total.min(buf.len());
            buf[..n].copy_from_slice(&gate_bytes_all[..n]);
        });
        let down = pin(total, &mut |buf| {
            let n = total.min(buf.len());
            buf[..n].copy_from_slice(&down_bytes_all[..n]);
        });
        if gate.len() < total || down.len() < total {
            return None;
        }
        let (gate_base, down_base) = (gate.noc_address(), down.noc_address());
        Some(HostLayer {
            gate: HostSegment {
                mem: gate,
                base: gate_base,
                stride: stride as u32,
                experts: rt.n_experts,
            },
            down: HostSegment {
                mem: down,
                base: down_base,
                stride: stride as u32,
                experts: rt.n_experts,
            },
        })
    }
}
