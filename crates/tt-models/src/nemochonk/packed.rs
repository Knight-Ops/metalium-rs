//! The packed expert ring for the traced decoder: per MoE layer, two resident BFP4
//! matrices — `gate` `[latent, slots*ff]` (each slot's `w1^T`, a column block) and
//! `down` `[slots*ff, latent]` (each slot's `w2^T`, a row block) — so both products are
//! routed ones over the picks' blocks ([`burn_tt::matmul_routed`], [`Routed::Columns`] and
//! [`Routed::Rows`]), reading only the chosen slots' bytes. A slot's blocks are written
//! in place from the host as packed tile bytes: `down`'s as whole tile rows
//! (whole tile runs of the packed slot layout), `gate`'s column block as one tile run per tile row
//! ([`burn_tt::tile_runs_from_host`]). A ring of BFP4 slots takes an eighth of the
//! dequantized F32 slots' GDDR, and a miss uploads the packed block (a quarter of the F32
//! bytes), not the dequantized one.
//!
//! The values are the MXFP4 checkpoint dequantized on the host and repacked to BFP4
//! per 16 (a group's shared exponent): MXFP4's E4M3 datum is BFP4's sign+3 magnitude
//! bits at a shared exponent, so the repack is exact where a 32-group's two 16-halves
//! share their largest exponent and rounds at most one ulp of BFP4 otherwise — well
//! inside the performance contract (ADR 0008); the agreement probe gates it.

use std::sync::Arc;

use burn::tensor::{backend::Backend, Int, Tensor, TensorPrimitive};
use burn_tt::storage::{from_source, Rows, StorageFormat};
use burn_tt::{tile_runs_from_host, HostWeight, Routed, TileRun, TtBackend, TtError};

use super::ops::{project, srelu};
use super::runtime::Runtime;

/// The BFP4 slot's bytes: the tile image (16-byte header, exponent section, datums)
/// rounded up to the slot alignment.
pub fn bfp4_slot_bytes() -> usize {
    tt_isa::format::TileFormat::BFP4.slot_bytes() as usize
}

/// A `[rows, cols]` F32 block (row-major) as its BFP4 slot bytes: tiles in row-major
/// order, each slot's header zero (a gather reads the format from its own record, not
/// the header) followed by [`tt_layout::bfp::pack_tiles`]'s exponents and datums — what
/// [`tile_runs_from_host`] writes into the block's tile rows of a resident packed tensor.
pub fn pack_bfp4_slots(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    assert_eq!(values.len(), rows * cols);
    let slot = bfp4_slot_bytes();
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let mut out = vec![0u8; tiles * slot];
    let row = |r: usize| &values[r * cols..][..cols];
    // Tiles in chunks, a chunk a core: the chunks write disjoint slots. A chunk's slice
    // starts at its first tile's slot, and `pack_tiles` writes its range's tile `n` at
    // `n * stride` from there.
    let chunk = tiles.div_ceil(8).max(1);
    out.par_chunks_mut(chunk * slot)
        .enumerate()
        .for_each(|(c, buf)| {
            let first = c * chunk;
            let last = (first + chunk).min(tiles);
            tt_layout::bfp::pack_tiles(
                row,
                rows,
                cols,
                first..last,
                tt_layout::bfp::BfpFormat::Bfp4,
                buf,
                slot,
            );
        });
    out
}

/// A zero `[rows, cols]` tensor stored BFP4 on `device`, uploaded packed (no F32 copy
/// crosses to the card).
pub fn packed_zeros<B: burn_tt::storage::StorageBackend>(
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    from_source(
        Arc::new(Rows::new(vec![0f32; rows * cols], [rows, cols])),
        StorageFormat::Bfp4,
        device,
    )
    .expect("a zero BFP4 tensor on the card")
}

/// One MoE layer's packed ring: the slot assignment (host) and the two resident
/// matrices on the card. Slot `s`'s `down` block is rows `s*ff..(s+1)*ff` of `down`;
/// its `gate` block is columns `s*ff..(s+1)*ff` of `gate`.
#[derive(Debug, Clone)]
pub struct PackedRing<B: Backend> {
    slots: usize,
    ff: usize,
    latent: usize,
    /// Slot -> expert id (`usize::MAX` when never filled).
    pub ids: Vec<usize>,
    lru: Vec<u64>,
    tick: u64,
    /// `[latent, slots*ff]`, BFP4-stored: slot `s`'s `w1^T` `[latent, ff]` as a column block.
    pub gate: Tensor<B, 2>,
    /// `[slots*ff, latent]`, BFP4-stored: slot `s`'s `w2^T` `[ff, latent]` as a row block.
    pub down: Tensor<B, 2>,
}

impl<B: burn_tt::storage::StorageBackend> PackedRing<B> {
    /// A fresh ring of `slots` slots of `[ff, latent]` blocks, both matrices zero-packed.
    pub fn new(slots: usize, ff: usize, latent: usize, device: &B::Device) -> Self {
        Self {
            slots,
            ff,
            latent,
            ids: vec![usize::MAX; slots],
            lru: vec![0; slots],
            tick: 0,
            gate: packed_zeros(latent, slots * ff, device),
            down: packed_zeros(slots * ff, latent, device),
        }
    }
}

impl<B: Backend> PackedRing<B> {
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Assign each pick (an expert id, in pick order) a slot, LRU, claiming the
    /// least-recently used slot for a miss. Returns the slot per pick and the misses as
    /// `(pick, expert id)`; `None` when there are more picks than slots.
    pub fn assign(&mut self, picks: &[usize]) -> Option<super::pager::SlotAssignment> {
        if picks.len() > self.slots {
            return None;
        }
        self.tick += 1;
        let mut out = Vec::with_capacity(picks.len());
        let mut missing = Vec::new();
        for (j, &e) in picks.iter().enumerate() {
            match self.ids.iter().position(|&id| id == e) {
                Some(s) => {
                    self.lru[s] = self.tick;
                    out.push(s);
                }
                None => {
                    let s = self
                        .lru
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, t)| *t)
                        .map(|(s, _)| s)?;
                    self.lru[s] = self.tick;
                    // The old expert is gone as soon as this pick claims the slot: a
                    // later pick of it must be a miss too, not a hit on this slot,
                    // which is about to hold `e`.
                    self.ids[s] = e;
                    out.push(s);
                    missing.push((j, e));
                }
            }
        }
        Some((out, missing))
    }

    /// Write slot `slot`'s two packed blocks in place: `gate_bytes` is the packed
    /// `[latent, ff]` `w1^T` block, written as one tile run per tile row of `gate`'s
    /// column block (run `r` takes tiles `r*ct + slot*block .. +block`, in row order, which
    /// is the packed block's own tile order); `down_bytes` is the packed `[ff, latent]`
    /// block, written as tile rows of `down`. Both from [`pack_bfp4_slots`]. Queued on the
    /// card, as an upload is. Card backend only.
    pub fn write_slot(
        &self,
        slot: usize,
        gate_bytes: Vec<u8>,
        down_bytes: Vec<u8>,
    ) -> Result<(), TtError> {
        let ff = self.ff;
        let latent = self.latent;
        let block = ff / 32;
        let ct = self.slots * block;
        let gate = as_tt(&self.gate).ok_or_else(|| TtError::Device("not the card".into()))?;
        let down = as_tt(&self.down).ok_or_else(|| TtError::Device("not the card".into()))?;
        let gate_t = gate.into_primitive().tensor();
        let down_t = down.into_primitive().tensor();
        let runs: Vec<TileRun> = (0..latent / 32)
            .map(|r| TileRun::of(&gate_t, r * ct + slot * block, block))
            .collect::<Result<_, _>>()?;
        tile_runs_from_host(&[runs], vec![Arc::new(gate_bytes)])?;
        let tiles = (latent / 32) * (ff / 32);
        let run = TileRun::of(&down_t, slot * tiles, tiles)?;
        tile_runs_from_host(&[vec![run]], vec![Arc::new(down_bytes)])
    }

    /// Write many slots' packed blocks in one pair of device submissions (one
    /// [`tile_runs_from_host`] for all the `gate` column blocks, one [`rows_from_host`]
    /// for all the `down` row blocks): `slots[i]` gets `gate_bytes[i]`/`down_bytes[i]`.
    /// Queued on the card, as an upload is. Card backend only.
    pub fn write_slots(
        &self,
        slots: &[usize],
        gate_bytes: &[Vec<u8>],
        down_bytes: &[Vec<u8>],
    ) -> Result<(), TtError> {
        assert_eq!(slots.len(), gate_bytes.len());
        assert_eq!(slots.len(), down_bytes.len());
        if slots.is_empty() {
            return Ok(());
        }
        let ff = self.ff;
        let latent = self.latent;
        let block = ff / 32;
        let ct = self.slots * block;
        let gate = as_tt(&self.gate).ok_or_else(|| TtError::Device("not the card".into()))?;
        let down = as_tt(&self.down).ok_or_else(|| TtError::Device("not the card".into()))?;
        let gate_t = gate.into_primitive().tensor();
        let down_t = down.into_primitive().tensor();
        let tiles = (latent / 32) * (ff / 32);
        let mut gate_groups: Vec<Vec<TileRun>> = Vec::with_capacity(slots.len());
        let mut down_groups: Vec<Vec<TileRun>> = Vec::with_capacity(slots.len());
        for &s in slots {
            let runs = (0..latent / 32)
                .map(|r| TileRun::of(&gate_t, r * ct + s * block, block))
                .collect::<Result<Vec<_>, _>>()?;
            gate_groups.push(runs);
            down_groups.push(vec![TileRun::of(&down_t, s * tiles, tiles)?]);
        }
        tile_runs_from_host(
            &gate_groups,
            gate_bytes.iter().map(|b| Arc::new(b.clone())).collect(),
        )?;
        tile_runs_from_host(
            &down_groups,
            down_bytes.iter().map(|b| Arc::new(b.clone())).collect(),
        )
    }
}

/// The BFP4 slot bytes of the TRANSPOSE of an MXFP4 matrix: `w` is U8 `[rows, cols/2]`
/// (E2M1 nibbles, low nibble first), `s` is U8 `[rows, cols/32]` (E8M0 scales),
/// `cols % 32 == 0`. The result packs the `[cols, rows]` transpose's tiles in row-major
/// order, each slot's header zero — the same bytes [`pack_bfp4_slots`] makes of the
/// dequantized-then-transposed F32 block: each datum's F32 bits are the dequant's own
/// `E2M1[code] * e8m0_to_f32(scale)` (an exact power-of-two multiply), fed to
/// [`tt_layout::bfp::pack_tile`], so no F32 matrix is materialized.
pub fn pack_mxfp4_tiles_t(w: &[u8], s: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use super::weights::{e8m0_to_f32, E2M1};
    use rayon::prelude::*;
    assert_eq!(w.len(), rows * cols / 2);
    assert_eq!(s.len(), rows * cols / 32);
    let slot = bfp4_slot_bytes();
    // The transpose's tiles: tile `n` is (ti, tj) = (n / ct, n % ct) with ct the target's
    // tile columns; its datum (r, side, k) is the source's (row 32*tj + 16*side + k,
    // col 32*ti + r).
    let ct = rows.div_ceil(32);
    let tiles = cols.div_ceil(32) * ct;
    let mut out = vec![0u8; tiles * slot];
    out.par_chunks_mut(slot).enumerate().for_each(|(n, chunk)| {
        let (ti, tj) = (n / ct, n % ct);
        let mut vals = [0f32; 1024];
        for (r, row_vals) in vals.chunks_exact_mut(32).enumerate() {
            let sc = 32 * ti + r;
            for (c, value) in row_vals.iter_mut().enumerate() {
                let sr = 32 * tj + c;
                let byte = w[sr * (cols / 2) + (sc >> 1)];
                let code = if sc & 1 == 0 { byte & 0xF } else { byte >> 4 };
                let scale = s[sr * (cols / 32) + (sc / 32)];
                *value = E2M1[code as usize] * e8m0_to_f32(scale);
            }
        }
        let row = |r: usize| &vals[r * 32..][..32];
        tt_layout::bfp::pack_tiles(
            row,
            32,
            32,
            0..1,
            tt_layout::bfp::BfpFormat::Bfp4,
            chunk,
            slot,
        );
    });
    out
}

/// The transpose of a row-major `[rows, cols]` F32 block, row-major: `out[c*rows + r] =
/// values[r*cols + c]`. Packing `w1^T` needs the values transposed: a BFP tile is not its
/// transpose's bytes.
pub fn transpose_f32(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    use rayon::prelude::*;
    assert_eq!(values.len(), rows * cols);
    let mut out = vec![0f32; rows * cols];
    // A column a core: column `c` is contiguous in `out`, its read strided in `values`.
    out.par_chunks_mut(rows).enumerate().for_each(|(c, col)| {
        for (r, v) in col.iter_mut().enumerate() {
            *v = values[r * cols + c];
        }
    });
    out
}

/// `t` as the card backend's tensor, when `B` is the card's backend (`None` elsewhere) —
/// the `Any` downcast the ops layer uses to cross the generic/concrete boundary.
fn as_tt<B: Backend, const D: usize>(t: &Tensor<B, D>) -> Option<Tensor<TtBackend, D>> {
    use std::any::Any;
    match t.clone().into_primitive() {
        TensorPrimitive::Float(f) => (Box::new(f) as Box<dyn Any>)
            .downcast::<burn_tt::TtTensor>()
            .ok()
            .map(|b| Tensor::<TtBackend, D>::from_primitive(TensorPrimitive::Float(*b))),
        TensorPrimitive::QFloat(_) => None,
    }
}

/// The packed pager path, for a block with a [`PackedRing`] (the card backend only; `None`
/// anywhere else or when the ring cannot serve the picks): assign the picks slots,
/// dequantize the misses on the host, pack them to BFP4 and write the slot blocks in
/// place, then serve with [`serve_packed`]. `None` off the card.
pub fn paged_packed<B: Backend>(
    rt: &Runtime,
    experts: &super::moe::Experts<B>,
    ckpt: Option<&super::weights::Checkpoint>,
    down_proj: &Tensor<B, 2>,
    routing: &crate::moe::Routing<B>,
    routed: &Tensor<B, 2>,
    ring: &std::sync::Arc<std::sync::Mutex<PackedRing<B>>>,
) -> Option<Tensor<B, 2>> {
    use rayon::prelude::*;
    let device = routed.device();
    let ids_v: Vec<usize> = routing
        .ids
        .clone()
        .into_data()
        .convert::<i64>()
        .to_vec::<i64>()
        .ok()?
        .into_iter()
        .map(|x| x as usize)
        .collect();
    let dbg = super::config::Env::get().packed_trace;
    let t0 = std::time::Instant::now();
    let mut r = ring.lock().ok()?;
    let (slots, missing) = r.assign(&ids_v)?;
    let t1 = std::time::Instant::now();
    let ff = rt.expert_hidden;
    let latent = rt.expert_latent;
    // Straight from the checkpoint's raw MXFP4 bytes when the experts are packed there;
    // else the F32 dequant + host pack.
    let packed: Vec<(usize, usize, Vec<u8>, Vec<u8>)> =
        match super::moe::misses_packed_bytes(rt, experts, ckpt, &missing) {
            Some(p) => p,
            None => super::moe::misses_host(rt, experts, ckpt, &missing)
                .par_iter()
                .map(|(j, e, g, d)| {
                    (
                        *j,
                        *e,
                        // The gate block is `w1^T` `[latent, ff]`: transpose before packing.
                        pack_bfp4_slots(&transpose_f32(g, ff, latent), latent, ff),
                        pack_bfp4_slots(d, ff, latent),
                    )
                })
                .collect(),
        };
    let t2 = std::time::Instant::now();
    // One pair of submissions for all the misses' blocks, not one per slot.
    let w_slots: Vec<usize> = packed.iter().map(|(j, ..)| slots[*j]).collect();
    let w_gate: Vec<Vec<u8>> = packed.iter().map(|(.., gb, _)| gb.clone()).collect();
    let w_down: Vec<Vec<u8>> = packed.iter().map(|(.., db)| db.clone()).collect();
    let t3 = std::time::Instant::now();
    r.write_slots(&w_slots, &w_gate, &w_down).ok()?;
    for (j, e, ..) in &packed {
        r.ids[slots[*j]] = *e;
    }
    let t4 = std::time::Instant::now();
    drop(r);
    if dbg {
        eprintln!(
            "paged_packed: assign {:?} load+pack {:?} write {} slots {:?} (misses {})",
            t1 - t0,
            t2 - t1,
            slots.len(),
            t4 - t3,
            missing.len()
        );
    }
    let k = rt.experts_per_tok;
    let pick_slots = Tensor::<B, 2, Int>::from_data(
        burn::tensor::TensorData::new(slots.iter().map(|&s| s as i64).collect::<Vec<_>>(), [1, k]),
        &device,
    );
    let r = ring.lock().ok()?;
    let y = serve_packed(
        rt,
        down_proj,
        &r.gate,
        &r.down,
        &pick_slots,
        &routing.weights,
        routed,
    );
    if dbg {
        let t5 = std::time::Instant::now();
        let _ = pick_slots.into_data(); // sync: drain the device queue
        eprintln!(
            "paged_packed: serve submit {:?}, drain {:?}",
            t4.elapsed(),
            t5.elapsed()
        );
    }
    y
}

/// The routed experts' output `y` (`[1, latent]`) served from the packed ring: `xl =
/// routed @ down_proj`, the gate product as one routed columns product over
/// `pick_slots` column blocks of the packed `gate` `[latent, slots*ff]`
/// ([`Routed::Columns`]), squared-ReLU and weighted, then the down product as one routed
/// product over `pick_slots` row blocks of the packed `down` ([`Routed::Rows`]). `None`
/// where the card does not take it.
pub fn serve_packed<B: Backend>(
    rt: &Runtime,
    down_proj: &Tensor<B, 2>,
    gate: &Tensor<B, 2>,
    down: &Tensor<B, 2>,
    pick_slots: &Tensor<B, 2, Int>,
    weights: &Tensor<B, 2>,
    routed: &Tensor<B, 2>,
) -> Option<Tensor<B, 2>> {
    let k = rt.experts_per_tok;
    let ff = rt.expert_hidden;
    if ff % 32 != 0 || routed.dims()[0] != 1 {
        return None;
    }
    let block = ff / 32;
    let trace = super::config::Env::get().serve_trace;
    let t0 = std::time::Instant::now();
    let xl = project(routed.clone(), down_proj); // [1, latent]
    if trace {
        let _ = xl.clone().into_data();
        eprintln!("    serve: xl {:?}", t0.elapsed());
    }
    let t1 = std::time::Instant::now();
    // The gate product as one routed columns product over the picks' column blocks of the
    // packed `gate`: `[1, latent] @ [latent, slots*ff]`, reading only the chosen slots'
    // bytes — a plain product over all slots runs ~2.2 s a layer (run 1798485015).
    let g = burn_tt::matmul_routed(&xl, gate, pick_slots, [0, k], block, Routed::Columns)?
        .reshape([k, ff]); // [k, ff]
    if trace {
        let _ = g.clone().into_data();
        eprintln!("    serve: routed gate {:?}", t1.elapsed());
    }
    let h = srelu(g, rt.srelu_clamp) * weights.clone().transpose(); // [k, ff] * [k, 1]
    let t2 = std::time::Instant::now();
    if trace {
        let _ = h.clone().into_data();
        eprintln!("    serve: srelu {:?}", t2.elapsed());
    }
    let t3 = std::time::Instant::now();
    let y = burn_tt::matmul_routed(
        &h.reshape([1, k * ff]),
        down,
        pick_slots,
        [0, k],
        block,
        Routed::Rows,
    )?;
    if trace {
        let _ = y.clone().into_data();
        eprintln!("    serve: routed down {:?}", t3.elapsed());
    }
    Some(y)
}

/// The host-resident weights of one `serve_packed_host` call: `B`'s geometry tensors
/// (`gate`, `down`) and where each matrix's 512-expert segment starts in host memory.
pub struct HostServe<'a, B: Backend> {
    pub gate: &'a Tensor<B, 2>,
    pub down: &'a Tensor<B, 2>,
    pub gate_weight: HostWeight,
    pub down_weight: HostWeight,
}

/// The routed experts' output `y` (`[1, latent]`) with every expert's `gate` and `down`
/// block in read-only host memory: like [`serve_packed`], but both routed products select
/// `ids[row, r]` (real expert ids `0..experts`) on the card and read the block from host
/// memory (`burn_tt::matmul_routed_host`, `record::GATHER_HOST`; ADR 0012). `host.gate` and
/// `host.down` supply `B`'s geometry and packed format only; their GDDR bytes are never read.
pub fn serve_packed_host<B: Backend>(
    rt: &Runtime,
    down_proj: &Tensor<B, 2>,
    host: &HostServe<'_, B>,
    ids: &Tensor<B, 2, Int>,
    weights: &Tensor<B, 2>,
    routed: &Tensor<B, 2>,
) -> Option<Tensor<B, 2>> {
    let k = rt.experts_per_tok;
    let ff = rt.expert_hidden;
    if ff % 32 != 0 || routed.dims()[0] != 1 {
        return None;
    }
    let block = ff / 32;
    let trace = super::config::Env::get().serve_trace;
    let t0 = std::time::Instant::now();
    let xl = project(routed.clone(), down_proj); // [1, latent]
    if trace {
        let _ = xl.clone().into_data();
        eprintln!("    serve host: xl {:?}", t0.elapsed());
    }
    let t1 = std::time::Instant::now();
    let g = burn_tt::matmul_routed_host(
        &xl,
        host.gate,
        ids,
        [0, k],
        block,
        Routed::Columns,
        host.gate_weight,
    )?
    .reshape([k, ff]); // [k, ff]
    if trace {
        let _ = g.clone().into_data();
        eprintln!("    serve host: routed gate {:?}", t1.elapsed());
    }
    let t2 = std::time::Instant::now();
    let h = srelu(g, rt.srelu_clamp) * weights.clone().transpose(); // [k, ff] * [k, 1]
    if trace {
        let _ = h.clone().into_data();
        eprintln!("    serve host: srelu {:?}", t2.elapsed());
    }
    let t3 = std::time::Instant::now();
    let y = burn_tt::matmul_routed_host(
        &h.reshape([1, k * ff]),
        host.down,
        ids,
        [0, k],
        block,
        Routed::Rows,
        host.down_weight,
    )?;
    if trace {
        let _ = y.clone().into_data();
        eprintln!("    serve host: routed down {:?}", t3.elapsed());
    }
    Some(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct MXFP4->BFP4 transpose pack makes the same bytes as dequantizing to F32,
    /// transposing, and host-packing: each datum's F32 bits are the dequant's own
    /// `E2M1[code] * e8m0_to_f32(scale)`.
    #[test]
    fn the_mxfp4_transpose_pack_is_the_dequant_transpose_pack() {
        use super::super::weights::{e8m0_to_f32, E2M1};
        let (rows, cols) = (96, 64);
        // Random codes and scales, a zero group and a max group among them.
        let mut w = vec![0u8; rows * cols / 2];
        let mut s = vec![0u8; rows * cols / 32];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = ((i * 2654435761 % 251) as u8) | (((i * 40503 % 239) as u8) << 4);
        }
        for (i, byte) in s.iter_mut().enumerate() {
            *byte = ((i * 1103515245 % 200) as u32 + 100) as u8;
        }
        s[0] = 0; // a 2^-127 scale group
        s[1] = 0xFF; // a NaN scale group
                     // The dequant of `w`/`s` as F32, transposed, host-packed.
        let mut values = vec![0f32; rows * cols];
        for r in 0..rows {
            for j in 0..cols {
                let byte = w[r * cols / 2 + (j >> 1)];
                let code = if j & 1 == 0 { byte & 0xF } else { byte >> 4 };
                values[r * cols + j] = E2M1[code as usize] * e8m0_to_f32(s[r * cols / 32 + j / 32]);
            }
        }
        let want = pack_bfp4_slots(&transpose_f32(&values, rows, cols), cols, rows);
        let got = pack_mxfp4_tiles_t(&w, &s, rows, cols);
        assert_eq!(
            got, want,
            "the direct MXFP4 pack is the dequant+transpose pack"
        );
    }

    /// The host pack of a block is the BFP4 round trip of its values: decode the packed
    /// bytes with the independent oracle ([`crate::quant::bfp_round_trip`]) and compare.
    /// Tile order is row-major; each 32x32 tile is four 16x16 faces, each row-major.
    #[test]
    fn the_host_pack_is_the_oracle_round_trip() {
        let (rows, cols) = (64, 96);
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let v = ((i * 2654435761 % 977) as f32 - 488.0) / 31.0
                    * 2.0f32.powi((i % 13) as i32 - 6);
                if i % 17 == 0 {
                    0.0
                } else {
                    v
                }
            })
            .collect();
        let want = crate::quant::bfp_round_trip(&values, cols, crate::quant::Format::Bfp4);
        let bytes = pack_bfp4_slots(&values, rows, cols);
        let slot = bfp4_slot_bytes();
        let image = tt_layout::bfp::BfpFormat::Bfp4.image();
        let header = image.header_bytes();
        let ct = cols / 32;
        // Decode each tile in tile order, datum by datum, and lay it back row-major.
        let mut got = vec![0f32; rows * cols];
        for t in 0..(rows / 32) * ct {
            let (ti, tj) = (t / ct, t % ct);
            let tile = &bytes[t * slot..(t + 1) * slot];
            // Faces: top left, top right, bottom left, bottom right; each 16x16 row-major.
            for r in 0..32 {
                for c in 0..32 {
                    let face = (r / 16) * 2 + c / 16;
                    let group = 16 * face + r % 16;
                    let k = c % 16;
                    let exponent = tile[image.exponent_byte_offset(group * 16).unwrap() - header];
                    let bit = image.datum_bit_offset(group * 16 + k) - header * 8;
                    let code = (tile[bit / 8] >> (bit % 8)) & 0xF;
                    let bf16 = tt_isa::tile::bfp4_to_bf16(code, exponent);
                    let v = if bf16 & 0x7f80 == 0 {
                        0.0
                    } else {
                        f32::from_bits(u32::from(bf16) << 16)
                    };
                    got[(32 * ti + r) * cols + 32 * tj + c] = v;
                }
            }
        }
        // The pack is the oracle's bytes: the decoded tiles are its round trip, bit for
        // bit (the packer and the oracle are held to the same bytes by `step92`'s gates).
        assert_eq!(got, want, "the host pack decodes to the oracle's values");
        // And the oracle is a fixed point of the result.
        let again = crate::quant::bfp_round_trip(&got, cols, crate::quant::Format::Bfp4);
        assert_eq!(again, got, "the packed values are a BFP4 fixed point");
    }
}

#[cfg(test)]
mod assign_tests {
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    /// A miss that claims a slot's expert must not leave that expert as a hit for a
    /// later pick of the same token.
    #[test]
    fn a_slot_claimed_by_a_miss_is_not_a_hit_for_a_later_pick() {
        let d = FlexDevice;
        let z = || Tensor::<Flex, 2>::zeros([32, 32], &d);
        let mut ring = PackedRing::<Flex> {
            slots: 4,
            ff: 32,
            latent: 32,
            ids: vec![1, 2, 3, 4],
            lru: vec![0; 4],
            tick: 0,
            gate: z(),
            down: z(),
        };
        let (slots, missing) = ring.assign(&[1, 5, 2]).unwrap();
        assert_eq!(missing, vec![(1, 5), (2, 2)]);
        assert_eq!(slots, vec![0, 1, 2]);
    }
}
