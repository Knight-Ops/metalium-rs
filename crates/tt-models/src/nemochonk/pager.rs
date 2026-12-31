//! The expert pager: per MoE layer, a ring of `slots` expert blocks resident on the device
//! as ordinary `[ff, latent]` tensors (the gate block transposed, i.e. `w1`, and `down`,
//! i.e. `w2^T`). A token's `k` routed picks are assigned slots LRU-style; a miss
//! dequantizes the expert (host, MXFP4 -> BF16) into the evicted slot, and the picks' ids
//! are remapped to block positions `0..k` so [`crate::moe::routed_experts`] reads only the
//! resident picks — the dense form of a token is one row-gather `cat` of the `k` slot blocks
//! along dim 0 (the tile-copy path, not the element map), with the gate read as the
//! transposed view (`docs/plans/nemochonk.md`, the expert-streaming lane).
//!
//! The ring holds the experts dequantized (BF16-stored when the model is packed); the packed
//! MXFP4 pages stay in the mmap'd checkpoint and stream through the host only on a miss.
//! Reading the routing ids back to the host is the serving/gate allowance; no weight does.

use burn::tensor::{backend::Backend, Tensor};
use burn_tt::Zeros;

use crate::moe::{DenseExperts, ExpertLayout};

/// A slot assignment: the slot per pick, and the misses as `(pick, expert id)`.
pub type SlotAssignment = (Vec<usize>, Vec<(usize, usize)>);

/// One ring slot: `(expert id, gate_t [ff, latent] (w1), down [ff, latent] (w2^T))`.
pub type RingEntry<B> = Option<(usize, Tensor<B, 2>, Tensor<B, 2>)>;

/// One MoE layer's ring of expert slots.
#[derive(Clone, Debug)]
pub struct ExpertRing<B: Backend> {
    slots: usize,
    /// Slot -> `(expert id, gate_t [ff, latent] (w1), down [ff, latent] (w2^T))`.
    entries: Vec<RingEntry<B>>,
    lru: Vec<u64>,
    tick: u64,
    /// The zero `up` of the dense form, `[latent, k*ff]` — the activation reads the gate
    /// product only, so it is built once per `k` and never written.
    up: Option<(usize, Tensor<B, 2>)>,
}

impl<B: Backend> ExpertRing<B> {
    pub fn new(slots: usize) -> Self {
        Self {
            slots,
            entries: vec![None; slots],
            lru: vec![0; slots],
            tick: 0,
            up: None,
        }
    }

    /// The ring's slot count.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Assign each pick (an expert id, in pick order) a slot, LRU, claiming the
    /// least-recently used slot for a miss. Returns the slot per pick and the misses as
    /// `(pick, expert id)`; `None` when `ids.len() > slots` (the caller falls back).
    pub fn assign(&mut self, ids: &[usize]) -> Option<SlotAssignment> {
        if ids.len() > self.slots {
            return None;
        }
        self.tick += 1;
        let mut out = Vec::with_capacity(ids.len());
        let mut missing = Vec::new();
        for (j, &e) in ids.iter().enumerate() {
            match self
                .entries
                .iter()
                .position(|x| matches!(x, Some((id, ..)) if *id == e))
            {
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
                    // The old entry is gone as soon as this pick claims the slot: a
                    // later pick of its expert must be a miss too, not a hit on this
                    // slot, which is about to hold `e`.
                    self.entries[s] = None;
                    out.push(s);
                    missing.push((j, e));
                }
            }
        }
        Some((out, missing))
    }

    /// Fill `slot` with expert `e`'s blocks: `gate_t` `[ff, latent]` (`w1`), `down`
    /// `[ff, latent]` (`w2^T`).
    pub fn fill(&mut self, slot: usize, e: usize, gate_t: Tensor<B, 2>, down: Tensor<B, 2>) {
        self.entries[slot] = Some((e, gate_t, down));
    }

    /// Record that `slot` now holds expert `e`, its blocks already written into the
    /// slot's own buffers (the traced decoder fills them in place through the shared
    /// state, so the slot tensors never change handles).
    pub fn fill_id(&mut self, slot: usize, e: usize) {
        if let Some((id, ..)) = &mut self.entries[slot] {
            *id = e;
        }
    }

    /// The slot tensors in slot order, `(gate_t, down)` of each filled slot.
    pub fn slot_tensors(&self) -> Vec<Option<(&Tensor<B, 2>, &Tensor<B, 2>)>> {
        self.entries
            .iter()
            .map(|x| x.as_ref().map(|(_, g, d)| (g, d)))
            .collect()
    }

    /// The expert id each slot holds (`usize::MAX` when never filled).
    pub fn slot_ids(&self) -> Vec<usize> {
        self.entries
            .iter()
            .map(|x| x.as_ref().map(|(id, ..)| *id).unwrap_or(usize::MAX))
            .collect()
    }

    /// Replace the entries wholesale (the traced decoder points the slots at the shared
    /// state's buffers).
    pub fn reset_entries(&mut self, entries: Vec<RingEntry<B>>) {
        self.entries = entries;
        self.lru = vec![0; self.slots];
        self.tick = 0;
    }

    /// Preallocate every slot with zero blocks of the right shapes, so the slot tensors
    /// are stable buffers from the start.
    pub fn preallocate(&mut self, ff: usize, latent: usize, device: &B::Device) {
        for e in self.entries.iter_mut() {
            *e = Some((
                usize::MAX,
                Tensor::zeros([ff, latent], device),
                Tensor::zeros([ff, latent], device),
            ));
        }
    }

    /// The dense form of `slots` (one slot per pick, in pick order): the slot blocks
    /// concatenated along dim 0 — `gate_t` `[k*ff, latent]` read as `gate` via its
    /// transposed view `[latent, k*ff]`, `down` `[k*ff, latent]` — with the zero `up`.
    /// Cached until an assignment changes. `None` if a slot is unfilled.
    pub fn dense_for(
        &mut self,
        slots: &[usize],
        ff: usize,
        latent: usize,
        device: &B::Device,
    ) -> Option<(ExpertLayout, DenseExperts<B>)> {
        let k = slots.len();
        let mut gates = Vec::with_capacity(k);
        let mut downs = Vec::with_capacity(k);
        for &s in slots {
            let (_, g, d) = self.entries.get(s)?.as_ref()?;
            gates.push(g.clone());
            downs.push(d.clone());
        }
        // Dim 0 of whole-row pieces: one row gather on the card, not the element map.
        let gate_t = Tensor::cat(gates, 0); // [k*ff, latent]
        let down = Tensor::cat(downs, 0); // [k*ff, latent]
                                          // The gate as a plain `[latent, k*ff]` matrix: the routed products read `b` where
                                          // it lies, so a transposed view would be copied plain per call — materialize it once
                                          // here (`* 1.0` is bit-exact and produces a fresh plain buffer).
        let gate = gate_t.transpose().mul_scalar(1.0); // [latent, k*ff]
        let up = match &self.up {
            Some((n, u)) if *n == k * ff => u.clone(),
            _ => {
                let u = Tensor::<B, 2>::zeros([latent, k * ff], device);
                self.up = Some((k * ff, u.clone()));
                u
            }
        };
        let layout = ExpertLayout {
            experts: k,
            ff,
            zeros: Zeros::None,
        };
        // Built fresh each call: the previous dense form is released as soon as the
        // caller drops it, so the ring holds the slot blocks, not a dense copy per layer.
        Some((layout, DenseExperts::new(gate, up, down)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    /// A miss that claims a slot's expert must not leave that expert as a hit for a
    /// later pick of the same token.
    #[test]
    fn a_slot_claimed_by_a_miss_is_not_a_hit_for_a_later_pick() {
        let d = FlexDevice;
        let z = || Tensor::<Flex, 2>::zeros([32, 32], &d);
        let mut ring = ExpertRing::<Flex>::new(4);
        ring.fill(0, 1, z(), z());
        ring.fill(1, 2, z(), z());
        ring.fill(2, 3, z(), z());
        ring.fill(3, 4, z(), z());
        let (slots, missing) = ring.assign(&[1, 5, 2]).unwrap();
        assert_eq!(missing, vec![(1, 5), (2, 2)]);
        assert_eq!(slots, vec![0, 1, 2]);
    }
}
