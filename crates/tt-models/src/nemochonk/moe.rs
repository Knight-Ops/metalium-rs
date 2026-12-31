//! The shortcut/latent MoE of `kernel-specs.md` §7.7, plus the dense squared-ReLU FFN
//! (§7.5). Routed experts stay MXFP4-packed in the mmap'd checkpoint and are
//! dequantized only when routed to (§7.9 invariant: never materialized as F32).

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;
use burn_tt::Zeros;

use super::ops::{project, rms_norm, srelu};
use super::pager::ExpertRing;
use super::runtime::Runtime;
use super::weights::Checkpoint;
use crate::moe::{routed_experts, sigmoid_routing, DenseExperts, ExpertLayout, Routing};

/// The router-weight denominator floor of the reference (`SUM_CLAMP` there): 2^-14.
const SUM_CLAMP: f32 = f32::from_bits(0x3880_0000);

/// Arguments of [`MoeW::serve_paged`]: the block's route outputs and the routing ids read back.
pub struct PagedServe<'a, B: Backend> {
    pub rt: &'a Runtime,
    pub ckpt: Option<&'a Checkpoint>,
    pub routing: &'a Routing<B>,
    pub ids_v: &'a [usize],
    pub routed: &'a Tensor<B, 2>,
    pub device: &'a B::Device,
    pub trace: bool,
    pub t_ids: std::time::Duration,
}

/// Routed experts: either dense F32 (synthetic tests) or packed MXFP4 in the checkpoint.
#[derive(Debug, Clone)]
pub enum Experts<B: Backend> {
    Dense(Vec<(Tensor<B, 2>, Tensor<B, 2>)>),
    Packed { prefix: String },
}

impl<B: Backend> Experts<B> {
    /// Dequantize expert `e`: `(w1 [hidden, latent], w2 [latent, hidden])`.
    pub fn pair(
        &self,
        ckpt: Option<&Checkpoint>,
        e: usize,
        rt: &Runtime,
        device: &B::Device,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        match self {
            Experts::Dense(v) => (v[e].0.clone(), v[e].1.clone()),
            Experts::Packed { prefix } => {
                let ckpt = ckpt.expect("packed experts need the checkpoint");
                let w1 = ckpt
                    .mxfp4_dequant(
                        &format!("{prefix}experts.{e}.w1.weight"),
                        &format!("{prefix}experts.{e}.w1.weight_scale"),
                        rt.expert_hidden,
                        rt.expert_latent,
                    )
                    .expect("expert w1");
                let w2 = ckpt
                    .mxfp4_dequant(
                        &format!("{prefix}experts.{e}.w2.weight"),
                        &format!("{prefix}experts.{e}.w2.weight_scale"),
                        rt.expert_latent,
                        rt.expert_hidden,
                    )
                    .expect("expert w2");
                (Tensor::from_data(w1, device), Tensor::from_data(w2, device))
            }
        }
    }
}

/// One MoE block's weights.
#[derive(Debug, Clone)]
pub struct MoeW<B: Backend> {
    pub gate: Tensor<B, 2>,                      // [n_experts, dim] plain BF16
    pub router_biases: Tensor<B, 1>,             // [n_experts]
    pub down: Tensor<B, 2>,                      // [latent, dim] plain
    pub up: Tensor<B, 2>,                        // [dim, latent] plain
    pub norm: Tensor<B, 1>,                      // [latent]
    pub shared_w1: Tensor<B, 2>,                 // [hidden, dim] FP8-block
    pub shared_w2: Tensor<B, 2>,                 // [dim, hidden] FP8-block
    pub shortcut_reader: Option<Tensor<B, 1>>,   // [streams]
    pub shortcut_pre_norm: Option<Tensor<B, 1>>, // [dim]
    pub experts: Experts<B>,
    /// The experts as the card's dense form (`gate` `[latent, experts*hidden]`, `down`
    /// `[experts*hidden, latent]`, `up` zeroed — the activation reads the gate product only),
    /// for [`routed_experts`] on the device. Built when the experts are already dense; packed
    /// checkpoint experts stay packed and are paged through `ring` instead (the ~46 GB do
    /// not fit one card's GDDR dequantized).
    pub dense: Option<Box<(ExpertLayout, DenseExperts<B>)>>,
    /// The expert pager for packed checkpoint experts: a per-layer ring of resident expert
    /// blocks; `None` for dense experts. Ring size `NEMOCHONK_EXPERT_RING` (default 16, at
    /// least `experts_per_tok`).
    pub ring: Option<std::sync::Arc<std::sync::Mutex<ExpertRing<B>>>>,
    /// The packed (BFP4) ring — [`super::packed::PackedRing`]: two resident
    /// `[slots*ff, latent]` matrices per layer, served read-where-they-lie. Preferred over
    /// `ring` when present (card backend only; created by [`MoeW::enable_packed_ring`]).
    pub packed: Option<std::sync::Arc<std::sync::Mutex<super::packed::PackedRing<B>>>>,
    /// All experts of this layer's `gate` and `down` packed in read-only host memory
    /// (card backend only; [`super::host_experts::HostLayer`]). When present,
    /// `forward_split` gathers the picked experts on the card
    /// ([`super::packed::serve_packed_host`]) instead of paging the ring: no routing-id
    /// readback and no host pack per pick.
    pub host: Option<std::sync::Arc<super::host_experts::HostLayer>>,
}

/// The pager's ring size: `NEMOCHONK_EXPERT_RING`, default 16.
pub fn ring_slots() -> usize {
    super::config::Env::get().expert_ring
}

impl<B: Backend> MoeW<B> {
    /// The routed path's input from the wide-residual streams (§7.7 Q9): the sigmoid mix
    /// (unnormalized), then the pre-norm. `streams: [streams, dim]`.
    pub fn shortcut_input(&self, rt: &Runtime, streams: &Tensor<B, 2>) -> Tensor<B, 2> {
        let reader = self.shortcut_reader.as_ref().expect("shortcut reader");
        let p = sigmoid(reader.clone()).unsqueeze_dim::<2>(1); // [streams, 1]
        let h = (streams.clone() * p).sum_dim(0); // [1, dim]
        rms_norm(
            h,
            self.shortcut_pre_norm.as_ref().expect("pre-norm"),
            rt.norm_eps,
        )
    }

    /// The routing of `routed` on the card: ids and combine weights, no read-back
    /// ([`sigmoid_routing`]). A traced segment ends here and hands the ids to the host.
    pub fn route(&self, rt: &Runtime, routed: &Tensor<B, 2>) -> Routing<B> {
        sigmoid_routing(
            routed.clone(),
            self.gate.clone().transpose(), // [dim, experts], what the router takes
            self.router_biases.clone(),
            rt.experts_per_tok,
            f64::from(rt.routed_scale),
        )
    }

    /// `forward_split`: routed experts read `routed`, the shared expert reads `shared`.
    /// Scores are `sigmoid(gate @ routed)`; selection is on `scores + router_biases`;
    /// the combine weights are the unbiased selected scores normalized by their sum
    /// (floored at `SUM_CLAMP`) times `routed_scale`.
    pub fn forward_split(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        routed: &Tensor<B, 2>,
        shared: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let k = rt.experts_per_tok;
        // Routing on the card (`crate::moe`): no weight is read back to the host. Numeric
        // notes against the reference loop below, both within the performance contract
        // (ADR 0008): `sigmoid_routing` floors the weight denominator by +1e-20 where
        // the reference clamps at SUM_CLAMP, and `routed_experts` scales the
        // activation before `down` where the reference scales the expert's output.
        let ftrace = super::config::Env::get().block_trace;
        let ft = std::time::Instant::now();
        let routing = self.route(rt, routed);
        if ftrace {
            eprintln!("  routing: {:?}", ft.elapsed());
        }
        // Host-resident experts (card backend): the card gathers each pick's BFP4 block
        // from read-only host memory by the routing ids already on the card (ADR 0011).
        if let (Some(packed), Some(host)) = (&self.packed, &self.host) {
            let t = std::time::Instant::now();
            let served = packed.lock().ok().and_then(|ring| {
                let host = super::packed::HostServe {
                    gate: &ring.gate,
                    down: &ring.down,
                    gate_weight: host.gate.weight(),
                    down_weight: host.down.weight(),
                };
                super::packed::serve_packed_host(
                    rt,
                    &self.down,
                    &host,
                    &routing.ids,
                    &routing.weights,
                    routed,
                )
            });
            if let Some(y) = served {
                if ftrace {
                    eprintln!("  host packed: {:?}", t.elapsed());
                }
                return self.finish(rt, y, shared);
            }
        }
        // The device path: all experts dense on the card.
        if let Some(boxed) = &self.dense {
            let (layout, dense) = &**boxed;
            let xl = project(routed.clone(), &self.down); // [1, latent]
            let act = |g: Tensor<B, 2>, _u: Tensor<B, 2>| srelu(g, rt.srelu_clamp);
            if let Some(y) = routed_experts(*layout, dense, xl, &routing, &act) {
                return self.finish(rt, y, shared);
            }
        }
        // The pager path: packed checkpoint experts paged through the ring; only the
        // routing ids come back to the host (the serving/gate allowance).
        if self.ring.is_some() {
            let ft = std::time::Instant::now();
            if let Some(y) = self.paged(rt, ckpt, &routing, routed, device) {
                if ftrace {
                    eprintln!("  paged: {:?}", ft.elapsed());
                }
                let ft = std::time::Instant::now();
                let out = self.finish(rt, y, shared);
                if ftrace {
                    eprintln!("  finish: {:?}", ft.elapsed());
                }
                return out;
            }
        }
        let scores = sigmoid(project(routed.clone(), &self.gate)); // [1, n]
        let biased = scores.clone() + self.router_biases.clone().unsqueeze::<2>();
        let (_bv, ids) = biased.squeeze_dim::<1>(0).topk_with_indices(k, 0); // [k] Int
        let sel_scores = scores.clone().gather(1, ids.clone().unsqueeze_dim::<2>(0)); // [1, k]
        let denom = sel_scores
            .clone()
            .sum()
            .clamp_min(SUM_CLAMP)
            .unsqueeze::<2>(); // [1, 1]
        let weights = sel_scores / denom * rt.routed_scale; // [1, k]

        let xl = project(routed.clone(), &self.down); // [1, latent]
        let mut y = Tensor::zeros([1, rt.expert_latent], device);
        let ids_v: Vec<usize> = ids
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("int ids")
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let w_v: Vec<f32> = weights
            .squeeze_dim::<1>(0)
            .into_data()
            .to_vec::<f32>()
            .expect("weights")
            .into_iter()
            .collect();
        for (i, e) in ids_v.iter().enumerate() {
            if w_v[i] == 0.0 {
                continue; // the reference skips zero-weight experts
            }
            let (w1, w2) = self.experts.pair(ckpt, *e, rt, device);
            let h = srelu(project(xl.clone(), &w1), rt.srelu_clamp); // [1, hidden]
            let yk = project(h, &w2); // [1, latent]
            y = y + yk * w_v[i];
        }
        let yr = rms_norm(y, &self.norm, rt.norm_eps);
        let mut out = project(yr, &self.up); // [1, dim]
                                             // shared expert, ungated, on the FFN-stream input
        let hs = srelu(project(shared.clone(), &self.shared_w1), rt.srelu_clamp);
        let ys = project(hs, &self.shared_w2);
        out = out + ys;
        out
    }

    /// The routed experts' output `y` through the norm, `up`, and the shared expert: the
    /// epilogue both device paths share.
    pub fn finish(&self, rt: &Runtime, y: Tensor<B, 2>, shared: &Tensor<B, 2>) -> Tensor<B, 2> {
        let dbg = super::config::Env::get().block_trace;
        let t = std::time::Instant::now();
        let yr = rms_norm(y, &self.norm, rt.norm_eps);
        let t1 = std::time::Instant::now();
        let mut out = project(yr, &self.up); // [1, dim]
        let t2 = std::time::Instant::now();
        let hs = srelu(project(shared.clone(), &self.shared_w1), rt.srelu_clamp);
        let t3 = std::time::Instant::now();
        out = out + project(hs, &self.shared_w2);
        if dbg {
            eprintln!(
                "    finish: norm {:?} up {:?} shared {:?} add {:?}",
                t1 - t,
                t2 - t1,
                t3 - t2,
                t3.elapsed()
            );
        }
        out
    }

    /// The pager path: assign the routed picks ring slots (loading misses from the
    /// checkpoint), remap the ids to their blocks, and run [`routed_experts`] over the
    /// ring's dense form. `None` when the ring cannot serve the picks (more picks than slots)
    /// or the grouped form refuses; the caller falls back to the reference loop.
    fn paged(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        routing: &Routing<B>,
        routed: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Option<Tensor<B, 2>> {
        let trace = super::config::Env::get().pager_trace;
        let t0 = std::time::Instant::now();
        // The ids to the host: the one read-back the pager does (the serving allowance).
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
        let t_ids = t0.elapsed();
        self.serve_paged(PagedServe {
            rt,
            ckpt,
            routing,
            ids_v: &ids_v,
            routed,
            device,
            trace,
            t_ids,
        })
    }

    /// The pager's device-and-host work after the ids are on the host: assign ring slots,
    /// load the misses, build the ring's dense form, run [`routed_experts`]. `None` when
    /// the ring cannot serve the picks; the caller falls back to the reference loop.
    pub fn serve_paged(&self, request: PagedServe<'_, B>) -> Option<Tensor<B, 2>> {
        let PagedServe {
            rt,
            ckpt,
            routing,
            ids_v,
            routed,
            device,
            trace,
            t_ids,
        } = request;
        // The packed ring (card backend): serve read-where-they-lie, misses repacked on
        // the host and written in place — no dense cat, no F32 upload per miss.
        if let Some(packed) = &self.packed {
            return super::packed::paged_packed(
                rt,
                &self.experts,
                ckpt,
                &self.down,
                routing,
                routed,
                packed,
            );
        }
        let t1 = std::time::Instant::now();
        let (slots, missing) = self.assign_slots(ids_v)?;
        let t_assign = t1.elapsed();
        let loaded = self.load_misses(rt, ckpt, &missing, device);
        let t_load = t1.elapsed();
        let t2 = std::time::Instant::now();
        {
            let mut ring = self.ring.as_ref()?.lock().ok()?;
            for (j, e, g, d) in loaded {
                ring.fill(slots[j], e, g, d);
            }
        }
        let t_fill = t2.elapsed();
        if trace {
            eprintln!(
                "paged: ids {t_ids:?} assign {t_assign:?} load {} misses {t_load:?} fill {t_fill:?} picks {ids_v:?}",
                missing.len()
            );
        }
        let t3 = std::time::Instant::now();
        let y = self.serve_with_slots(rt, routing, &slots, routed, device);
        if trace {
            eprintln!("paged: routed_experts {:?}", t3.elapsed());
        }
        y
    }

    /// Assign each pick a ring slot (LRU): the slot per pick and the misses as
    /// `(pick, expert id)`. `None` when there are more picks than slots.
    pub fn assign_slots(&self, ids_v: &[usize]) -> Option<super::pager::SlotAssignment> {
        let ring = self.ring.as_ref()?;
        ring.lock().ok()?.assign(ids_v)
    }

    /// The misses' blocks dequantized (in parallel): `(pick, expert id, gate_t, down)`.
    /// `gate_t` is `w1` `[ff, latent]` as stored, `down` is `w2^T` `[ff, latent]`.
    pub fn load_misses(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        missing: &[(usize, usize)],
        device: &B::Device,
    ) -> Vec<(usize, usize, Tensor<B, 2>, Tensor<B, 2>)> {
        use rayon::prelude::*;
        missing
            .par_iter()
            .map(|&(j, e)| {
                let (g, d) = match (&self.experts, ckpt) {
                    (Experts::Packed { prefix }, Some(ckpt)) => (
                        Tensor::<B, 2>::from_data(
                            ckpt.mxfp4_dequant(
                                &format!("{prefix}experts.{e}.w1.weight"),
                                &format!("{prefix}experts.{e}.w1.weight_scale"),
                                rt.expert_hidden,
                                rt.expert_latent,
                            )
                            .expect("expert w1"),
                            device,
                        ),
                        Tensor::<B, 2>::from_data(
                            ckpt.mxfp4_dequant_f32_t(
                                &format!("{prefix}experts.{e}.w2.weight"),
                                &format!("{prefix}experts.{e}.w2.weight_scale"),
                                rt.expert_latent,
                                rt.expert_hidden,
                            )
                            .expect("expert w2"),
                            device,
                        ),
                    ),
                    _ => {
                        let (w1, w2) = self.experts.pair(ckpt, e, rt, device);
                        (w1, w2.transpose())
                    }
                };
                (j, e, g, d)
            })
            .collect()
    }

    /// The misses' blocks dequantized on the host as F32 row-major values — see
    /// [`misses_host`].
    pub fn load_misses_host(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        missing: &[(usize, usize)],
    ) -> Vec<(usize, usize, Vec<f32>, Vec<f32>)> {
        misses_host(rt, &self.experts, ckpt, missing)
    }
}

/// The misses' blocks dequantized on the host as F32 row-major values: `(pick, expert id,
/// w1 [ff, latent] as stored, w2^T [ff, latent])` — what the packed ring packs
/// ([`super::packed::pack_bfp4_slots`]). Packed in parallel.
pub fn misses_host<B: Backend>(
    rt: &Runtime,
    experts: &Experts<B>,
    ckpt: Option<&Checkpoint>,
    missing: &[(usize, usize)],
) -> Vec<(usize, usize, Vec<f32>, Vec<f32>)> {
    use rayon::prelude::*;
    missing
        .par_iter()
        .map(|&(j, e)| {
            let (g, d) = match (experts, ckpt) {
                (Experts::Packed { prefix }, Some(ckpt)) => {
                    let g = ckpt
                        .mxfp4_dequant(
                            &format!("{prefix}experts.{e}.w1.weight"),
                            &format!("{prefix}experts.{e}.w1.weight_scale"),
                            rt.expert_hidden,
                            rt.expert_latent,
                        )
                        .expect("expert w1");
                    let d = ckpt
                        .mxfp4_dequant_f32_t(
                            &format!("{prefix}experts.{e}.w2.weight"),
                            &format!("{prefix}experts.{e}.w2.weight_scale"),
                            rt.expert_latent,
                            rt.expert_hidden,
                        )
                        .expect("expert w2");
                    (
                        g.to_vec::<f32>().expect("our own f32 dequant"),
                        d.to_vec::<f32>().expect("our own f32 dequant"),
                    )
                }
                (Experts::Dense(v), _) => {
                    let g: Vec<f32> = v[e]
                        .0
                        .clone()
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .expect("f32 experts");
                    let w2: Vec<f32> = v[e]
                        .1
                        .clone()
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .expect("f32 experts");
                    let [lr, lh] = [rt.expert_latent, rt.expert_hidden];
                    // w2 is [latent, hidden]; its transpose [hidden, latent] row-major.
                    let mut d = vec![0f32; lr * lh];
                    for r in 0..lr {
                        for c in 0..lh {
                            d[c * lr + r] = w2[r * lh + c];
                        }
                    }
                    (g, d)
                }
                (Experts::Packed { .. }, None) => {
                    panic!("packed experts need the checkpoint")
                }
            };
            (j, e, g, d)
        })
        .collect()
}

/// One packed miss: `(pick, expert id, gate bytes, down bytes)`.
pub type PackedMiss = (usize, usize, Vec<u8>, Vec<u8>);

/// The misses' blocks packed to BFP4 tile bytes straight from the checkpoint's raw MXFP4
/// bytes — no F32 dequant in between ([`super::packed::pack_mxfp4_tiles_t`]): `(pick,
/// expert id, gate bytes, down bytes)`, the gate block being `w1^T` `[latent, ff]` and
/// the down block `w2^T` `[ff, latent]`. `None` when the experts are not packed in a
/// checkpoint (the caller falls back to [`misses_host`] + a host pack). Packed in
/// parallel.
pub fn misses_packed_bytes<B: Backend>(
    rt: &Runtime,
    experts: &Experts<B>,
    ckpt: Option<&Checkpoint>,
    missing: &[(usize, usize)],
) -> Option<Vec<PackedMiss>> {
    use rayon::prelude::*;
    let (prefix, ckpt) = match (experts, ckpt) {
        (Experts::Packed { prefix }, Some(ckpt)) => (prefix, ckpt),
        _ => return None,
    };
    let ff = rt.expert_hidden;
    let latent = rt.expert_latent;
    Some(
        missing
            .par_iter()
            .map(|&(j, e)| {
                let (w1, s1) = ckpt
                    .mxfp4_raw(
                        &format!("{prefix}experts.{e}.w1.weight"),
                        &format!("{prefix}experts.{e}.w1.weight_scale"),
                        ff,
                        latent,
                    )
                    .expect("expert w1");
                let (w2, s2) = ckpt
                    .mxfp4_raw(
                        &format!("{prefix}experts.{e}.w2.weight"),
                        &format!("{prefix}experts.{e}.w2.weight_scale"),
                        latent,
                        ff,
                    )
                    .expect("expert w2");
                (
                    j,
                    e,
                    super::packed::pack_mxfp4_tiles_t(w1, s1, ff, latent),
                    super::packed::pack_mxfp4_tiles_t(w2, s2, latent, ff),
                )
            })
            .collect(),
    )
}

impl<B: Backend> MoeW<B> {
    /// Run [`routed_experts`] over the ring's dense form of ALL its slots (cat in slot
    /// order, fixed), gathering each pick's block by `pick_slots` — an on-card index, so
    /// a traced segment replays with new picks. The ring must already hold the slots'
    /// blocks.
    pub fn serve_all_slots(
        &self,
        rt: &Runtime,
        weights: &Tensor<B, 2>,
        pick_slots: &Tensor<B, 2, burn::tensor::Int>,
        routed: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Option<Tensor<B, 2>> {
        let ring = self.ring.as_ref()?;
        let all: Vec<usize> = {
            let ring = ring.lock().ok()?;
            (0..ring.slots()).collect()
        };
        let (layout, dense) = {
            let mut ring = ring.lock().ok()?;
            ring.dense_for(&all, rt.expert_hidden, rt.expert_latent, device)?
        };
        let routing = Routing {
            ids: pick_slots.clone(),
            weights: weights.clone(),
            experts: layout.experts,
        };
        let xl = project(routed.clone(), &self.down); // [1, latent]
        let act = |g: Tensor<B, 2>, _u: Tensor<B, 2>| srelu(g, rt.srelu_clamp);
        routed_experts(layout, &dense, xl, &routing, &act)
    }

    /// Run [`routed_experts`] over the ring's dense form of `slots` (the ring already
    /// holds their blocks). The picks' ids are remapped to the dense form's block order.
    pub fn serve_with_slots(
        &self,
        rt: &Runtime,
        routing: &Routing<B>,
        slots: &[usize],
        routed: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Option<Tensor<B, 2>> {
        let ring = self.ring.as_ref()?;
        let (layout, dense) = {
            let mut ring = ring.lock().ok()?;
            ring.dense_for(slots, rt.expert_hidden, rt.expert_latent, device)?
        };
        // Pick `j` sits in block `j` of the dense form (the cat's pick order).
        let t = routing.tokens();
        let k = routing.k();
        let remapped: Vec<i32> = (0..slots.len()).map(|j| j as i32).collect();
        let ids = Tensor::<B, 2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(remapped, [t, k]),
            device,
        );
        let routing = Routing {
            ids,
            weights: routing.weights.clone(),
            experts: layout.experts,
        };
        let xl = project(routed.clone(), &self.down); // [1, latent]
        let act = |g: Tensor<B, 2>, _u: Tensor<B, 2>| srelu(g, rt.srelu_clamp);
        routed_experts(layout, &dense, xl, &routing, &act)
    }

    /// The MTP block's MoE: no shortcut, both paths read `x`.
    pub fn forward(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        x: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        self.forward_split(rt, ckpt, x, x, device)
    }
}

/// The dense squared-ReLU FFN (`ffn.ffn.*`, FP8-block).
#[derive(Debug, Clone)]
pub struct DenseFfnW<B: Backend> {
    pub w1: Tensor<B, 2>, // [hidden, dim]
    pub w2: Tensor<B, 2>, // [dim, hidden]
}

impl<B: Backend> DenseFfnW<B> {
    pub fn forward(&self, rt: &Runtime, x: &Tensor<B, 2>) -> Tensor<B, 2> {
        let h = srelu(project(x.clone(), &self.w1), rt.srelu_clamp);
        project(h, &self.w2)
    }
}

/// Load a MoE block. `prefix` is `layers.N.` or `mtp_layers.0.`; `with_shortcut` is true
/// for decoder slots (the MTP block has no shortcut reader).
pub fn load_moe<B: Backend>(
    ckpt: &Checkpoint,
    prefix: &str,
    with_shortcut: bool,
    device: &B::Device,
) -> Result<MoeW<B>, super::CheckpointError> {
    let f = |name: &str| {
        Ok(Tensor::<B, 2>::from_data(
            ckpt.tensor_f32(&format!("{prefix}{name}"))?,
            device,
        ))
    };
    let f1 = |name: &str| {
        let d = ckpt.tensor_f32(&format!("{prefix}{name}"))?;
        let n = d.shape.dims::<1>()[0];
        Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
    };
    let fp8 = |name: &str| {
        Ok(Tensor::<B, 2>::from_data(
            ckpt.fp8_dequant(
                &format!("{prefix}{name}.weight"),
                &format!("{prefix}{name}.qscale_weight"),
            )?,
            device,
        ))
    };
    Ok(MoeW {
        gate: f("gate.weight")?,
        router_biases: f1("router_biases")?,
        down: f("routed_expert_down_proj.weight")?,
        up: f("routed_expert_up_proj.weight")?,
        norm: f1("routed_expert_norm.weight")?,
        shared_w1: fp8("shared_experts.w1")?,
        shared_w2: fp8("shared_experts.w2")?,
        shortcut_reader: if with_shortcut {
            Some(f1("shortcut_moe_reader.read_logit")?)
        } else {
            None
        },
        shortcut_pre_norm: if with_shortcut {
            Some(f1("shortcut_moe_pre_norm.weight")?)
        } else {
            None
        },
        experts: Experts::Packed {
            prefix: prefix.to_owned(),
        },
        // Packed experts stay packed; the card's dense form is not built (the ~46 GB do
        // not fit one card's GDDR dequantized) — they are paged through the ring.
        dense: None,
        ring: Some(std::sync::Arc::new(std::sync::Mutex::new(ExpertRing::new(
            ring_slots(),
        )))),
        packed: None,
        host: None,
    })
}

impl<B: Backend> MoeW<B> {
    /// Test access: route through the pager ring instead of the dense form, so gates can
    /// exercise [`ExpertRing`] with dense (synthetic) experts.
    #[doc(hidden)]
    pub fn page_through_ring(&mut self) {
        self.dense = None;
        self.ring = Some(std::sync::Arc::new(std::sync::Mutex::new(ExpertRing::new(
            ring_slots(),
        ))));
    }
}

impl<B: burn_tt::storage::StorageBackend> MoeW<B> {
    /// Give this block a packed BFP4 ring of `NEMOCHONK_EXPERT_RING` slots (card backends
    /// only): two resident `[slots*ff, latent]` matrices, served read-where-they-lie.
    pub fn enable_packed_ring(&mut self, rt: &Runtime, device: &B::Device) {
        self.packed = Some(std::sync::Arc::new(std::sync::Mutex::new(
            super::packed::PackedRing::new(
                ring_slots(),
                rt.expert_hidden,
                rt.expert_latent,
                device,
            ),
        )));
    }
}

/// Load a dense FFN slot.
pub fn load_dense_ffn<B: Backend>(
    ckpt: &Checkpoint,
    layer: usize,
    device: &B::Device,
) -> Result<DenseFfnW<B>, super::CheckpointError> {
    let p = format!("layers.{layer}.ffn.ffn.");
    Ok(DenseFfnW {
        w1: Tensor::from_data(
            ckpt.fp8_dequant(&format!("{p}w1.weight"), &format!("{p}w1.qscale_weight"))?,
            device,
        ),
        w2: Tensor::from_data(
            ckpt.fp8_dequant(&format!("{p}w2.weight"), &format!("{p}w2.qscale_weight"))?,
            device,
        ),
    })
}

/// A synthetic MoE block for tests.
pub fn random_moe<B: Backend>(rt: &Runtime, with_shortcut: bool, device: &B::Device) -> MoeW<B> {
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    let r = |shape: [usize; 2]| Tensor::<B, 2>::random(shape, n, device);
    let r1 = |d: usize| Tensor::<B, 1>::random([d], n, device);
    let experts = random_experts(rt, device);
    // The card's dense form of the same experts: `gate` holds each expert's `w1`
    // transposed as its column block (`[latent, experts*hidden]`), `down` each `w2`
    // transposed as its row block (`[experts*hidden, latent]`); `up` is zero — the
    // squared-ReLU activation reads the gate product only.
    let dense = match &experts {
        Experts::Dense(v) => {
            let layout = ExpertLayout {
                experts: rt.n_experts,
                ff: rt.expert_hidden,
                zeros: Zeros::None,
            };
            let gate = Tensor::cat(
                v.iter()
                    .map(|(w1, _)| w1.clone().transpose())
                    .collect::<Vec<_>>(),
                1,
            );
            let up =
                Tensor::<B, 2>::zeros([rt.expert_latent, rt.n_experts * rt.expert_hidden], device);
            let down = Tensor::cat(
                v.iter()
                    .map(|(_, w2)| w2.clone().transpose())
                    .collect::<Vec<_>>(),
                0,
            );
            Some(Box::new((layout, DenseExperts::new(gate, up, down))))
        }
        Experts::Packed { .. } => None,
    };
    MoeW {
        gate: r([rt.n_experts, rt.dim]),
        router_biases: r1(rt.n_experts),
        down: r([rt.expert_latent, rt.dim]),
        up: r([rt.dim, rt.expert_latent]),
        norm: r1(rt.expert_latent),
        shared_w1: r([rt.expert_hidden, rt.dim]),
        shared_w2: r([rt.dim, rt.expert_hidden]),
        shortcut_reader: if with_shortcut {
            Some(r1(rt.wide_streams))
        } else {
            None
        },
        shortcut_pre_norm: if with_shortcut {
            Some(r1(rt.dim))
        } else {
            None
        },
        experts,
        dense,
        ring: None,
        packed: None,
        host: None,
    }
}

/// Synthetic experts for tests.
pub fn random_experts<B: Backend>(rt: &Runtime, device: &B::Device) -> Experts<B> {
    use burn::tensor::Distribution;
    Experts::Dense(
        (0..rt.n_experts)
            .map(|_| {
                (
                    Tensor::<B, 2>::random(
                        [rt.expert_hidden, rt.expert_latent],
                        Distribution::Normal(0.0, 0.02_f64),
                        device,
                    ),
                    Tensor::<B, 2>::random(
                        [rt.expert_latent, rt.expert_hidden],
                        Distribution::Normal(0.0, 0.02_f64),
                        device,
                    ),
                )
            })
            .collect(),
    )
}
