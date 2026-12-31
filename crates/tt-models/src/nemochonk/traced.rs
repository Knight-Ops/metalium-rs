//! Traced decode for the NemoChonk decoder: the step captured once as a trace over the
//! flattened decode state ([`SharedStateTraces`]), replayed per token with the token id,
//! its position and the attention prefix mask going in and the logits coming out
//! (`docs/guide/traced-execution.md`).
//!
//! The state is the `NemoState`'s tensors in a fixed order — the wide-residual streams,
//! then per block its GDP recurrence (`hist_q`, `hist_k`, `hist_v`, `s`) or its attention
//! KV buffer and indexer keys — each owning its buffer, F32. A capture runs
//! [`NemoModel::traced_step`] once over a state of `max_len` positions; its replays write
//! the state back in place on the card, so no state crosses the host. The position and the
//! valid-prefix mask are trace inputs (`TraceStep`), so **one capture serves every length** up
//! to `max_len`: the KV and indexer rows are written by the card's row scatter at the runtime
//! position, attention reads the fixed `0..max_len` buffer, and a `0`/`-1e30` mask cuts it to
//! the current prefix.
//!
//! Every routed pick is gathered from host memory on the card (`GATHER_HOST`, ADR 0012), so
//! the readback-free path serves the real checkpoint as well as the tiny probe model.
//! `SegmentedNemo` remains the segmented fallback.

use burn::tensor::{Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, SharedStateTraces, TtBackend, TtDevice, TtError, TtTensor};

use super::dsa::{AttnState, IndexerState};
use super::gdp::GdpState;
use super::model::{BlockState, NemoModel, NemoState, TraceStep};
use super::residual::WideResidual;

/// The decode state flattened to the tensors a trace set holds, in a fixed order.
fn flatten(st: &NemoState<TtBackend>) -> Vec<TtTensor> {
    let tt = |t: &Tensor<TtBackend, 2>| t.clone().into_primitive().tensor();
    let mut out = vec![tt(&st.wide.streams)];
    for b in &st.blocks {
        match b {
            BlockState::Empty => {}
            BlockState::Gdp(g) => {
                out.push(tt(&g.hist_q));
                out.push(tt(&g.hist_k));
                out.push(tt(&g.hist_v));
                out.push(tt(&g.s));
            }
            BlockState::Attn(a, i) => {
                out.push(tt(&a.kv));
                out.push(tt(&i.keys));
            }
        }
    }
    out
}

/// Rebuild a `NemoState` over the state tensors `handles` (the trace set's own), with every
/// cache holding `rows` rows so far. The wide connection logits are set per block by the
/// step itself.
fn unflatten(
    model: &NemoModel<TtBackend>,
    handles: &[TtTensor],
    rows: usize,
) -> NemoState<TtBackend> {
    let mut it = handles.iter();
    let wide = WideResidual {
        streams: burn::tensor::Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(
            it.next().expect("streams").clone(),
        )),
        read_logit: Tensor::zeros([model.rt.wide_streams], &model.embed.device()),
        write_logit: Tensor::zeros([model.rt.wide_streams], &model.embed.device()),
        retention_logit: Tensor::zeros([model.rt.wide_streams], &model.embed.device()),
        max_forget: model.rt.max_forget,
    };
    let mut blocks = Vec::with_capacity(model.plan.len());
    for slot in model.plan.slots() {
        let two = |it: &mut std::slice::Iter<'_, TtTensor>| {
            let t = |h: &TtTensor| {
                Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(h.clone()))
            };
            (t(it.next().expect("state")), t(it.next().expect("state")))
        };
        blocks.push(match slot.mixer() {
            Some(super::inventory::SlotKind::Gdp) => {
                let (hist_q, hist_k) = two(&mut it);
                let (hist_v, s) = two(&mut it);
                BlockState::Gdp(GdpState {
                    hist_q,
                    hist_k,
                    hist_v,
                    s,
                })
            }
            Some(super::inventory::SlotKind::Attn { .. }) => {
                let (kv, keys) = two(&mut it);
                BlockState::Attn(
                    AttnState::from_buffer(kv, rows),
                    IndexerState::from_buffer(keys, rows),
                )
            }
            _ => BlockState::Empty,
        });
    }
    NemoState {
        pos: rows,
        blocks,
        wide,
    }
}

/// A NemoChonk decoder whose step is one captured trace over one shared state on the card.
/// The trace takes the token id, its position and the attention prefix mask as inputs, so it
/// serves every length up to the state's capacity.
pub struct TracedNemo {
    pub model: NemoModel<TtBackend>,
    set: SharedStateTraces<usize>,
    /// The same handles as `set.state()`, to rebuild the state for a capture.
    state: Vec<TtTensor>,
    max_len: usize,
    device: TtDevice,
}

impl TracedNemo {
    /// `model` on `device`, with a fresh state of `max_len` positions, no trace yet.
    pub fn new(
        model: NemoModel<TtBackend>,
        max_len: usize,
        device: &TtDevice,
    ) -> Result<Self, TtError> {
        assert!(max_len >= 1, "a traced state needs at least one position");
        let st = model.new_state_with(device, max_len);
        let state = flatten(&st);
        let set = SharedStateTraces::<usize>::new(state.clone())?;
        Ok(Self {
            model,
            set,
            state,
            max_len,
            device: *device,
        })
    }

    /// Capture the step over a state of `max_len` positions, running `token` through once.
    /// The trace's inputs are the token id `[1, 1]`, the position `[1, 1]` and the valid-prefix
    /// mask `[1, max_len]`; its output is the logits `[1, vocab]`. One capture serves every
    /// length `1..=max_len` (see [`TracedNemo::step`]).
    pub fn capture(&mut self, token: &Tensor<TtBackend, 2, Int>) -> Result<(), TtError> {
        let max_len = self.max_len;
        let state = self.state.clone();
        let model = &self.model;
        let tok: TtTensor = token.clone().into_primitive();
        let tok_b = token.clone();
        let pos = Tensor::<TtBackend, 2, Int>::from_data(
            TensorData::new(vec![0i64], [1, 1]),
            &self.device,
        );
        let pos_in: TtTensor = pos.clone().into_primitive();
        let mut valid_vals = vec![-1e30f32; max_len];
        valid_vals[0] = 0.0;
        let valid = Tensor::<TtBackend, 2>::from_data(
            TensorData::new(valid_vals, [1, max_len]),
            &self.device,
        );
        let valid_in: TtTensor = valid.clone().into_primitive().tensor();
        self.set.capture(0, &[&tok, &pos_in, &valid_in], move || {
            let mut st = unflatten(model, &state, 1);
            let step = TraceStep {
                pos: pos.clone(),
                valid: valid.clone(),
                capacity: max_len,
            };
            let (_h, l) = model.traced_step(&mut st, &tok_b, &step);
            (vec![l.into_primitive().tensor()], flatten(&st))
        })?;
        Ok(())
    }

    /// Replay the captured step for `len` positions (`1..=max_len`) with `token`: its logits,
    /// read back. The card writes the new KV/indexer rows at `len - 1` and masks attention to
    /// positions `0..len`.
    pub fn step(&self, tok: u32, len: usize) -> Result<Vec<f32>, TtError> {
        assert!(len >= 1 && len <= self.max_len);
        let tr = self
            .set
            .get(0)
            .ok_or_else(|| TtError::Device("no step trace captured".into()))?;
        let mut valid = vec![-1e30f32; self.max_len];
        for v in valid.iter_mut().take(len) {
            *v = 0.0;
        }
        let out = tr.run(vec![
            InputPayload::Bits(vec![tok]),
            InputPayload::Bits(vec![(len - 1) as u32]),
            InputPayload::F32(valid),
        ])?;
        match out.into_iter().next() {
            Some(burn_tt::OutputPayload::F32(v)) => Ok(v),
            other => Err(TtError::Device(format!(
                "the step's output is not F32 logits: {other:?}"
            ))),
        }
    }

    /// Overwrite the shared state with a fresh one (all caches empty), on the card: the
    /// capture ran its step once, so what it left in the state is not a sequence's.
    pub fn reset(&self) -> Result<(), TtError> {
        let fresh = flatten(&self.model.new_state_with(&self.device, self.max_len));
        self.set.write_state(&fresh)
    }

    /// The trace set, e.g. for `footprint`.
    pub fn traces(&self) -> &SharedStateTraces<usize> {
        &self.set
    }
}
/// One segment of the decode step, captured per length: a run of whole blocks, a MoE
/// block's mixer+routing (its ids/weights/routed/shared are the segment's outputs, read
/// back to the host between segments), a MoE block's serve (its inputs), or the head.
#[derive(Clone, Copy, Debug)]
enum Seg {
    Blocks { first: usize, last: usize },
    MoeRoute { block: usize },
    MoeServe { block: usize },
    Head,
}

/// The segment plan of one step: runs of non-MoE blocks between the MoE blocks (each MoE
/// block split into route and serve), then the head. Segment 0 also embeds the token.
fn plan_segments(model: &NemoModel<TtBackend>) -> Vec<Seg> {
    // A slot with neither mixer nor FFN runs no ops; a segment of only those is an empty
    // trace, which a capture refuses. Such slots join the neighbouring run (their
    // `run_block` is a no-op).
    let empty = |i: usize| model.blocks[i].mixer.is_none() && model.blocks[i].ffn.is_none();
    let mut segs = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_has_work = false;
    for (i, b) in model.blocks.iter().enumerate() {
        let is_moe = matches!(b.ffn, Some(super::model::Ffn::Moe(_)));
        if is_moe {
            if let Some(first) = run_start.take() {
                if run_has_work {
                    segs.push(Seg::Blocks { first, last: i - 1 });
                }
            }
            run_has_work = false;
            segs.push(Seg::MoeRoute { block: i });
            segs.push(Seg::MoeServe { block: i });
        } else {
            run_start.get_or_insert(i);
            run_has_work |= !empty(i);
        }
    }
    if let Some(first) = run_start.take() {
        if run_has_work {
            segs.push(Seg::Blocks {
                first,
                last: model.blocks.len() - 1,
            });
        }
    }
    segs.push(Seg::Head);
    segs
}

/// A NemoChonk decoder whose paged MoE forces a host read-back per MoE layer, served as
/// segment-wise traces: each segment at each length is captured once into one
/// [`SharedStateTraces`] set over the flattened state (whose tail holds each MoE layer's
/// packed ring matrices, [`super::packed::PackedRing`]), and a token replays the segments in
/// order, the host assigning and loading expert slots between a route and its serve.
pub struct SegmentedNemo {
    pub model: NemoModel<TtBackend>,
    set: SharedStateTraces<(usize, usize)>,
    /// The same handles as `set.state()`.
    state: Vec<TtTensor>,
    segs: Vec<Seg>,
    /// Per MoE block (block order), its packed ring: the two BFP4 matrices are stable
    /// resident buffers outside the trace state (captures read them like weights; the
    /// host writes slot blocks in place between segments).
    rings: Vec<(usize, super::packed::PackedRing<TtBackend>)>,
    max_len: usize,
    device: TtDevice,
    /// Input tensors of each MoE serve segment: `(pick_slots, weights, routed, shared)`.
    serve_inputs: Vec<(TtTensor, TtTensor, TtTensor, TtTensor)>,
    token_input: TtTensor,
    /// Where the ring tail of the state begins.
    state_front_len: usize,
    /// Route outputs read back, waiting for their serve segment:
    /// block -> (pick slots, weights, routed, shared).
    pending: std::collections::HashMap<usize, PendingServe>,
}

/// A route's outputs read back to the host, waiting for its serve segment:
/// `(pick slots, weights, routed, shared)`.
type PendingServe = (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// `flatten(st)` plus the ring tail `tail` (the trace set's state has that tail).
fn with_tail(st: &NemoState<TtBackend>, tail: &[TtTensor]) -> Vec<TtTensor> {
    let mut v = flatten(st);
    v.extend_from_slice(tail);
    v
}

/// Rebuild the state over `handles`.
fn unflatten_seg(
    model: &NemoModel<TtBackend>,
    handles: &[TtTensor],
    rows: usize,
) -> NemoState<TtBackend> {
    let mut st = unflatten(model, handles, rows);
    st.pos = rows;
    st
}

impl SegmentedNemo {
    /// `model` with every MoE block's packed ring resident (the two big BFP4 matrices,
    /// stable buffers in the shared state's tail), and no traces yet.
    pub fn new(
        model: NemoModel<TtBackend>,
        max_len: usize,
        device: &TtDevice,
    ) -> Result<Self, TtError> {
        let st = model.new_state_with(device, max_len);
        let state = flatten(&st);
        let mut rings = Vec::new();
        for (i, b) in model.blocks.iter().enumerate() {
            if matches!(b.ffn, Some(super::model::Ffn::Moe(_))) {
                rings.push((
                    i,
                    super::packed::PackedRing::new(
                        super::moe::ring_slots(),
                        model.rt.expert_hidden,
                        model.rt.expert_latent,
                        device,
                    ),
                ));
            }
        }
        let set = SharedStateTraces::<(usize, usize)>::new(state.clone())?;
        let segs = plan_segments(&model);
        let token_input = Tensor::<TtBackend, 2, Int>::from_data(
            burn::tensor::TensorData::new(vec![0i64], [1, 1]),
            device,
        )
        .into_primitive();
        let k = model.rt.experts_per_tok;
        let d = model.rt.dim;
        let mk_f = |shape: [usize; 2]| -> TtTensor {
            Tensor::<TtBackend, 2>::from_data(
                burn::tensor::TensorData::new(vec![0f32; shape[0] * shape[1]], shape),
                device,
            )
            .into_primitive()
            .tensor()
        };
        let mk_i = |shape: [usize; 2]| -> TtTensor {
            Tensor::<TtBackend, 2, Int>::from_data(
                burn::tensor::TensorData::new(vec![0i64; shape[0] * shape[1]], shape),
                device,
            )
            .into_primitive()
        };
        let serve_inputs = segs
            .iter()
            .filter(|s| matches!(s, Seg::MoeServe { .. }))
            .map(|_| (mk_i([1, k]), mk_f([1, k]), mk_f([1, d]), mk_f([1, d])))
            .collect();
        let state_front_len = state.len();
        Ok(Self {
            model,
            set,
            state,
            segs,
            rings,
            max_len,
            device: *device,
            serve_inputs,
            token_input,
            state_front_len,
            pending: Default::default(),
        })
    }

    /// Assign the picks `ids_v` of MoE `block` ring slots and load the misses into the
    /// ring's state slot buffers (on the card, in place, via the shared state).
    /// Assign the picks `ids_v` of MoE `block`'s packed ring slots, dequantize the
    /// misses on the host, pack them to BFP4 tile bytes, and write the slot blocks in
    /// place into the ring matrices (whole tile rows, via [`burn_tt::rows_from_host`]):
    /// the state's handles stay the captures' own, so a replay sees the new blocks.
    fn load_into_state(&mut self, block: usize, ids_v: &[usize]) -> Result<Vec<usize>, TtError> {
        use rayon::prelude::*;
        let ri = self
            .rings
            .iter()
            .position(|(b, _)| *b == block)
            .expect("moe block registered");
        let (slots, missing) = self.rings[ri]
            .1
            .assign(ids_v)
            .ok_or_else(|| TtError::Device("more picks than ring slots".into()))?;
        let Some(super::model::Ffn::Moe(w)) = &self.model.blocks[block].ffn else {
            unreachable!("not a MoE block")
        };
        let ff = self.model.rt.expert_hidden;
        let latent = self.model.rt.expert_latent;
        let packed: Vec<(usize, usize, Vec<u8>, Vec<u8>)> = match super::moe::misses_packed_bytes(
            &self.model.rt,
            &w.experts,
            self.model.ckpt.as_ref(),
            &missing,
        ) {
            Some(p) => p,
            None => w
                .load_misses_host(&self.model.rt, self.model.ckpt.as_ref(), &missing)
                .par_iter()
                .map(|(j, e, g, d)| {
                    (
                        *j,
                        *e,
                        super::packed::pack_bfp4_slots(
                            &super::packed::transpose_f32(g, ff, latent),
                            latent,
                            ff,
                        ),
                        super::packed::pack_bfp4_slots(d, ff, latent),
                    )
                })
                .collect(),
        };
        let w_slots: Vec<usize> = packed.iter().map(|(j, ..)| slots[*j]).collect();
        let w_gate: Vec<Vec<u8>> = packed.iter().map(|(.., gb, _)| gb.clone()).collect();
        let w_down: Vec<Vec<u8>> = packed.iter().map(|(.., db)| db.clone()).collect();
        self.rings[ri].1.write_slots(&w_slots, &w_gate, &w_down)?;
        for (j, e, ..) in &packed {
            self.rings[ri].1.ids[slots[*j]] = *e;
        }
        Ok(slots)
    }

    /// Capture every segment at length `len`, running one token (`tok`) through the
    /// segments in order with the host assigning/loading expert slots between a route and
    /// its serve — the same loop a replay runs.
    pub fn capture(&mut self, len: usize, tok: u32) -> Result<(), TtError> {
        assert!(len >= 1 && len <= self.max_len);
        let pos = len - 1;
        if super::config::Env::get().seg_trace {
            eprintln!("capture len {len}: {} segments", self.segs.len());
            for (i, s) in self.segs.iter().enumerate() {
                eprintln!("  seg {i}: {s:?}");
            }
        }
        for si in 0..self.segs.len() {
            let seg = self.segs[si];
            if super::config::Env::get().seg_trace {
                eprintln!("capturing seg {si}: {seg:?} at len {len}");
            }
            match seg {
                Seg::Blocks { first, last } => {
                    let state = self.state.clone();
                    let model = &self.model;
                    let tok_in = self.token_input.clone();
                    let tok_in_c = tok_in.clone();
                    let inputs: Vec<&TtTensor> = vec![&tok_in_c];
                    let (first, last) = (first, last);
                    let front = self.state_front_len;
                    self.set.capture((si, len), &inputs, move || {
                        let tail = state[front..].to_vec();
                        let mut st = unflatten_seg(model, &state, pos);
                        if si == 0 {
                            // embed the token read from the input
                            let t = Tensor::<TtBackend, 2, Int>::from_primitive(tok_in.clone());
                            let emb = model
                                .embed
                                .clone()
                                .select(0, t.reshape([1]))
                                .squeeze_dim::<1>(0)
                                .cast(burn::tensor::DType::F32);
                            st.wide.init_embedding(emb);
                        }
                        for i in first..=last {
                            model.run_block(&mut st, i, pos, len);
                        }
                        (Vec::new(), with_tail(&st, &tail))
                    })?;
                }
                Seg::MoeRoute { block } => {
                    let state = self.state.clone();
                    let model = &self.model;
                    let tok_in = self.token_input.clone();
                    let tok_in_c = tok_in.clone();
                    let inputs: Vec<&TtTensor> = vec![&tok_in_c];
                    let front = self.state_front_len;
                    self.set.capture((si, len), &inputs, move || {
                        let tail = state[front..].to_vec();
                        let mut st = unflatten_seg(model, &state, pos);
                        if si == 0 {
                            let t = Tensor::<TtBackend, 2, Int>::from_primitive(tok_in.clone());
                            let emb = model
                                .embed
                                .clone()
                                .select(0, t.reshape([1]))
                                .squeeze_dim::<1>(0)
                                .cast(burn::tensor::DType::F32);
                            st.wide.init_embedding(emb);
                        }
                        model.run_block_mixer(&mut st, block, pos, len);
                        let (routed, shared, routing) = model
                            .run_block_ffn_route(&mut st, block)
                            .expect("a MoE block routes");
                        (
                            vec![
                                routing.ids.clone().into_primitive(),
                                routing.weights.into_primitive().tensor(),
                                routed.into_primitive().tensor(),
                                shared.into_primitive().tensor(),
                            ],
                            with_tail(&st, &tail),
                        )
                    })?;
                    // Read the ids this capture routed and load the ring, as a replay does.
                    let tr = self.set.get((si, len)).expect("just captured");
                    let out = tr.run(vec![InputPayload::Bits(vec![tok])])?;
                    let ids_v: Vec<usize> = match &out[0] {
                        burn_tt::OutputPayload::Bits(v) => v.iter().map(|&x| x as usize).collect(),
                        other @ burn_tt::OutputPayload::F32(_) => {
                            return Err(TtError::Device(format!("ids {other:?}")))
                        }
                    };
                    // With host-resident experts the card gathers each pick by its
                    // routing id; there is no GDDR ring to load.
                    let host_resident = matches!(
                        &self.model.blocks[block].ffn,
                        Some(super::model::Ffn::Moe(w)) if w.host.is_some()
                    );
                    if !host_resident {
                        self.load_into_state(block, &ids_v)?;
                    }
                }
                Seg::MoeServe { block } => {
                    let state = self.state.clone();
                    let model = &self.model;
                    let (gate_h, down_h) = {
                        let ring = &self
                            .rings
                            .iter()
                            .find(|(b, _)| *b == block)
                            .expect("moe block")
                            .1;
                        (
                            ring.gate.clone().into_primitive(),
                            ring.down.clone().into_primitive(),
                        )
                    };
                    let n_serve_before = self.segs[..si]
                        .iter()
                        .filter(|s| matches!(s, Seg::MoeServe { .. }))
                        .count();
                    let inputs4 = self.serve_inputs[n_serve_before].clone();
                    let inputs4_c = inputs4.clone();
                    let inputs: Vec<&TtTensor> =
                        [&inputs4_c.0, &inputs4_c.1, &inputs4_c.2, &inputs4_c.3].to_vec();
                    let block_ = block;
                    let front = self.state_front_len;
                    self.set.capture((si, len), &inputs, move || {
                        let tail = state[front..].to_vec();
                        let mut st = unflatten_seg(model, &state, pos);
                        let (pick_slots, weights, routed, shared) = (
                            Tensor::<TtBackend, 2, Int>::from_primitive(inputs4.0.clone()),
                            Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                                inputs4.1.clone(),
                            )),
                            Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                                inputs4.2.clone(),
                            )),
                            Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                                inputs4.3.clone(),
                            )),
                        );
                        if let Some(super::model::Ffn::Moe(w)) = &model.blocks[block_].ffn {
                            // The packed ring's two matrices are stable resident buffers:
                            // both products are routed over `pick_slots`' blocks of them —
                            // column blocks of `gate`, row blocks of `down` — so a
                            // replay serves new picks. With host-resident experts the
                            // pick ids themselves select the host blocks.
                            let gate = Tensor::<TtBackend, 2>::from_primitive(gate_h.clone());
                            let down = Tensor::<TtBackend, 2>::from_primitive(down_h.clone());
                            let y = match &w.host {
                                Some(host) => {
                                    let host = super::packed::HostServe {
                                        gate: &gate,
                                        down: &down,
                                        gate_weight: host.gate.weight(),
                                        down_weight: host.down.weight(),
                                    };
                                    super::packed::serve_packed_host(
                                        &model.rt,
                                        &w.down,
                                        &host,
                                        &pick_slots,
                                        &weights,
                                        &routed,
                                    )
                                    .expect("serve host")
                                }
                                None => super::packed::serve_packed(
                                    &model.rt,
                                    &w.down,
                                    &gate,
                                    &down,
                                    &pick_slots,
                                    &weights,
                                    &routed,
                                )
                                .expect("serve"),
                            };
                            let out = w.finish(&model.rt, y, &shared);
                            let conn = model.blocks[block_].ffn_conn.as_ref().expect("conn");
                            st.wide.write_logit = conn.write.clone();
                            st.wide.retention_logit = conn.retention.clone();
                            st.wide.write(out.squeeze_dim::<1>(0));
                        }
                        (Vec::new(), with_tail(&st, &tail))
                    })?;
                }
                Seg::Head => {
                    let state = self.state.clone();
                    let model = &self.model;
                    let front = self.state_front_len;
                    let tok_in = self.token_input.clone();
                    let tok_in_c = tok_in.clone();
                    let inputs: Vec<&TtTensor> = vec![&tok_in_c];
                    self.set.capture((si, len), &inputs, move || {
                        let tail = state[front..].to_vec();
                        let _ = &tok_in;
                        let st = unflatten_seg(model, &state, pos);
                        let hidden = st.wide.readout(&model.wide_readout).unsqueeze::<2>();
                        let logits = model.logits(hidden);
                        (
                            vec![logits.into_primitive().tensor()],
                            with_tail(&st, &tail),
                        )
                    })?;
                }
            }
            if super::config::Env::get().seg_trace {
                let fp = self.set.get((si, len)).map(|t| {
                    t.footprint().map_or((0, 0), |us| {
                        us.iter()
                            .filter_map(|u| u.as_ref())
                            .map(|u| (u.gddr_bytes, u.cache_held_bytes))
                            .fold((0u64, 0u64), |(g, c), (ug, uc)| (g + ug, c.max(uc)))
                    })
                });
                eprintln!(
                    "  after seg {si} ({seg:?}): gddr {:?} trace gddr/cache {:?}",
                    burn_tt::gddr_free_probe(self.device),
                    fp
                );
            }
        }
        Ok(())
    }

    /// Replay one token at length `len` through the segments, returning the logits.
    pub fn step(&mut self, tok: u32, len: usize) -> Result<Vec<f32>, TtError> {
        let mut last_logits = None;
        let seg_trace = super::config::Env::get().seg_trace;
        for si in 0..self.segs.len() {
            let seg = self.segs[si];
            let key = (si, len);
            let started = std::time::Instant::now();
            let trace = self
                .set
                .get(key)
                .ok_or_else(|| TtError::Device(format!("no trace for {key:?}")))?;
            match seg {
                Seg::Blocks { .. } | Seg::Head => {
                    let inputs = vec![InputPayload::Bits(vec![tok])];
                    let out = trace.run(inputs)?;
                    if matches!(seg, Seg::Head) {
                        last_logits = match out.into_iter().next() {
                            Some(burn_tt::OutputPayload::F32(v)) => Some(v),
                            other => return Err(TtError::Device(format!("logits {other:?}"))),
                        };
                    }
                }
                Seg::MoeRoute { block } => {
                    let inputs = vec![InputPayload::Bits(vec![tok])];
                    let out = trace.run(inputs)?;
                    let ids_v: Vec<usize> = match &out[0] {
                        burn_tt::OutputPayload::Bits(v) => v.iter().map(|&x| x as usize).collect(),
                        other @ burn_tt::OutputPayload::F32(_) => {
                            return Err(TtError::Device(format!("ids {other:?}")))
                        }
                    };
                    let weights = match &out[1] {
                        burn_tt::OutputPayload::F32(v) => v.clone(),
                        other @ burn_tt::OutputPayload::Bits(_) => {
                            return Err(TtError::Device(format!("weights {other:?}")))
                        }
                    };
                    let routed = match &out[2] {
                        burn_tt::OutputPayload::F32(v) => v.clone(),
                        other @ burn_tt::OutputPayload::Bits(_) => {
                            return Err(TtError::Device(format!("routed {other:?}")))
                        }
                    };
                    let shared = match &out[3] {
                        burn_tt::OutputPayload::F32(v) => v.clone(),
                        other @ burn_tt::OutputPayload::Bits(_) => {
                            return Err(TtError::Device(format!("shared {other:?}")))
                        }
                    };
                    let host_resident = matches!(
                        &self.model.blocks[block].ffn,
                        Some(super::model::Ffn::Moe(w)) if w.host.is_some()
                    );
                    let pick_slots: Vec<u32> = if host_resident {
                        ids_v.iter().map(|&e| e as u32).collect()
                    } else {
                        self.load_into_state(block, &ids_v)?
                            .iter()
                            .map(|&s| s as u32)
                            .collect()
                    };
                    self.pending
                        .insert(block, (pick_slots, weights, routed, shared));
                }
                Seg::MoeServe { block } => {
                    let (pick_slots, weights, routed, shared) =
                        self.pending.remove(&block).expect("route ran first");
                    let n_serve_before = self.segs[..si]
                        .iter()
                        .filter(|s| matches!(s, Seg::MoeServe { .. }))
                        .count();
                    let _ = &self.serve_inputs[n_serve_before];
                    let inputs = vec![
                        InputPayload::Bits(pick_slots),
                        InputPayload::F32(weights),
                        InputPayload::F32(routed),
                        InputPayload::F32(shared),
                    ];
                    trace.run(inputs)?;
                }
            }
            if seg_trace {
                eprintln!(
                    "  replay len {len} seg {si} {seg:?}: {:?}",
                    started.elapsed()
                );
            }
        }
        last_logits.ok_or_else(|| TtError::Device("no head segment ran".into()))
    }

    /// Overwrite the shared state's non-ring part with a fresh one (captures write it),
    /// on the card; the ring slots keep their buffers and ids.
    pub fn reset(&self) -> Result<(), TtError> {
        let fresh = flatten(&self.model.new_state_with(&self.device, self.max_len));
        self.set.write_state(&fresh)
    }

    /// The trace set, e.g. for `footprint`.
    pub fn traces(&self) -> &SharedStateTraces<(usize, usize)> {
        &self.set
    }
}
