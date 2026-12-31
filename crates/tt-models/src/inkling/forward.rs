//! The pass over the layer visits, shared by the growing and the fixed-shape states, the
//! embedding and the head.

use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::attention::{KvSlot, RelativeIndex};
use super::config::{InklingConfig, Visit};
use super::conv::Convs;
use super::moe::{moe_experts, route};
use super::primitives::{softcap, unit, Norm, Ones};
use super::residual::{attention_residual, Controllers, Gate};
use super::{Inkling, Layer};
use burn_tt::profile::section;

/// What every visit of a pass reads.
pub(super) struct Pass<'a, B: Backend> {
    /// The pairs of a query and a key: masks, distances and the log scale.
    pub(super) at: RelativeIndex<B>,
    /// The rows a prompt chunk's convolutions carry on; `None` where they advance to the last one.
    pub(super) carry: Option<&'a crate::short_conv::Carry<B>>,
    pub(super) ones: Ones<B>,
}

/// A visit's own state: its keys and values, and its four convolutions'.
pub(super) struct Slot<'a, B: Backend> {
    pub(super) kv: &'a mut dyn KvSlot<B>,
    pub(super) convs: &'a mut Convs<B>,
}

/// What a visit reads beside the running state.
struct Beside<'a, B: Backend> {
    /// The running state's RMS-normalised form.
    nx: &'a Tensor<B, 3>,
    /// The finished block states, normalised.
    blocks: &'a [Tensor<B, 3>],
    /// The previous pass's four messages (query, key, value, MLP) in passes after the first.
    messages: Option<&'a [Tensor<B, 3>; 4]>,
}

impl<B: Backend> Beside<'_, B> {
    /// The states a block residual mixes: the finished blocks' and `more`.
    fn states(&self, more: &[&Tensor<B, 3>]) -> Vec<Tensor<B, 3>> {
        let mut s = self.blocks.to_vec();
        s.extend(more.iter().map(|t| (*t).clone()));
        s
    }
}

/// A norm of the layer's kind, full or sliding.
fn norm_of<B: Backend>(norm: Option<&Norm<B>>) -> &Norm<B> {
    norm.expect("a layer has its kind's input norms")
}

impl<B: Backend> Layer<B> {
    /// The message gates, with the messages they let in: a looped layer's in passes after the first.
    fn gated<'a>(
        &'a self,
        beside: &Beside<'a, B>,
    ) -> Option<(&'a Controllers<B>, &'a [Tensor<B, 3>; 4])> {
        self.controllers.as_ref().zip(beside.messages)
    }

    /// The attention's query, key and value inputs: the block residual's mix, the message gates and
    /// the norms. A full layer mixes one of each, a sliding layer one for the three.
    fn attention_inputs(
        &self,
        cfg: &InklingConfig,
        full: bool,
        x: &Tensor<B, 3>,
        beside: &Beside<'_, B>,
        ones: &Ones<B>,
    ) -> [Tensor<B, 3>; 3] {
        let eps = cfg.eps;
        let u = |t: &Tensor<B, 3>| unit(t.clone(), &ones.hidden, eps);
        let gated = self.gated(beside);
        if full {
            let [q, k, v] = match &self.attn_queries {
                None => [x.clone(), x.clone(), x.clone()],
                Some(queries) => attention_residual(queries.val(), &beside.states(&[beside.nx]))
                    .try_into()
                    .expect("a mix for each of three queries"),
            };
            let [q, k, v] = match gated {
                Some((g, m)) => {
                    // Without queries the three inputs are `x`: one norm for the three gates.
                    let uq = u(&q);
                    let (uk, uv) = match &self.attn_queries {
                        None => (uq.clone(), uq.clone()),
                        Some(_) => (u(&k), u(&v)),
                    };
                    [
                        g.attn.forward(q, uq, m[0].clone(), ones, eps),
                        g.k.forward(k, uk, m[1].clone(), ones, eps),
                        g.v.forward(v, uv, m[2].clone(), ones, eps),
                    ]
                }
                None => [q, k, v],
            };
            return [
                norm_of(self.q_input_norm.as_ref()).forward(q),
                norm_of(self.k_input_norm.as_ref()).forward(k),
                norm_of(self.v_input_norm.as_ref()).forward(v),
            ];
        }
        let h = match &self.attn_query {
            None => x.clone(),
            Some(query) => {
                let states = beside.states(&[beside.nx]);
                attention_residual(query.val().unsqueeze::<2>(), &states).remove(0)
            }
        };
        let norm = norm_of(self.attn_norm.as_ref());
        match gated {
            Some((g, m)) => {
                let uh = u(&h);
                let gate = |gate: &Gate<B>, h, uh, message: &Tensor<B, 3>| {
                    norm.forward(gate.forward(h, uh, message.clone(), ones, eps))
                };
                [
                    gate(&g.attn, h.clone(), uh.clone(), &m[0]),
                    gate(&g.k, h.clone(), uh.clone(), &m[1]),
                    gate(&g.v, h, uh, &m[2]),
                ]
            }
            None => {
                let h = norm.forward(h);
                [h.clone(), h.clone(), h]
            }
        }
    }
}

impl<B: Backend> Inkling<B> {
    /// What every visit of a pass at `at` reads, its convolutions carrying `carry` on.
    pub(super) fn pass<'a>(
        &self,
        at: RelativeIndex<B>,
        carry: Option<&'a crate::short_conv::Carry<B>>,
    ) -> Pass<'a, B> {
        let ones = Ones {
            hidden: self.ones_hidden.val(),
            head: self.ones_head.val(),
        };
        Pass { at, carry, ones }
    }

    /// One layer visit: the layer's output for the running state `x` (`[1, t, hidden]`).
    fn visit(
        &self,
        layer: usize,
        x: Tensor<B, 3>,
        beside: &Beside<'_, B>,
        slot: &mut Slot<'_, B>,
        pass: &Pass<'_, B>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let l = &self.layers[layer];
        let full = cfg.is_full(layer);
        let ones = &pass.ones;
        let eps = cfg.eps;
        let dev = x.device();
        let s = section::<B>(&dev, "attn.in");
        let inputs = l.attention_inputs(cfg, full, &x, beside, ones);
        drop(s);
        let a = l.attn.forward(cfg, full, inputs, slot, pass);
        let s = section::<B>(&dev, "attn.conv");
        let a = l.attn_sconv.forward(a, &mut slot.convs.attn, pass.carry);
        drop(s);
        // The MoE's input: the residual, the block residual's mix, the message gate and the norm.
        let s = section::<B>(&dev, "mlp.in");
        let boundary = layer % cfg.block == 0;
        let residual = if boundary { a } else { x.cast(DType::F32) + a };
        let nr = unit(residual.clone(), &ones.hidden, eps);
        let states = if boundary {
            beside.states(&[beside.nx, &nr])
        } else {
            beside.states(&[&nr])
        };
        let m_in = attention_residual(l.mlp_query.val().unsqueeze::<2>(), &states).remove(0);
        let m_in = match l.gated(beside) {
            Some((g, m)) => {
                let um = unit(m_in.clone(), &ones.hidden, eps);
                g.mlp.forward(m_in, um, m[3].clone(), ones, eps)
            }
            None => m_in,
        };
        let m_in = l.mlp_norm.forward(m_in);
        let [_, t, h] = m_in.dims();
        let flat = m_in.reshape([t, h]);
        drop(s);
        let s = section::<B>(&dev, "router");
        let routing = route(cfg, &l.mlp, flat.clone());
        drop(s);
        let s = section::<B>(&dev, "experts");
        let bank = self.bank.as_deref().map(|b| (b, layer));
        let y = moe_experts(cfg, &l.mlp, bank, flat, &routing).reshape([1, t, h]);
        drop(s);
        let _s = section::<B>(&dev, "mlp.out");
        let y = l.mlp_sconv.forward(y, &mut slot.convs.mlp, pass.carry);
        residual + y
    }

    /// The message queries' mixes of the previous pass's states `from` for looped layer `layer`:
    /// query, key, value, MLP.
    fn messages(&self, layer: usize, from: &[Tensor<B, 3>]) -> [Tensor<B, 3>; 4] {
        let i = layer - self.config.loop_start;
        let rows = |q: &Option<Param<Tensor<B, 2>>>, r: usize| {
            let q = q.as_ref().expect("a model with a loop has message queries");
            q.val().narrow(0, 2 * i + r, 1)
        };
        let queries = Tensor::cat(
            vec![
                rows(&self.message_queries, 0),
                rows(&self.message_kv_queries, 0),
                rows(&self.message_kv_queries, 1),
                rows(&self.message_queries, 1),
            ],
            0,
        );
        let _s = section::<B>(&from[0].device(), "messages");
        attention_residual(queries, from)
            .try_into()
            .expect("a mix for each of four queries")
    }

    /// Every visit of `x` (embedded, `[1, t, hidden]`), each with its slot of `slots`, then the final
    /// mix and norm: `[1, t, hidden]`. Block states are kept RMS-normalised, each normalised once
    /// where it is made: every read of one normalises it.
    ///
    /// Beside it the residual stream entering each visit whose index (in [`InklingConfig::visits`]
    /// order) is in `taps`, `[1, t, hidden]`, in visit order: the target features a draft reads
    /// (SGLang's `state.partial` at `layers_to_capture`).
    pub(super) fn decode(
        &self,
        x: Tensor<B, 3>,
        slots: &mut [Slot<'_, B>],
        pass: &Pass<'_, B>,
        taps: &[usize],
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 3>>) {
        let cfg = &self.config;
        let norm = |t: &Tensor<B, 3>| unit(t.clone(), &pass.ones.hidden, cfg.eps);
        let mut h = x;
        let mut tapped = Vec::with_capacity(taps.len());
        let mut blocks: Vec<Tensor<B, 3>> = Vec::new();
        let mut pre: Option<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> = None;
        let mut messages_from: Option<Vec<Tensor<B, 3>>> = None;
        let pre_blocks = cfg.loop_start / cfg.block;
        for (index, visit) in cfg.visits().into_iter().enumerate() {
            let Visit {
                layer,
                pass: nth,
                slot,
            } = visit;
            if layer == cfg.loop_start && cfg.is_loop(layer) {
                if nth == 0 {
                    pre = Some((h.clone(), blocks.clone()));
                } else {
                    // The previous pass's block states past its first (`transformers` skips the one
                    // the pass appended at its first layer) and its output; restart from the
                    // prelude's state.
                    let mut from = blocks[pre_blocks + 1..].to_vec();
                    from.push(norm(&h));
                    messages_from = Some(from);
                    let (ph, pb) = pre.clone().expect("the prelude's state");
                    h = ph;
                    blocks = pb;
                }
            }
            let messages = messages_from
                .as_ref()
                .filter(|_| nth > 0)
                .map(|from| self.messages(layer, from));
            if taps.contains(&index) {
                tapped.push(h.clone());
            }
            let nh = {
                let _s = section::<B>(&h.device(), "norm");
                norm(&h)
            };
            let beside = Beside {
                nx: &nh,
                blocks: &blocks,
                messages: messages.as_ref(),
            };
            h = self.visit(layer, h, &beside, &mut slots[slot], pass);
            if layer % cfg.block == 0 {
                blocks.push(nh);
            }
        }
        let _s = section::<B>(&h.device(), "final");
        let mut states = blocks;
        states.push(norm(&h));
        let mixed = attention_residual(self.output_query.val().unsqueeze::<2>(), &states).remove(0);
        (self.norm.forward(mixed), tapped)
    }

    /// The logits `[1, unpadded_vocab]` of a normed row `[1, hidden]`, soft-capped.
    pub(super) fn head(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        softcap(self.unembed_rows(last), self.config.logit_softcap)
    }

    /// The output projection of rows `[n, hidden]`, `[n, unpadded_vocab]` F32, not soft-capped: the
    /// head a draft shares (`tt_models::inkling_dspark`).
    pub fn unembed_rows(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let cfg = &self.config;
        let product = |last: Tensor<B, 2>, weight: Tensor<B, 2>| {
            if weight.dtype() == DType::BF16 {
                // The BF16 table read where it lies, an F32 result (`burn_tt::matmul_wide`).
                let last = last.cast(DType::F32);
                burn_tt::matmul_wide(&last, &weight)
                    .unwrap_or_else(|| last.matmul(weight.cast(DType::F32)))
            } else {
                last.matmul(weight).cast(DType::F32)
            }
        };
        let logits = if self.unembed_parts.is_empty() {
            product(last, self.unembed.weight.val())
        } else {
            Tensor::cat(
                self.unembed_parts
                    .iter()
                    .map(|w| product(last.clone(), w.val()))
                    .collect(),
                1,
            )
        };
        if logits.dims()[1] > cfg.unpadded_vocab {
            logits.narrow(1, 0, cfg.unpadded_vocab)
        } else {
            logits
        }
    }

    /// The normed embedding rows of `tokens` (`[1, t]`), F32.
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        if self.embed_parts.is_empty() {
            return self
                .embed_norm
                .forward(self.embed.forward(tokens).cast(DType::F32));
        }
        // Each piece's rows of the tokens it holds, the others' masked to zero, summed.
        let [n, t] = tokens.dims();
        let ids = tokens.reshape([t]);
        let mut rows: Option<Tensor<B, 2>> = None;
        let mut first = 0i64;
        for part in &self.embed_parts {
            let w = part.val();
            let len = w.dims()[0] as i64;
            let local = ids.clone().sub_scalar(first);
            let inside = local
                .clone()
                .greater_equal_elem(0)
                .bool_and(local.clone().lower_elem(len));
            let got = w
                .select(0, local.clamp(0, len - 1))
                .cast(DType::F32)
                .mask_fill(
                    inside
                        .bool_not()
                        .reshape([t, 1])
                        .expand([t, self.config.hidden]),
                    0.0,
                );
            rows = Some(match rows {
                None => got,
                Some(r) => r + got,
            });
            first += len;
        }
        let x = rows.expect("a piece").reshape([n, t, self.config.hidden]);
        self.embed_norm.forward(x)
    }
}
