//! Attention, the delta rule and the short convolution.

use crate::error::TtError;
use crate::server::{
    AttentionGradient, AttentionOperands, BoundedAttention, BoundedSegment, BufferId, DeltaJobs,
    DramBuffers, OnlineAttention, PartialsAttention, PartialsOperands, RowsAttention, Update,
};
use tt_kernels::attention::{OnlineHeads, Operands, Partials, Rows, Sinks};
use tt_kernels::matmul::{Arithmetic, Fidelity};
use tt_kernels::session::Session;
use tt_kernels::tensor::DramTensor;

fn tensors(of: &AttentionOperands<DramTensor>) -> Operands<'_> {
    Operands {
        q: &of.q,
        k: &of.k,
        v: &of.v,
        mask: &of.mask,
    }
}

impl DramBuffers {
    pub fn delta_rule<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        operands: [BufferId; 6],
        update: Update,
        jobs: &DeltaJobs<tt_kernels::delta_rule::Item>,
        how: Arithmetic,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let DeltaJobs { items, out, dims } = jobs;
        let t = operands
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: [&_; 6] = std::array::from_fn(|i| &t[i]);
        let rule = tt_kernels::delta_rule::DeltaRule {
            operands: refs,
            s_out: update.over(&t[0]),
            items,
            out_dims: *out,
            dims: *dims,
            how,
        };
        let (o, fresh) = s.delta_rule_with(rule, budget).map_err(TtError::from)?;
        let mut made = vec![self.insert(o)];
        made.extend(fresh.map(|f| self.insert(f)));
        Ok(made)
    }

    pub fn delta_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        operands: [BufferId; 8],
        update: Update,
        jobs: &DeltaJobs<tt_kernels::delta_blocks::Item>,
        how: Arithmetic,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let DeltaJobs { items, out, dims } = jobs;
        let t = operands
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: [&_; 8] = std::array::from_fn(|i| &t[i]);
        let rule = tt_kernels::delta_blocks::DeltaBlocks {
            operands: refs,
            s_out: update.over(&t[0]),
            items,
            out_dims: *out,
            dims: *dims,
            how,
        };
        let (o, fresh) = s.delta_blocks_with(rule, budget).map_err(TtError::from)?;
        let mut made = vec![self.insert(o)];
        made.extend(fresh.map(|f| self.insert(f)));
        Ok(made)
    }

    pub fn delta_blocks_raw<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        operands: [BufferId; 6],
        update: Update,
        dims: [usize; 4],
        how: Arithmetic,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t = operands
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: [&_; 6] = std::array::from_fn(|i| &t[i]);
        let state = update.over(&t[0]);
        let (o, fresh) = s
            .delta_blocks_raw_with(refs, state, dims, how, budget)
            .map_err(TtError::from)?;
        let mut made = vec![self.insert(o)];
        made.extend(fresh.map(|f| self.insert(f)));
        Ok(made)
    }

    pub fn attention_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        of: AttentionOperands,
        sinks: Option<[BufferId; 2]>,
        asked: &RowsAttention,
        how: Arithmetic,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let of = self.attended(of)?;
        let sinks = match sinks {
            Some([bias, sink]) => Some((self.get(bias)?.clone(), self.get(sink)?.clone())),
            None => None,
        };
        let asked = Rows {
            of: tensors(&of),
            items: &asked.items,
            place: asked.place,
            dims: asked.dims,
            scale: asked.scale,
            how,
            sinks: sinks.as_ref().map(|(bias, sink)| Sinks { bias, sink }),
        };
        let c = s.attention_rows(&asked, budget).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn attention_gradient<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        of: AttentionOperands,
        grad: BufferId,
        asked: &AttentionGradient,
        how: Arithmetic,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let of = self.attended(of)?;
        let grad = self.get(grad)?.clone();
        let asked = tt_kernels::attention::Gradient {
            of: tensors(&of),
            grad: &grad,
            heads: &asked.heads,
            dims: asked.dims,
            causal: asked.causal,
            scale: asked.scale,
            how,
        };
        let made = s
            .attention_gradient(&asked, budget)
            .map_err(TtError::from)?;
        let made = [made.probabilities, made.scores, made.queries];
        Ok(made.map(|t| self.insert(t)).into())
    }

    /// The tensors an attention reads: BF16 keys and values (a BF16 KV cache) as they lie.
    fn attended(
        &self,
        AttentionOperands { q, k, v, mask }: AttentionOperands,
    ) -> Result<AttentionOperands<DramTensor>, TtError> {
        Ok(AttentionOperands {
            q: self.get(q)?.clone(),
            k: self.operand(k)?,
            v: self.operand(v)?,
            mask: self.get(mask)?.clone(),
        })
    }

    pub fn attention_chosen<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [q, k, v, ids, skip]: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tq, ti, ts) = (
            self.get(q)?.clone(),
            self.get(ids)?.clone(),
            self.get(skip)?.clone(),
        );
        let (tk, tv) = (self.operand(k)?, self.operand(v)?);
        // Each position's row of every query head's.
        let heads = shape.kv * shape.per;
        let rows: Vec<u32> = (0..t * heads)
            .map(|i| (i % heads * t + i / heads) as u32)
            .collect();
        let rows = s
            .metadata(&rows, [t, heads], tt_kernels::tensor::Elem::I32)
            .map_err(TtError::from)?;
        let of = tt_kernels::chosen_attention::Operands {
            q: &tq,
            k: &tk,
            v: &tv,
            ids: &ti,
            skip: &ts,
            rows: &rows,
        };
        let c = s.attention_chosen(of, &shape, fidelity, budget);
        s.free(rows).map_err(TtError::from)?;
        Ok(self.insert(c.map_err(TtError::from)?))
    }

    pub fn write_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [cache, positions, values]: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        update: Update,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tc, tv) = (self.operand(cache)?, self.operand(values)?);
        let at = self.get(positions)?.clone();
        if update == Update::InPlace {
            s.write_blocks(&tc, &at, &tv, heads, d)
                .map_err(TtError::from)?;
            return Ok((cache, [tc.rows, tc.cols]));
        }
        let copy = s.copy(&tc).map_err(TtError::from)?;
        if let Err(e) = s.write_blocks(&copy, &at, &tv, heads, d) {
            let _ = s.free(copy);
            return Err(e.into());
        }
        Ok(self.insert_any(copy))
    }

    pub fn take_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tc, ti) = (self.operand(cache)?, self.get(ids)?.clone());
        let c = s.take_blocks(&tc, &ti, d).map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    pub fn attention_online<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        of: AttentionOperands,
        asked: &OnlineAttention,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let of = self.attended(of)?;
        let c = s
            .attention_online(
                tensors(&of),
                &asked.chains,
                asked.rows,
                &OnlineHeads {
                    dims: asked.dims,
                    scale: asked.scale,
                    fidelity,
                },
                budget,
            )
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn attention_bounded<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        q: BufferId,
        segments: &[BoundedSegment],
        asked: &BoundedAttention,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let tq = self.get(q)?.clone();
        // Keys, values and bias are read as they lie, BF16 as BF16.
        let operands = segments
            .iter()
            .map(|&(k, v, bias)| {
                let bias = bias
                    .map(|(b, by)| Ok::<_, TtError>((self.operand(b)?, by)))
                    .transpose()?;
                Ok((self.operand(k)?, self.operand(v)?, bias))
            })
            .collect::<Result<Vec<_>, TtError>>()?;
        let segments: Vec<_> = operands
            .iter()
            .map(|(k, v, bias)| tt_kernels::attention_bounded::Segment {
                k,
                v,
                bias: bias.as_ref().map(|(b, by)| (b, *by)),
            })
            .collect();
        let c = s
            .attention_bounded(
                &tq,
                &segments,
                &asked.chains,
                &OnlineHeads {
                    dims: asked.dims,
                    scale: asked.scale,
                    fidelity,
                },
                asked.out,
                budget,
            )
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn attention_partials<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        PartialsOperands { of, bias, index }: PartialsOperands,
        asked: &PartialsAttention,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let of = self.attended(of)?;
        let bias = self.get(bias)?.clone();
        let index = match index {
            Some((id, bound)) => Some((self.get(id)?.clone(), bound)),
            None => None,
        };
        let asked = Partials {
            of: tensors(&of),
            bias: &bias,
            items: &asked.items,
            index: index.as_ref().map(|(t, bound)| (t, *bound)),
            dims: asked.dims,
            heads: asked.heads,
            rows: asked.rows,
            scale: asked.scale,
            fidelity,
        };
        let c = s
            .attention_partials(&asked, budget)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn causal_conv<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [x, state, taps]: [BufferId; 3],
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, ts, tw) = (
            self.get(x)?.clone(),
            self.get(state)?.clone(),
            self.get(taps)?.clone(),
        );
        let c = s
            .causal_conv_cols(&tx, x_cols, &ts, &tw, dilation, epilogue)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn conv_carry<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [x, state, index]: [BufferId; 3],
        x_cols: Option<tt_kernels::causal_conv::Cols>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, ts, ti) = (
            self.get(x)?.clone(),
            self.get(state)?.clone(),
            self.get(index)?.clone(),
        );
        let c = s.conv_carry(&tx, x_cols, &ts, &ti).map_err(TtError::from)?;
        Ok(self.insert(c))
    }
}
