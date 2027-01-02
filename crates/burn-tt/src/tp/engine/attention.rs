//! [`AttentionOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::AttentionOps;
use crate::server::{
    AttentionGradient, AttentionOperands, BoundedAttention, BoundedSegment, BufferId, DeltaJobs,
    OnlineAttention, PartialsAttention, PartialsOperands, RowsAttention, Update,
};
use crate::tp::{Placed, TpEngine};
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> AttentionOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn delta_blocks(
        &mut self,
        operands: [BufferId; 8],
        update: Update,
        jobs: &DeltaJobs<tt_kernels::delta_blocks::Item>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the delta rule's token op: each card its own copy of every head.
        self.state_written(operands[0], update, "a delta rule")?;
        let (how, budget) = ((self.route, self.fidelity).into(), self.budget);
        let made = self.each("delta_blocks", |bf, s, m| {
            bf.delta_blocks(s, m.each(operands)?, update, jobs, how, budget)
        })?;
        self.rule_made(made)
    }
    fn delta_blocks_raw(
        &mut self,
        operands: [BufferId; 6],
        update: Update,
        dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        self.state_written(operands[0], update, "a raw delta rule")?;
        let (how, budget) = ((self.route, self.fidelity).into(), self.budget);
        let made = self.each("delta_blocks_raw", |bf, s, m| {
            bf.delta_blocks_raw(s, m.each(operands)?, update, dims, how, budget)
        })?;
        self.rule_made(made)
    }
    fn delta_rule(
        &mut self,
        operands: [BufferId; 6],
        update: Update,
        jobs: &DeltaJobs<tt_kernels::delta_rule::Item>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the recurrent layers are: each card its own copy of every head.
        self.state_written(operands[0], update, "a delta rule")?;
        let (how, budget) = ((self.route, self.fidelity).into(), self.budget);
        let made = self.each("delta_rule", |bf, s, m| {
            bf.delta_rule(s, m.each(operands)?, update, jobs, how, budget)
        })?;
        self.rule_made(made)
    }
    fn attention_rows(
        &mut self,
        of: AttentionOperands,
        sinks: Option<[BufferId; 2]>,
        asked: &RowsAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let (Some(kp), Some(vp)) = (self.one_part(of.k), self.one_part(of.v)) {
            return self.attention_heads(of, [kp, vp], sinks.is_some(), asked);
        }
        let (how, budget) = ((self.route, self.fidelity).into(), self.budget);
        self.rep_op("attention", |bf, s, m| {
            let of = of.renamed(|id| m.id(id))?;
            let sinks = sinks.map(|ids| m.each(ids)).transpose()?;
            bf.attention_rows(s, of, sinks, asked, how, budget)
        })
    }
    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[BoundedSegment],
        asked: &BoundedAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("bounded attention", |bf, s, m| {
            let q = m.id(q)?;
            let segments = segments
                .iter()
                .map(|&(k, v, bias)| {
                    let bias = bias
                        .map(|(b, by)| Ok::<_, TtError>((m.id(b)?, by)))
                        .transpose()?;
                    Ok((m.id(k)?, m.id(v)?, bias))
                })
                .collect::<Result<Vec<_>, TtError>>()?;
            bf.attention_bounded(s, q, &segments, asked, fidelity, budget)
        })
    }
    fn attention_online(
        &mut self,
        of: AttentionOperands,
        asked: &OnlineAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("online attention", |bf, s, m| {
            bf.attention_online(s, of.renamed(|id| m.id(id))?, asked, fidelity, budget)
        })
    }
    fn attention_gradient(
        &mut self,
        of: AttentionOperands,
        grad: BufferId,
        asked: &AttentionGradient,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the attention it is the gradient of.
        let (how, budget) = ((self.route, self.fidelity).into(), self.budget);
        let made = self.each("attention_gradient", |bf, s, m| {
            let of = of.renamed(|id| m.id(id))?;
            bf.attention_gradient(s, of, m.id(grad)?, asked, how, budget)
        })?;
        self.rule_made(made)
    }
    fn attention_partials(
        &mut self,
        of: PartialsOperands,
        asked: &PartialsAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is part of (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("attention partials", |bf, s, m| {
            bf.attention_partials(s, of.renamed(|id| m.id(id))?, asked, fidelity, budget)
        })
    }
}

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// A state that `rule` writes over must be replicated; one placed in parts is refused.
    fn state_written(&self, state: BufferId, update: Update, rule: &str) -> Result<(), TtError> {
        match (update, self.placed.get(&state)) {
            (Update::Fresh, _) | (_, Some(Placed::Rep(_))) => Ok(()),
            _ => Err(TtError::unsupported(format!(
                "tensor parallelism: {rule}'s state written in place that is not replicated"
            ))),
        }
    }

    /// The buffers that a delta rule made on each card, held as one each.
    fn rule_made(
        &mut self,
        [a, b]: [Vec<(BufferId, [usize; 2])>; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        a.into_iter()
            .zip(b)
            .map(|(a, b)| self.rep([a, b]))
            .collect()
    }
}
