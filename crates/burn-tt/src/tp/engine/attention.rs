//! [`AttentionOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::AttentionOps;
use crate::server::BufferId;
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
        in_place: bool,
        items: &[tt_kernels::delta_blocks::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the delta rule's token op: each card its own copy of every head.
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_blocks", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
                m.id(operands[6])?,
                m.id(operands[7])?,
            ];
            bf.delta_blocks(s, ops, in_place, items, out, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn delta_blocks_raw(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a raw delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_blocks_raw", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
            ];
            bf.delta_blocks_raw(s, ops, in_place, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn delta_rule(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        items: &[tt_kernels::delta_rule::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the recurrent layers are: each card its own copy of every head. A state
        // written in place must be replicated too; one placed in parts is refused.
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_rule", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
            ];
            bf.delta_rule(s, ops, in_place, items, out, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn attention_rows(
        &mut self,
        buffers: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        if let (Some(kp), Some(vp)) = (self.one_part(buffers[1]), self.one_part(buffers[2])) {
            return self.attention_heads(
                buffers,
                kp,
                vp,
                items,
                place,
                dims,
                scale,
                sinks.is_some(),
            );
        }
        self.rep_op("attention", |bf, s, m| {
            let b = [
                m.id(buffers[0])?,
                m.id(buffers[1])?,
                m.id(buffers[2])?,
                m.id(buffers[3])?,
            ];
            let k = match sinks {
                Some([x, y]) => Some([m.id(x)?, m.id(y)?]),
                None => None,
            };
            bf.attention_rows(s, b, items, place, dims, scale, route, fidelity, budget, k)
        })
    }
    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[crate::server::BoundedSegment],
        chains: &[tt_kernels::attention_bounded::Chain],
        dims: [usize; 3],
        out: [usize; 2],
        scale: f32,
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
            bf.attention_bounded(s, q, &segments, chains, dims, out, scale, fidelity, budget)
        })
    }
    fn attention_online(
        &mut self,
        buffers: [BufferId; 4],
        chains: &[tt_kernels::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("online attention", |bf, s, m| {
            let mut b = [buffers[0]; 4];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = m.id(id)?;
            }
            bf.attention_online(s, b, chains, dims, rows, scale, fidelity, budget)
        })
    }
    fn attention_partials(
        &mut self,
        buffers: [BufferId; 5],
        items: &[tt_kernels::attention::BlockItem],
        index: Option<(BufferId, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is part of (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("attention partials", |bf, s, m| {
            let mut b = [buffers[0]; 5];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = m.id(id)?;
            }
            let ix = match index {
                Some((id, bound)) => Some((m.id(id)?, bound)),
                None => None,
            };
            bf.attention_partials(s, b, items, ix, dims, layout, rows, scale, fidelity, budget)
        })
    }
}
