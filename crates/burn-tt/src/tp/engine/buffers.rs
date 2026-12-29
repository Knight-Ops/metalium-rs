//! [`BufferOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::BufferOps;
use crate::server::{BlockArg, BufferId};
use crate::tp::probes::REUSE_AT_ONCE;
use crate::tp::reserve::Owner;
use crate::tp::{Pending, Placed, Rows, TpEngine};
use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl<T: Transport> BufferOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload(s, v, rows, cols).map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bfp(
        &mut self,
        v: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bfp(s, v, rows, cols, format)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.metadata(s, bits, dims, elem).map(|i| (i, dims))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bf16(s, bits, rows, cols)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bits(s, v, rows, cols, elem)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download(self.mesh.card(0), ids[0])
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bits(self.mesh.card(0), ids[0])
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bf16(self.mesh.card(0), ids[0])
    }
    fn free(&mut self, id: BufferId) {
        let Some(p) = self.placed.remove(&id) else {
            return;
        };
        let card_ids: Vec<(usize, BufferId)> = match &p {
            Placed::Rep(ids)
            | Placed::Pending(Pending { ids, .. })
            | Placed::Rows(Rows { ids, .. }) => {
                vec![(0, ids[0]), (1, ids[1])]
            }
            // A card's parts share its one tensor.
            Placed::Parts(parts) => (0..2)
                .filter_map(|c| parts.cards[c].first().map(|part| (c, part.id)))
                .collect(),
            Placed::RowParts(r) => vec![(0, r.ids[0]), (1, r.ids[1])],
            Placed::Halves(h) => vec![(0, h.ids[0]), (1, h.ids[1])],
            Placed::Experts(x) => vec![(0, x.ids[0]), (1, x.ids[1])],
            Placed::Local(l) => vec![(0, l.ids[0]), (1, l.ids[1])],
        };
        for (c, i) in card_ids {
            self.bufs[c].free(self.mesh.card(c), i);
        }
        // The ids' local forms go with them.
        let keys: Vec<_> = self
            .local_ids
            .keys()
            .filter(|k| k.0 == id)
            .copied()
            .collect();
        for k in keys {
            if let Some(local) = self.local_ids.remove(&k) {
                for (c, i) in local.into_iter().enumerate() {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
        }
        if let Some(g) = self.gathers.remove(&id) {
            // Free for exchange `exchanges + 2` on (module docs); a kept trace's stays its own.
            let owner = match g.trace {
                Some(k) if self.traces.contains_key(&k) || self.capturing == Some(k) => {
                    Owner::Trace(k)
                }
                _ => Owner::Eager,
            };
            let ready = match REUSE_AT_ONCE.load(std::sync::atomic::Ordering::Relaxed) {
                true => self.exchanges,
                false => self.exchanges + 1,
            };
            self.reserves[g.reserve].give(g.t0, g.n, ready, owner);
        }
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_float(s, i, bf16))
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id)]) {
            return self.local_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16));
        }
        if let Some(r) = self.split_cast(a, bf16)? {
            return Ok(r);
        }
        self.rep_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16))
    }
    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("cast", |b, s, m| b.cast_f16(s, m.id(id)?, to_f16))
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("zeros", |bf, s, _| bf.zeros(s, dims, elem, bf16))
    }
    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("random", |bf, s, _| bf.random(s, dims, draw, base))
    }
}
