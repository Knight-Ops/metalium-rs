//! [`PlacementOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::{BufferOps, PlacementOps};
use crate::server::BufferId;
use crate::tp::layout::{check_units, deal_units};
use crate::tp::place::expert_extent;
use crate::tp::probes::PERTURB;
use crate::tp::{intern, Experts, Pending, Placed, TpEngine};
use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl<T: Transport> PlacementOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn place_split(
        &mut self,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        let perturb = PERTURB.swap(false, std::sync::atomic::Ordering::Relaxed);
        match dim {
            // A row-parallel projection (`o`, `down`): dealt by its `K` rows (the Megatron
            // layout).
            0 => self.place_rows(id, segments, perturb),
            1 => {
                check_units(segments)?;
                self.place_parts(id, segments, perturb)
            }
            _ => Err(TtError::unsupported(format!(
                "tensor parallelism: a weight split along dimension {dim} (its rows, 0, or its \
                 columns, 1)"
            ))),
        }
    }
    fn place_experts(&mut self, id: BufferId, dim: usize, experts: usize) -> Result<(), TtError> {
        self.place_by_expert(id, dim, experts)
    }
    fn place_heads(&mut self, id: BufferId, unit: usize) -> Result<(), TtError> {
        let cols = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => self.bufs[0].operand(ids[0])?.cols,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let segment = [(cols, unit)];
        check_units(&segment)?;
        // One head: nothing to share, the state stays on both cards whole.
        if (0..2).any(|c| deal_units(&segment, c).is_empty()) {
            return Ok(());
        }
        self.place_parts(id, &segment, false)
    }
    fn store_experts(
        &mut self,
        v: &[f32],
        [rows, cols]: [usize; 2],
        dim: usize,
        experts: usize,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<BufferId, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Deal);
        let extent = expert_extent([rows, cols], dim, experts)?;
        let half = extent / 2;
        let mut ids = [BufferId::MAX; 2];
        for c in 0..2 {
            // Card `c`'s half: rows `c half..` (dimension 0) or columns `c half..` of each row,
            // packed where it lies; only an F32 column half is copied out first.
            let s = self.mesh.card(c);
            let made = match (dim, format) {
                (0, Some(f)) => {
                    self.bufs[c].upload_bfp(s, &v[c * half * cols..][..half * cols], half, cols, f)
                }
                (0, None) => {
                    self.bufs[c].upload(s, &v[c * half * cols..][..half * cols], half, cols)
                }
                (_, Some(f)) => self.bufs[c].upload_bfp_part(s, v, [cols, c * half], rows, half, f),
                (_, None) => {
                    let part: Vec<f32> = {
                        let _copy = crate::startup::span(crate::startup::Stage::HostCopy);
                        (0..rows)
                            .flat_map(|r| v[r * cols + c * half..][..half].iter().copied())
                            .collect()
                    };
                    self.bufs[c].upload(s, &part, rows, half)
                }
            };
            match made {
                Ok(id) => ids[c] = id,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), ids[0]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(self.name(Placed::Experts(Experts {
            dim,
            rows,
            cols,
            held: experts / 2,
            ids,
        })))
    }
    fn cast_bfp(
        &mut self,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bfp(s, i, format))
    }
    fn cast_bf16_storage(
        &mut self,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bf16_storage(s, i, store))
    }
    fn sum_cards(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let Some(Placed::Local(l)) = self.placed.get(&a).cloned() else {
            return Err(TtError::unsupported(
                "tensor parallelism: the cards' sum of a tensor that is not each card's own",
            ));
        };
        let t0 = self.bufs[0].operand(l.ids[0])?;
        let (m, n) = (t0.rows, t0.cols);
        if t0.elem != Elem::F32 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: the cards' sum of {:?} partials (F32 only)",
                t0.elem
            )));
        }
        // Each card's partial crosses as one run of its tiles: viewed as `[32, w]`
        // (`DramTensor::tiles_view`), copied into its block of a one-row destination the exchange
        // completes, then each card adds the two blocks, card 0's first
        // (`Session::halves_sum_as`: F32 on the SFPU, correctly rounded, so element by element
        // wherever a tile sits), the sum seen again as `[m, n]`. One exchange whatever `m`, its
        // descriptors the run's bytes'.
        let w = m.div_ceil(32) * n.div_ceil(32) * 32;
        let made = intern(format!("the cards' {m}x{n} partials"));
        let (id, whole) = self.destination(32, 2 * w, Elem::F32)?;
        let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
            for c in 0..2 {
                let src = self.bufs[c]
                    .operand(l.ids[c])?
                    .tiles_view(32, w)
                    .map_err(TtError::from)?;
                let into = whole[c].run_view(c * w, 32, w).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .copy_into(&src, &into)
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols: [vec![(0, w)], vec![(w, w)]],
                    made,
                }),
            );
            self.gather_for(id, "the cards' sum")?;
            let sums = self.each("the cards' sum", |bf, s, mp| {
                let t = bf.operand(mp.id(id)?)?;
                let sum = s
                    .halves_sum_as(&t, [0, w], w, Elem::F32)
                    .and_then(|sum| sum.into_tiles(m, n))
                    .map_err(TtError::from)?;
                Ok(bf.insert_any(sum))
            })?;
            self.rep(sums)
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        result
    }
}
