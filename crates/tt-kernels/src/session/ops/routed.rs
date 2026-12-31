//! Routed and grouped products: each row by the expert its route names.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// A routed product: `a` (`[1, K]` or `[1, k block 32]`) against the blocks of `b` (a whole
    /// matrix of column or row blocks) that `routes` names on the card
    /// (`tensor::RoutedProduct`, `tt_isa::dm::record::GATHER_INDEXED`;
    /// `docs/guide/mixture-of-experts.md`): a mixture-of-experts layer's `gate` or `up` (`[1, k block 32]`,
    /// block `r` from `b`'s block `ids[r]`) or its `down` (`[1, N]`, `a`'s block `r` against `b`'s
    /// block `ids[r]`), reading only the chosen blocks' weights. Each output tile's `K` chain is
    /// the plain product's over those blocks, ascending through FP32 partials, so it is the dense
    /// product's where the unchosen blocks add exact zeros. An index at or past `b`'s blocks stops
    /// the mover (`DOMAIN`) before it reads. `a`'s row is packed first (`tensor::pack_row`); each
    /// job reads the indices' tile into a slot kept out of the arena while it is planned.
    ///
    /// **Several rows** (`a` of `t` rows, `2..=tensor::ROUTED_ROWS_MAX`): row `i` of the `[t, N]`
    /// result is row `i` of `a` against the blocks of `ids`' row `row + i`, by the jobs the one-row
    /// product of that row makes, so bit for bit `t` one-row products; one op (and one op packing
    /// the rows, `tensor::pack_rows`) rather than `t` (`docs/guide/mixture-of-experts.md`).
    pub fn matmul_routed(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        routes: &tensor::Routes<'_>,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let mut outs = self.matmul_routed_many(a, &[b], routes, fidelity, out_elem)?;
        Ok(outs.pop().expect("one product's result"))
    }

    /// [`Session::matmul_routed`] of one `a` against several matrices `bs` of one shape and format
    /// (a mixture-of-experts layer's `gate` and `up`), as **one joined op**
    /// (`docs/guide/mixture-of-experts.md`): `a` packed once, each product's jobs its own
    /// (`tensor::RoutedProduct::against`), so each result is bit for bit the product alone; one
    /// result a matrix, in `bs`' order. The products are the op's ordered parts
    /// (`graph::OpDesc::parts`): none touches another's result, so they share one launch and one
    /// barrier, and one read of `a`'s packed row. Several rows as [`Session::matmul_routed`].
    pub fn matmul_routed_many(
        &mut self,
        a: &DramTensor,
        bs: &[&DramTensor],
        routes: &tensor::Routes<'_>,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<Vec<DramTensor>, TensorError> {
        self.matmul_routed_many_with_host(a, bs, routes, fidelity, out_elem, None)
    }

    /// [`Session::matmul_routed`] with `B`'s expert blocks in read-only host memory,
    /// pinned for the card (`tt_isa::dm::record::GATHER_HOST`, `tensor::HostWeight`):
    /// the card selects each expert by `routes.ids` and reads its tiles from `host`.
    /// `b` supplies geometry and format only; its GDDR bytes are never read.
    pub fn matmul_routed_host(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        routes: &tensor::Routes<'_>,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        host: tensor::HostWeight,
    ) -> Result<DramTensor, TensorError> {
        let mut outs =
            self.matmul_routed_many_with_host(a, &[b], routes, fidelity, out_elem, Some(host))?;
        Ok(outs.pop().expect("one product's result"))
    }

    fn matmul_routed_many_with_host(
        &mut self,
        a: &DramTensor,
        bs: &[&DramTensor],
        routes: &tensor::Routes<'_>,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        host: Option<tensor::HostWeight>,
    ) -> Result<Vec<DramTensor>, TensorError> {
        let b = *bs
            .first()
            .ok_or_else(|| TensorError::Shape("a routed op of no products".into()))?;
        let out = tensor::product_out(out_elem, "a routed matmul's result")?;
        let route = SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "a routed product of {:?} and {:?} operands: no gather reads them",
                a.format(),
                b.format()
            ))
        })?;
        let how = self.arithmetic(route, fidelity);
        if !matches!(
            route.packed_a(),
            None | Some(tt_isa::format::TileFormat::BF16)
        ) {
            return Err(TensorError::Shape(format!(
                "a routed product's `A` is packed as a row: FP32 or BF16, not {:?}",
                a.format()
            )));
        }
        let chosen = routes.k * routes.block;
        let (kt, nt) = match routes.mode {
            tensor::Routed::Columns => (a.cols.div_ceil(32), chosen),
            tensor::Routed::Rows => (chosen, b.cols.div_ceil(32)),
        };
        let units = self
            .spread_for_product(nt * kt)
            .min(if route.packed_b().is_some() {
                self.settings.thin_stream_count_bf16
            } else {
                self.settings.thin_stream_count
            });
        let units = units.max(1);
        // One row packed as it always was -- or its packed twin read, where the element-wise op
        // that made it wrote one ([`Session::set_packed_twins`]; an alias, which frees nothing);
        // several rows each packed in one op.
        let twin = match a.rows == 1 && tensor::column_blocks() {
            true => self
                .packed_twin(a)
                .filter(|t| t.elem == a.elem)
                .map(DramTensor::alias),
            false => None,
        };
        let packed = match twin {
            Some(twin) => twin,
            None => self
                .dram_state()
                .and_then(|d| match a.rows {
                    1 => tensor::pack_row(&mut d.alloc, a, units),
                    _ => tensor::pack_rows(&mut d.alloc, a, units),
                })
                .and_then(|work| self.execute_on(work, units, RESET_BUDGET))?,
        };
        // The kept slot is the indices'.
        let (_, work) = crate::l1::keeping_a_slot(|slot| {
            let on = tensor::IndexedJobs {
                how,
                out,
                units,
                slot,
            };
            let product = tensor::RoutedProduct {
                a,
                packed: &packed,
                routes,
                on,
                host,
            };
            self.dram_state()
                .and_then(|d| product.against(&mut d.alloc, bs))
        });
        let result = work.and_then(|work| {
            let tensor::JoinedWork { outs, jobs, desc } = work;
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            Ok(outs)
        });
        self.free(packed)?;
        let outs = result?;
        for c in &outs {
            c.set_pad(tensor::Pad::Undefined);
        }
        Ok(outs)
    }

    /// A grouped product (`tensor::GroupedProduct`): `a`'s tile rows are pages of tokens,
    /// page `p` multiplied by the block of `b` that row `p` of `pid` (I32 `[pages, 1]`) names on
    /// the card. `Columns`: a mixture-of-experts layer's `gate` or `up`, `[pages 32, block 32]`;
    /// `Rows`: its `down`, `[pages 32, N]`. Each page streams its expert's block once for its up
    /// to 32 tokens; the pages `skip` names stream none (`docs/guide/mixture-of-experts.md`). Under
    /// the performance contract (ADR 0008); its padding is undefined.
    pub fn matmul_grouped(
        &mut self,
        of: &tensor::Grouped<'_>,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let (tensor::Work { out: c, jobs, desc }, units, _) =
            self.grouped_work(of, fidelity, out_elem, None)?;
        // Every page as run, padding tokens included: `[32, K] @ [K, N]` a page, `K` `A`'s columns
        // and `N` the result's in both modes.
        self.note_flops(
            2 * of.a.rows as u64 * of.a.cols as u64 * c.cols as u64,
            Some(fidelity),
        );
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        c.set_pad(tensor::Pad::Undefined);
        Ok(c)
    }

    /// What [`Session::matmul_grouped`] would read and write, unit by unit, were the pages'
    /// ids `pid_values` (one a page, as the card finds them): its jobs built and not run, each
    /// indexed gather resolved by its page's id (`tensor::grouped_bytes`). The host's count of
    /// `docs/guide/mixture-of-experts.md`; a capture's own (`profile_mode::OpBytes`) reads
    /// every id as 0.
    pub fn matmul_grouped_bytes(
        &mut self,
        of: &tensor::Grouped<'_>,
        fidelity: Fidelity,
        pid_values: &[u32],
    ) -> Result<Vec<crate::profile_mode::OpBytes>, TensorError> {
        let (work, units, slot) = self.grouped_work(of, fidelity, tensor::Elem::F32, None)?;
        let bytes = tensor::grouped_bytes(&work.jobs, units, pid_values, slot);
        Ok(bytes)
    }

    /// [`Session::matmul_grouped`] of an FP32 result written as its **rows laid dense**
    /// (`tensor::GroupedProduct`'s `dense`; `docs/guide/storage-formats.md`): the slots
    /// [`Session::select_dense`] picks rows from with no copy, each pick one read of its datums
    /// where the tiles' face rows took two 64-byte reads a tile column. The same reads and the same
    /// datums as the tiled product, so a row picked from it is bit for bit the row picked from
    /// that ([`Session::select_rows`]); only the pack and the writes differ, as
    /// [`Session::rows_write`] says (face rows also narrow the runs: the same datums). `K` must
    /// stay whole in `Dst` (refused otherwise).
    pub fn matmul_grouped_dense(
        &mut self,
        of: &tensor::Grouped<'_>,
        fidelity: Fidelity,
    ) -> Result<crate::index::DenseRows, TensorError> {
        let how = self.rows_write();
        let (tensor::Work { out: c, jobs, desc }, units, _) =
            self.grouped_work(of, fidelity, tensor::Elem::F32, Some(how))?;
        let rows = of.a.rows;
        let cols = match of.mode {
            tensor::Routed::Columns => of.block * 32,
            tensor::Routed::Rows => of.b.cols,
        };
        self.note_flops(
            2 * rows as u64 * of.a.cols as u64 * cols as u64,
            Some(fidelity),
        );
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        c.set_pad(tensor::Pad::Undefined);
        // Whole tile columns: a row has no datums past `cols` for a select's padding to take.
        crate::index::DenseRows::new(c, rows, cols, tensor::Pad::Zero)
    }

    /// A grouped product's work, its units and the indices' slot, not submitted: its result tiles,
    /// or with `dense` its rows laid dense, written as that says.
    fn grouped_work(
        &mut self,
        of: &tensor::Grouped<'_>,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        dense: Option<tensor::RowsWrite>,
    ) -> Result<(tensor::Work, usize, u32), TensorError> {
        let out = tensor::product_out(out_elem, "a grouped matmul's result")?;
        let route = SrcRoute::edges(of.a.format(), of.b.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "a grouped product of {:?} and {:?} operands: no gather reads them",
                of.a.format(),
                of.b.format()
            ))
        })?;
        let how = self.arithmetic(route, fidelity);
        let units = self.units.len().max(1);
        // The indices' slot is the kept one, as a routed product's.
        let (slot, work) = crate::l1::keeping_a_slot(|slot| {
            let on = tensor::IndexedJobs {
                how,
                out,
                units,
                slot,
            };
            let product = tensor::GroupedProduct { of: *of, on, dense };
            self.dram_state().and_then(|d| product.work(&mut d.alloc))
        });
        Ok((work?, units, slot))
    }
}
