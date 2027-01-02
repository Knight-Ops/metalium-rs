//! Products of GDDR tensors, whole or in `K` halves, and the one path each takes: its operands' forms, its blocks, and
//! its jobs.

use tt_device::Transport;

use crate::matmul::weight_stream::Streamed;
use crate::matmul::{Fidelity, SrcRoute};
use crate::session::Session;
use crate::tensor::{self, Arithmetic, DramTensor, Operand, Product, ResultAs, TensorError};

mod product;

/// Where a product's result goes ([`Session::product`]).
#[derive(Clone, Copy)]
struct Destination<'a> {
    /// What the result is.
    of: ResultAs,
    /// The tensor it is written into, in place of a new one.
    into: Option<&'a DramTensor>,
    /// Where the product's tile columns go instead of `into`'s, then a stand-in of its shape
    /// ([`Session::matmul_dram_into_runs`]): the whole tensor, and its `(first, tiles)` runs.
    runs: Option<(&'a DramTensor, &'a [(usize, usize)])>,
    /// Its rows are packed into this too, by the jobs that wrote them.
    dense: Option<&'a DramTensor>,
}

impl Destination<'_> {
    /// A new tensor `of` what the product makes.
    fn fresh(of: ResultAs) -> Self {
        Destination {
            of,
            into: None,
            runs: None,
            dense: None,
        }
    }
}

impl<T: Transport> Session<T> {
    /// `route` at `fidelity`, or at the fewer phases its formats need
    /// ([`Session::set_derived_fidelity`]).
    pub(in crate::session) fn arithmetic(&self, route: SrcRoute, fidelity: Fidelity) -> Arithmetic {
        let how = Arithmetic { route, fidelity };
        match self.settings.derived_fidelity {
            true => how.derived(),
            false => how,
        }
    }

    /// `op(A) @ op(B)` with every operand and the result in GDDR (`tensor::matmul_dram`), on the
    /// resident roles: an operand is a tensor, or [`Operand::transposed`] one.
    pub fn matmul_dram<'a>(
        &mut self,
        a: impl Into<Operand<'a>>,
        b: impl Into<Operand<'a>>,
        how: impl Into<Arithmetic>,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.product(
            Product::new(a, b, how),
            budget,
            Destination::fresh(tensor::Elem::F32.into()),
        )
    }

    /// [`Session::matmul_dram`] with a result of `out`: F32, or BF16, each output tile rounded once its
    /// `K` chain is done and packed as BF16 (`tile_op::matmul::TileProduct`). An element alone asks for
    /// ties to even ([`tensor::Bf16Rounding`]): bit for bit `bf16_from_f32` of the F32 product. A BF16
    /// result has no K-blocked schedule and no packed twin.
    pub fn matmul_dram_as<'a>(
        &mut self,
        a: impl Into<Operand<'a>>,
        b: impl Into<Operand<'a>>,
        how: impl Into<Arithmetic>,
        budget: u64,
        out: impl Into<ResultAs>,
    ) -> Result<DramTensor, TensorError> {
        self.product(
            Product::new(a, b, how),
            budget,
            Destination::fresh(out.into()),
        )
    }

    /// A product whose partials stay in `Dst`, its weight streamed past resident strips of `A`
    /// ([`crate::matmul::weight_stream`]): the bits of [`Session::matmul_dram_as`].
    pub fn matmul_weight_stream(
        &mut self,
        product: Streamed<'_>,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let tiles = self.unit_tiles(self.units.len());
        let work = (self.dram_state()).and_then(|d| product.work(&mut d.alloc, &tiles, None))?;
        let units = work.jobs.len();
        let Streamed { a, b, fidelity, .. } = product;
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * b.cols as u64,
            Some(fidelity),
        );
        let c = self.writing_arena(|s| s.execute_on(work, units, budget))?;
        c.set_pad(tensor::Pad::Zero);
        Ok(c)
    }

    /// The tiles of units `0..units`.
    pub(in crate::session) fn unit_tiles(&self, units: usize) -> Vec<(u8, u8)> {
        self.units[..units]
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect()
    }

    /// [`Session::matmul_dram_as`] with the result written into `into`, a tensor the caller
    /// holds or a column view of one ([`DramTensor::cols_view`]), of the result's shape, its
    /// element the result's (F32 or BF16): a product split along `N` over cards writes its
    /// columns into its view of the whole-width tensor, which an exchange then completes
    /// (`docs/guide/multi-card.md`). The same jobs as a product into a new tensor,
    /// so the same bits; no packed twin of the result is made (a twin names a whole tensor), and
    /// any twin of `into`'s allocation is dropped. `into`'s padding claim is the product's.
    pub fn matmul_dram_into<'a>(
        &mut self,
        a: impl Into<Operand<'a>>,
        b: impl Into<Operand<'a>>,
        how: impl Into<Arithmetic>,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.product_into(Product::new(a, b, how), budget, into, None)
    }

    /// `product` into `into` ([`Session::matmul_dram_into`]), the result's rows packed into `dense`
    /// (if given) by the jobs that wrote them.
    fn product_into(
        &mut self,
        product: Product<'_>,
        budget: u64,
        into: &DramTensor,
        dense: Option<&DramTensor>,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let to = Destination {
            into: Some(into),
            dense,
            ..Destination::fresh(into.elem.into())
        };
        let out = self.product(product, budget, to)?;
        into.set_pad(out.claimed_pad());
        Ok(())
    }

    /// [`Session::matmul_dram_into`] of a product of at most 32 rows whose columns go to several
    /// runs of `into`'s columns: `runs` are `(first column, columns)` of `into`, in the product's
    /// column order, their widths summing to its `N`. **One product, however many runs**: the
    /// jobs of the product into a tensor of its own shape, each output tile written to its run's
    /// place ([`tensor::scatter_one_row_into_runs`]), so the same jobs, units and bits as that
    /// product (each output column's `K` sum is its own whichever columns share a product). A
    /// card of a tensor-parallel split holds a fused weight's shares (`[q_c | k_c | v_c]`) as one
    /// weight and writes them where they lie in the whole-width result
    /// (`docs/guide/multi-card.md`).
    ///
    /// `into` is one tile row and interleaved; each run starts a tile column and is whole tile
    /// columns, but one ending at `into`'s last column; the runs are disjoint. Anything else is
    /// refused by name. `into`'s padding claim drops to [`tensor::Pad::Undefined`].
    pub fn matmul_dram_into_runs<'a>(
        &mut self,
        a: impl Into<Operand<'a>>,
        b: impl Into<Operand<'a>>,
        how: impl Into<Arithmetic>,
        budget: u64,
        into: &DramTensor,
        runs: &[(usize, usize)],
    ) -> Result<(), TensorError> {
        let product = Product::new(a, b, how);
        let [_, _, n] = product.mkn();
        let refuse = |why: String| {
            Err(TensorError::Shape(format!(
                "a product into runs {runs:?} of a [{}, {}] tensor: {why}",
                into.rows, into.cols
            )))
        };
        if runs.iter().map(|r| r.1).sum::<usize>() != n {
            return refuse(format!("the runs are not the product's {n} columns"));
        }
        let mut tiles = vec![false; into.grid()[1]];
        for &(first, cols) in runs {
            let end = first + cols;
            if first % 32 != 0
                || cols == 0
                || end > into.cols
                || (end % 32 != 0 && end != into.cols)
            {
                return refuse(format!(
                    "columns {first}..{end} are not whole tile columns of it"
                ));
            }
            for t in &mut tiles[first / 32..end.div_ceil(32)] {
                if std::mem::replace(t, true) {
                    return refuse("two runs share a tile column".into());
                }
            }
        }
        if let [(first, cols)] = *runs {
            let view = into.cols_view(first, cols)?;
            return self.product_into(product, budget, &view, None);
        }
        // The jobs are built to write a stand-in of the product's shape over `into`'s slots (one
        // allocation, so the graph and the capture see `into` written), then sent to the runs.
        let lo = runs.iter().map(|r| r.0).min().unwrap_or(0);
        let stand_in = into.run_view(lo, into.rows, n)?;
        let tile_runs: Vec<(usize, usize)> = runs
            .iter()
            .map(|&(first, cols)| (first / 32, cols.div_ceil(32)))
            .collect();
        self.drop_twin(into)?;
        let to = Destination {
            into: Some(&stand_in),
            runs: Some((into, &tile_runs)),
            ..Destination::fresh(into.elem.into())
        };
        self.product(product, budget, to)?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// One `K` half of a row-parallel product (`docs/guide/multi-card.md`, the
    /// Megatron layout's `o` and `down`): `A`'s columns `k0..k0 + half.rows` times `half` (`B`'s
    /// rows from `k0`, a tensor of its own: a card's part, or one card's oracle half) into `into`,
    /// F32, of `[A's rows, half.cols]`: the half's partial, its `K` chain from zero in the product's
    /// own order. `A` is at most 32 rows (one tile row, read through a column view, its padding
    /// claim kept) and interleaved; `k0` starts a tile column; neither operand is transposed.
    /// Anything else is refused by name. A packed operand's values are exact in either `Src`
    /// type: its edge picks the route, as every product's does.
    pub fn matmul_dram_half_into(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        how: impl Into<Arithmetic>,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.half_product_into((a, k0), half, how.into(), budget, into, None)
    }

    /// [`Session::matmul_dram_half_into`] of `A`'s columns from `k0`, its result's rows packed into
    /// `dense` (if given) by the jobs that wrote them ([`Session::matmul_dram_half_dense`]).
    pub(super) fn half_product_into(
        &mut self,
        (a, k0): (&DramTensor, usize),
        half: &DramTensor,
        how: Arithmetic,
        budget: u64,
        into: &DramTensor,
        dense: Option<&DramTensor>,
    ) -> Result<(), TensorError> {
        let refuse = |why: String| {
            Err(TensorError::Shape(format!(
                "a row-parallel product's `K` half ([{}, {}] from column {k0} times [{}, {}]): {why}",
                a.rows, a.cols, half.rows, half.cols
            )))
        };
        if into.elem != tensor::Elem::F32 {
            return refuse(format!(
                "its partial is F32 (the halves are added in F32 and rounded once), not {:?}",
                into.elem
            ));
        }
        if k0 % 32 != 0 {
            return refuse("a `K` split not on a tile boundary".into());
        }
        if k0 + half.rows > a.cols {
            return refuse("past `A`'s columns".into());
        }
        if !(1..=32).contains(&a.rows) {
            return refuse("`A` of more than 32 rows (a decode row or a chunk's)".into());
        }
        // Read, not written: the parent's claim stays as it was.
        let claim = a.claimed_pad();
        let view = a.cols_view(k0, half.rows);
        a.set_pad(claim);
        let route = match (a.elem, half.elem) {
            (tensor::Elem::Packed(_), _) | (_, tensor::Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
            _ => how.route,
        };
        let view = view?;
        let product = Product::new(&view, half, (route, how.fidelity));
        self.product_into(product, budget, into, dense)
    }

    /// The two halves of a row-parallel product added: `partials`' columns
    /// `at[0]..at[0] + n` plus its columns `at[1]..at[1] + n`, in that order (card 0's half first),
    /// in F32 on the SFPU (an add correctly rounded), the sum rounded once at the pack to `out`
    /// (F32, or BF16 for a consumer that reads BF16). A new tensor `[partials' rows, n]`; each
    /// block starts a tile column and its whole tiles lie in `partials`.
    pub fn halves_sum_as(
        &mut self,
        partials: &DramTensor,
        at: [usize; 2],
        n: usize,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if partials.elem != tensor::Elem::F32
            || !matches!(out, tensor::Elem::F32 | tensor::Elem::BF16)
        {
            return Err(TensorError::Shape(format!(
                "a row-parallel product's halves' sum: F32 partials into F32 or BF16, not {:?} into \
                 {out:?}",
                partials.elem
            )));
        }
        // Whole tiles of each block (a ragged `n`'s padding columns added too), the sum then named
        // by its `n` columns: the same tiles, its padding claim undefined.
        let w = n.div_ceil(32) * 32;
        if at.iter().any(|&c| c % 32 != 0 || c + w > partials.cols) {
            return Err(TensorError::Shape(format!(
                "a row-parallel product's halves' sum: blocks of {n} columns at {at:?} of a [{}, \
                 {}] partials tensor (each whole tiles, inside it)",
                partials.rows, partials.cols
            )));
        }
        let block = |c: usize| tensor::BlockOperand {
            tensor: partials,
            at: [0, at[c]],
            dims: [partials.rows, w],
        };
        let add = tensor::Eltwise {
            kind: crate::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let out = (out == tensor::Elem::BF16).then_some(tensor::Elem::BF16);
        let sum = self.eltwise_blocks_as(add, block(0), Some(block(1)), None, out)?;
        match w == n {
            true => Ok(sum),
            false => sum.into_tiles(partials.rows, n),
        }
    }

    /// One card's row-parallel product: the two-card Megatron layout's arithmetic on
    /// one card (its oracle, `TT_ROW_PARALLEL=halves`). `A` (at most 32 rows) times `B` held as
    /// two `K` row blocks `halves` (`B`'s rows `0..h` and `h..K`, `h` = `halves[0].rows` a whole
    /// number of tiles): each half's partial F32 from zero into its block of one partials tensor
    /// (`[m, 2 np]`, half 0 at column 0 and half 1 at `np`, `n` rounded up to a tile column, as a
    /// tensor-parallel card's destination lies), then the halves added, half 0 first, and rounded
    /// once at the pack to `out` ([`Session::halves_sum_as`]). Anything else is refused by name.
    pub fn matmul_dram_halves_as(
        &mut self,
        a: &DramTensor,
        halves: [&DramTensor; 2],
        how: Arithmetic,
        budget: u64,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let (m, n, h) = (a.rows, halves[0].cols, halves[0].rows);
        if halves[1].cols != n || h + halves[1].rows != a.cols || h % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a row-parallel product of [{m}, {}] by halves [{h}, {n}] and [{}, {}]: the halves \
                 are `A`'s columns split on a tile boundary, of one width",
                a.cols, halves[1].rows, halves[1].cols
            )));
        }
        if !(1..=32).contains(&m) {
            return Err(TensorError::Shape(format!(
                "a row-parallel product of {m} rows (at most 32: a decode row or a chunk's)"
            )));
        }
        let np = n.div_ceil(32) * 32;
        let partials = self.empty(m, 2 * np, tensor::Elem::F32)?;
        let made = (|| {
            for (c, half) in halves.into_iter().enumerate() {
                let into = partials.run_view(c * np, m, n)?;
                self.matmul_dram_half_into(a, c * h, half, how, budget, &into)?;
            }
            self.halves_sum_as(&partials, [0, np], n, out)
        })();
        self.free(partials)?;
        made
    }
}
