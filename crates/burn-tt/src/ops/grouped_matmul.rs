//! Experts' products grouped by page: a chunk's route table, the products over its pages, and
//! the dense rows a product can leave.

use super::card_op::{callers_numerics, card_op, float, int, under};
use super::routed_matmul::{blocks_product, product_by_ids};
use super::*;
use crate::server::{GroupedMoe, GroupedProduct};
use tt_kernels::tensor::Routed;

/// A chunk's route table on the card (`Session::route_pages`): the pages of up to 32
/// picks each, every page one expert's, that [`matmul_grouped`] reads.
#[derive(Clone, Debug)]
pub struct Pages<B: burn_backend::Backend> {
    /// `[P, 1]`: each page's expert block, a grouped product's `pid`.
    pub ids: burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    /// `[32 P]`: each slot's token row (an unused slot's, any token's).
    pub rows: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    /// `[32 P]`: each slot's flat pick `token k + j` (an unused slot's, `t k`: the caller's zero
    /// weight past the picks).
    pub picks: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    /// `[t, k]`: each pick's slot; a pick not on this card the last slot, which no pick takes.
    pub slots: burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    /// The block an unused page names, for [`matmul_grouped`]'s `skip`: the zero block of a halves
    /// layout, or on one card's experts with no zero block their count, past the weight's blocks
    /// (`tt_kernels::route::Unused::Skipped`), which only a product skipping it may be given.
    pub unused: Option<usize>,
}

/// The route table of a chunk's picks `ids` (`[t, k]` I32 on the card, each row's experts
/// distinct) over `experts` experts laid out as `halves` says ([`Pages`]): counting-sorted by
/// expert on the card, exact. On experts dealt by expert over `cards` cards (2, the expert
/// matrices' `tp::cards_of`), each card's table of its own. `None` where the backend is not the
/// card's.
pub fn route_pages<B: burn_backend::Backend>(
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    experts: usize,
    zeros: crate::Zeros,
    cards: usize,
) -> Option<Pages<B>> {
    let [t, k] = ids.dims();
    let halves = zeros == crate::Zeros::Halves;
    let held = if halves && cards >= 2 {
        experts / 2
    } else {
        experts
    };
    let p = (t * k).div_ceil(32) + held;
    let n = 32 * p;
    let shapes = [[p, 1], [1, n], [1, n], [t, k]];
    // The zero block past the experts, past a card's own half, or on one card past the second half;
    // on one card with no zero block the experts' count, past the weight's blocks
    // (`one_card_unused`), every product skipping it.
    let unused = match zeros {
        crate::Zeros::None => (cards < 2).then_some(experts),
        crate::Zeros::Last => Some(experts),
        crate::Zeros::Halves => Some(if cards >= 2 { held } else { experts + 1 }),
    };
    let made = card_op(
        "burn-tt:route_pages",
        [int(ids.clone())],
        shapes.each_ref().map(|dims| (&dims[..], DType::I32)),
        move |[ids]| {
            let device = ids.device;
            if !crate::server::supports_dram(device) {
                return None;
            }
            let _op = crate::report::enter("route_pages", true);
            let d = plain_dram(ids);
            let made = crate::server::route_pages(device, d.buffer.id, experts, zeros);
            crate::report::made(true);
            let made: [_; 4] = made.try_into().expect("a route table of four parts");
            debug_assert_eq!(made.map(|(_, dims)| dims), shapes);
            Some(made.map(|(id, dims)| {
                device_result_shaped(device, id, dims, burn_backend::Shape::new(dims), DType::I32)
            }))
        },
    );
    let [ids, rows, picks, slots] = made?;
    Some(Pages {
        ids: ids.int(),
        rows: rows.int::<2>().reshape([n]),
        picks: picks.int::<2>().reshape([n]),
        slots: slots.int(),
        unused,
    })
}

/// A grouped product on the card as one op (`Session::matmul_grouped`;
/// `docs/guide/mixture-of-experts.md`): `a`'s tile rows are pages of up
/// to 32 tokens routed to one expert, and page `p` is multiplied by the block of
/// `b` that row `p` of `pid` (I32 `[pages, 1]`) names on the card: `Columns`, `[pages 32, K] @
/// [K, block 32]` (a mixture-of-experts layer's `gate`/`up`); `Rows`, `[pages 32, block 32] @
/// [block 32, N]` (its `down`). Each page streams its expert's block once. Pages naming `skip`
/// ([`Pages::unused`]) hold no tokens: they read nothing and their rows are undefined, but the last
/// page's, which are computed (`docs/guide/mixture-of-experts.md`). Under the performance contract
/// (ADR 0008).
/// `None` where the card does not take it (another backend, `a` not F32, shapes not whole pages
/// and blocks).
pub fn matmul_grouped<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: Routed,
    skip: Option<usize>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    let [rows, _] = a.dims();
    let n = grouped_cols(a, b, pid, block, mode)?;
    let of = GroupedProduct { block, mode, skip };
    let made = card_op(
        "burn-tt:matmul_grouped",
        [float(a.clone())?, float(b.clone())?, int(pid.clone())],
        [(&[rows, n], DType::F32)],
        move |x| {
            product_by_ids(x, "matmul_grouped", |device, [a, b, pid]| {
                crate::server::matmul_grouped(device, a, b, pid, of)
            })
        },
    );
    made.map(|[y]| y.float())
}

/// The columns of a grouped product of `a`, F32 rows of whole pages with a block named for each;
/// `None` where the shapes are not such pages and blocks.
fn grouped_cols<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: Routed,
) -> Option<usize> {
    let ([ar, ac], [pages, _]) = (a.dims(), pid.dims());
    let fits = a.dtype() == DType::F32 && ar % 32 == 0 && ar > 0 && pages * 32 >= ar;
    fits.then(|| blocks_product(ac, b.dims(), 1, block, mode))
        .flatten()
}

/// A grouped product's result with its **rows laid dense** ([`matmul_grouped_dense`]; the
/// "Dense rows" of `docs/guide/storage-formats.md`): storage that [`select_dense`] picks rows
/// from, one read of up to 2 KB a pick, not a matrix. Its rows and columns are the product's.
#[derive(Clone, Debug)]
pub struct DenseRows<B: burn_backend::Backend> {
    /// The slots (`tt_kernels::index::DenseRows`), held as a tensor of their own shape.
    pub(super) slots: burn_tensor::Tensor<B, 2>,
    pub(super) rows: usize,
    pub(super) cols: usize,
}

/// The dims of the slots of `rows` dense rows of `cols`: a tile row a row, a tile for every 32 tile
/// columns.
fn slot_dims(rows: usize, cols: usize) -> [usize; 2] {
    [rows * 32, cols.div_ceil(32).div_ceil(32) * 32]
}

impl<B: burn_backend::Backend> DenseRows<B> {
    /// The product's `[rows, cols]`.
    pub fn dims(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
}

/// [`matmul_grouped`] written as dense rows (`Session::matmul_grouped_dense`): the same reads
/// and the same datums, its result's rows laid for [`select_dense`] to pick with no copy. An FP32
/// result with `K` whole in `Dst` (the card refuses the product otherwise). `None` where
/// [`matmul_grouped`] would be.
pub fn matmul_grouped_dense<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: Routed,
    skip: Option<usize>,
) -> Option<DenseRows<B>> {
    let [rows, _] = a.dims();
    let cols = grouped_cols(a, b, pid, block, mode)?;
    let of = GroupedProduct { block, mode, skip };
    let dims = slot_dims(rows, cols);
    let made = card_op(
        "burn-tt:matmul_grouped_dense",
        [float(a.clone())?, float(b.clone())?, int(pid.clone())],
        [(&dims, DType::F32)],
        move |x| {
            product_by_ids(x, "matmul_grouped_dense", |device, [a, b, pid]| {
                let made = crate::server::matmul_grouped_dense(device, a, b, pid, of);
                debug_assert_eq!(made.1, dims);
                made
            })
        },
    );
    made.map(|[slots]| DenseRows {
        slots: slots.float(),
        rows,
        cols,
    })
}

/// Fused L1-resident grouped MoE expert-page stage (`Session::moe_grouped_fused`): gathers each
/// page's 32 token rows from `x` directly into L1, runs `gate`, `up`, `silu(g) * u * wp`, and
/// `down` wholly in L1, writing dense output rows consumed unchanged by [`combine_dense`].
/// `pages` names each slot's token row and each page's expert, `wp` (`[32 P, 1]`) weighs the slots,
/// and pages that name `skip` or past it read nothing.
/// `None` where the backend is not the card's or the shape does not fit the L1 arena.
pub fn moe_grouped_fused<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    pages: &Pages<B>,
    wp: &burn_tensor::Tensor<B, 2>,
    [gate, up, down]: [&burn_tensor::Tensor<B, 2>; 3],
    block: usize,
    skip: Option<usize>,
) -> Option<DenseRows<B>> {
    let (page_rows, pid) = (&pages.rows, &pages.ids);
    let ([xr, xc], [p32], [wpr, wpc]) = (x.dims(), page_rows.dims(), wp.dims());
    let ([gr, gc], [ur, uc], [dr, dc], [pr, _]) = (gate.dims(), up.dims(), down.dims(), pid.dims());
    let ff = block.checked_mul(32)?;
    let fits = xr > 0
        && xc > 0
        && xc % 32 == 0
        && block > 0
        && pr > 0
        && p32 == pr * 32
        && wpr == p32
        && wpc == 1
        && gr == xc
        && ur == xc
        && dc == xc
        && gc == uc
        && gc % ff == 0
        && dr == gc
        && x.dtype() == DType::F32
        && page_rows.dtype() == DType::I32
        && pid.dtype() == DType::I32
        && wp.dtype() == DType::F32
        && tt_kernels::moe_fused::fits(
            xc,
            ff,
            tt_isa::format::TileFormat::FP32,
            tt_isa::format::TileFormat::FP32,
            tt_kernels::tensor::Elem::F32,
            tt_kernels::tensor::RowsWrite::FaceRows,
        );
    if !fits {
        return None;
    }
    let dims = slot_dims(p32, xc);
    let numerics = callers_numerics::<B>(&x.device());
    let made = card_op(
        "burn-tt:moe_grouped_fused",
        [
            float(x.clone())?,
            int(page_rows.clone()),
            float(wp.clone())?,
            float(gate.clone())?,
            float(up.clone())?,
            float(down.clone())?,
            int(pid.clone()),
        ],
        [(&dims, DType::F32)],
        move |x| under(numerics, || expert_stage(x, dims, block, skip)),
    );
    made.map(|[slots]| DenseRows {
        slots: slots.float(),
        rows: p32,
        cols: xc,
    })
}

/// [`moe_grouped_fused`] on the device, its slots of `dims`. `None` where the device has no GDDR
/// execution or a weight lies transposed.
fn expert_stage(
    [x, page_rows, wp, gate, up, down, pid]: &[TtTensor; 7],
    dims: [usize; 2],
    block: usize,
    skip: Option<usize>,
) -> Option<[TtTensor; 1]> {
    let device = x.device;
    if !crate::server::supports_dram(device) {
        return None;
    }
    let _op = crate::report::enter("moe_grouped_fused", true);
    let [x, page_rows, wp] = [x, page_rows, wp].map(plain_dram);
    let weights = [gate, up, down].map(TtTensor::to_dram);
    let pid = plain_dram(pid);
    if weights.iter().any(|w| w.transposed) {
        return None;
    }
    let [gate, up, down] = weights.map(|w| w.buffer.id);
    let of = GroupedMoe {
        x: x.buffer.id,
        page_rows: page_rows.buffer.id,
        wp: wp.buffer.id,
        gate,
        up,
        down,
        pid: pid.buffer.id,
        block,
        skip,
        hidden: match crate::numerics::reorders(device) {
            true => Elem::BF16,
            false => Elem::F32,
        },
    };
    let (id, made) = crate::server::moe_grouped_fused(device, of);
    debug_assert_eq!(made, dims);
    crate::report::made(true);
    Some([device_result(device, id, made)])
}
