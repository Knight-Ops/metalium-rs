//! Batches of small products as one op ([`BatchedLayout`]).

use tt_device::Transport;

use crate::matmul::{Arithmetic, SrcRoute};
use crate::session::Session;
use crate::tensor::{self, BatchedProduct, Block, DramTensor, OpPadding, TensorError};
use tt_isa::format::TileFormat;

/// How [`Session::matmul_dram_batched_with`] lays out its left operand and
/// output when a product's `m` is not whole tiles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BatchedLayout {
    /// `a` holds a block per whole tile rows already (a previous product's
    /// output left unstacked): each left block starts on a tile row and the
    /// rows to the next block are its own, whatever they hold -- they are `M`,
    /// so they only make output rows that are not read. Never gathered.
    pub lhs_padded: bool,
    /// The output is the stacked `[batch m, n]`; otherwise `[batch mt 32, n]`,
    /// product `i` from tile row `i mt`, its tail rows the products of the left
    /// block's tail rows.
    pub stacked: bool,
}

impl BatchedLayout {
    /// The products stacked, every operand gathered as it needs.
    pub const STACKED: BatchedLayout = BatchedLayout {
        lhs_padded: false,
        stacked: true,
    };
}

/// `[m, k, n]` products' block of operand `side` (0 the left one, 1 the right) as its tensor has it.
fn extent([m, k, n]: [usize; 3], side: usize, block: Block) -> [usize; 2] {
    let [rows, cols] = [[m, k], [k, n]][side];
    match block.transposed {
        true => [cols, rows],
        false => [rows, cols],
    }
}

/// Which operands have a block whose `K` ends at its tensor's ragged edge.
fn k_ragged(product: &BatchedProduct<'_>) -> [bool; 2] {
    let ragged =
        |t: &DramTensor, k_is_cols: bool| (if k_is_cols { t.cols } else { t.rows }) % 32 != 0;
    // `K` is `op(A)`'s columns and `op(B)`'s rows.
    let a = |(a, _): &(Block, Block)| ragged(product.a, !a.transposed);
    let b = |(_, b): &(Block, Block)| ragged(product.b, b.transposed);
    [product.items.iter().any(a), product.items.iter().any(b)]
}

/// A batch's operands and blocks as its op reads them, and which are laid out a block per whole tile
/// rows ([`BatchedProduct::work`]).
struct Gathered {
    operands: [DramTensor; 2],
    items: Vec<(Block, Block)>,
    padded: [bool; 2],
}

impl<T: Transport> Session<T> {
    /// `op(A_i) @ op(B_i)` for each pair of blocks in `items`, every product
    /// `[m, k] @ [k, n]`, into one `[items.len() m, n]` tensor in GDDR
    /// ([`BatchedProduct`]): a batched matmul whose operands are
    /// resident tensors or blocks of them, each product [`Session::matmul_dram`]'s
    /// bit for bit.
    ///
    /// A block is read where it lies when it starts on a tile and ends on one
    /// or at its tensor's edge ([`tensor::block_fits`]). An operand with a block
    /// that does not, but whose blocks are each whole rows of it (attention's
    /// heads stacked in a `[heads s, d]` buffer, `s` not whole tiles), is first
    /// gathered by rows into a block per whole tile rows with zero tail rows --
    /// one row gather, not a copy a block. When `m` is not whole tiles each
    /// product's output starts on a tile row of its own, and one row gather
    /// stacks the products' rows.
    pub fn matmul_dram_batched(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        how: Arithmetic,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let product = BatchedProduct {
            a,
            b,
            items,
            mkn,
            how,
        };
        self.matmul_dram_batched_with(product, BatchedLayout::STACKED, budget)
    }

    /// [`Session::matmul_dram_batched`] with the left operand, the output, or
    /// both laid out a product per whole tile rows ([`BatchedLayout`]): a
    /// composition that keeps its products' rows apart between two batched
    /// products (attention's scores, from `Q K^T` to `P V`) skips the stacking
    /// gather after the first and the operand gather before the second.
    pub fn matmul_dram_batched_with(
        &mut self,
        product: BatchedProduct<'_>,
        layout: BatchedLayout,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let ([m, k, n], fidelity) = (product.mkn, product.how.fidelity);
        self.note_flops(
            2 * product.items.len() as u64 * m as u64 * k as u64 * n as u64,
            Some(fidelity),
        );
        let route = self.batched_route(&product)?;
        let how = Arithmetic { route, fidelity };
        let mut temporary = Vec::new();
        let product = BatchedProduct { how, ..product };
        let result = self.batched_through(product, layout, budget, &mut temporary);
        for t in temporary {
            self.free(t)?;
        }
        result
    }

    /// The route of a batched product's operands, each read in its own edge format as
    /// [`Session::matmul_dram_as`] reads them: a BF16 `B` (a BF16 KV cache's keys and values) unpacked
    /// as BF16, the product of the values it widens to, bit for bit the widened `B`'s
    /// (`SrcRoute::Edges`, gate `step270`).
    fn batched_route(&self, product: &BatchedProduct<'_>) -> Result<SrcRoute, TensorError> {
        let &BatchedProduct { a, b, items, .. } = product;
        let packed = a.format() != TileFormat::FP32 || b.format() != TileFormat::FP32;
        let route = match product.how.route {
            SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. } if packed => {
                SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a batched product of {:?} and {:?} operands: no gather reads them",
                        a.format(),
                        b.format()
                    ))
                })?
            }
            route if packed => {
                return Err(TensorError::Shape(format!(
                    "packed operands ({:?}, {:?}) multiply through TF32 only, not {route:?}",
                    a.format(),
                    b.format()
                )))
            }
            route => route,
        };
        // Only `B` may be packed here, and a transposed one only where the unpacker transposes it.
        if a.format() != TileFormat::FP32 {
            a.expect("a batched matmul's left operand", tensor::Elem::F32)?;
        }
        if route.packed_b().is_some()
            && items.iter().any(|(_, bb)| bb.transposed)
            && !(self.settings.unpack_transposed_b && route.unpacks_transposed_b())
        {
            return Err(TensorError::Shape(
                "a batched product's packed `B` is read transposed only by the unpacker, which is \
                 off or not on this route"
                    .into(),
            ));
        }
        Ok(route)
    }

    /// `product` through whatever copies of its operands it needs, which go to `temporary`, the
    /// caller's to free.
    fn batched_through(
        &mut self,
        product: BatchedProduct<'_>,
        layout: BatchedLayout,
        budget: u64,
        temporary: &mut Vec<DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        // A block that reaches its tensor's ragged edge reads the tensor's padding: as `K`'s
        // when the edge is along `K`, which must then be zero, the fill `matmul_dram` asks
        // for. Along `M` or `N` it reaches only the output's padding (or rows a stacked output
        // leaves out), so an operand whose stored `K` dimension is whole tiles is used as it is
        // (`tensor::matmul_padding_off_k`), and the output's padding is then undefined.
        let need = tensor::MatmulPadding;
        let ragged = k_ragged(&product);
        let asked = [product.a, product.b];
        let dirty = (0..2).any(|side| !ragged[side] && asked[side].pad() != tensor::Pad::Zero);
        let needs = |side: usize| match ragged[side] {
            true => need.requires(side),
            false => tensor::PadNeed::Any,
        };
        let a = self.met(product.a, needs(0), temporary)?;
        let b = self.met(product.b, needs(1), temporary)?;
        let Gathered {
            operands: [a, b],
            items,
            padded,
        } = self.batched_operands([a, b], &product, layout, temporary)?;
        let [m, k, n] = product.mkn;
        let units = self.spread_for(items.len() * m.div_ceil(32) * n.div_ceil(32) * k.div_ceil(32));
        let on = tensor::BatchedJobs {
            units,
            allow_mop: false,
            pipeline: self.settings.pipeline,
            max_k_tiles: self.settings.matmul_k_block_limit,
            unpack_b: self.settings.unpack_transposed_b,
            block_stream: self.settings.block_stream,
        };
        let product = BatchedProduct {
            a: &a,
            b: &b,
            items: &items,
            ..product
        };
        let work = (self.dram_state()).and_then(|d| product.work(&mut d.alloc, padded, on))?;
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(match dirty {
            true => tensor::Pad::Undefined,
            false => need.produces(&[&a, &b]),
        });
        if !layout.stacked || items.len() == 1 || m % 32 == 0 {
            return Ok(out);
        }
        // Each product's rows from its own tile row: stack them.
        let stride = m.div_ceil(32) * 32;
        let rows: Vec<_> = (0..items.len())
            .flat_map(|i| (0..m).map(move |r| (0, i * stride + r)))
            .collect();
        let stacked = self.gather_rows(&[&out], &rows, n);
        temporary.push(out);
        stacked
    }

    /// A handle of `t` with the padding `need` asks for, or of the copy [`Session::meet`] made for it,
    /// which goes to `temporary` too. A handle has its own note of its padding, so it is taken once `t`'s
    /// says what a fill in place left there.
    fn met(
        &mut self,
        t: &DramTensor,
        need: tensor::PadNeed,
        temporary: &mut Vec<DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        let copy = self.meet(t, need)?;
        temporary.extend(copy.clone());
        Ok(copy.unwrap_or_else(|| t.clone()))
    }

    /// `operands`, one with a block of `product` that is not read where it lies gathered first, into a
    /// block per whole tile rows.
    fn batched_operands(
        &mut self,
        mut operands: [DramTensor; 2],
        product: &BatchedProduct<'_>,
        layout: BatchedLayout,
        temporary: &mut Vec<DramTensor>,
    ) -> Result<Gathered, TensorError> {
        let mut items = product.items.to_vec();
        // A padded left operand's blocks each start on a tile row and own the rows to the next
        // block: its tail rows only make output rows nobody reads.
        let mut padded = [layout.lhs_padded, false];
        for side in usize::from(layout.lhs_padded)..2 {
            let t = &operands[side];
            let extent = |block: &Block| extent(product.mkn, side, *block);
            let of = |&(a, b): &(Block, Block)| [a, b][side];
            if (items.iter().map(of)).all(|block| tensor::block_fits(t, block.at, extent(&block))) {
                continue;
            }
            // Row gathers move FP32 rows: a packed operand's blocks are read where they lie.
            if t.format() != TileFormat::FP32 {
                continue;
            }
            let blocks: Vec<Block> = items.iter().map(of).collect();
            // An untransposed left block's tail rows are `M` rows: they make only output rows
            // past each product's `m`, which a stacked output leaves out. Anything else
            // (a `K` row, an output kept padded) is read: zero.
            let unread = side == 0 && layout.stacked && blocks.iter().all(|b| !b.transposed);
            let Some((gathered, blocks)) = self.rows_padded(t, &blocks, extent, !unread)? else {
                // Not whole rows: the product refuses the block by name.
                continue;
            };
            for (item, block) in items.iter_mut().zip(blocks) {
                *[&mut item.0, &mut item.1][side] = block;
            }
            temporary.push(gathered.clone());
            operands[side] = gathered;
            padded[side] = true;
        }
        Ok(Gathered {
            operands,
            items,
            padded,
        })
    }
}
