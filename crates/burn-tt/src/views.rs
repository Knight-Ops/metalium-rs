//! Strided views of device buffers: reshapes and dimension swaps that move
//! nothing.
//!
//! A device buffer is a matrix (`tensor::stored_dims`). A view says where
//! each element of a tensor of any shape lies in it: element `idx` is at
//! `base + sum_k idx_k strides[k]`, a row and a column. A plain tensor is the
//! view with the row-major strides of its own stored matrix. Attention's head
//! split -- `[b, s, d]` reshaped to `[b, s, h, dk]` and swapped to `[b, h, s,
//! dk]` -- is a view of the projection's `[b s, d]` buffer, each head the
//! `[s, dk]` block at `[i s, j dk]`; `K^T` is the same blocks read
//! transposed. A batched matmul reads such blocks where they lie
//! (`Session::matmul_dram_batched`). Anything else that needs the tensor as
//! a plain matrix materialises it on the card: whole-tile moves
//! (`Session::copy_blocks`) when tile-coherent, otherwise aligned reads and
//! bit-preserving word repacking (`Session::repack`).

use crate::tensor::{stored_dims, DramRef};
use crate::{Block, BlockMove};

/// A view of `src`'s buffer, which is never itself a transposed view (a
/// transpose is in the strides).
#[derive(Clone, Debug)]
pub(crate) struct Strided {
    pub(crate) src: DramRef,
    pub(crate) base: [usize; 2],
    pub(crate) strides: Vec<[usize; 2]>,
}

/// The row-major strides of a tensor of `shape` stored as
/// `stored_dims(shape)`: the last dimension along a row, every other one
/// down the rows.
pub(crate) fn plain_strides(shape: &[usize]) -> Vec<[usize; 2]> {
    let n = shape.len();
    let mut s = vec![[0, 0]; n];
    if n == 0 {
        return s;
    }
    s[n - 1] = [0, 1];
    let mut rows = 1;
    for k in (0..n - 1).rev() {
        s[k] = [rows, 0];
        rows *= shape[k];
    }
    s
}

impl Strided {
    /// A device copy of a tensor of `shape` as a view.
    pub(crate) fn of(d: &DramRef, shape: &[usize]) -> Strided {
        let mut strides = plain_strides(shape);
        if d.transposed {
            // Only a matrix is ever transposed, or a packed one with leading ones: element `(i, j)` is the
            // buffer's `(j, i)`.
            let lead = shape.len() - 2;
            debug_assert!(shape[..lead].iter().all(|&d| d == 1));
            strides = vec![[0, 0]; lead];
            strides.extend([[0, 1], [1, 0]]);
        }
        Strided {
            src: DramRef::of(d.buffer.clone(), false, d.generation),
            base: [0, 0],
            strides,
        }
    }

    /// A broadcast of `src`'s tensor of `from` to `to` (Burn's `expand`: `from` padded with
    /// leading ones, each one of them repeated `to`'s count) that moves nothing: a repeated
    /// dimension's stride is zero, so its every index names the one element.
    pub(crate) fn broadcast(&self, from: &[usize], to: &[usize]) -> Strided {
        let pad = to.len() - from.len();
        let strides = (0..to.len())
            .map(|k| match k.checked_sub(pad) {
                Some(j) if from[j] == to[k] => self.strides[j],
                _ => [0, 0],
            })
            .collect();
        Strided {
            src: self.src.clone(),
            base: self.base,
            strides,
        }
    }

    /// If this view of a tensor of `shape` repeats any dimension (a zero stride on a
    /// dimension longer than one, [`Strided::broadcast`]): the view of the tensor it repeats,
    /// each such dimension one long, and that tensor's shape. The view is that tensor
    /// broadcast to `shape`, whatever reshapes and swaps came between.
    pub(crate) fn unbroadcast(&self, shape: &[usize]) -> Option<(Strided, Vec<usize>)> {
        let repeated = |k: usize| shape[k] > 1 && self.strides[k] == [0, 0];
        if !(0..shape.len()).any(repeated) {
            return None;
        }
        let from = (0..shape.len())
            .map(|k| if repeated(k) { 1 } else { shape[k] })
            .collect();
        Some((self.clone(), from))
    }

    fn src_dims(&self) -> [usize; 2] {
        [self.src.buffer.rows, self.src.buffer.cols]
    }

    /// Does this view cover every logical source element exactly once?
    /// Reshapes and swaps can change the stored matrix (a loss's `[n, 1]`
    /// column viewed as `[n]`) without changing a full reduction's inputs.
    pub(crate) fn covers_source(&self, shape: &[usize]) -> bool {
        self.base == [0, 0] && self.covered(shape) == Some(self.src_dims())
    }

    /// The `[rows, cols]` this view's elements fill from `base`, if they fill
    /// it one to one: each dimension longer than one along a single axis of
    /// the buffer, and along each axis the strides, smallest first, each the
    /// extent of the ones before it (the first 1).
    fn covered(&self, shape: &[usize]) -> Option<[usize; 2]> {
        if shape.len() != self.strides.len() || shape.contains(&0) {
            return None;
        }
        let mut dimensions = [Vec::new(), Vec::new()];
        for (&n, &stride) in shape.iter().zip(&self.strides) {
            if n == 1 {
                continue;
            }
            match stride {
                [r, 0] if r > 0 => dimensions[0].push((r, n)),
                [0, c] if c > 0 => dimensions[1].push((c, n)),
                _ => return None,
            }
        }
        let mut covered = [1, 1];
        for (axis, dims) in dimensions.iter_mut().enumerate() {
            dims.sort_unstable();
            for &(stride, n) in dims.iter() {
                if stride != covered[axis] {
                    return None;
                }
                covered[axis] = covered[axis].checked_mul(n)?;
            }
        }
        Some(covered)
    }

    /// The block of its buffer this view is, if it is one the card reads
    /// where it lies: its elements fill the `dims` block at `base` one to one
    /// ([`Strided::covered`]), which starts on a tile and is ragged only at
    /// the buffer's own edge ([`Strided::block_fits`]). An element-wise op
    /// on the view is then the op on that block, in whatever order the view
    /// names it: a gate's columns of a fused projection (`[1, 1, ff]` at
    /// column `at`), the heads of `q` laid along a projection's row
    /// (`[1, h, 1, d]`, `h` at a stride of `d` columns). The whole buffer at
    /// the origin is the block [`Strided::covers_source`] asks for.
    pub(crate) fn as_block(&self, shape: &[usize]) -> Option<[usize; 2]> {
        let dims = self.covered(shape)?;
        self.block_fits(self.base, dims).then_some(dims)
    }

    /// The element at row-major position `flat` of a tensor of `shape`.
    pub(crate) fn at(&self, shape: &[usize], mut flat: usize) -> [usize; 2] {
        let [mut r, mut c] = self.base;
        for k in (0..shape.len()).rev() {
            let i = flat % shape[k];
            flat /= shape[k];
            r += i * self.strides[k][0];
            c += i * self.strides[k][1];
        }
        [r, c]
    }

    /// The view as a plain device copy, if it is one: `src` itself, all of
    /// it, in row-major order -- or, at rank 2, all of it transposed.
    pub(crate) fn as_plain(&self, shape: &[usize]) -> Option<DramRef> {
        if self.base != [0, 0] {
            return None;
        }
        let dims = self.src_dims();
        let same = |s: &[[usize; 2]]| -> bool {
            s.iter()
                .zip(&self.strides)
                .zip(shape)
                .all(|((a, b), &n)| n == 1 || a == b)
        };
        if stored_dims(shape) == Some(dims) && same(&plain_strides(shape)) {
            return Some(DramRef::of(
                self.src.buffer.clone(),
                false,
                self.src.generation,
            ));
        }
        if shape.len() == 2 && [shape[1], shape[0]] == dims && same(&[[0, 1], [1, 0]]) {
            return Some(DramRef::of(
                self.src.buffer.clone(),
                true,
                self.src.generation,
            ));
        }
        None
    }

    /// Dimensions `a` and `b` swapped.
    pub(crate) fn swapped(&self, a: usize, b: usize) -> Strided {
        let mut v = self.clone();
        v.strides.swap(a, b);
        v
    }

    /// The view of the same elements as a tensor of `to`, if the reshape
    /// keeps them strided (PyTorch's `computeStride`, over the two
    /// coordinates of a matrix): each run of dimensions that `from`'s
    /// strides make contiguous may be split and merged freely.
    pub(crate) fn reshaped(&self, from: &[usize], to: &[usize]) -> Option<Strided> {
        if from.contains(&0) || to.contains(&0) {
            return None;
        }
        if from.is_empty() || to.is_empty() {
            return None;
        }
        let s = &self.strides;
        let mut out = vec![[0usize, 0]; to.len()];
        let scale = |x: [usize; 2], n: usize| [x[0] * n, x[1] * n];
        let mut view_d = to.len() as isize - 1;
        let mut chunk = s[from.len() - 1];
        let (mut tensor_numel, mut view_numel) = (1usize, 1usize);
        for d in (0..from.len()).rev() {
            tensor_numel *= from[d];
            if d == 0 || (from[d - 1] != 1 && s[d - 1] != scale(chunk, tensor_numel)) {
                while view_d >= 0 && (view_numel < tensor_numel || to[view_d as usize] == 1) {
                    out[view_d as usize] = scale(chunk, view_numel);
                    view_numel *= to[view_d as usize];
                    view_d -= 1;
                }
                if view_numel != tensor_numel {
                    return None;
                }
                if d > 0 {
                    chunk = s[d - 1];
                    tensor_numel = 1;
                    view_numel = 1;
                }
            }
        }
        if view_d != -1 {
            return None;
        }
        Some(Strided {
            src: self.src.clone(),
            base: self.base,
            strides: out,
        })
    }

    /// The view's elements (a tensor of `from`) laid out as a tensor of `to` that is runs of one
    /// source row in rows of `w` (attention's head split of a one-row projection, `[1, h hd]` as
    /// `[h, hd]`, which changes the stored matrix; or each head's first `hd` columns of a row that
    /// holds more, Qwen3.5's queries beside their gates; or one row of a multi-row result, as
    /// one output row, Inkling's `mixed.narrow(2, q, 1)`): the `RowSplit` for
    /// `Session::split_row`, where element `f` in row-major order is the source's `[at[0], at[1] +
    /// (f / w) stride + f % w]`, `at[1]` on a tile, `to` stored `[rows, w]`, `w` and the stride
    /// multiples of 16 (one row: the stride is `w`). `to` may be `from` (a view materialised as
    /// itself) or a reshape of it no strides express. `None` for anything else.
    pub(crate) fn row_split(
        &self,
        from: &[usize],
        to: &[usize],
    ) -> Option<tt_kernels::tensor::RowSplit> {
        let [rows, w] = stored_dims(to)?;
        let n = rows.checked_mul(w)?;
        let [r0, c0] = self.base;
        let [src_rows, src_cols] = self.src_dims();
        if rows == 0
            || w % 16 != 0
            || c0 % 32 != 0
            || r0 >= src_rows
            || from.len() != self.strides.len()
            || from.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(n)
        {
            return None;
        }
        // The second row's first element sets the stride (one row has none: `w`); every element
        // is then checked against it (as many as the source row holds at most: the span is inside
        // it first).
        let [r1, c1] = match rows {
            1 => [r0, c0 + w],
            _ => self.at(from, w),
        };
        let stride = c1.checked_sub(c0)?;
        let s = tt_kernels::tensor::RowSplit {
            at: [r0, c0],
            rows,
            w,
            stride,
        };
        if r1 != r0
            || stride < w
            || stride % 16 != 0
            || (rows - 1)
                .checked_mul(stride)
                .and_then(|x| x.checked_add(w + c0))
                .is_none_or(|end| end > src_cols)
        {
            return None;
        }
        (0..n)
            .all(|f| self.at(from, f) == [r0, c0 + (f / w) * stride + f % w])
            .then_some(s)
    }

    /// The view as the first `rows` rows and `cols` columns from column `first` (on a tile) of a
    /// source one tile row tall, in its own order: `(first, rows, cols)` for a read view of the
    /// same slots (`DramTensor::read_view`), no copy. A padded vocabulary's logits narrowed to the
    /// real one (`[1, 201024]` to `[1, 200058]`): a column prefix of one tile row, ragged where the
    /// source is not, which no whole-tile move takes. `None` for anything else, the whole source
    /// included ([`Strided::as_plain`]'s).
    pub(crate) fn row_prefix(&self, shape: &[usize]) -> Option<(usize, usize, usize)> {
        let [rows, cols] = stored_dims(shape)?;
        let [r0, c0] = self.base;
        let [src_rows, src_cols] = self.src_dims();
        if src_rows > 32
            || r0 != 0
            || c0 % 32 != 0
            || rows > src_rows
            || c0 + cols > src_cols
            || [rows, cols] == [src_rows, src_cols]
            || shape.len() != self.strides.len()
        {
            return None;
        }
        let plain = plain_strides(shape);
        // Rows down the source's rows, the last dimension along its columns: the source's
        // row-major order, each row of the view one of the source's.
        let ordered = shape
            .iter()
            .zip(&self.strides)
            .zip(&plain)
            .all(|((&n, s), p)| n == 1 || s == p);
        ordered.then_some((c0, rows, cols))
    }

    /// Is a `[r, c]` block at `at` of the source one the card can read where
    /// it lies: on tile boundaries, ragged only at the buffer's own edge?
    /// (`tt_kernels::tensor::block_ref`'s rule, checked here so an unfit view
    /// takes another path rather than an error.)
    fn block_fits(&self, [r0, c0]: [usize; 2], [r, c]: [usize; 2]) -> bool {
        let [rows, cols] = self.src_dims();
        r0 + r <= rows
            && c0 + c <= cols
            && r0 % 32 == 0
            && c0 % 32 == 0
            && (r % 32 == 0 || r0 + r == rows)
            && (c % 32 == 0 || c0 + c == cols)
    }

    /// The block a batched matmul reads for each index of `batch` (a tensor
    /// of `shape` is `[lead.., r, c]`, `lead` broadcast to `batch` from the
    /// right): its first element, and whether it is read transposed. `None`
    /// unless the last two dimensions are a block of the source (or its
    /// transpose) and every block fits ([`Strided::block_fits`]) or every block
    /// is whole rows of the source (heads stacked in a `[h s, d]` buffer, which
    /// `Session::matmul_dram_batched` gathers into whole tile rows).
    pub(crate) fn matrix_blocks(&self, shape: &[usize], batch: &[usize]) -> Option<Vec<Block>> {
        let n = shape.len();
        if n < 2 || batch.len() < n - 2 {
            return None;
        }
        let [r, c] = [shape[n - 2], shape[n - 1]];
        let ok = |k: usize, want: [usize; 2]| shape[k] == 1 || self.strides[k] == want;
        let transposed = if ok(n - 2, [1, 0]) && ok(n - 1, [0, 1]) {
            false
        } else if ok(n - 2, [0, 1]) && ok(n - 1, [1, 0]) {
            true
        } else {
            return None;
        };
        let extent = if transposed { [c, r] } else { [r, c] };
        let lead = n - 2;
        let pad = batch.len() - lead;
        let count: usize = batch.iter().product();
        let [rows, cols] = self.src_dims();
        let mut fits = true;
        let mut whole_rows = true;
        let mut blocks = Vec::with_capacity(count);
        for flat in 0..count {
            let [mut r0, mut c0] = self.base;
            let mut rest = flat;
            for k in (0..batch.len()).rev() {
                let i = rest % batch[k];
                rest /= batch[k];
                if k >= pad && shape[k - pad] != 1 {
                    r0 += i * self.strides[k - pad][0];
                    c0 += i * self.strides[k - pad][1];
                }
            }
            fits &= self.block_fits([r0, c0], extent);
            whole_rows &= c0 == 0 && extent[1] == cols && r0 + extent[0] <= rows;
            if !fits && !whole_rows {
                return None;
            }
            blocks.push(Block {
                at: [r0, c0],
                transposed,
            });
        }
        Some(blocks)
    }

    /// Whole-tile moves that lay a tensor of `out` out by `strides` -- the
    /// layout of a view, filling a new `[rows, cols]` buffer one to one
    /// (returned with the moves) -- from `pieces`, views of one buffer
    /// concatenated along `dim` (one piece: the tensor itself, whose strides
    /// may be zero along dimensions it broadcasts over). Each output tile
    /// must be one tile of the source: each of its rows a run of the
    /// layout's innermost column dimension, read along a row of the source,
    /// the rows the source's next ones, the block starting on a tile and
    /// ragged only at the source's edge ([`Strided::block_fits`]). This is
    /// how an element-wise op meets an operand in a view's own layout: RoPE's
    /// `cos` table repeated over the heads of a projection's row, and its
    /// halves swapped (`cat` of two views of the projection). `None` where a
    /// tile is not one source tile (a head of 32 columns: halves of 16).
    pub(crate) fn layout_moves(
        pieces: &[(&Strided, &[usize])],
        dim: usize,
        out: &[usize],
        strides: &[[usize; 2]],
    ) -> Option<([usize; 2], Vec<BlockMove>)> {
        let first = pieces.first()?.0;
        let layout = Strided {
            src: first.src.clone(),
            base: [0, 0],
            strides: strides.to_vec(),
        };
        let [rows, cols] = layout.covered(out)?;
        if pieces.iter().any(|(v, s)| {
            v.src.buffer.id != first.src.buffer.id || v.src.transposed || s.len() != out.len()
        }) {
            return None;
        }
        // The extent of the innermost dimension along the columns: a tile row
        // must not carry out of it, so that it is one run of the pieces.
        let run = (0..out.len())
            .find(|&k| out[k] > 1 && strides[k] == [0, 1])
            .map_or(1, |k| out[k]);
        // Each dimension lies along one axis, so an element's place in the source is the sum of its row's part and
        // its column's: each part once a row and once a column, where a tensor has a million elements and more.
        let along =
            [0, 1].map(|axis| Along::of(pieces, dim, out, strides, axis, [rows, cols][axis]));
        let mut moves: Vec<BlockMove> = Vec::new();
        for ti in 0..rows.div_ceil(32) {
            let rr = (rows - ti * 32).min(32);
            for tj in 0..cols.div_ceil(32) {
                let cc = (cols - tj * 32).min(32);
                if (tj * 32) % run + cc > run {
                    return None;
                }
                let (r, c) = (ti * 32, tj * 32);
                let piece = along[0]
                    .piece(r)
                    .or_else(|| along[1].piece(c))
                    .or_else(|| {
                        // The dimension is of one element: the first piece that has it.
                        pieces.iter().position(|(_, s)| s[dim] > 0)
                    })?;
                if !along[0].is_run(piece, [r, rr], [1, 0])
                    || !along[1].is_run(piece, [c, cc], [0, 1])
                {
                    return None;
                }
                let (base, a, b) = (
                    pieces[piece].0.base,
                    along[0].at(piece, r),
                    along[1].at(piece, c),
                );
                let s0 = [base[0] + a[0] + b[0], base[1] + a[1] + b[1]];
                if !first.block_fits(s0, [rr, cc]) {
                    return None;
                }
                // A tile next to the last one in the source too extends its move.
                match moves.last_mut() {
                    Some(m)
                        if m.to[0] == ti * 32
                            && m.extent[0] == rr
                            && m.to[1] + m.extent[1] == tj * 32
                            && m.from[0] == s0[0]
                            && m.from[1] + m.extent[1] == s0[1] =>
                    {
                        m.extent[1] += cc;
                    }
                    _ => moves.push(BlockMove {
                        from: s0,
                        to: [ti * 32, tj * 32],
                        extent: [rr, cc],
                        transposed: false,
                    }),
                }
            }
        }
        Some(([rows, cols], moves))
    }

    /// Whole-tile moves that build the plain matrix of a tensor of `to`
    /// holding this view's elements (of a tensor of `from`) in row-major
    /// order -- `to` may be `from` itself, or a reshape no strides express,
    /// such as attention's heads merged back into `[b, s, d]`. Each output
    /// tile must be one source tile, or one source tile transposed: the view's
    /// last dimension contiguous along the source's rows (or, transposed, down
    /// its columns), each of the tile's rows inside one row of the view, and
    /// each output tile's rows the source's next rows (columns). A ragged last
    /// tile row or column is taken where the source block ends at the source's
    /// own edge too ([`Strided::block_fits`]): 197 tokens' heads, a slice of
    /// columns of a projection. Adjacent tiles that are adjacent in the source
    /// too are one move.
    pub(crate) fn tile_moves(&self, from: &[usize], to: &[usize]) -> Option<Vec<BlockMove>> {
        let [p, c] = stored_dims(to)?;
        let last = *from.last()?;
        let transposed = match self.strides.last()? {
            [0, 1] => false,
            [1, 0] => true,
            _ => return None,
        };
        if p == 0 || c == 0 || last == 0 {
            return None;
        }
        // Along an output row, and down an output column, in the source.
        let (along, down) = if transposed { (0, 1) } else { (1, 0) };
        let step = |s: [usize; 2], axis: usize, n: usize| {
            let mut s = s;
            s[axis] += n;
            s
        };
        let mut moves: Vec<BlockMove> = Vec::new();
        for ti in 0..p.div_ceil(32) {
            let rows = (p - ti * 32).min(32);
            for tj in 0..c.div_ceil(32) {
                let cols = (c - tj * 32).min(32);
                let f0 = ti * 32 * c + tj * 32;
                let s0 = self.at(from, f0);
                let extent = if transposed {
                    [cols, rows]
                } else {
                    [rows, cols]
                };
                if !self.block_fits(s0, extent) {
                    return None;
                }
                // Each row of the tile is a run inside one row of the view, so the last
                // dimension's stride carries it along the source; and the rows are the
                // source's next ones.
                if (0..rows).any(|a| (f0 + a * c) % last + cols > last)
                    || (1..rows).any(|a| self.at(from, f0 + a * c) != step(s0, down, a))
                {
                    return None;
                }
                let to_at = [ti * 32, tj * 32];
                match moves.last_mut() {
                    Some(m)
                        if m.to[0] == to_at[0]
                            && m.extent[0] == rows
                            && m.to[1] + m.extent[1] == to_at[1]
                            && step(m.from, along, m.extent[1]) == s0 =>
                    {
                        m.extent[1] += cols;
                    }
                    _ => moves.push(BlockMove {
                        from: s0,
                        to: to_at,
                        extent: [rows, cols],
                        transposed,
                    }),
                }
            }
        }
        Some(moves)
    }
}

/// What the rows (or the columns) of a layout give to their elements' places in the pieces it is laid from
/// ([`Strided::layout_moves`]).
struct Along {
    /// The piece of each position, where the pieces are joined along a dimension of this axis.
    piece: Option<Vec<usize>>,
    /// For each piece, each position's part of the place in the buffer.
    at: Vec<Vec<[usize; 2]>>,
}

impl Along {
    fn of(
        pieces: &[(&Strided, &[usize])],
        dim: usize,
        out: &[usize],
        strides: &[[usize; 2]],
        axis: usize,
        len: usize,
    ) -> Self {
        let here: Vec<usize> = (0..out.len())
            .filter(|&k| out[k] > 1 && strides[k][axis] > 0)
            .collect();
        let index = |p: usize, k: usize| p / strides[k][axis] % out[k];
        // Where each piece starts along the dimension they are joined in.
        let starts: Vec<usize> = pieces
            .iter()
            .scan(0, |end, (_, s)| Some(std::mem::replace(end, *end + s[dim])))
            .collect();
        let holder = |p: usize| {
            let i = index(p, dim);
            let holds = |&n: &usize| (starts[n]..starts[n] + pieces[n].1[dim]).contains(&i);
            (0..pieces.len()).find(holds).unwrap_or(pieces.len())
        };
        let piece = here.contains(&dim).then(|| (0..len).map(holder).collect());
        let part = |n: usize, p: usize| {
            here.iter().fold([0, 0], |[r, c], &k| {
                let first = if k == dim { starts[n] } else { 0 };
                let i = index(p, k).saturating_sub(first);
                let [sr, sc] = pieces[n].0.strides[k];
                [r + i * sr, c + i * sc]
            })
        };
        let at = (0..pieces.len())
            .map(|n| (0..len).map(|p| part(n, p)).collect())
            .collect();
        Self { piece, at }
    }

    fn piece(&self, p: usize) -> Option<usize> {
        self.piece.as_ref().map(|of| of[p])
    }

    fn at(&self, piece: usize, p: usize) -> [usize; 2] {
        self.at[piece][p]
    }

    /// Whether the `n` positions from `first` are all of `piece`, each `step` past the one before.
    fn is_run(&self, piece: usize, [first, n]: [usize; 2], step: [usize; 2]) -> bool {
        let Some(at) = self.at.get(piece) else {
            return false;
        };
        let held = |p: usize| self.piece(p).is_none_or(|of| of == piece);
        let next = |p: usize| at[p] == [at[p - 1][0] + step[0], at[p - 1][1] + step[1]];
        (first..first + n).all(|p| held(p) && (p == first || next(p)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Buffer, DramRef};
    use std::sync::Arc;

    #[test]
    fn full_source_coverage_requires_each_element_once() {
        let plain = view(64, 96, &[64, 96]);
        assert!(plain.covers_source(&[64, 96]));
        let split = plain.reshaped(&[64, 96], &[2, 32, 3, 32]).unwrap();
        for a in 0..4 {
            for b in 0..4 {
                let mut shape = [2, 32, 3, 32];
                shape.swap(a, b);
                assert!(split.swapped(a, b).covers_source(&shape));
            }
        }
        assert!(view(128, 1, &[128, 1])
            .reshaped(&[128, 1], &[128])
            .unwrap()
            .covers_source(&[128]));
        assert!(!plain.covers_source(&[32, 96]));
        let mut invalid = plain;
        invalid.base = [1, 0];
        assert!(!invalid.covers_source(&[64, 96]));
        invalid.base = [0, 0];
        invalid.strides[0] = [0, 0];
        assert!(!invalid.covers_source(&[64, 96]));
        invalid.strides[0] = [2, 0];
        assert!(!invalid.covers_source(&[64, 96]));
    }

    /// A view of a `[rows, cols]` buffer nobody frees (a test-only device).
    pub(super) fn view(rows: usize, cols: usize, shape: &[usize]) -> Strided {
        let buffer = Arc::new(Buffer {
            id: crate::server::BufferName::NONE,
            device: crate::TtDevice::new(u16::MAX),
            rows,
            cols,
            parent: None,
            storage: crate::storage::StorageFormat::F32,
            plain: Default::default(),
        });
        let v = Strided::of(&DramRef::of(buffer.clone(), false, 0), shape);
        // Never dropped: dropping would free buffer 0 on a device no one
        // attached.
        std::mem::forget(buffer);
        v
    }

    /// Every element of a view, by the definition: unravel, then strides.
    fn elements(v: &Strided, shape: &[usize]) -> Vec<[usize; 2]> {
        (0..shape.iter().product())
            .map(|f| v.at(shape, f))
            .collect()
    }

    type Piece<'a> = (&'a Strided, &'a [usize]);

    /// [`Strided::layout_moves`] by its definition, an element at a time: the whole tiles of `out`, each the source
    /// tile its elements name, or `None`.
    fn tiles_by_definition(
        pieces: &[(&Strided, &[usize])],
        dim: usize,
        out: &[usize],
        strides: &[[usize; 2]],
    ) -> Option<Vec<([usize; 2], [usize; 2])>> {
        let layout = Strided {
            strides: strides.to_vec(),
            ..view(1, 1, &[1])
        };
        let [rows, cols] = layout.covered(out)?;
        let run = (0..out.len())
            .find(|&k| out[k] > 1 && strides[k] == [0, 1])
            .map_or(1, |k| out[k]);
        let source = |pos: [usize; 2]| {
            let mut idx: Vec<usize> = (0..out.len())
                .map(|k| match strides[k] {
                    _ if out[k] == 1 => 0,
                    [s, 0] => pos[0] / s % out[k],
                    [_, s] => pos[1] / s % out[k],
                })
                .collect();
            for (n, (v, s)) in pieces.iter().enumerate() {
                if idx[dim] < s[dim] {
                    let flat = idx.iter().zip(*s).fold(0, |f, (&i, &d)| f * d + i);
                    return (n, v.at(s, flat));
                }
                idx[dim] -= s[dim];
            }
            unreachable!("the pieces are as long as `out`")
        };
        let mut tiles = Vec::new();
        for r in (0..rows).step_by(32) {
            for c in (0..cols).step_by(32) {
                let extent = [(rows - r).min(32), (cols - c).min(32)];
                let (n, at) = source([r, c]);
                let whole = (0..extent[0]).all(|a| {
                    (0..extent[1]).all(|b| source([r + a, c + b]) == (n, [at[0] + a, at[1] + b]))
                });
                if c % run + extent[1] > run || !whole || !pieces[0].0.block_fits(at, extent) {
                    return None;
                }
                tiles.push(([r, c], at));
            }
        }
        Some(tiles)
    }

    #[test]
    fn layout_moves_are_the_definitions_tiles() {
        let (mut laid, mut refused) = (0, 0);
        for (b, h, t, d) in [
            (1, 2, 32, 64),
            (2, 3, 64, 64),
            (2, 2, 40, 64),
            (1, 4, 1, 128),
            (4, 2, 7, 32),
            (3, 1, 96, 48),
        ] {
            let out = [b, h, t, d];
            // The heads along a projection's columns, the heads stacked, and a layout that covers nothing.
            let layouts = [
                [[t, 0], [0, d], [1, 0], [0, 1]],
                [[h * t, 0], [t, 0], [1, 0], [0, 1]],
                [[1, 0], [0, d], [b, 0], [0, 1]],
                [[t, 0], [0, 1], [1, 0], [0, h]],
                [[2 * t, 0], [0, d], [1, 0], [0, 1]],
            ];
            let table = view(t, d, &[1, 1, t, d]);
            let repeated = Strided {
                strides: vec![[0, 0], [0, 0], [1, 0], [0, 1]],
                ..table
            };
            let heads = view(b * t, h * d, &[b, t, h * d])
                .reshaped(&[b, t, h * d], &[b, t, h, d])
                .unwrap()
                .swapped(1, 2);
            let half = |first: usize| {
                let mut v = heads.clone();
                v.base[1] += first;
                v
            };
            let (low, high) = (half(0), half(d / 2));
            let halves = [b, h, t, d / 2];
            let along_rows = [b, h, t, d];
            for strides in &layouts {
                let cases: [(&[Piece<'_>], usize); 3] = [
                    (&[(&repeated, &along_rows)], 0),
                    (&[(&heads, &along_rows)], 0),
                    (&[(&high, &halves), (&low, &halves)], 3),
                ];
                for (pieces, dim) in cases {
                    let want = tiles_by_definition(pieces, dim, &out, strides);
                    let got =
                        Strided::layout_moves(pieces, dim, &out, strides).map(|(_, moves)| {
                            let mut tiles: Vec<_> = moves
                                .iter()
                                .flat_map(|m| {
                                    (0..m.extent[1]).step_by(32).map(|c| {
                                        ([m.to[0], m.to[1] + c], [m.from[0], m.from[1] + c])
                                    })
                                })
                                .collect();
                            tiles.sort_unstable();
                            tiles
                        });
                    match want {
                        Some(_) => laid += 1,
                        None => refused += 1,
                    }
                    assert_eq!(got, want, "{out:?} by {strides:?}, {} pieces", pieces.len());
                }
            }
        }
        assert!(laid > 20 && refused > 20, "{laid} laid, {refused} refused");
    }

    #[test]
    fn heads_split_by_a_reshape_and_a_swap_are_blocks_of_the_projection() {
        let (b, s, h, dk) = (2, 64, 2, 32);
        let x = view(b * s, h * dk, &[b, s, h * dk]);
        let split = x.reshaped(&[b, s, h * dk], &[b, s, h, dk]).unwrap();
        assert_eq!(split.strides, vec![[s, 0], [1, 0], [0, dk], [0, 1]]);
        let heads = split.swapped(1, 2);
        let blocks = heads.matrix_blocks(&[b, h, s, dk], &[b, h]).unwrap();
        let at: Vec<_> = blocks.iter().map(|x| (x.at, x.transposed)).collect();
        assert_eq!(
            at,
            vec![
                ([0, 0], false),
                ([0, 32], false),
                ([64, 0], false),
                ([64, 32], false)
            ]
        );
        // `K^T`: the same blocks, read transposed.
        let kt = heads.swapped(2, 3);
        let blocks = kt.matrix_blocks(&[b, h, dk, s], &[b, h]).unwrap();
        assert!(blocks.iter().all(|x| x.transposed));
        assert_eq!(blocks[3].at, [64, 32]);
    }

    #[test]
    fn a_reshape_the_strides_cannot_express_is_refused_and_tile_moves_build_it() {
        let (b, s, h, dk) = (2, 64, 2, 32);
        // A batched product's output, `[b h s, dk]`, as `[b, h, s, dk]`,
        // swapped to `[b, s, h, dk]` and merged to `[b, s, d]`.
        let ctx = view(b * h * s, dk, &[b, h, s, dk]).swapped(1, 2);
        let from = [b, s, h, dk];
        assert!(ctx.reshaped(&from, &[b, s, h * dk]).is_none());
        let moves = ctx.tile_moves(&from, &[b, s, h * dk]).unwrap();
        // Every output element comes from the view's element in that
        // row-major position.
        let want = elements(&ctx, &from);
        assert_eq!(sources(&moves, h * dk, want.len()), want);
        // One move per head and batch element's 2 tile rows.
        assert_eq!(moves.len(), b * h * (s / 32));
    }

    #[test]
    fn ragged_edges_are_tile_moves_where_the_source_ends_too() {
        // ViT's fused projection `[197, 576]`: the columns of `k`.
        let qkv = view(197, 576, &[1, 197, 576]);
        let mut k = qkv;
        k.base = [0, 192];
        let from = [1, 197, 192];
        let moves = k
            .tile_moves(&from, &from)
            .expect("a column block to the source's last row");
        let want = elements(&k, &from);
        assert_eq!(sources(&moves, 192, want.len()), want);
        // Its heads `[1, 3, 197, 64]` laid out flat are `[591, 64]`: a tile row crosses from one
        // head's last rows to the next head's first, which no single source block holds (a batched
        // matmul reads the heads in place instead, `matrix_blocks`).
        let heads = k.reshaped(&from, &[1, 197, 3, 64]).unwrap().swapped(1, 2);
        assert!(heads
            .tile_moves(&[1, 3, 197, 64], &[1, 3, 197, 64])
            .is_none());
        // Transposed: a `[70, 40]` buffer read as `[40, 70]`, ragged both ways at its edges.
        let t = view(70, 40, &[70, 40]).swapped(0, 1);
        let moves = t
            .tile_moves(&[40, 70], &[40, 70])
            .expect("a transposed ragged copy");
        let want = elements(&t, &[40, 70]);
        assert_eq!(sources(&moves, 70, want.len()), want);
        // Not at the source's edge: rows 0..197 of a 300-row buffer end inside a tile.
        let tall = view(300, 64, &[300, 64]);
        let mut first = tall;
        first.strides = vec![[1, 0], [0, 1]];
        assert!(first.tile_moves(&[197, 64], &[197, 64]).is_none());
        // A tile row of the output that crosses a row of the view: `[2, 40]` read as `[80]`.
        let v = view(2, 40, &[2, 40]);
        assert!(v.tile_moves(&[2, 40], &[1, 80]).is_none());
    }

    /// Where each output element of `moves` comes from, by the moves.
    fn sources(moves: &[BlockMove], c: usize, n: usize) -> Vec<[usize; 2]> {
        let mut got = vec![[usize::MAX; 2]; n];
        for m in moves {
            for i in 0..m.extent[0] {
                for j in 0..m.extent[1] {
                    got[(m.to[0] + i) * c + m.to[1] + j] = if m.transposed {
                        [m.from[0] + j, m.from[1] + i]
                    } else {
                        [m.from[0] + i, m.from[1] + j]
                    };
                }
            }
        }
        got
    }

    #[test]
    fn a_view_of_transposed_blocks_is_built_by_transposing_tile_moves() {
        // `K`'s gradient through `K^T`: `[b h dk, s]` stacked products as
        // `[b, h, dk, s]`, transposed back to `[b, h, s, dk]`, swapped to
        // `[b, s, h, dk]` and merged to `[b, s, d]`.
        let (b, s, h, dk) = (2, 64, 2, 32);
        let g = view(b * h * dk, s, &[b, h, dk, s])
            .swapped(2, 3)
            .swapped(1, 2);
        let from = [b, s, h, dk];
        let to = [b, s, h * dk];
        let merged = g.reshaped(&from, &to).unwrap_or_else(|| g.clone());
        let from = if merged.strides.len() == 3 {
            &to[..]
        } else {
            &from[..]
        };
        let moves = merged.tile_moves(from, &to).unwrap();
        assert!(moves.iter().all(|m| m.transposed));
        assert_eq!(
            sources(&moves, h * dk, b * s * h * dk),
            elements(&merged, from)
        );
    }

    #[test]
    fn a_restrided_view_names_the_same_elements() {
        for (from, to) in [
            (vec![4, 6, 8], vec![24, 8]),
            (vec![4, 6, 8], vec![4, 48]),
            (vec![4, 6, 8], vec![4, 6, 2, 4]),
            (vec![2, 1, 3, 4], vec![6, 4]),
        ] {
            let v = view(
                from[..from.len() - 1].iter().product(),
                from[from.len() - 1],
                &from,
            );
            match v.reshaped(&from, &to) {
                Some(r) => assert_eq!(elements(&r, &to), elements(&v, &from), "{from:?} -> {to:?}"),
                None => assert_eq!(to, vec![4, 48], "{from:?} -> {to:?} refused"),
            }
        }
    }

    #[test]
    fn a_head_split_of_one_row_is_a_row_split_and_nothing_else_is() {
        // Inkling's queries: `[1, 1, 24 128]` as `[1, 1, 24, 128]`, element `f` at column `f`.
        let q = view(1, 3072, &[1, 1, 3072]);
        let split = q.reshaped(&[1, 1, 3072], &[1, 1, 24, 128]).unwrap();
        let shape = [1, 1, 24, 128];
        let run = tt_kernels::tensor::RowSplit::run;
        assert_eq!(split.row_split(&shape, &shape), Some(run([0, 0], 24, 128)));
        assert!(elements(&split, &shape)
            .iter()
            .enumerate()
            .all(|(f, &at)| at == [0, f]));
        // Rows of 16 (the position state's `d_rel`), from a later tile, in a row of a taller source.
        let mut v = view(4, 1024, &[1, 384]);
        v.base = [3, 64];
        let heads = v.reshaped(&[1, 384], &[1, 24, 16]).unwrap();
        assert_eq!(
            heads.row_split(&[1, 24, 16], &[1, 24, 16]),
            Some(run([3, 64], 24, 16))
        );
        // Each head's first half of a row of two halves a head (Qwen3.5's queries beside their
        // gates): rows of 128 at a stride of 256.
        let qg = view(1, 4096, &[1, 1, 4096])
            .reshaped(&[1, 1, 4096], &[1, 1, 16, 256])
            .unwrap();
        let mut q = qg;
        q.strides[3] = [0, 1];
        assert_eq!(
            q.row_split(&[1, 1, 16, 128], &[1, 1, 16, 128]),
            Some(tt_kernels::tensor::RowSplit {
                at: [0, 0],
                rows: 16,
                w: 128,
                stride: 256
            })
        );
        // A reshape no strides express: `[24, 128]`'s view as itself read as `[48, 64]`.
        assert_eq!(
            split.row_split(&shape, &[48, 64]),
            Some(run([0, 0], 48, 64))
        );
        // Not: one row (a plain view), rows of 8, a start inside a tile, heads swapped first, a
        // second source row, more than the source holds.
        assert!(q.row_split(&[1, 1, 3072], &[1, 1, 3072]).is_none());
        let narrow = q.reshaped(&[1, 1, 3072], &[1, 1, 384, 8]).unwrap();
        assert!(narrow.row_split(&[1, 1, 384, 8], &[1, 1, 384, 8]).is_none());
        let mut inside = split.clone();
        inside.base = [0, 16];
        assert!(inside
            .row_split(&[1, 1, 23, 128], &[1, 1, 23, 128])
            .is_none());
        let swapped = split.swapped(2, 3);
        assert!(swapped
            .row_split(&[1, 1, 128, 24], &[1, 1, 128, 24])
            .is_none());
        let two = view(2, 256, &[2, 256])
            .reshaped(&[2, 256], &[2, 2, 128])
            .unwrap();
        assert!(two.row_split(&[2, 2, 128], &[2, 2, 128]).is_none());
        let mut late = split;
        late.base = [0, 32];
        assert!(late.row_split(&shape, &shape).is_none());
    }

    #[test]
    fn a_prefix_of_one_tile_row_is_a_read_view_and_nothing_else_is() {
        // Inkling's logits: `[1, 201024]` narrowed to `[1, 200058]`.
        let logits = view(1, 201_024, &[1, 201_024]);
        assert_eq!(logits.row_prefix(&[1, 200_058]), Some((0, 1, 200_058)));
        // Columns from a later tile, of the first rows of a source one tile row tall.
        let mut v = view(5, 300, &[5, 300]);
        v.base = [0, 64];
        assert_eq!(v.row_prefix(&[3, 100]), Some((64, 3, 100)));
        // Not: the whole source, a start inside a tile, rows from the second, a source taller
        // than a tile row, the columns transposed.
        assert!(logits.row_prefix(&[1, 201_024]).is_none());
        let mut inside = logits;
        inside.base = [0, 7];
        assert!(inside.row_prefix(&[1, 100]).is_none());
        let mut second = v;
        second.base = [1, 0];
        assert!(second.row_prefix(&[2, 100]).is_none());
        assert!(view(40, 64, &[40, 64]).row_prefix(&[40, 50]).is_none());
        let t = view(4, 64, &[4, 64]).swapped(0, 1);
        assert!(t.row_prefix(&[50, 4]).is_none());
    }

    #[test]
    fn a_plain_view_is_recognised_and_a_transpose_too() {
        let v = view(64, 32, &[2, 32, 32]);
        assert!(v.as_plain(&[2, 32, 32]).is_some());
        let t = view(64, 32, &[64, 32]).swapped(0, 1);
        assert!(t.as_plain(&[32, 64]).unwrap().transposed);
        assert!(v.swapped(1, 2).as_plain(&[2, 32, 32]).is_none());
    }
}
