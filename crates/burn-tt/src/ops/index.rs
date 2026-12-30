//! Indexing compositions: `gather_nd` and `scatter_nd`.
//!
//! Every method here is a composition of resident primitives; the host builds
//! address metadata only and never sees a tensor value.
//!
//! # `gather_nd` / `scatter_nd`
//!
//! `indices` has shape `[..., K]`, `data` has shape `[d_0, ..., d_{D-1}]` and the
//! last axis of `indices` names the leading `K` axes of `data`; the slice
//! `data[i_0, ..., i_{K-1}]` has the remaining `D - K` axes. Both ops view `data`
//! as `[P, R]` (`P = d_0 * ... * d_{K-1}`, `R = d_K * ... * d_{D-1}`) and the batch
//! of `N = prod(indices.shape[..M-1])` index tuples as `N` rows of it.
//!
//! The flat row `sum_j i_j * stride_j` is computed on the device with the native
//! integer ops. **Every coordinate is bounds-checked against its own axis**, not
//! only the flat row: coordinate `j` is read back through the checked resident
//! gather (`Session::gather_indexed`, DOMAIN code 11 outside `[0, d_j)`) from a
//! device-side `0..d_j` table, and the flat row is built from those checked
//! copies. A tuple like `[0, 5]` into a `[3, 4]` tensor therefore fails although
//! its flat row `5` is inside `[12]`. Flex (the oracle for in-range tuples) does
//! no per-coordinate check: its flat offset wraps negatives into a panic and lets
//! a coordinate overflow its axis into the next one.
//!
//! * `gather_nd` selects the `N` rows of `[P, R]` with the resident select
//!   (raw datums, any F32/BF16/I32 payload bit-exact).
//! * `scatter_nd(Add)` is the resident `select_add` over `[P, R]`: duplicates
//!   fold in index order, `((data + v_0) + v_1) + ...`, as Flex's sequential
//!   `+=` does.
//! * `scatter_nd(Assign)`: **the last writer in index order wins** (Flex's
//!   sequential overwrite). One row scatter on the card (`Session::scatter_rows`,
//!   the mover's `SCATTER_ROWS`): a tile copy of the data, then each tuple's row
//!   written at the row the card holds, a repeated row from its last tuple. With
//!   `K = 1` the indices are read where they are and the mover's own `DOMAIN`
//!   check is the coordinate's, so a cache write at a resident position is one
//!   op. Packed storage keeps the mask loop of `Mul` below.
//! * `scatter_nd(Mul | Min | Max)` run the same per-tuple loop as Assign, so
//!   duplicates fold in index order as Flex's sequential update does (Burn leaves
//!   the order undefined; ours is Flex's). `Mul` replaces the row by
//!   `current * value`; `Min`/`Max` replace an element only when `value < current`
//!   (`value > current`) is true, so a NaN on either side never replaces and
//!   `-0.0` against `0.0` keeps the element already there, as Flex's
//!   `if b < cur { cur = b }` does.

use super::card_op::{card_op_always, float, int, on_card};
use super::*;
use crate::server::IndexShape;
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::Backend;
use burn_tensor::{Int, Tensor};
use tt_kernels::index::Repeats;

/// Multi-dimensional gather: see the module documentation.
pub fn float_gather_nd(data: TtTensor, indices: TtTensor) -> TtTensor {
    gather_nd(data, indices, "float_gather_nd")
}

/// Multi-dimensional scatter: every reduction; see the module documentation.
pub fn float_scatter_nd(
    data: TtTensor,
    indices: TtTensor,
    values: TtTensor,
    reduction: IndexingUpdateOp,
) -> TtTensor {
    let last = Repeats::LastWins;
    scatter_nd(data, indices, values, reduction, last, "float_scatter_nd")
}

/// `table` with `values`' row `i` at its row `rows[i]` (`[n, 1]`), each row named once: bit for bit
/// `table.scatter_nd(rows, values, Assign)`, on any backend.
///
/// That op promises that the last of two equal indices wins, which past 32 of them keeps every
/// batch of a tile column on one unit of the card. A cache's write names no row twice, and says so
/// here: its batches are dealt over the units. A row that is named twice all the same holds data of
/// any of its values (`tt_kernels::index::Repeats::Unordered`); every other row is exact.
pub fn write_rows<B: Backend, const D: usize>(
    table: Tensor<B, D>,
    rows: &Tensor<B, 2, Int>,
    values: Tensor<B, D>,
) -> Tensor<B, D> {
    if !on_card::<B>() {
        return table.scatter_nd(rows.clone(), values, IndexingUpdateOp::Assign);
    }
    let (dims, dtype) = (table.dims(), table.dtype());
    let made = card_op_always(
        "burn-tt:write_rows",
        [
            float(table).expect("a table is a float tensor"),
            float(values).expect("a table's values are a float tensor"),
            int(rows.clone()),
        ],
        [(&dims, dtype)],
        |[table, values, rows]| [write_rows_tt(table, rows, values)],
    );
    let [y] = made.expect("on a card's backend: asked above");
    y.float()
}

fn write_rows_tt(table: TtTensor, rows: TtTensor, values: TtTensor) -> TtTensor {
    let _op = crate::report::enter("cache/write_rows", true);
    let (assign, once) = (IndexingUpdateOp::Assign, Repeats::Unordered);
    let y = scatter_nd(table, rows, values, assign, once, "write_rows");
    crate::report::made(true);
    y
}

pub fn int_gather_nd(data: TtTensor, indices: TtTensor) -> TtTensor {
    gather_nd(data, indices, "int_gather_nd")
}

pub fn int_scatter_nd(
    data: TtTensor,
    indices: TtTensor,
    values: TtTensor,
    reduction: IndexingUpdateOp,
) -> TtTensor {
    let last = Repeats::LastWins;
    scatter_nd(data, indices, values, reduction, last, "int_scatter_nd")
}

/// `tensor` as `shape`: a free view when the stored matrix is the same,
/// otherwise a device repack of its logical elements in order. (A reshape that
/// changes the stored matrix of an integer tensor has no view form.)
pub(super) fn restack(tensor: &TtTensor, shape: Vec<usize>) -> TtTensor {
    let from = tensor.shape().to_vec();
    if from == shape {
        return tensor.clone();
    }
    let free = crate::tensor::stored_dims(&from) == crate::tensor::stored_dims(&shape)
        && !tensor.is_view()
        && !tensor.is_transposed();
    if free && tensor.is_storable() {
        return reshaped(tensor.clone(), shape.into());
    }
    let count: usize = shape.iter().product();
    mapped_native(&[tensor], (0..count).map(|i| (0, i)).collect(), shape)
}

/// Geometry shared by the `_nd` ops, validated.
struct Nd {
    /// Index tuples: `prod(indices.shape[..M-1])`.
    n: usize,
    /// Leading data axes the tuples name.
    k: usize,
    /// `prod(data.shape[..k])`.
    rows: usize,
    /// `prod(data.shape[k..])`.
    rest: usize,
    /// Row stride of each named axis.
    strides: Vec<usize>,
    /// `indices.shape[..M-1] ++ data.shape[k..]`.
    out_shape: Vec<usize>,
}

fn nd_geometry(name: &str, data: &TtTensor, indices: &TtTensor, extra: &str) -> Nd {
    let shape = data.shape().to_vec();
    let idx = indices.shape().to_vec();
    let refuse = |why: &str| -> ! {
        fail(
            name,
            format_args!(
                "{why}: data=({}), indices=({}){extra}",
                context(data),
                context(indices)
            ),
        )
    };
    if indices.dtype() != DType::I32 {
        refuse("indices must be I32");
    }
    if data.device != indices.device
        || !data.is_storable()
        || !indices.is_storable()
        || !crate::server::supports_dram(data.device)
    {
        refuse("tensors must be resident-storable on one device with GDDR");
    }
    if idx.is_empty() || shape.is_empty() || idx.contains(&0) || shape.contains(&0) {
        refuse("empty tensors and rank-0 indices are not supported");
    }
    let k = idx[idx.len() - 1];
    if k == 0 || k > shape.len() {
        refuse("the last index axis K must satisfy 1 <= K <= data rank");
    }
    let mut out_shape = idx[..idx.len() - 1].to_vec();
    out_shape.extend_from_slice(&shape[k..]);
    if out_shape.is_empty() {
        refuse("a rank-0 result is not supported");
    }
    let rows: usize = shape[..k].iter().product();
    if rows > i32::MAX as usize {
        refuse("the named axes exceed the I32 index range");
    }
    let mut strides = vec![1; k];
    for j in (0..k.saturating_sub(1)).rev() {
        strides[j] = strides[j + 1] * shape[j + 1];
    }
    Nd {
        n: idx[..idx.len() - 1].iter().product(),
        k,
        rows,
        rest: shape[k..].iter().product(),
        strides,
        out_shape,
    }
}

/// The flat row of every index tuple, `[N]` `I32`, each coordinate checked
/// against its own axis on the device (module documentation).
fn nd_flat_rows(data: &TtTensor, indices: &TtTensor, nd: &Nd) -> TtTensor {
    let device = data.device;
    let shape = data.shape().to_vec();
    let mut flat: Option<TtTensor> = None;
    for (j, &extent) in shape.iter().enumerate().take(nd.k) {
        let coordinate = mapped_native(
            &[indices],
            (0..nd.n).map(|i| (0, i * nd.k + j)).collect(),
            vec![nd.n],
        );
        // The checked resident gather is the domain test: the table holds
        // 0..extent, so the copy equals the coordinate and anything outside
        // [0, extent) is a DOMAIN fault before any datum moves.
        let id = crate::server::metadata(
            device,
            (0..extent).map(|i| i as u32).collect(),
            [1, extent],
            Elem::I32,
        );
        let table = device_result_shaped(device, id, [1, extent], vec![extent].into(), DType::I32);
        let checked = gather_native(0, table, coordinate);
        let term = if nd.strides[j] == 1 {
            checked
        } else {
            crate::ops::int::int_mul_scalar(checked, (nd.strides[j] as i32).into())
        };
        flat = Some(match flat {
            None => term,
            Some(sum) => crate::ops::int::int_add(sum, term),
        });
    }
    flat.expect("K >= 1")
}

fn gather_nd(data: TtTensor, indices: TtTensor, name: &str) -> TtTensor {
    if !matches!(
        data.dtype(),
        DType::F32 | DType::BF16 | DType::F16 | DType::I32
    ) {
        fail(name, format_args!("data=({})", context(&data)));
    }
    let nd = nd_geometry(name, &data, &indices, "");
    let flat = nd_flat_rows(&data, &indices, &nd);
    let table = restack(&data, vec![nd.rows, nd.rest]);
    let picked = select_native(table, 0, flat);
    restack(&picked, nd.out_shape)
}

fn scatter_nd(
    data: TtTensor,
    indices: TtTensor,
    values: TtTensor,
    reduction: IndexingUpdateOp,
    repeats: Repeats,
    name: &str,
) -> TtTensor {
    let variant = format!(", reduction={reduction:?}");
    let dtype = data.dtype();
    if !matches!(dtype, DType::F32 | DType::I32 | DType::BF16) || values.dtype() != dtype {
        fail(
            name,
            format_args!(
                "data=({}), values=({}){variant}",
                context(&data),
                context(&values)
            ),
        );
    }
    let nd = nd_geometry(name, &data, &indices, &variant);
    if values.shape().to_vec() != nd.out_shape
        || values.device != data.device
        || !values.is_storable()
    {
        fail(
            name,
            format_args!(
                "values must have shape {:?} (indices batch ++ data tail) on the data's \
                 device: data=({}), indices=({}), values=({}){variant}",
                nd.out_shape,
                context(&data),
                context(&indices),
                context(&values)
            ),
        );
    }
    // A view of a cache's rows (`[P, kv_heads, head_dim]` over its `[P, kv_heads head_dim]`
    // buffer, `FixedWrite::write`'s) is taken as the matrix it views and given back as a view, as
    // `reshape` makes them: no copy of the cache either way.
    let viewed = data.is_view();
    let matrix = |t: &TtTensor, shape: Vec<usize>| match viewed {
        true => reshaped_as(t, shape),
        false => restack(t, shape),
    };
    let table = matrix(&data, vec![nd.rows, nd.rest]);
    if reduction == IndexingUpdateOp::Assign {
        if let Some(updated) = scatter_row_segments_native(&data, &indices, &table, &values, &nd) {
            return matrix(&updated, data.shape().to_vec());
        }
    }
    let rows = matrix(&values, vec![nd.n, nd.rest]);
    if reduction == IndexingUpdateOp::Assign {
        if let Some(updated) = scatter_rows_native(&data, &indices, &table, &rows, &nd, repeats) {
            return matrix(&updated, data.shape().to_vec());
        }
    }
    // BF16 rows move whole only through the row scatter (a BF16 KV cache's write); anything
    // else is the F32 op over the widened tensors, narrowed: exact, as each datum is one of
    // them, or (`Add`) one sum rounded once.
    if dtype == DType::BF16 {
        let wide = scatter_nd(
            crate::ops::float_compute_input(data),
            indices,
            crate::ops::float_compute_input(values),
            reduction,
            repeats,
            name,
        );
        return crate::ops::cast_native(wide, DType::BF16);
    }
    let flat = nd_flat_rows(&data, &indices, &nd);
    let updated = match reduction {
        IndexingUpdateOp::Add => select_add_native(table, 0, flat, rows),
        _ => scatter_rows(table, flat, rows, reduction),
    };
    matrix(&updated, data.shape().to_vec())
}

/// `t` as `shape` as `reshape` makes it: a view where the strides allow (a cache's
/// `[P, kv_heads, head_dim]` view of its rows, and back), else [`restack`]'s copy.
fn reshaped_as(t: &TtTensor, shape: Vec<usize>) -> TtTensor {
    if t.shape().to_vec() == shape {
        return t.clone();
    }
    super::float::reshaped_strided(t, &shape.clone().into()).unwrap_or_else(|| restack(t, shape))
}

/// Whether a one-row write whose values lie as a row's segments takes the segment scatter
/// ([`scatter_row_segments_native`]): on, always, outside gates. Kept only
/// so step309 can compare against the repack and row scatter it replaces, which stays the path of
/// every write it does not take.
static ROW_SEGMENTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn row_segments() -> &'static std::sync::atomic::AtomicBool {
    &ROW_SEGMENTS
}

/// Turn the segment scatter of a KV cache's write off (or back on), process-wide: off, values
/// that lie as a row's segments are repacked into the row and row-scattered, as before it. For
/// gates' comparisons only.
#[doc(hidden)]
pub fn set_kv_write_fused(on: bool) {
    row_segments().store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether the segment scatter of a KV cache's write is on ([`set_kv_write_fused`]).
#[doc(hidden)]
pub fn kv_write_fused() -> bool {
    row_segments().load(std::sync::atomic::Ordering::SeqCst)
}

/// `scatter_nd(Assign)` of one row written in place from values that lie as that row's segments
/// (`Session::scatter_row_segments_into`): a decode step's keys or values as a per-head norm or
/// RoPE leaves them, `[1, kv_heads, head_dim]` stored as `[kv_heads, head_dim]`, written into a
/// position-major cache's row at the index the card holds, with no repack of them into the row
/// first. The same bytes in the same addresses as the repack and row scatter
/// ([`scatter_rows_native`]) it replaces.
///
/// Taken for one index (`K = 1`, `N = 1`) into a table the open capture writes in place (a traced
/// decode step's cache), from values stored as `[g, S]` (`g` of 2 to 32 rows, `S` whole tiles,
/// `g S` the row): a plain resident buffer. `None` for anything else, which the row scatter then
/// writes as before (several rows, an eager write's copy, values that already lie as one row).
fn scatter_row_segments_native(
    data: &TtTensor,
    indices: &TtTensor,
    table: &TtTensor,
    values: &TtTensor,
    nd: &Nd,
) -> Option<TtTensor> {
    if !kv_write_fused() || nd.k != 1 || nd.n != 1 {
        return None;
    }
    let width = *values.shape().to_vec().last()?;
    let g = nd.rest / width.max(1);
    if width == 0 || width % 32 != 0 || !(2..=32).contains(&g) || g * width != nd.rest {
        return None;
    }
    // Values plain on the card, `[g, S]` as they lie; a view (a block of a projection's row) is
    // the row scatter's, which reads it where it lies.
    if values.is_view() || values.is_transposed() || values.device != data.device {
        return None;
    }
    let v = values.dram()?.clone();
    let words = |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !words(&v) || [v.buffer.rows, v.buffer.cols] != [g, width] {
        return None;
    }
    let t = plain_dram(table);
    if !words(&t)
        || t.transposed
        || t.buffer.parent.is_some()
        || [t.buffer.rows, t.buffer.cols] != [nd.rows, nd.rest]
        || crate::server::donated_since(t.buffer.id).is_none()
    {
        return None;
    }
    // One index, read as it lies (a `[1, 1]` buffer read transposed is the same datum).
    let index = restack(indices, vec![1, 1]);
    let i = match index.dram() {
        Some(d) if d.transposed && [d.buffer.rows, d.buffer.cols] == [1, 1] => {
            crate::tensor::DramRef::of(d.buffer.clone(), false, d.generation)
        }
        _ => plain_dram(&index),
    };
    if !words(&i) || [i.buffer.rows, i.buffer.cols] != [1, 1] {
        return None;
    }
    let block = crate::server::BlockArg {
        id: v.buffer.id,
        at: [0, 0],
        dims: [g, width],
    };
    let device = data.device;
    let generation =
        crate::server::scatter_row_segments_into(device, t.buffer.id, i.buffer.id, block)
            .unwrap_or_else(|e| crate::unsupported::fail("scatter_nd", e));
    Some(TtTensor::on_device(
        crate::tensor::DramRef::of(t.buffer.clone(), false, generation),
        vec![nd.rows, nd.rest].into(),
        data.dtype(),
        device,
    ))
}

/// `scatter_nd(Assign)` as one row scatter on the card (`Session::scatter_rows`):
/// a copy of `table` (`[P, R]`) with `rows[j]` written at row `flat[j]`, the
/// last writer winning, no mask pass over the table. With one coordinate
/// (`K = 1`) the indices are the flat rows themselves, an `[N, 1]` column the
/// mover reads where it is, and its own `DOMAIN` check (`0..P`, read as
/// unsigned) is the coordinate's; with more, the checked flat rows of
/// [`nd_flat_rows`]. `None` for what the primitive does not take (packed
/// storage), which the mask loop then runs.
fn scatter_rows_native(
    data: &TtTensor,
    indices: &TtTensor,
    table: &TtTensor,
    rows: &TtTensor,
    nd: &Nd,
    repeats: Repeats,
) -> Option<TtTensor> {
    let device = data.device;
    let (index, at) = if nd.k == 1 {
        (restack(indices, vec![nd.n, 1]), IndexShape::Column)
    } else {
        (nd_flat_rows(data, indices, nd), IndexShape::Row)
    };
    // An `[n, 1]` column that is a `[1, n]` buffer read transposed (a `[n]` index reshaped, as a
    // cache write's rows are) is read as the row it is: the record takes either, so no copy.
    let (i, at) = match index.dram() {
        Some(d)
            if at.is_column() && d.transposed && [d.buffer.rows, d.buffer.cols] == [1, nd.n] =>
        {
            (
                crate::tensor::DramRef::of(d.buffer.clone(), false, d.generation),
                IndexShape::Row,
            )
        }
        _ => (plain_dram(&index), at),
    };
    let t = plain_dram(table);
    let words = |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !words(&t)
        || !words(&i)
        || [t.buffer.rows, t.buffer.cols] != [nd.rows, nd.rest]
        || [i.buffer.rows, i.buffer.cols] != at.dims(nd.n)
    {
        return None;
    }
    // The rows written in place may be read where they lie, a block of their buffer (a value
    // head's columns of a projection's row): no copy of them first. Elsewhere, made plain.
    let in_place = !t.transposed
        && t.buffer.parent.is_none()
        && crate::server::donated_since(t.buffer.id).is_some();
    let block = in_place
        .then(|| super::block_view(rows))
        .flatten()
        .filter(|(w, dims)| *dims == [nd.n, nd.rest] && w.base[0] % 32 == 0 && w.base[1] % 32 == 0);
    let (v, values) = match block {
        Some((w, dims)) => {
            let arg = crate::server::BlockArg {
                id: w.src.buffer.id,
                at: w.base,
                dims,
            };
            (w.src, arg)
        }
        None => {
            let v = plain_dram(rows);
            if !words(&v) || [v.buffer.rows, v.buffer.cols] != [nd.n, nd.rest] {
                return None;
            }
            let arg = crate::server::BlockArg {
                id: v.buffer.id,
                at: [0, 0],
                dims: [nd.n, nd.rest],
            };
            (v, arg)
        }
    };
    // A table the open capture owns as its state (a traced decode step's cache) is written in
    // place: the step's result is the state's own buffer, at the generation the write made, so
    // the trace needs neither the copy nor a write-back. Everything else, and every eager
    // call, writes a copy and leaves `table` as it was.
    if !t.transposed
        && t.buffer.parent.is_none()
        && crate::server::donated_since(t.buffer.id).is_some()
    {
        let [table, numbers] = [t.buffer.id, i.buffer.id];
        let generation =
            crate::server::scatter_rows_into(device, table, numbers, values, at, repeats)
                .unwrap_or_else(|e| crate::unsupported::fail("scatter_nd", e));
        return Some(TtTensor::on_device(
            crate::tensor::DramRef::of(t.buffer.clone(), false, generation),
            vec![nd.rows, nd.rest].into(),
            data.dtype(),
            device,
        ));
    }
    let (id, dims) = crate::server::scatter_rows(
        device,
        t.buffer.id,
        i.buffer.id,
        v.buffer.id,
        at,
        [nd.rows, nd.rest],
    );
    Some(device_result_shaped(
        device,
        id,
        dims,
        vec![nd.rows, nd.rest].into(),
        data.dtype(),
    ))
}

/// `table` (`[P, R]`) updated by `rows[j]` into row `flat[j]` for `j = 0..N` in
/// order, so duplicated rows fold in index order (for `Assign` the last writer
/// wins). `flat` is already domain-checked. `Assign` moves raw datums (a mask
/// select, never arithmetic); `Mul` selects `current * value`; `Min` and `Max`
/// select `value` where it compares lower (greater) than `current`.
fn scatter_rows(
    table: TtTensor,
    flat: TtTensor,
    rows: TtTensor,
    reduction: IndexingUpdateOp,
) -> TtTensor {
    const NATIVE: burn_backend::BoolDType = burn_backend::BoolDType::Native;
    let device = table.device;
    let dtype = table.dtype();
    let [p, rest] = [table.shape()[0], table.shape()[1]];
    let n = rows.shape()[0];
    let id = crate::server::metadata(
        device,
        (0..p).map(|i| i as u32).collect(),
        [p, 1],
        Elem::I32,
    );
    let positions = device_result_shaped(device, id, [p, 1], vec![p, 1].into(), DType::I32);
    let positions = expanded(&positions, vec![p, rest].into(), "scatter_nd rows");
    let mut current = table;
    for j in 0..n {
        let target = mapped_native(&[&flat], vec![(0, j)], vec![1, 1]);
        let target = expanded(&target, vec![p, rest].into(), "scatter_nd target");
        let mut mask = device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &positions, Some(&target))
            .expect("integer scatter equality");
        let value = mapped_native(
            &[&rows],
            (0..rest).map(|c| (0, j * rest + c)).collect(),
            vec![1, rest],
        );
        let value = expanded(&value, vec![p, rest].into(), "scatter_nd value");
        let is_i32 = dtype == DType::I32;
        // What the selected rows take: the value itself, or the product.
        let incoming = match reduction {
            IndexingUpdateOp::Mul if is_i32 => crate::ops::int::int_mul(current.clone(), value),
            IndexingUpdateOp::Mul => crate::ops::float::float_mul(current.clone(), value),
            IndexingUpdateOp::Min | IndexingUpdateOp::Max => {
                let better = match (reduction, is_i32) {
                    (IndexingUpdateOp::Min, true) => {
                        crate::ops::int::int_lower(value.clone(), current.clone(), NATIVE)
                    }
                    (IndexingUpdateOp::Min, false) => {
                        crate::ops::float::float_lower(value.clone(), current.clone(), NATIVE)
                    }
                    (_, true) => {
                        crate::ops::int::int_greater(value.clone(), current.clone(), NATIVE)
                    }
                    (_, false) => {
                        crate::ops::float::float_greater(value.clone(), current.clone(), NATIVE)
                    }
                };
                mask = crate::ops::bool::bool_and(mask, better);
                value
            }
            _ => value,
        };
        current = if is_i32 {
            crate::ops::int::int_mask_where(current, mask, incoming)
        } else {
            crate::ops::float::float_mask_where(current, mask, incoming)
        };
    }
    current
}
