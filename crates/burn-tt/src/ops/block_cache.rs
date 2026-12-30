//! A key/value cache laid by block of positions, for a sparse attention that chooses its keys by
//! block (`tt_kernels::block_cache`, `docs/adr/0009-sparse-attention-gathers-its-chosen-keys.md`):
//! positions written into it, chosen blocks taken from it as rows, and a chunk of queries each over
//! the blocks it chose.
//!
//! A cache of `blocks` blocks of `block` positions, of `kv` heads of `d` columns with
//! `block d = 1,024`, is a tensor `[1, 1, 32 blocks, 32 kv]` ([`block_cache_shape`]): head `h`'s
//! block `b` is its tile `(b, h)`, the `block x d` values in the tile's own order. No caller reads it
//! as that tensor. Each function here is one op on the card and, elsewhere and where the card's op
//! does not take the layouts it finds, Burn operations that give the same values.

use burn_backend::{Backend, DType, Shape, TensorMetadata};
use burn_tensor::{Bool, IndexingUpdateOp, Int, Tensor};

use super::card_op::{
    boolean, burn_bool, burn_float, burn_int, callers_numerics, card_op_always, device_float,
    float, int, on_card, tt_device, under,
};
use crate::tensor::DramRef;
use crate::TtTensor;

pub use tt_kernels::block_cache::blocks_fit;

/// The shape of a cache of `max_len` positions, whole blocks of `block`, of `kv` heads.
pub fn block_cache_shape(max_len: usize, block: usize, kv: usize) -> [usize; 4] {
    assert_eq!(
        max_len % block,
        0,
        "{max_len} positions in blocks of {block}"
    );
    [1, 1, max_len / block * 32, kv * 32]
}

/// `[blocks, block, d]` of a cache of heads of `d` columns.
fn sizes<B: Backend>(cache: &Tensor<B, 4>, d: usize) -> [usize; 3] {
    let [one, also, rows, cols] = cache.dims();
    let block = tt_kernels::block_cache::TILE_VALUES / d.max(1);
    assert!(
        one * also == 1 && rows % 32 == 0 && cols % 32 == 0 && blocks_fit(block, d),
        "a cache laid by block of heads of {d} columns, not {:?}",
        cache.dims()
    );
    [rows / 32, block, cols / 32]
}

/// `n` blocks as they are stored (`[n, 1024 kv]`), as `[n, block, kv, d]`.
fn unlaid<B: Backend>(stored: Tensor<B, 2>, [block, kv, d]: [usize; 3]) -> Tensor<B, 4> {
    let n = stored.dims()[0];
    stored
        .reshape([n, 2, 16, kv, 2, 16])
        .permute([0, 3, 1, 4, 2, 5])
        .reshape([n, kv, block, d])
        .swap_dims(1, 2)
}

/// [`unlaid`]'s inverse.
fn laid<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 2> {
    let [n, block, kv, d] = x.dims();
    x.swap_dims(1, 2)
        .reshape([n, kv, 2, 2, 16, 16])
        .permute([0, 2, 4, 1, 3, 5])
        .reshape([n, kv * block * d])
}

/// `cache` with `new` (`[1, kv, t, d]`, the cache's dtype) at `positions` (`[t, 1]`, each once),
/// every other position's as it was.
pub fn write_block_cache<B: Backend>(
    cache: Tensor<B, 4>,
    positions: &Tensor<B, 2, Int>,
    new: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [one, kv, t, d] = new.dims();
    let [_, _, heads] = sizes(&cache, d);
    assert!(
        one == 1 && kv == heads && positions.dims() == [t, 1] && new.dtype() == cache.dtype(),
        "{:?} at {:?} into a cache of {heads} heads",
        new.dims(),
        positions.dims()
    );
    if !on_card::<B>() {
        return write_composed(cache, positions, new);
    }
    let (shape, dtype) = (cache.dims(), cache.dtype());
    let made = card_op_always(
        "burn-tt:write_block_cache",
        [
            float(cache).expect("a cache is a float tensor"),
            float(new).expect("a cache's values are a float tensor"),
            int(positions.clone()),
        ],
        [(&shape, dtype)],
        |[cache, new, positions]| {
            [write_native(&cache, &positions, &new).unwrap_or_else(|| {
                let positions = burn_int(positions);
                device_float(write_composed(
                    burn_float(cache),
                    &positions,
                    burn_float(new),
                ))
            })]
        },
    );
    let [y] = made.expect("on a card's backend: asked above");
    y.float()
}

/// [`write_block_cache`] in Burn's operations.
fn write_composed<B: Backend>(
    cache: Tensor<B, 4>,
    positions: &Tensor<B, 2, Int>,
    new: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [_, _, t, d] = new.dims();
    let shape = cache.dims();
    let [blocks, block, kv] = sizes(&cache, d);
    let rows = unlaid(cache.reshape([blocks, 1024 * kv]), [block, kv, d]);
    let rows = rows.reshape([blocks * block, kv * d]).scatter_nd(
        positions.clone(),
        new.swap_dims(1, 2).reshape([t, kv * d]),
        IndexingUpdateOp::Assign,
    );
    laid(rows.reshape([blocks, block, kv, d])).reshape(shape)
}

/// A tensor of whole numbers as the mover reads it, along a row or down a column: its buffer and
/// whether down one.
fn indices(x: &TtTensor) -> Option<(DramRef, bool)> {
    let n = x.shape().num_elements();
    let d = match x.dram() {
        Some(d) if d.transposed && d.buffer.rows.min(d.buffer.cols) == 1 => {
            DramRef::of(d.buffer.clone(), false, d.generation)
        }
        _ => super::plain_dram(x),
    };
    let dims = [d.buffer.rows, d.buffer.cols];
    (dims == [1, n] || dims == [n, 1]).then_some((d, dims != [1, n]))
}

/// [`write_block_cache`] as the card's op, `None` where it does not take the tensors as they lie.
fn write_native(cache: &TtTensor, positions: &TtTensor, new: &TtTensor) -> Option<TtTensor> {
    let _op = crate::report::enter("cache/write_blocks", true);
    let device = cache.device;
    if !crate::server::supports_dram(device) || [positions.device, new.device] != [device; 2] {
        return None;
    }
    let s = new.shape().to_vec();
    let (kv, t, d) = (s[1], s[2], s[3]);
    let (shape, dtype) = (cache.shape(), cache.dtype());
    let c = super::plain_dram(cache);
    let (at, _) = indices(positions)?;
    // Each head's rows where they lie, else made plain once.
    let lies = |x: &TtTensor| {
        let v = x.as_strided()?;
        let blocks = v.matrix_blocks(&s, &[1, kv])?;
        let ok = blocks.iter().all(|b| {
            let [r, c] = b.at;
            !b.transposed && c % 32 == 0 && (r % 32 == 0 || r % 32 + t <= 32)
        });
        ok.then(|| (v.src, blocks.iter().map(|b| b.at).collect::<Vec<_>>()))
    };
    let (values, heads) = lies(new).or_else(|| {
        new.to_dram();
        lies(new)
    })?;
    let half = |d: &DramRef| d.buffer.storage;
    if values.transposed || half(&values) != half(&c) {
        return None;
    }
    let ids = [c.buffer.id, at.buffer.id, values.buffer.id];
    // A state the open capture owns is written in place, its generation the write's.
    if c.buffer.parent.is_none() && crate::server::donated_since(c.buffer.id).is_some() {
        let generation = crate::server::write_blocks_into(device, ids, heads, d)
            .unwrap_or_else(|e| crate::unsupported::fail("write_block_cache", e));
        let own = DramRef::of(c.buffer.clone(), false, generation);
        crate::report::made(true);
        return Some(TtTensor::on_device(own, shape, dtype, device));
    }
    let stored = [c.buffer.rows, c.buffer.cols];
    let (id, dims) = crate::server::write_blocks(device, ids, heads, d, stored);
    crate::report::made(true);
    Some(super::device_result_shaped(device, id, dims, shape, dtype))
}

/// The blocks `ids` (`[n]`) of every head of `cache`, as an attention reads keys or values:
/// `[1, kv, n block, d]`, `ids`' in order. An id past the cache is the card's error.
pub fn take_blocks<B: Backend>(
    cache: Tensor<B, 4>,
    ids: &Tensor<B, 1, Int>,
    d: usize,
) -> Tensor<B, 4> {
    if !on_card::<B>() {
        return take_composed(cache, ids, d);
    }
    let ([_, block, kv], [n]) = (sizes(&cache, d), ids.dims());
    let (shape, dtype) = ([1, kv, n * block, d], cache.dtype());
    let made = card_op_always(
        "burn-tt:take_blocks",
        [
            float(cache).expect("a cache is a float tensor"),
            int(ids.clone()),
        ],
        [(&shape, dtype)],
        move |[cache, ids]| {
            [take_native(&cache, &ids, shape).unwrap_or_else(|| {
                device_float(take_composed(burn_float(cache), &burn_int(ids), d))
            })]
        },
    );
    let [y] = made.expect("on a card's backend: asked above");
    y.float()
}

/// [`take_blocks`] as the card's op, its result of `shape`; `None` where the device has no GDDR
/// execution or the rows are not whole tiles.
fn take_native(cache: &TtTensor, ids: &TtTensor, shape: [usize; 4]) -> Option<TtTensor> {
    let _op = crate::report::enter("cache/take_blocks", true);
    let [_, kv, rows, d] = shape;
    let device = cache.device;
    if !crate::server::supports_dram(device) || rows % 32 != 0 {
        return None;
    }
    let (dc, di) = (super::plain_dram(cache), super::plain_dram(ids));
    let dims = [kv * rows, d];
    let (id, dims) = crate::server::take_blocks(device, dc.buffer.id, di.buffer.id, d, dims);
    crate::report::made(true);
    let (shape, dtype) = (Shape::new(shape), cache.dtype());
    Some(super::device_result_shaped(device, id, dims, shape, dtype))
}

/// [`take_blocks`] in Burn's operations.
fn take_composed<B: Backend>(
    cache: Tensor<B, 4>,
    ids: &Tensor<B, 1, Int>,
    d: usize,
) -> Tensor<B, 4> {
    let ([blocks, block, kv], [n]) = (sizes(&cache, d), ids.dims());
    let stored = cache.reshape([blocks, 1024 * kv]).select(0, ids.clone());
    unlaid(stored, [block, kv, d])
        .reshape([1, n * block, kv, d])
        .swap_dims(1, 2)
}

/// The shape of a chunk's attention over chosen blocks: `kv` heads of `d` columns, `per` query heads
/// each, over `ids` blocks a row.
#[derive(Clone, Copy, Debug)]
pub struct ChosenShape {
    pub kv: usize,
    pub per: usize,
    pub d: usize,
    pub ids: usize,
}

/// Whether [`attention_chosen`] is one op on `device` in this shape, for keys and values of `cache`'s
/// dtype: on the card, under the performance contract (its sums are another association than a
/// composition's). A caller that would mask a whole cache instead asks before it chooses.
pub fn attention_chosen_runs<B: Backend>(device: &B::Device, x: ChosenShape, cache: DType) -> bool {
    on_card::<B>() && tt_device::<B>(device).is_some_and(|device| runs(device, x, cache))
}

fn runs(device: crate::TtDevice, x: ChosenShape, cache: DType) -> bool {
    use tt_kernels::tensor::Elem;
    let elem = match cache {
        DType::F32 => Elem::F32,
        DType::BF16 => Elem::BF16,
        _ => return false,
    };
    let shape = tt_kernels::chosen_attention::Shape {
        kv: x.kv,
        per: x.per,
        block: tt_kernels::block_cache::TILE_VALUES / x.d.max(1),
        d: x.d,
        scale: 1.0,
    };
    super::ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        && crate::numerics::reorders(device)
        && crate::matmul_mode::effective(device) == crate::MatmulMode::Fast
        && crate::matmul_mode::fidelity_override().is_none()
        && crate::server::supports_batched_layout(device)
        && tt_kernels::chosen_attention::fits(&shape, x.ids, elem)
}

/// `softmax(q K^T scale, masked) V` where each of `t` positions has its own keys: `q` is
/// `[1, kv, per t, d]` F32 (a key/value head's query heads one after another), `k` and `v` the caches,
/// row `p` of `ids` (`[t, n]`) the blocks position `p` attends and of `skip` (`[t, n block]`) their
/// positions it does not. The result is `q`'s shape. What it costs does not follow the cache's
/// length.
///
/// One op on the card where [`attention_chosen_runs`]; else a gather of every row's keys, `t` times a
/// step's.
pub fn attention_chosen<B: Backend>(
    q: Tensor<B, 4>,
    [k, v]: [Tensor<B, 4>; 2],
    ids: &Tensor<B, 2, Int>,
    skip: &Tensor<B, 2, Bool>,
    scale: f64,
) -> Tensor<B, 4> {
    let ([one, kv, m, d], [t, n]) = (q.dims(), ids.dims());
    let [_, block, heads] = sizes(&k, d);
    assert!(
        one == 1 && kv == heads && m % t == 0 && skip.dims() == [t, n * block],
        "queries {:?}, ids {:?}, a mask {:?}, {heads} heads",
        q.dims(),
        ids.dims(),
        skip.dims()
    );
    if !on_card::<B>() {
        return gathered(q, [k, v], ids, skip, scale);
    }
    let numerics = callers_numerics::<B>(&q.device());
    let shape = tt_kernels::chosen_attention::Shape {
        kv,
        per: m / t,
        block,
        d,
        scale: scale as f32,
    };
    let made = card_op_always(
        "burn-tt:attention_chosen",
        [
            float(q).expect("queries are a float tensor"),
            float(k).expect("a cache is a float tensor"),
            float(v).expect("a cache is a float tensor"),
            int(ids.clone()),
            boolean(skip.clone()),
        ],
        [(&[1, kv, m, d], DType::F32)],
        move |x| {
            under(numerics, || {
                let _op = crate::report::enter("attention/chosen", true);
                if let Some(y) = chosen_native(&x, shape, [t, n]) {
                    return [y];
                }
                let _charged = crate::report::charge(super::ATTENTION_COMPOSED);
                let [q, k, v, ids, skip] = x;
                let (kv, ids, skip) = ([k, v].map(burn_float), burn_int(ids), burn_bool(skip));
                [device_float(gathered(
                    burn_float(q),
                    kv,
                    &ids,
                    &skip,
                    scale,
                ))]
            })
        },
    );
    let [y] = made.expect("on a card's backend: asked above");
    y.float()
}

/// [`attention_chosen`] of `t` positions over `n` blocks each as the card's op; `None` where
/// [`attention_chosen_runs`] would not have it.
fn chosen_native(
    x: &[TtTensor; 5],
    shape: tt_kernels::chosen_attention::Shape,
    [t, n]: [usize; 2],
) -> Option<TtTensor> {
    let [q, k, v, ..] = x;
    let asked = ChosenShape {
        kv: shape.kv,
        per: shape.per,
        d: shape.d,
        ids: n,
    };
    if q.dtype() != DType::F32 || k.dtype() != v.dtype() || !runs(q.device, asked, k.dtype()) {
        return None;
    }
    let held = x.each_ref().map(super::plain_dram);
    let ids = held.each_ref().map(|d| d.buffer.id);
    let (id, dims) = crate::server::attention_chosen(q.device, ids, shape, t);
    crate::report::made(true);
    Some(super::device_result_shaped(
        q.device,
        id,
        dims,
        q.shape(),
        DType::F32,
    ))
}

/// [`attention_chosen`] in Burn's operations.
fn gathered<B: Backend>(
    q: Tensor<B, 4>,
    [k, v]: [Tensor<B, 4>; 2],
    ids: &Tensor<B, 2, Int>,
    skip: &Tensor<B, 2, Bool>,
    scale: f64,
) -> Tensor<B, 4> {
    let ([_, kv, m, d], [t, n]) = (q.dims(), ids.dims());
    let (per, keys) = (m / t, skip.dims()[1]);
    let ids = ids.clone().reshape([t * n]);
    let own = |x: Tensor<B, 4>| {
        take_blocks(x, &ids, d)
            .reshape([kv, t, keys, d])
            .cast(DType::F32)
    };
    let (k, v) = (own(k), own(v));
    let q = q.reshape([kv, per, t, d]).swap_dims(1, 2);
    let mask = skip
        .clone()
        .reshape([1, t, 1, keys])
        .expand([kv, t, per, keys]);
    let scores = q
        .matmul(k.swap_dims(2, 3))
        .mul_scalar(scale)
        .mask_fill(mask, f32::NEG_INFINITY);
    burn_tensor::activation::softmax(scores, 3)
        .matmul(v)
        .swap_dims(1, 2)
        .reshape([1, kv, m, d])
}
