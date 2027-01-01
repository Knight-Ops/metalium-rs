//! Attention with an additive bias on the keys, one op each: sink logits, a flash-style attention's
//! block parts and whole rows, and bounded scores.

use super::*;
use crate::server::{
    AttentionOperands, BoundedAttention, BufferName, OnlineAttention, PartialsAttention,
    PartialsOperands, RowsAttention,
};
use tt_kernels::attention_bounded::{Bias, Block, Chain};

/// `dot_product_attention::attention_rows` with an additive bias and sink logits
/// (`attention::Softmax::BiasSink`): `query` `[b, h, m, d]` (a key/value head's query rows folded into `m`),
/// `key`/`value` `[b, h, l, d]`/`[b, h, l, dv]`, `mask` one `[l]` row for every query row, `bias`
/// `[b, h, m, l]` and `sink` `[b, h, m, 1]` row for row with the queries. `None` where it does
/// not apply.
pub(crate) fn attention_sinks_rows(
    AttentionOperands {
        q: query,
        k: key,
        v: value,
        mask,
    }: AttentionOperands<&TtTensor>,
    bias: &TtTensor,
    sink: &TtTensor,
    scale: f64,
) -> Option<TtTensor> {
    use tt_kernels::attention::{fits_with, Item, Placement, Softmax};
    let device = query.device;
    let kv = kv_elem(key, value)?;
    if !has_attention_kernels(device)
        || query.dtype() != DType::F32
        || bias.dtype() != DType::F32
        || sink.dtype() != DType::F32
        || [bias.device, sink.device, mask.device] != [device; 3]
    {
        return None;
    }
    let (qs, ks, vs, ms) = (
        query.shape().to_vec(),
        key.shape().to_vec(),
        value.shape().to_vec(),
        mask.shape().to_vec(),
    );
    let dims = [qs[2], qs[3], ks[2], vs[3]];
    let [m, d, l, dv] = dims;
    let rows = qs[0] * qs[1] * m;
    if ms.len() != 4
        || ms[..3].iter().any(|&x| x != 1)
        || ms[3] != l
        || bias.shape().to_vec() != [qs[0], qs[1], m, l]
        || sink.shape().to_vec() != [qs[0], qs[1], m, 1]
        || !fits_with(dims, 0, kv, Softmax::BiasSink)
    {
        return None;
    }
    // The queries, bias and sinks as stored, row for row: `[b h m, d]`, `[b h m, l]`, `[b h m, 1]`.
    let (dq, db, ds) = (plain_dram(query), plain_dram(bias), plain_dram(sink));
    // The sinks a column, or a row (a projection's output, `[1, b h m]`).
    let sinks = is_plain(&ds, [rows, 1]) || is_plain(&ds, [1, rows]);
    if !is_plain(&dq, [rows, d]) || !is_plain(&db, [rows, l]) || !sinks {
        return None;
    }
    let key_t = float::float_transpose(key.clone());
    let qk = float::batched_plan(query, &key_t)?;
    let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
    if qk.mkn != [m, d, l] || value_blocks.len() != qk.items.len() || qk.a != dq.buffer.id {
        return None;
    }
    let items: Vec<Item> = qk
        .items
        .iter()
        .zip(&value_blocks)
        .enumerate()
        .map(|(i, ((bq, bk), bv))| {
            (!bq.transposed
                && bk.transposed
                && !bv.transposed
                && bq.at == [i * m, 0]
                && fits_with(dims, bq.at[0] % 32, kv, Softmax::BiasSink))
            .then_some(Item::stacked(i, m, dv, bq.at, bk.at, bv.at))
        })
        .collect::<Option<_>>()?;
    let mask_dram = plain_dram(mask);
    if [mask_dram.buffer.rows, mask_dram.buffer.cols] != [1, l] {
        return None;
    }
    let made = crate::server::attention_rows(
        device,
        AttentionOperands {
            q: qk.a,
            k: qk.b,
            v: vb,
            mask: mask_dram.buffer.id,
        },
        Some([db.buffer.id, ds.buffer.id]),
        RowsAttention {
            place: Placement::stacked(qk.items.len(), m, dv),
            items,
            dims,
            scale: scale as f32,
        },
    );
    Some(result_view(
        result_dram(device, made),
        [0, 0],
        vec![[0, qs[1] * m * dv], [0, m * dv], [0, dv], [0, 1]],
        [qs[0], qs[1], m, dv],
    ))
}

/// [`super::attention_online`] on the card: the chains of `g` query heads (the most of 4, 2 and
/// 1 that divide the groups and fit L1), each a key/value head's tile row of positions against
/// every block in order.
pub(crate) fn attention_online_rows(
    AttentionOperands {
        q: query,
        k: key,
        v: value,
        mask,
    }: AttentionOperands<&TtTensor>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<TtTensor> {
    use tt_kernels::attention::{online_fits, OnlineChain};
    let device = query.device;
    let (qs, ks, vs, ms) = (
        query.shape().to_vec(),
        key.shape().to_vec(),
        value.shape().to_vec(),
        mask.shape().to_vec(),
    );
    // Every refusal named and counted (`attention_fallbacks_named`, the composition charged to
    // `ATTENTION_COMPOSED`): a shape that misses the op is a cliff to see.
    let refuse = |why: &str| {
        fallback_named(format!(
            "online attention: {why}, queries {qs:?}, keys {ks:?}, values {vs:?}, mask {ms:?}"
        ));
        None
    };
    let Some(elem) = kv_elem(key, value) else {
        let (a, b) = (key.dtype(), value.dtype());
        return refuse(&format!("keys and values of {a:?} and {b:?}"));
    };
    // Its sums are another association than the composition's: the performance contract's.
    if !crate::numerics::reorders(device) {
        return refuse("the reference contract, which composes bit for bit");
    }
    if !has_attention_kernels(device)
        || query.dtype() != DType::F32
        || [key.device, value.device, mask.device] != [device; 3]
    {
        return refuse("not the fast matmul mode, an F32 query, or one device");
    }
    let [b, kv, m, d] = [qs[0], qs[1], qs[2], qs[3]];
    let (l, dv) = (ks[2], vs[3]);
    if ks[..2] != [b, kv]
        || vs[..3] != [b, kv, l]
        || ks[3] != d
        || ms[..2] != [1, 1]
        || ms[3] != l
        || ![1, t].contains(&ms[2])
        || t == 0
        || t % 32 != 0
        || m % t != 0
        || lb == 0
        || l % lb != 0
    {
        return refuse(&format!(
            "shapes it does not take ({t} rows a head, blocks of {lb})"
        ));
    }
    let groups = m / t;
    let Some(g) = [4, 2, 1]
        .into_iter()
        .find(|&g| groups % g == 0 && online_fits([d, lb, dv], g, elem))
    else {
        return refuse(&format!(
            "its heads and a block of {lb} keys do not fit L1 (head dims {d}, {dv})"
        ));
    };
    let rows = b * kv * m;
    let (dq, dm) = (plain_dram(query), plain_dram(mask));
    if !is_plain(&dq, [rows, d]) || [dm.buffer.rows, dm.buffer.cols] != [ms[2], l] {
        return refuse("the queries or the mask not laid as plain F32 rows");
    }
    let Some((kb, key_blocks)) = float::operand_blocks(key, &[b, kv]) else {
        return refuse("keys not in blocks it reads");
    };
    let Some((vb, value_blocks)) = float::operand_blocks(value, &[b, kv]) else {
        return refuse("values not in blocks it reads");
    };
    if key_blocks.iter().chain(&value_blocks).any(|x| x.transposed) {
        return refuse("transposed keys or values");
    }
    let nb = l / lb;
    let mut chains = Vec::with_capacity(b * kv * (t / 32) * (groups / g));
    for (i, (bk, bv)) in key_blocks.iter().zip(&value_blocks).enumerate() {
        for tr in (0..t).step_by(32) {
            for first in (0..groups).step_by(g) {
                let heads: Vec<usize> = (first..first + g).map(|h| i * m + h * t + tr).collect();
                chains.push(OnlineChain {
                    q: heads.clone(),
                    k: bk.at,
                    v: bv.at,
                    row: if ms[2] == 1 { 0 } else { tr },
                    blocks: (0..nb).map(|blk| blk * lb).collect(),
                    o: heads,
                    partial: None,
                });
            }
        }
    }
    let made = crate::server::attention_online(
        device,
        AttentionOperands {
            q: dq.buffer.id,
            k: kb,
            v: vb,
            mask: dm.buffer.id,
        },
        OnlineAttention {
            chains,
            dims: [d, lb, dv],
            rows,
            scale: scale as f32,
        },
    );
    debug_assert_eq!(made.1, [rows, dv]);
    Some(result_view(
        result_dram(device, made),
        [0, 0],
        vec![[kv * m, 0], [m, 0], [1, 0], [0, 1]],
        [b, kv, m, dv],
    ))
}

/// A segment of [`attention_bounded`]: keys, values and their bias.
pub(crate) type BoundedTensors = (TtTensor, TtTensor, Option<(TtTensor, BiasKind)>);

/// [`super::attention_bounded`] on the card: chains of as many items as fit L1 beside a block of
/// keys, an item a query head's tile row of positions. A chain's are of one key/value head, and of
/// one tile row where a mask has a column a position.
pub(crate) fn attention_bounded_rows(
    query: &TtTensor,
    segments: &[BoundedTensors],
    scale: f64,
) -> Option<TtTensor> {
    use tt_kernels::attention_bounded::shape_of_rows;
    /// A card's units, for the shape's estimate only: the session spreads over what there are.
    const UNITS: usize = 120;
    let device = query.device;
    let qs = query.shape().to_vec();
    let refuse = |why: &str| {
        let keys: Vec<_> = segments
            .iter()
            .map(|(k, v, b)| (k.shape(), v.shape(), b.as_ref().map(|(b, _)| b.shape())))
            .collect();
        fallback_named(format!(
            "bounded attention: {why}, queries {qs:?}, keys {keys:?}"
        ));
        None
    };
    if !crate::numerics::reorders(device) {
        return refuse("the reference contract");
    }
    let dtype = segments[0].0.dtype();
    let elem = match dtype {
        DType::F32 => Elem::F32,
        DType::BF16 => Elem::BF16,
        _ => return refuse("keys that are neither F32 nor BF16"),
    };
    let mut parts = segments
        .iter()
        .flat_map(|(k, v, b)| [Some(k), Some(v), b.as_ref().map(|(b, _)| b)])
        .flatten();
    if !has_attention_kernels(device)
        || query.dtype() != DType::F32
        || parts.any(|x| x.device != device || x.dtype() != dtype)
    {
        return refuse("not the fast matmul mode, an F32 query, or one device and dtype");
    }
    let [b, h, t, d] = [qs[0], qs[1], qs[2], qs[3]];
    let kv = segments[0].0.shape()[1];
    let dv = segments[0].1.shape()[3];
    let sound = |(k, v, bias): &BoundedTensors| {
        let l = k.shape()[2];
        k.shape().to_vec() == [b, kv, l, d]
            && v.shape().to_vec() == [b, kv, l, dv]
            && l > 0
            && l % 32 == 0
            && bias
                .as_ref()
                .is_none_or(|(x, kind)| x.shape().to_vec() == [l, kind.cols([b, t])])
    };
    if t == 0 || t % 32 != 0 || kv == 0 || h % kv != 0 || !segments.iter().all(sound) {
        return refuse("shapes it does not take");
    }
    let has = |kind: Option<BiasKind>| {
        let mut kinds = segments
            .iter()
            .filter_map(|(.., bias)| Some(bias.as_ref()?.1));
        kinds.any(|k| kind.is_none_or(|kind| k == kind))
    };
    if has(None) && (scale as f32) < tt_kernels::attention_bounded::MASKED_SCALE {
        return refuse("a mask at so small a scale");
    }
    // A kernel's rows read one column of every one-column bias: a sequence's own, or the first.
    if b > 1 && has(Some(BiasKind::Sequence)) && has(Some(BiasKind::Shared)) {
        return refuse("a sequence's own mask beside a shared one");
    }
    let groups = h / kv;
    // Tile rows that see the same columns of every bias may be one chain's items; a column a
    // position keeps them apart.
    let apart = has(Some(BiasKind::Position));
    let [stacks, deep] = if apart { [t / 32, 1] } else { [1, t / 32] };
    let lengths: Vec<_> = segments.iter().map(|(k, ..)| k.shape()[2]).collect();
    let rows = b * kv * stacks;
    let shape = shape_of_rows([d, dv], [groups, deep], rows, &lengths, elem, UNITS);
    let Some((deep, g, lb)) = shape else {
        return refuse("no block of its keys fits L1");
    };
    let Some((queries, heads)) = float::operand_blocks(query, &[b, h]) else {
        return refuse("queries not in blocks it reads");
    };
    if !heads.iter().all(is_whole_tiles) {
        return refuse("a head's queries not whole tiles");
    }
    let mut buffers = Vec::with_capacity(segments.len());
    let mut placed = Vec::with_capacity(segments.len());
    for segment in segments {
        match PlacedSegment::of(segment, [b, kv]) {
            Ok((of, segment)) => {
                buffers.push(of);
                placed.push(segment);
            }
            Err(why) => return refuse(why),
        }
    }
    let cut = ChainCut {
        batch: b,
        kv,
        groups,
        t,
        dv,
        deep,
        items: g,
        block: lb,
    };
    let chains = cut.chains(&heads, &placed);
    let made = crate::server::attention_bounded(
        device,
        queries,
        buffers,
        BoundedAttention {
            chains,
            dims: [d, lb, dv],
            out: [b * t, h * dv],
            scale: scale as f32,
        },
    );
    Some(result_view(
        result_dram(device, made),
        [0, 0],
        vec![[t, 0], [0, dv], [1, 0], [0, 1]],
        [b, h, t, dv],
    ))
}

/// Whether a head's block begins on a tile, its rows down the buffer's.
fn is_whole_tiles(x: &crate::Block) -> bool {
    !x.transposed && x.at.iter().all(|at| at % 32 == 0)
}

/// A segment's keys, values and bias as the server names them.
type SegmentBuffers = (BufferName, BufferName, Option<(BufferName, Bias)>);

/// Where a segment of a bounded attention lies in its buffers.
struct PlacedSegment {
    keys: usize,
    bias: Option<BiasKind>,
    /// Where each key/value head's keys and values begin.
    heads: Vec<([usize; 2], [usize; 2])>,
}

impl PlacedSegment {
    /// Of the segment's `heads` (`[b, kv]`), with its buffers; or why the op does not read them.
    fn of(
        (k, v, bias): &BoundedTensors,
        heads: [usize; 2],
    ) -> Result<(SegmentBuffers, Self), &'static str> {
        let blocks = |x| float::operand_blocks(x, &heads);
        let (Some((kb, ks)), Some((vb, vs))) = (blocks(k), blocks(v)) else {
            return Err("keys or values not in blocks it reads");
        };
        if !ks.iter().chain(&vs).all(is_whole_tiles) {
            return Err("keys or values not whole tiles, or transposed");
        }
        let laid = match bias {
            None => None,
            Some((x, kind)) => match float::operand_blocks(x, &[]) {
                Some((id, at)) if at.len() == 1 && !at[0].transposed && at[0].at == [0, 0] => {
                    let by = match kind {
                        BiasKind::Position | BiasKind::Tile => Bias::Each,
                        BiasKind::Shared | BiasKind::Sequence => Bias::One,
                    };
                    Some((id, by))
                }
                _ => return Err("a bias not laid as plain rows"),
            },
        };
        let segment = PlacedSegment {
            keys: k.shape()[2],
            bias: bias.as_ref().map(|(_, kind)| *kind),
            heads: ks.iter().zip(&vs).map(|(k, v)| (k.at, v.at)).collect(),
        };
        Ok(((kb, vb, laid), segment))
    }
}

/// How a bounded attention over `batch` sequences of `t` positions is cut into chains.
struct ChainCut {
    batch: usize,
    kv: usize,
    /// Query heads a key/value head.
    groups: usize,
    t: usize,
    dv: usize,
    /// Tile rows of positions whose items share chains.
    deep: usize,
    /// Items a chain.
    items: usize,
    /// Keys a block.
    block: usize,
}

impl ChainCut {
    /// The chains over `segments`, `queries` where each query head's rows begin.
    fn chains(&self, queries: &[crate::Block], segments: &[PlacedSegment]) -> Vec<Chain> {
        let &Self {
            kv, groups, t, dv, ..
        } = self;
        let (stacks, items) = (t / 32 / self.deep, groups * self.deep);
        let mut chains = Vec::with_capacity(self.batch * kv * stacks * (items / self.items));
        for i in 0..self.batch * kv {
            for tr in (0..t).step_by(self.deep * 32) {
                let mut blocks = Vec::new();
                for (segment, of) in segments.iter().enumerate() {
                    let (k0, v0) = of.heads[i];
                    let col = match of.bias {
                        Some(BiasKind::Position) => tr,
                        Some(BiasKind::Sequence) => i / kv,
                        Some(BiasKind::Tile) => i / kv * 32,
                        Some(BiasKind::Shared) | None => 0,
                    };
                    blocks.extend((0..of.keys).step_by(self.block).map(|at| Block {
                        segment,
                        keys: self.block.min(of.keys - at),
                        k: [k0[0] + at, k0[1]],
                        v: [v0[0] + at, v0[1]],
                        bias: [at, col],
                    }));
                }
                for first in (0..items).step_by(self.items) {
                    let items = first..first + self.items;
                    // Item `n` of the chains here: its tile row, then its head.
                    let row_of = |n: usize| tr + n / groups * 32;
                    let query = |n: usize| {
                        let [row, col] = queries[i * groups + n % groups].at;
                        [row + row_of(n), col]
                    };
                    let result = |n: usize| {
                        let head = i % kv * groups + n % groups;
                        [i / kv * t + row_of(n), head * dv]
                    };
                    chains.push(Chain {
                        q: items.clone().map(query).collect(),
                        o: items.map(result).collect(),
                        blocks: blocks.clone(),
                        partial: None,
                    });
                }
            }
        }
        chains
    }
}

/// What the jobs of [`attention_partials_rows`] read: a key/value head's `groups` query heads of `t` rows each,
/// by `nb` blocks of `lb` keys.
struct PartialJobs {
    groups: usize,
    t: usize,
    /// Rows a job: all of a key/value head's, one query head's `t`, or a tile row of them.
    per_job: usize,
    lb: usize,
    nb: usize,
    /// The card chooses the blocks.
    chosen: bool,
    mask_rows: usize,
}

impl PartialJobs {
    /// A job of each block of each run of rows of each key/value head, whose keys and values begin at `keys`
    /// and `values`.
    fn items(
        &self,
        keys: &[crate::Block],
        values: &[crate::Block],
    ) -> Vec<tt_kernels::attention::BlockItem> {
        let &Self {
            groups,
            t,
            per_job,
            lb,
            nb,
            chosen,
            mask_rows,
        } = self;
        let m = groups * t;
        // The first rows: row `r0` of head `g`.
        let starts: Vec<(usize, usize)> = if per_job >= t {
            (0..groups).step_by(per_job / t).map(|g| (g, 0)).collect()
        } else {
            (0..groups)
                .flat_map(|g| (0..t).step_by(per_job).map(move |r0| (g, r0)))
                .collect()
        };
        let mut items = Vec::with_capacity(keys.len() * nb * starts.len());
        for (i, (bk, bv)) in keys.iter().zip(values).enumerate() {
            for &(g, r0) in &starts {
                for blk in 0..nb {
                    // Chosen by the card, block `blk` is the index's register `blk`, read from the
                    // head's block 0.
                    let fixed = if chosen { 0 } else { blk * lb };
                    items.push(tt_kernels::attention::BlockItem {
                        q: [i * m + g * t + r0, 0],
                        k: [bk.at[0] + fixed, bk.at[1]],
                        v: [bv.at[0] + fixed, bv.at[1]],
                        c0: blk * lb,
                        o: ((i * groups + g) * nb + blk) * t + r0,
                        // One mask row; a head's `t` (a chunk's causal rows); or every row's own.
                        row: match mask_rows {
                            1 => 0,
                            x if x == m && m > t => g * t + r0,
                            _ => r0,
                        },
                        block: chosen.then_some(blk as u32),
                    });
                }
            }
        }
        items
    }
}

/// A flash-style attention's block part as one op (`Session::attention_partials`,
/// `tt_kernels::attention::Softmax::BiasPartials`): `query` `[b, kv, m, d]` (a key/value head's
/// `m = groups t` query rows folded), `key`/`value` `[b, kv, l, d]`/`[b, kv, l, dv]`, `mask`
/// `[1, 1, 1, l]`, `[1, 1, t, l]` or `[1, 1, m, l]` (as [`crate::attention_partials`]'), `bias`
/// `[b, kv, m, l]`; blocks of `lb` keys. The result `[o_b, m_b, l_b]`, each `[b kv groups, l / lb, t, _]` (`dv`, 1, 1 columns): views of one buffer. `None` where it
/// does not apply.
pub(crate) fn attention_partials_rows(
    AttentionOperands {
        q: query,
        k: key,
        v: value,
        mask,
    }: AttentionOperands<&TtTensor>,
    bias: &TtTensor,
    blocks: Option<&TtTensor>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<[TtTensor; 3]> {
    use tt_kernels::attention::{fits_with, Softmax, PARTIALS_EXTRA};
    let device = query.device;
    let elem = kv_elem(key, value)?;
    if !has_attention_kernels(device)
        || query.dtype() != DType::F32
        || bias.dtype() != DType::F32
        || [key.device, value.device, bias.device, mask.device] != [device; 4]
    {
        return None;
    }
    let (qs, ks, vs) = (
        query.shape().to_vec(),
        key.shape().to_vec(),
        value.shape().to_vec(),
    );
    let [b, kv, m, d] = [qs[0], qs[1], qs[2], qs[3]];
    let (lk, dv) = (ks[2], vs[3]);
    if lb == 0 || lk % lb != 0 {
        return None;
    }
    // The blocks read: every one of the keys', or those `blocks` names (`l` the columns of the
    // mask and bias, `nb lb`).
    let nb = match blocks {
        Some(x) if x.shape().to_vec() == [1, x.shape().to_vec()[1]] && x.device == device => {
            x.shape().to_vec()[1]
        }
        Some(_) => return None,
        None => lk / lb,
    };
    let l = nb * lb;
    let ms = mask.shape().to_vec();
    if ks[..2] != [b, kv]
        || vs[..3] != [b, kv, lk]
        || ks[3] != d
        || ms[..2] != [1, 1]
        || ms[3] != l
        || ![1, t, m].contains(&ms[2])
        || bias.shape().to_vec() != [b, kv, m, l]
        || t == 0
        || m % t != 0
    {
        return None;
    }
    // Blocks the card chooses are named by an index's registers, `0..32`
    // (`tt_kernels::attention::BlockItem::block`); every block in order has no limit.
    if blocks.is_some() && nb > ATTENTION_MAX_BLOCKS {
        fallback_named(format!(
            "{nb} chosen key blocks of {lb} (an index holds {ATTENTION_MAX_BLOCKS}), queries {qs:?}, keys {ks:?}"
        ));
        return None;
    }
    // A chunk's rows (`t` whole tile rows a head) a tile row a job, read and written whole;
    // else a key/value head's rows a job where they fit one list, or each query head's `t`.
    let tiled = t % 32 == 0;
    let row_mask = tt_kernels::attention::partials_row_mask(ms[2], tiled);
    let softmax = Softmax::BiasPartials { row_mask, tiled };
    let fits = |r: usize| fits_with([r, d, lb, dv], 0, elem, softmax);
    let per_job = match tiled {
        true => fits(32).then_some(32),
        false => [m, t].into_iter().find(|&r| fits(r)),
    };
    let Some(per_job) = per_job else {
        fallback_named(format!(
            "a job's rows and a block of {lb} keys do not fit L1 (head dims {d}, {dv}), queries {qs:?}"
        ));
        return None;
    };
    let groups = m / t;
    let rows = b * kv * m;
    let index = match blocks.map(plain_dram) {
        Some(x) if !x.transposed && [x.buffer.rows, x.buffer.cols] == [1, nb] => {
            Some((x.buffer.id, lk / lb))
        }
        Some(_) => return None,
        None => None,
    };
    let (dq, db, dm) = (plain_dram(query), plain_dram(bias), plain_dram(mask));
    if !is_plain(&dq, [rows, d])
        || !is_plain(&db, [rows, l])
        || [dm.buffer.rows, dm.buffer.cols] != [ms[2], l]
    {
        return None;
    }
    let (kb, key_blocks) = float::operand_blocks(key, &[b, kv])?;
    let (vb, value_blocks) = float::operand_blocks(value, &[b, kv])?;
    if key_blocks.iter().chain(&value_blocks).any(|x| x.transposed) {
        return None;
    }
    let jobs = PartialJobs {
        groups,
        t,
        per_job,
        lb,
        nb,
        chosen: index.is_some(),
        mask_rows: ms[2],
    };
    let items = jobs.items(&key_blocks, &value_blocks);
    let out_rows = b * kv * groups * nb * t;
    let made = crate::server::attention_partials(
        device,
        PartialsOperands {
            of: AttentionOperands {
                q: dq.buffer.id,
                k: kb,
                v: vb,
                mask: dm.buffer.id,
            },
            bias: db.buffer.id,
            index,
        },
        PartialsAttention {
            items,
            dims: [per_job, d, lb, dv],
            heads: [t, nb * t],
            rows: out_rows,
            scale: scale as f32,
        },
    );
    debug_assert_eq!(made.1, [out_rows, dv + PARTIALS_EXTRA]);
    let out = result_dram(device, made);
    let view = |col: usize, cols: usize| {
        let strides = vec![[nb * t, 0], [t, 0], [1, 0], [0, 1]];
        let shape = [b * kv * groups, nb, t, cols];
        result_view(out.clone(), [0, col], strides, shape)
    };
    Some([view(0, dv), view(dv, 1), view(dv + 32, 1)])
}
