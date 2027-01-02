//! Attention, the delta rule and the short convolution.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::donation::{donate, write_row_runs_into};
use crate::server::donation::{is_state, next_generation};
use crate::server::ids::dims_of;
use crate::server::queue::{submit, submit_many};
use crate::server::{
    AttentionGradient, AttentionOperands, BoundedAttention, BoundedSegment, BufferName, DeltaJobs,
    OnlineAttention, PartialsAttention, PartialsOperands, RowsAttention, Update,
};
use crate::TtDevice;

/// The causal depthwise convolution of `x` (`[t, c]`, F32) after `state` with `taps` at
/// `dilation`, then `epilogue`, `x`'s dims (`CacheOps::causal_conv`), without waiting.
pub(crate) fn causal_conv(
    device: TtDevice,
    [x, state, taps]: [BufferName; 3],
    x_cols: Option<tt_kernels::causal_conv::Cols>,

    dilation: usize,
    epilogue: tt_kernels::causal_conv::Epilogue,
) -> (BufferName, [usize; 2]) {
    let [rows, cols] = dims_of(x);
    let dims = [rows, x_cols.map_or(cols, |w| w.cols)];
    submit(
        "causal_conv",
        device,
        dims,
        move || {
            format!(
                "[{}, {}] at dilation {dilation}, then {epilogue:?}",
                dims[0], dims[1]
            )
        },
        move |engine, ids| {
            engine.causal_conv(ids.each([x, state, taps])?, x_cols, dilation, epilogue)
        },
    )
}

/// A padded chunk's next convolution state, `[past, c]` (`state`'s dims): the rows of the window
/// `[state, x]` that `index` names (`CacheOps::conv_carry`), without waiting.
pub(crate) fn conv_carry(
    device: TtDevice,
    [x, state, index]: [BufferName; 3],
    x_cols: Option<tt_kernels::causal_conv::Cols>,
) -> (BufferName, [usize; 2]) {
    let dims = dims_of(state);
    submit(
        "conv_carry",
        device,
        dims,
        move || format!("[{}, {}] from the window", dims[0], dims[1]),
        move |engine, ids| engine.conv_carry(ids.each([x, state, index])?, x_cols),
    )
}

/// Attention for a few query rows a key/value head as one op on the device
/// (`AttentionOps::attention_rows`), without waiting: the result `asked.place.out`.
pub(crate) fn attention_rows(
    device: TtDevice,
    of: AttentionOperands<BufferName>,
    sinks: Option<[BufferName; 2]>,
    asked: RowsAttention,
) -> (BufferName, [usize; 2]) {
    submit(
        "attention_rows",
        device,
        asked.place.out,
        || "attention rows".into(),
        move |engine, ids| {
            let of = of.renamed(|name| ids.get(name))?;
            let sinks = sinks.map(|of| ids.each(of)).transpose()?;
            engine.attention_rows(of, sinks, &asked)
        },
    )
}

/// Attention's backward pass up to its last two products (`AttentionOps::attention_gradient`), without waiting: the
/// probabilities, the scores' gradient and the queries'.
pub(crate) fn attention_gradient(
    device: TtDevice,
    of: AttentionOperands<BufferName>,
    grad: BufferName,
    asked: AttentionGradient,
) -> [(BufferName, [usize; 2]); 3] {
    let [t, d, l, _] = asked.dims;
    let rows = asked.heads.len() * t;
    let made = submit_many(
        "attention_gradient",
        device,
        vec![[rows, l], [rows, l], [rows, d]],
        || "an attention's gradient".to_string(),
        move |engine, ids| {
            let of = of.renamed(|name| ids.get(name))?;
            engine.attention_gradient(of, ids.get(grad)?, &asked)
        },
    );
    [made[0], made[1], made[2]]
}

/// The Gated DeltaNet's delta rule for one token as one op (`AttentionOps::delta_rule`), without
/// waiting: `[s, q, k, v, decay, beta]`; the heads' output rows and the new state (`s`'s
/// dims).
pub(crate) fn delta_rule(
    device: TtDevice,
    operands: [BufferName; 6],
    jobs: DeltaJobs<tt_kernels::delta_rule::Item>,
) -> [(BufferName, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let made = submit_many(
        "delta_rule",
        device,
        vec![jobs.out, state],
        || "the delta rule".to_string(),
        move |engine, ids| {
            let ops = ids.each(operands)?;
            engine.delta_rule(ops, Update::Fresh, &jobs)
        },
    );
    [made[0], made[1]]
}

/// [`delta_rule`] with the state written over `s`'s own buffer, a state of the open capture
/// ([`donate`]), without waiting: the heads' output rows, and the write's generation of `s`
/// (as [`write_row_runs_into`]'s).
pub(crate) fn delta_rule_in_place(
    device: TtDevice,
    operands: [BufferName; 6],
    jobs: DeltaJobs<tt_kernels::delta_rule::Item>,
) -> Result<((BufferName, [usize; 2]), u64), TtError> {
    let s = operands[0];
    is_state(s)?;
    let made = submit(
        "delta_rule",
        device,
        jobs.out,
        || "the delta rule, its state in place".to_string(),
        move |engine, ids| {
            let ops = ids.each(operands)?;
            let made = engine.delta_rule(ops, Update::InPlace, &jobs)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// The chunkwise delta rule's in-order part as one op (`AttentionOps::delta_blocks`), without
/// waiting: `[s, w, u, qg, p, kdt, gamma, a]`; the blocks' outputs and the new state (`s`'s
/// dims).
pub(crate) fn delta_blocks(
    device: TtDevice,
    operands: [BufferName; 8],
    jobs: DeltaJobs<tt_kernels::delta_blocks::Item>,
) -> [(BufferName, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let made = submit_many(
        "delta_blocks",
        device,
        vec![jobs.out, state],
        || "the delta rule's blocks".to_string(),
        move |engine, ids| {
            let ops = ids.each(operands)?;
            engine.delta_blocks(ops, Update::Fresh, &jobs)
        },
    );
    [made[0], made[1]]
}

/// [`delta_blocks`] with the state written over `s`'s own buffer, a state of the open capture
/// ([`donate`]), without waiting: the blocks' outputs, and the write's generation of `s`
/// (as [`delta_rule_in_place`]'s).
pub(crate) fn delta_blocks_in_place(
    device: TtDevice,
    operands: [BufferName; 8],
    jobs: DeltaJobs<tt_kernels::delta_blocks::Item>,
) -> Result<((BufferName, [usize; 2]), u64), TtError> {
    let s = operands[0];
    is_state(s)?;
    let made = submit(
        "delta_blocks",
        device,
        jobs.out,
        || "the delta rule's blocks, its state in place".to_string(),
        move |engine, ids| {
            let ops = ids.each(operands)?;
            let made = engine.delta_blocks(ops, Update::InPlace, &jobs)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// The fused raw chunkwise delta rule (`AttentionOps::delta_blocks_raw`), returning token-major
/// output `[T, vh * vd]` and next state (`s`'s dims).
pub(crate) fn delta_blocks_raw(
    device: TtDevice,
    operands: [BufferName; 6],
    dims: [usize; 4],
) -> [(BufferName, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let out = [dims_of(operands[1])[0], dims[1] * dims[3]];
    let made = submit_many(
        "delta_blocks_raw",
        device,
        vec![out, state],
        || "the raw delta rule's blocks".to_string(),
        move |engine, ids| {
            let ops = ids.each(operands)?;
            engine.delta_blocks_raw(ops, Update::Fresh, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_blocks_raw`] writing `s` in place (for state of an open capture).
pub(crate) fn delta_blocks_raw_in_place(
    device: TtDevice,
    operands: [BufferName; 6],
    dims: [usize; 4],
) -> Result<((BufferName, [usize; 2]), u64), TtError> {
    let s = operands[0];
    is_state(s)?;
    let out = [dims_of(operands[1])[0], dims[1] * dims[3]];
    let made = submit(
        "delta_blocks_raw",
        device,
        out,
        || "the raw delta rule's blocks, its state in place".to_string(),
        move |engine, ids| {
            let ops = ids.each(operands)?;
            let made = engine.delta_blocks_raw(ops, Update::InPlace, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// Rows that each chose their keys, on the device, without waiting (`CacheOps::attention_chosen`).
pub(crate) fn attention_chosen(
    device: TtDevice,
    buffers: [BufferName; 5],
    shape: tt_kernels::chosen_attention::Shape,
    t: usize,
) -> (BufferName, [usize; 2]) {
    submit(
        "attention_chosen",
        device,
        [shape.kv * shape.per * t, shape.d],
        move || format!("{t} rows' attention over blocks of their own"),
        move |engine, ids| {
            let b = ids.each(buffers)?;
            engine.attention_chosen(b, shape, t)
        },
    )
}

/// A copy of a cache laid by block (`dims` as stored) with positions written into it, without
/// waiting (`CacheOps::write_blocks`).
pub(crate) fn write_blocks(
    device: TtDevice,
    buffers: [BufferName; 3],
    heads: Vec<[usize; 2]>,
    d: usize,
    dims: [usize; 2],
) -> (BufferName, [usize; 2]) {
    submit(
        "write_blocks",
        device,
        dims,
        || "positions written into a cache laid by block".into(),
        move |engine, ids| {
            let b = ids.each(buffers)?;
            engine.write_blocks(b, &heads, d, Update::Fresh)
        },
    )
}

/// Blocks of a cache laid by block, as rows, without waiting (`CacheOps::take_blocks`).
pub(crate) fn take_blocks(
    device: TtDevice,
    cache: BufferName,
    ids_at: BufferName,
    d: usize,
    dims: [usize; 2],
) -> (BufferName, [usize; 2]) {
    submit(
        "take_blocks",
        device,
        dims,
        || "blocks taken from a cache".into(),
        move |engine, ids| engine.take_blocks(ids.get(cache)?, ids.get(ids_at)?, d),
    )
}

/// A flash-style attention's whole rows on the device, without waiting.
pub(crate) fn attention_online(
    device: TtDevice,
    of: AttentionOperands<BufferName>,
    asked: OnlineAttention,
) -> (BufferName, [usize; 2]) {
    submit(
        "attention_online",
        device,
        [asked.rows, asked.dims[2]],
        || "online attention".into(),
        move |engine, ids| engine.attention_online(of.renamed(|name| ids.get(name))?, &asked),
    )
}

/// Attention whose scores are bounded on the device, without waiting.
pub(crate) fn attention_bounded(
    device: TtDevice,
    q: BufferName,
    segments: Vec<BoundedSegment<BufferName>>,
    asked: BoundedAttention,
) -> (BufferName, [usize; 2]) {
    submit(
        "attention_bounded",
        device,
        asked.out,
        || "bounded attention".into(),
        move |engine, ids| {
            let segments = segments
                .iter()
                .map(|&(k, v, bias)| {
                    let bias = bias
                        .map(|(b, by)| Ok::<_, TtError>((ids.get(b)?, by)))
                        .transpose()?;
                    Ok((ids.get(k)?, ids.get(v)?, bias))
                })
                .collect::<Result<Vec<_>, TtError>>()?;
            engine.attention_bounded(ids.get(q)?, &segments, &asked)
        },
    )
}

/// A flash-style attention's block part on the device, without waiting.
pub(crate) fn attention_partials(
    device: TtDevice,
    of: PartialsOperands<BufferName>,
    asked: PartialsAttention,
) -> (BufferName, [usize; 2]) {
    let out = [
        asked.rows,
        asked.dims[3] + tt_kernels::attention::PARTIALS_EXTRA,
    ];
    submit(
        "attention_partials",
        device,
        out,
        || "attention partials".into(),
        move |engine, ids| engine.attention_partials(of.renamed(|name| ids.get(name))?, &asked),
    )
}
