//! The Gated DeltaNet's delta rule for a token or a chunk's tokens as one op (`tt_kernels::delta_rule`,
//! `crates/tt-models/src/qwen4/README.md`): each value head's recurrent state through L1 once
//! instead of the composition's ~13 ops (decay, `k S`, `v - k S`, the write strength, `S + k^T d`,
//! `q S`, a token) and the key heads' widening; a chunk's tokens run in order inside it. The bits are the composition's (the module documentation
//! of `tt_kernels::delta_rule` says why). The state is written over its own buffer where the open
//! capture owns it ([`crate::server::donate`]), else into a new one. Elsewhere (another backend,
//! a shape or dtype the op does not take) the caller composes.

use burn_backend::{DType, Shape, TensorMetadata};

use super::card_op::{card_op, float};
use crate::server::{BufferName, DeltaJobs};
use crate::tensor::{DramRef, TtTensor};

/// Whether the delta rule runs as one op ([`set_delta_rule_one_op`]): on; off only for gates'
/// comparisons.
fn knob() -> &'static std::sync::atomic::AtomicBool {
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    &ON
}

/// Turn the one-op delta rule off (or back on), process-wide: off, the model composes it. For
/// gates' comparisons only.
#[doc(hidden)]
pub fn set_delta_rule_one_op(on: bool) {
    knob().store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether the one-op delta rule is on ([`set_delta_rule_one_op`]).
#[doc(hidden)]
pub fn delta_rule_one_op() -> bool {
    knob().load(std::sync::atomic::Ordering::SeqCst)
}

/// A buffer the server names, and its dims.
type Made = (BufferName, [usize; 2]);

/// The dims [`delta_rule`] takes, `[t, vh, kh, kd, vd]`, from its operands' shapes.
fn rule_dims(
    [n, vh, kd, vd]: [usize; 4],
    [q, k, v]: [[usize; 4]; 3],
    [decay, beta]: [[usize; 3]; 2],
) -> Option<[usize; 5]> {
    let [_, t, kh, _] = q;
    let ok = n == 1
        && t > 0
        && q == [1, t, kh, kd]
        && k == q
        && v == [1, t, vh, vd]
        && decay == [1, t, vh]
        && beta == [1, t, vh]
        && kh > 0
        && vh % kh == 0
        && tt_kernels::delta_rule::fits([kd, vd]);
    ok.then_some([t, vh, kh, kd, vd])
}

/// Whether one of the rules may run on `operands`: on ([`set_delta_rule_one_op`]), on one device,
/// which has GDDR execution.
fn runs_on(operands: &[TtTensor]) -> bool {
    let device = operands[0].device;
    delta_rule_one_op()
        && operands.iter().all(|t| t.device == device)
        && crate::server::supports_dram(device)
}

/// Whether `d` holds F32 rows as they are read.
fn f32_rows(d: &DramRef) -> bool {
    d.buffer.storage == crate::storage::StorageFormat::F32 && !d.transposed
}

/// Whether `x` lies row-major in the whole of its buffer `d`, its last dimension the columns.
fn plain(d: &DramRef, x: &TtTensor) -> bool {
    let shape = x.shape();
    let count: usize = shape.iter().product();
    f32_rows(d) && shape.last() == Some(&d.buffer.cols) && d.buffer.rows * d.buffer.cols == count
}

/// A rule's outputs, `out`, and the state after it. The state `s`, held in `held`, is written where
/// it lies if the open capture owns it (a replay then does so too) and `in_place` is not refused;
/// with `in_place` `None`, and elsewhere, the next state is a buffer of its own that `fresh` makes.
/// Both take the op's `jobs`.
fn advance<const D: usize, J: Clone>(
    s: &TtTensor,
    held: &DramRef,
    out: [usize; D],
    jobs: J,
    in_place: Option<impl FnOnce(J) -> Result<(Made, u64), crate::TtError>>,
    fresh: impl FnOnce(J) -> [Made; 2],
) -> [TtTensor; 2] {
    let tensor = |(id, dims): Made, shape: Shape| {
        super::device_result_shaped(s.device, id, dims, shape, DType::F32)
    };
    let own =
        || held.buffer.parent.is_none() && crate::server::donated_since(held.buffer.id).is_some();
    let written = in_place
        .filter(|_| own())
        .and_then(|write| write(jobs.clone()).ok());
    let made = match written {
        Some((o, generation)) => {
            let state = DramRef::of(held.buffer.clone(), false, generation);
            [
                tensor(o, out.into()),
                TtTensor::on_device(state, s.shape(), DType::F32, s.device),
            ]
        }
        None => {
            let [o, state] = fresh(jobs);
            [tensor(o, out.into()), tensor(state, s.shape())]
        }
    };
    crate::report::made(true);
    made
}

/// [`delta_rule`] on the device's `[s, q, k, v, decay, beta]`. `None` where the card's op does not
/// take them as they lie (nothing queued).
fn rule_on_device(x: &[TtTensor; 6], [t, vh, kh, kd, vd]: [usize; 5]) -> Option<[TtTensor; 2]> {
    if !runs_on(x) {
        return None;
    }
    // Charged from here on, where a view's copy or an upload is this op's work, not a caller's.
    let _op = crate::report::enter("delta rule", true);
    let d = x.each_ref().map(super::plain_dram);
    if !d.iter().all(f32_rows) || [d[0].buffer.rows, d[0].buffer.cols] != [vh * kd, vd] {
        return None;
    }
    // Element `flat` of a row-major tensor in its buffer.
    let at = |d: &DramRef, flat: usize| [flat / d.buffer.cols, flat % d.buffer.cols];
    // Token `i`'s rows of value head `h` (key head `h / (vh / kh)`), each where its flat index
    // falls in its buffer; the output `[t vh, vd]`, token `i`'s head `h` on row `i vh + h`.
    let items: Vec<tt_kernels::delta_rule::Item> = (0..vh)
        .map(|h| {
            let g = h / (vh / kh);
            tt_kernels::delta_rule::Item {
                s: [h * kd, 0],
                tokens: (0..t)
                    .map(|i| tt_kernels::delta_rule::Rows {
                        q: at(&d[1], (i * kh + g) * kd),
                        k: at(&d[2], (i * kh + g) * kd),
                        v: at(&d[3], (i * vh + h) * vd),
                        decay: at(&d[4], i * vh + h),
                        beta: at(&d[5], i * vh + h),
                        o: [i * vh + h, 0],
                    })
                    .collect(),
            }
        })
        .collect();
    // Every row whole inside its buffer's columns, on a tile's first column.
    let row_ok = |d: &DramRef, [r, c]: [usize; 2], n: usize| {
        r < d.buffer.rows && c % 32 == 0 && c + n <= d.buffer.cols
    };
    if items
        .iter()
        .flat_map(|it| &it.tokens)
        .any(|x| !row_ok(&d[1], x.q, kd) || !row_ok(&d[2], x.k, kd) || !row_ok(&d[3], x.v, vd))
    {
        return None;
    }
    let (device, ids) = (x[0].device, d.each_ref().map(|d| d.buffer.id));
    let jobs = DeltaJobs {
        items,
        out: [t * vh, vd],
        dims: [kd, vd],
    };
    let write = |jobs| crate::server::delta_rule_in_place(device, ids, jobs);
    let fresh = |jobs| crate::server::delta_rule(device, ids, jobs);
    Some(advance(
        &x[0],
        &d[0],
        [1, t, vh, vd],
        jobs,
        Some(write),
        fresh,
    ))
}

/// The Gated DeltaNet's delta rule for `t` tokens, as one op on `TtBackend` and `Tt`: for each
/// token in order and value head `h` (its key head `h / (vh / kh)`), `S = S decay`,
/// `d = (v - k S) beta`, `S = S + k^T d`, `o = q S`. `s` is `[1, vh, kd, vd]`, `q` and `k`
/// `[1, t, kh, kd]` (not widened to the value heads), `v` `[1, t, vh, vd]`, `decay` and `beta`
/// `[1, t, vh]` (a chunk's padding rows decay 1 and write 0), all F32. Returns the outputs
/// `[1, t, vh, vd]` and the next state, bit for bit the composition
/// `qwen35::GatedDeltaNet::forward` runs. `None` on another backend, with the op turned off
/// ([`set_delta_rule_one_op`]) or for shapes or dtypes it does not take: the caller composes.
pub fn delta_rule<B: burn_backend::Backend>(
    s: &burn_tensor::Tensor<B, 4>,
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    decay: &burn_tensor::Tensor<B, 3>,
    beta: &burn_tensor::Tensor<B, 3>,
) -> Option<(burn_tensor::Tensor<B, 4>, burn_tensor::Tensor<B, 4>)> {
    let dtypes = [
        s.dtype(),
        q.dtype(),
        k.dtype(),
        v.dtype(),
        decay.dtype(),
        beta.dtype(),
    ];
    if dtypes != [DType::F32; 6] || !delta_rule_one_op() {
        return None;
    }
    let (rows, scales) = ([q.dims(), k.dims(), v.dims()], [decay.dims(), beta.dims()]);
    let dims @ [t, vh, _, _, vd] = rule_dims(s.dims(), rows, scales)?;
    let made = card_op(
        "burn-tt:delta_rule",
        [
            float(s.clone())?,
            float(q.clone())?,
            float(k.clone())?,
            float(v.clone())?,
            float(decay.clone())?,
            float(beta.clone())?,
        ],
        [(&[1, t, vh, vd], DType::F32), (&s.dims(), DType::F32)],
        move |x| rule_on_device(x, dims),
    );
    made.map(|[y, next]| (y.float(), next.float()))
}

/// The dims [`delta_wy`] takes, `[nb, vh, kd, vd]` (`nb` blocks of
/// [`tt_kernels::delta_blocks::BLOCK`] rows), from its operands' shapes.
fn block_dims(
    [n, vh, kd, vd]: [usize; 4],
    [a, w, u, qg, p, kdt, gamma]: [[usize; 4]; 7],
) -> Option<[usize; 4]> {
    const C: usize = tt_kernels::delta_blocks::BLOCK;
    let rows = w[2];
    let nb = rows / C;
    let ok = n == 1
        && nb > 0
        && rows == nb * C
        && w == [1, vh, rows, kd]
        && qg == w
        && u == [1, vh, rows, vd]
        && p == [1, vh, rows, C]
        && kdt == [1, vh, nb * kd, C]
        && gamma == [1, vh, rows, 1]
        && a == [1, vh, rows, C]
        && tt_kernels::delta_blocks::fits([kd, vd]);
    ok.then_some([nb, vh, kd, vd])
}

/// [`delta_wy`] on the device's `[s, w, u, qg, p, kdt, gamma, a]`. `None` where the card's op does
/// not take them as they lie (nothing queued).
fn blocks_on_device(x: &[TtTensor; 8], [nb, vh, kd, vd]: [usize; 4]) -> Option<[TtTensor; 2]> {
    if !runs_on(x) {
        return None;
    }
    // Charged from here on, where a view's copy or an upload is this op's work, not a caller's.
    let _op = crate::report::enter("delta rule WY", true);
    let d = x.each_ref().map(super::plain_dram);
    if !d.iter().zip(x).all(|(d, x)| plain(d, x)) {
        return None;
    }
    const C: usize = tt_kernels::delta_blocks::BLOCK;
    let rows = nb * C;
    // Head `h`'s block `b`: rows `h rows + b 32` of the row operands and of the head-major
    // `[vh rows, vd]` output, `(h nb + b) kd` of `Kd^T`'s.
    let items: Vec<tt_kernels::delta_blocks::Item> = (0..vh)
        .map(|h| tt_kernels::delta_blocks::Item {
            s: [h * kd, 0],
            blocks: (0..nb)
                .map(|b| {
                    let r = h * rows + b * C;
                    tt_kernels::delta_blocks::Block {
                        a: [r, 0],
                        w: [r, 0],
                        u: [r, 0],
                        qg: [r, 0],
                        p: [r, 0],
                        kdt: [(h * nb + b) * kd, 0],
                        gamma: [r, 0],
                        o: [r, 0],
                    }
                })
                .collect(),
        })
        .collect();
    let (device, ids) = (x[0].device, d.each_ref().map(|d| d.buffer.id));
    let jobs = DeltaJobs {
        items,
        out: [vh * rows, vd],
        dims: [kd, vd],
    };
    let write = |jobs| crate::server::delta_blocks_in_place(device, ids, jobs);
    let fresh = |jobs| crate::server::delta_blocks(device, ids, jobs);
    Some(advance(
        &x[0],
        &d[0],
        [1, vh, rows, vd],
        jobs,
        Some(write),
        fresh,
    ))
}

/// The chunkwise delta rule's wide part, what [`delta_wy`] solves and runs a chunk's blocks of
/// [`tt_kernels::delta_blocks::BLOCK`] rows from: all F32, block `b` of head `h` its rows
/// `b 32 .. b 32 + 32` of `[1, vh, nb 32, _]`.
#[derive(Clone, Debug)]
pub struct DeltaWy<B: burn_backend::Backend> {
    /// `strictly_lower(beta K K^T exp(G_i - G_j))`, `[1, vh, nb 32, 32]`: zero on and above each
    /// block's diagonal.
    pub a: burn_tensor::Tensor<B, 4>,
    /// `beta K exp(G)`, `[1, vh, nb 32, kd]`: `W`'s right-hand side.
    pub rw: burn_tensor::Tensor<B, 4>,
    /// `beta V`, `[1, vh, nb 32, vd]`: `U`'s right-hand side.
    pub ru: burn_tensor::Tensor<B, 4>,
    /// `[1, vh, nb 32, kd]`.
    pub qg: burn_tensor::Tensor<B, 4>,
    /// `[1, vh, nb 32, 32]`.
    pub p: burn_tensor::Tensor<B, 4>,
    /// Each block's `Kd^T` stacked, `[1, vh, nb kd, 32]`.
    pub kdt: burn_tensor::Tensor<B, 4>,
    /// `[1, vh, nb 32, 1]`: each block's value on its 32 rows.
    pub gamma: burn_tensor::Tensor<B, 4>,
}

/// The chunkwise delta rule as one fused op a chunk (the WY form's `T` and its products in F32,
/// `docs/learnings/prefill-prior-art.md` section 1), on `TtBackend` and `Tt`: for each value head and each
/// block of [`tt_kernels::delta_blocks::BLOCK`] rows in order, `(I + A) [W | U] = [beta K exp(G) |
/// beta V]` solved by forward substitution on the SFPU (`tt_kernels::sfpu::solve`), then
/// `V' = U - W S`, `O = Qg S + P V'`, `S = gamma S + Kd^T V'`. From the state `s`, F32
/// `[1, vh, kd, vd]`, and the WY form's wide part (`tt_models::qwen35::delta_wy_wide`). Returns the outputs `[1, vh, nb 32, vd]` (head-major, as the operands) and the next state.
/// A head's value columns may be split over several jobs on the card
/// (`tt_kernels::delta_blocks::slices`), bit for bit the same. `None` on another backend, with the
/// one-op rule turned off ([`set_delta_rule_one_op`]) or for shapes or dtypes it does not take: the
/// caller composes.
pub fn delta_wy<B: burn_backend::Backend>(
    s: &burn_tensor::Tensor<B, 4>,
    x: &DeltaWy<B>,
) -> Option<(burn_tensor::Tensor<B, 4>, burn_tensor::Tensor<B, 4>)> {
    let DeltaWy {
        a,
        rw,
        ru,
        qg,
        p,
        kdt,
        gamma,
    } = x;
    let rows = [a, rw, ru, qg, p, kdt, gamma];
    if s.dtype() != DType::F32
        || rows.iter().any(|x| x.dtype() != DType::F32)
        || !delta_rule_one_op()
    {
        return None;
    }
    let dims @ [nb, vh, _, vd] = block_dims(s.dims(), rows.map(burn_tensor::Tensor::dims))?;
    let out = [1, vh, nb * tt_kernels::delta_blocks::BLOCK, vd];
    let made = card_op(
        "burn-tt:delta_wy",
        [
            float(s.clone())?,
            float(rw.clone())?,
            float(ru.clone())?,
            float(qg.clone())?,
            float(p.clone())?,
            float(kdt.clone())?,
            float(gamma.clone())?,
            float(a.clone())?,
        ],
        [(&out, DType::F32), (&s.dims(), DType::F32)],
        move |x| blocks_on_device(x, dims),
    );
    made.map(|[y, next]| (y.float(), next.float()))
}

/// The dims [`delta_wy_raw`] takes, `[t, kh, vh, kd, vd]`, from its operands' shapes.
fn raw_dims(
    [n, vh, kd, vd]: [usize; 4],
    [q, k, v, g, beta]: [[usize; 3]; 5],
) -> Option<[usize; 5]> {
    let [_, t, key_dim] = q;
    if n != 1 || t == 0 || kd == 0 || key_dim % kd != 0 {
        return None;
    }
    let kh = key_dim / kd;
    let ok = vh > 0
        && kh > 0
        && vh % kh == 0
        && q == [1, t, kh * kd]
        && k == q
        && v == [1, t, vh * vd]
        && g == [1, t, vh]
        && beta == [1, t, vh]
        && tt_kernels::delta_blocks::fits_raw([kd, vd.min(kd)])
        && {
            let split = tt_kernels::delta_blocks::slices(vh, [kd, vd], 120);
            tt_kernels::delta_blocks::fits_raw([kd, vd / split])
        };
    ok.then_some([t, kh, vh, kd, vd])
}

/// [`delta_wy_raw`] on the device's `[s, q, k, v, g, beta]`, or with `keep` [`delta_wy_raw_from`].
/// `None` where the card's op does not take them as they lie (nothing queued).
fn raw_on_device(
    x: &[TtTensor; 6],
    [t, kh, vh, kd, vd]: [usize; 5],
    keep: bool,
) -> Option<[TtTensor; 2]> {
    if !runs_on(x) {
        return None;
    }
    let _op = crate::report::enter("delta rule WY raw", true);
    let d = x.each_ref().map(super::plain_dram);
    if !d.iter().zip(x).all(|(d, x)| plain(d, x)) {
        return None;
    }
    let (device, ids) = (x[0].device, d.each_ref().map(|d| d.buffer.id));
    let dims = [kh, vh, kd, vd];
    let write = |()| crate::server::delta_blocks_raw_in_place(device, ids, dims);
    let fresh = |()| crate::server::delta_blocks_raw(device, ids, dims);
    let write = (!keep).then_some(write);
    Some(advance(&x[0], &d[0], [1, t, vh * vd], (), write, fresh))
}

/// Fused L1-resident chunkwise delta rule starting directly from token-major F32 tensors
/// (`s: [1, vh, kd, vd]`, `q/k: [1, T, kh * kd]`, `v: [1, T, vh * vd]`, `g/beta: [1, T, vh]`) and
/// returning token-major `[1, T, vh * vd]` + next state `[1, vh, kd, vd]`, for any `T >= 1`.
/// `None` on non-TT backends, when `set_delta_rule_one_op(false)`, or for unsupported shapes/dtypes.
pub fn delta_wy_raw<B: burn_backend::Backend>(
    s: &burn_tensor::Tensor<B, 4>,
    q: &burn_tensor::Tensor<B, 3>,
    k: &burn_tensor::Tensor<B, 3>,
    v: &burn_tensor::Tensor<B, 3>,
    g: &burn_tensor::Tensor<B, 3>,
    beta: &burn_tensor::Tensor<B, 3>,
) -> Option<(burn_tensor::Tensor<B, 3>, burn_tensor::Tensor<B, 4>)> {
    wy_raw([q, k, v, g, beta], s, false)
}

/// [`delta_wy_raw`]'s output with `s` left as it is, also where a capture owns `s`'s buffer and
/// [`delta_wy_raw`] would write the next state over it: what tokens that may yet be refused would
/// say from `s` (a speculative pass, `crates/tt-models/src/qwen4/README.md`).
pub fn delta_wy_raw_from<B: burn_backend::Backend>(
    s: &burn_tensor::Tensor<B, 4>,
    q: &burn_tensor::Tensor<B, 3>,
    k: &burn_tensor::Tensor<B, 3>,
    v: &burn_tensor::Tensor<B, 3>,
    g: &burn_tensor::Tensor<B, 3>,
    beta: &burn_tensor::Tensor<B, 3>,
) -> Option<burn_tensor::Tensor<B, 3>> {
    wy_raw([q, k, v, g, beta], s, true).map(|(out, _)| out)
}

fn wy_raw<B: burn_backend::Backend>(
    [q, k, v, g, beta]: [&burn_tensor::Tensor<B, 3>; 5],
    s: &burn_tensor::Tensor<B, 4>,
    keep: bool,
) -> Option<(burn_tensor::Tensor<B, 3>, burn_tensor::Tensor<B, 4>)> {
    let rows = [q, k, v, g, beta];
    if s.dtype() != DType::F32
        || rows.iter().any(|x| x.dtype() != DType::F32)
        || !delta_rule_one_op()
    {
        return None;
    }
    let dims @ [t, _, vh, _, vd] = raw_dims(s.dims(), rows.map(burn_tensor::Tensor::dims))?;
    let made = card_op(
        "burn-tt:delta_wy_raw",
        [
            float(s.clone())?,
            float(q.clone())?,
            float(k.clone())?,
            float(v.clone())?,
            float(g.clone())?,
            float(beta.clone())?,
        ],
        [(&[1, t, vh * vd], DType::F32), (&s.dims(), DType::F32)],
        move |x| raw_on_device(x, dims, keep),
    );
    made.map(|[y, next]| (y.float(), next.float()))
}
