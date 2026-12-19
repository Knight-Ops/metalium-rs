//! The Gated DeltaNet's delta rule for a token or a chunk's tokens as one op (`tt_kernels::delta_rule`,
//! `docs/plans/qwen4-loop.md` section 6.4): each value head's recurrent state through L1 once
//! instead of the composition's ~13 ops (decay, `k S`, `v - k S`, the write strength, `S + k^T d`,
//! `q S`, a token) and the key heads' widening; a chunk's tokens run in order inside it. The bits are the composition's (the module documentation
//! of `tt_kernels::delta_rule` says why). The state is written over its own buffer where the open
//! capture owns it ([`crate::server::donate`]), else into a new one. Elsewhere (another backend,
//! a shape or dtype the op does not take) the caller composes.

use burn_backend::{DType, Shape, TensorMetadata};

use crate::tensor::{DramRef, TtTensor};

/// Whether the delta rule runs as one op ([`set_delta_rule_one_op`]): on (qwen4-loop slice A,
/// kept 2026-12-15: Qwen4 two cards -13.57% decode, -8.9% prefill; Qwen3.5-4B -8.8% decode, -22%
/// prefill); off only for gates' comparisons.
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

/// The dims the op takes, `[t, vh, kh, kd, vd]`, from the model's shapes: `s` `[1, vh, kd, vd]`,
/// `q` and `k` `[1, t, kh, kd]`, `v` `[1, t, vh, vd]`, `decay` and `beta` `[1, t, vh]`, every
/// one F32 and `vh` a multiple of `kh`.
fn dims_of(shapes: [&[usize]; 6], dtypes: [DType; 6]) -> Option<[usize; 5]> {
    if dtypes.iter().any(|&d| d != DType::F32) {
        return None;
    }
    let [s, q, k, v, decay, beta] = shapes;
    let [1, vh, kd, vd] = <[usize; 4]>::try_from(s).ok()? else {
        return None;
    };
    let [1, t, kh, qd] = <[usize; 4]>::try_from(q).ok()? else {
        return None;
    };
    let ok = qd == kd
        && t > 0
        && k == q
        && v == [1, t, vh, vd]
        && decay == [1, t, vh]
        && beta == [1, t, vh]
        && kh > 0
        && vh % kh == 0
        && tt_kernels::delta_rule::fits([kd, vd]);
    ok.then_some([t, vh, kh, kd, vd])
}

/// The op on `TtBackend`'s tensors: the heads' outputs `[1, 1, vh, vd]` and the next state.
/// `None` where it does not apply (nothing queued).
pub(crate) fn delta_rule_tt(
    [s, q, k, v, decay, beta]: [&TtTensor; 6],
) -> Option<(TtTensor, TtTensor)> {
    let all = [s, q, k, v, decay, beta];
    let shapes: Vec<Vec<usize>> = all.iter().map(|t| t.shape().to_vec()).collect();
    let [t, vh, kh, kd, vd] = dims_of(
        [
            &shapes[0], &shapes[1], &shapes[2], &shapes[3], &shapes[4], &shapes[5],
        ],
        all.map(|t| t.dtype()),
    )?;
    if !delta_rule_one_op()
        || all.iter().any(|t| t.device != s.device)
        || !crate::server::supports_dram(s.device)
    {
        return None;
    }
    // Charged from here on, where a view's copy or an upload is this op's work, not a caller's.
    let _op = crate::report::enter("delta rule", true);
    let device = s.device;
    let f32_words =
        |d: &DramRef| d.buffer.storage == crate::storage::StorageFormat::F32 && !d.transposed;
    let d: Vec<DramRef> = all.iter().map(|t| super::plain_dram(t)).collect();
    if d.iter().any(|d| !f32_words(d)) || [d[0].buffer.rows, d[0].buffer.cols] != [vh * kd, vd] {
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
    let ids = [
        d[0].buffer.id,
        d[1].buffer.id,
        d[2].buffer.id,
        d[3].buffer.id,
        d[4].buffer.id,
        d[5].buffer.id,
    ];
    let out_shape = Shape::new([1, t, vh, vd]);
    let wrap = |(id, dims): (crate::server::BufferId, [usize; 2]), shape: Shape| {
        let t = super::device_view(device, id, dims, None, DType::F32);
        TtTensor::on_device(t.to_dram().clone(), shape, DType::F32, device)
    };
    // In place where the open capture owns the state: a replay then writes it where it lies.
    let own = d[0].buffer.parent.is_none() && crate::server::donated_since(ids[0]).is_some();
    if own {
        if let Ok((o, generation)) =
            crate::server::delta_rule_in_place(device, ids, items.clone(), [t * vh, vd], [kd, vd])
        {
            crate::report::made(true);
            let state = TtTensor::on_device(
                DramRef::of(d[0].buffer.clone(), false, generation),
                s.shape(),
                DType::F32,
                device,
            );
            return Some((wrap(o, out_shape), state));
        }
    }
    let [o, state] = crate::server::delta_rule(device, ids, items, [t * vh, vd], [kd, vd]);
    crate::report::made(true);
    Some((wrap(o, out_shape), wrap(state, s.shape())))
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
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let shapes = [
        s.dims().to_vec(),
        q.dims().to_vec(),
        k.dims().to_vec(),
        v.dims().to_vec(),
        decay.dims().to_vec(),
        beta.dims().to_vec(),
    ];
    let dtypes = [
        s.dtype(),
        q.dtype(),
        k.dtype(),
        v.dtype(),
        decay.dtype(),
        beta.dtype(),
    ];
    let [t, vh, _, _, vd] = dims_of(
        [
            &shapes[0], &shapes[1], &shapes[2], &shapes[3], &shapes[4], &shapes[5],
        ],
        dtypes,
    )?;
    if !delta_rule_one_op() {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        type F = burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>;
        fn f<B: burn_backend::Backend, const D: usize>(t: &Tensor<B, D>) -> Option<F> {
            let t: Tensor<crate::Tt, D> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        }
        let inputs = vec![f(s)?, f(q)?, f(k)?, f(v)?, f(decay)?, f(beta)?];
        let state = Shape::from(shapes[0].clone());
        let out = crate::fusion::custom::register(
            "burn-tt:delta_rule",
            inputs,
            &[
                (Shape::new([1, t, vh, vd]), DType::F32),
                (state, DType::F32),
            ],
            std::sync::Arc::new(move |desc, h| {
                let ([s, q, k, v, decay, beta], [o, s_out]) = desc.as_fixed::<6, 2>();
                let mut get = |x| h.get_float_tensor::<crate::TtBackend>(x);
                let ops = [get(s), get(q), get(k), get(v), get(decay), get(beta)];
                let refs = [&ops[0], &ops[1], &ops[2], &ops[3], &ops[4], &ops[5]];
                // Checked before it was queued: the same shapes on the card.
                let (y, next) = delta_rule_tt(refs).unwrap_or_else(|| {
                    crate::unsupported::fail(
                        "delta rule",
                        crate::TtError::unsupported("the delta rule's operands on the card"),
                    )
                });
                h.register_float_tensor::<crate::TtBackend>(&o.id, y);
                h.register_float_tensor::<crate::TtBackend>(&s_out.id, next);
            }),
        );
        let mut out = out.into_iter();
        let y = Tensor::<crate::Tt, 4>::from_primitive(TensorPrimitive::Float(out.next()?));
        let next = Tensor::<crate::Tt, 4>::from_primitive(TensorPrimitive::Float(out.next()?));
        return Some((cast(y)?, cast(next)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    fn tt<B: burn_backend::Backend, const D: usize>(t: &Tensor<B, D>) -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, D> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    }
    let ops = [tt(s)?, tt(q)?, tt(k)?, tt(v)?, tt(decay)?, tt(beta)?];
    let (y, next) = delta_rule_tt([&ops[0], &ops[1], &ops[2], &ops[3], &ops[4], &ops[5]])?;
    let y = Tensor::<crate::TtBackend, 4>::from_primitive(TensorPrimitive::Float(y));
    let next = Tensor::<crate::TtBackend, 4>::from_primitive(TensorPrimitive::Float(next));
    Some((cast(y)?, cast(next)?))
}

/// The dims the chunkwise blocks op takes, `[nb, vh, kd, vd]` (`nb` blocks of
/// [`tt_kernels::delta_blocks::BLOCK`] rows), from its operands' shapes: `s` `[1, vh, kd, vd]`,
/// `w` and `qg` `[1, vh, nb 32, kd]`, `u` `[1, vh, nb 32, vd]`, `p` `[1, vh, nb 32, 32]`, `kdt`
/// `[1, vh, nb kd, 32]` and `gamma` `[1, vh, nb 32, 1]` (and `a` `[1, vh, nb 32, 32]` where
/// `solve`), every one F32.
fn block_dims_of(shapes: &[Vec<usize>], dtypes: &[DType], solve: bool) -> Option<[usize; 4]> {
    const C: usize = tt_kernels::delta_blocks::BLOCK;
    if dtypes.iter().any(|&d| d != DType::F32) || shapes.len() != 7 + usize::from(solve) {
        return None;
    }
    let [1, vh, kd, vd] = <[usize; 4]>::try_from(&shapes[0][..]).ok()? else {
        return None;
    };
    let [1, wh, rows, wd] = <[usize; 4]>::try_from(&shapes[1][..]).ok()? else {
        return None;
    };
    let nb = rows / C;
    let ok = wh == vh
        && wd == kd
        && nb > 0
        && rows == nb * C
        && shapes[3] == shapes[1]
        && shapes[2] == [1, vh, rows, vd]
        && shapes[4] == [1, vh, rows, C]
        && shapes[5] == [1, vh, nb * kd, C]
        && shapes[6] == [1, vh, rows, 1]
        && (!solve || shapes[7] == [1, vh, rows, C])
        && tt_kernels::delta_blocks::fits([kd, vd], solve);
    ok.then_some([nb, vh, kd, vd])
}

/// The blocks op on `TtBackend`'s tensors (`[s, w, u, qg, p, kdt, gamma]`, then `a` where it
/// solves): the outputs `[1, vh, nb 32, vd]` and the next state. `None` where it does not apply
/// (nothing queued).
pub(crate) fn delta_blocks_tt(all: &[&TtTensor]) -> Option<(TtTensor, TtTensor)> {
    const C: usize = tt_kernels::delta_blocks::BLOCK;
    let solve = all.len() == 8;
    let s = all[0];
    let shapes: Vec<Vec<usize>> = all.iter().map(|t| t.shape().to_vec()).collect();
    let dtypes: Vec<DType> = all.iter().map(|t| t.dtype()).collect();
    let [nb, vh, kd, vd] = block_dims_of(&shapes, &dtypes, solve)?;
    if !delta_rule_one_op()
        || all.iter().any(|t| t.device != s.device)
        || !crate::server::supports_dram(s.device)
    {
        return None;
    }
    // Charged from here on, where a view's copy or an upload is this op's work, not a caller's.
    let _op = crate::report::enter(
        if solve {
            "delta rule WY"
        } else {
            "delta rule blocks"
        },
        true,
    );
    let device = s.device;
    let d: Vec<DramRef> = all.iter().map(|t| super::plain_dram(t)).collect();
    // Each operand row-major in its own buffer: its last dim the buffer's columns.
    let plain = |d: &DramRef, shape: &[usize]| {
        let cols = *shape.last().expect("a rank-4 shape");
        d.buffer.storage == crate::storage::StorageFormat::F32
            && !d.transposed
            && d.buffer.cols == cols
            && d.buffer.rows * cols == shape.iter().product::<usize>()
    };
    if d.iter().zip(&shapes).any(|(d, sh)| !plain(d, sh)) {
        return None;
    }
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
    let ids: [crate::server::BufferId; 7] = std::array::from_fn(|i| d[i].buffer.id);
    let a = solve.then(|| d[7].buffer.id);
    let out_shape = Shape::new([1, vh, rows, vd]);
    let wrap = |(id, dims): (crate::server::BufferId, [usize; 2]), shape: Shape| {
        let t = super::device_view(device, id, dims, None, DType::F32);
        TtTensor::on_device(t.to_dram().clone(), shape, DType::F32, device)
    };
    // In place where the open capture owns the state: a replay then writes it where it lies.
    let own = d[0].buffer.parent.is_none() && crate::server::donated_since(ids[0]).is_some();
    if own {
        if let Ok((o, generation)) = crate::server::delta_blocks_in_place(
            device,
            ids,
            a,
            items.clone(),
            [vh * rows, vd],
            [kd, vd],
        ) {
            crate::report::made(true);
            let state = TtTensor::on_device(
                DramRef::of(d[0].buffer.clone(), false, generation),
                s.shape(),
                DType::F32,
                device,
            );
            return Some((wrap(o, out_shape), state));
        }
    }
    let [o, state] = crate::server::delta_blocks(device, ids, a, items, [vh * rows, vd], [kd, vd]);
    crate::report::made(true);
    Some((wrap(o, out_shape), wrap(state, s.shape())))
}

/// The chunkwise delta rule's in-order part as one op on `TtBackend` and `Tt`
/// (`tt_kernels::delta_blocks`): for each value head and each block of
/// [`tt_kernels::delta_blocks::BLOCK`] rows in order, `V' = U - W S`, `O = Qg S + P V'`,
/// `S = gamma S + Kd^T V'`, from the WY form's wide part (`tt_models::qwen35::delta_blocks_wide`).
/// `s` is `[1, vh, kd, vd]`, `w` and `qg` `[1, vh, nb 32, kd]`, `u` `[1, vh, nb 32, vd]`, `p`
/// `[1, vh, nb 32, 32]`, `kdt` `[1, vh, nb kd, 32]` (each block's `Kd^T` stacked), `gamma`
/// `[1, vh, nb 32, 1]` (each block's value on its 32 rows), all F32. Returns the outputs
/// `[1, vh, nb 32, vd]` (head-major, as the operands) and the next state. `None` on another backend, with the
/// one-op rule turned off ([`set_delta_rule_one_op`]) or for shapes or dtypes it does not take:
/// the caller composes.
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks<B: burn_backend::Backend>(
    s: &burn_tensor::Tensor<B, 4>,
    w: &burn_tensor::Tensor<B, 4>,
    u: &burn_tensor::Tensor<B, 4>,
    qg: &burn_tensor::Tensor<B, 4>,
    p: &burn_tensor::Tensor<B, 4>,
    kdt: &burn_tensor::Tensor<B, 4>,
    gamma: &burn_tensor::Tensor<B, 4>,
) -> Option<(burn_tensor::Tensor<B, 4>, burn_tensor::Tensor<B, 4>)> {
    blocks_op(&[s, w, u, qg, p, kdt, gamma])
}

/// The chunkwise delta rule as one fused op a chunk (the WY form's `T` and its products in F32,
/// `docs/plans/compute-bound-prefill.md` Q3): [`delta_blocks`] whose op first solves each
/// block's `(I + A) [W | U] = [beta K exp(G) | beta V]` by forward substitution on the SFPU
/// (`tt_kernels::sfpu::solve`), instead of taking `W` and `U` from `T`'s products on the Matrix
/// Unit. `a` is `[1, vh, nb 32, 32]`, each block's `strictly_lower(beta K K^T exp(G_i - G_j))`
/// (zero on and above its diagonal), `rw` `[1, vh, nb 32, kd]` and `ru` `[1, vh, nb 32, vd]` the
/// right-hand sides; the rest as [`delta_blocks`]'s. A head's value columns may be split over
/// several jobs on the card (`tt_kernels::delta_blocks::slices`), bit for bit the same. `None`
/// where [`delta_blocks`] would be: the caller composes.
#[allow(clippy::too_many_arguments)]
pub fn delta_wy<B: burn_backend::Backend>(
    s: &burn_tensor::Tensor<B, 4>,
    a: &burn_tensor::Tensor<B, 4>,
    rw: &burn_tensor::Tensor<B, 4>,
    ru: &burn_tensor::Tensor<B, 4>,
    qg: &burn_tensor::Tensor<B, 4>,
    p: &burn_tensor::Tensor<B, 4>,
    kdt: &burn_tensor::Tensor<B, 4>,
    gamma: &burn_tensor::Tensor<B, 4>,
) -> Option<(burn_tensor::Tensor<B, 4>, burn_tensor::Tensor<B, 4>)> {
    blocks_op(&[s, rw, ru, qg, p, kdt, gamma, a])
}

/// [`delta_blocks`] (seven operands) or [`delta_wy`] (eight, `a` last) on any backend.
fn blocks_op<B: burn_backend::Backend>(
    all: &[&burn_tensor::Tensor<B, 4>],
) -> Option<(burn_tensor::Tensor<B, 4>, burn_tensor::Tensor<B, 4>)> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let solve = all.len() == 8;
    let shapes: Vec<Vec<usize>> = all.iter().map(|t| t.dims().to_vec()).collect();
    let dtypes: Vec<DType> = all.iter().map(|t| t.dtype()).collect();
    let [nb, vh, _, vd] = block_dims_of(&shapes, &dtypes, solve)?;
    if !delta_rule_one_op() {
        return None;
    }
    let out_shape = Shape::new([1, vh, nb * tt_kernels::delta_blocks::BLOCK, vd]);
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        type F = burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>;
        fn f<B: burn_backend::Backend, const D: usize>(t: &Tensor<B, D>) -> Option<F> {
            let t: Tensor<crate::Tt, D> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        }
        let inputs = all.iter().map(|t| f(t)).collect::<Option<Vec<F>>>()?;
        let state = Shape::from(shapes[0].clone());
        let name = if solve {
            "burn-tt:delta_wy"
        } else {
            "burn-tt:delta_blocks"
        };
        let what = if solve {
            "delta rule WY"
        } else {
            "delta rule blocks"
        };
        let out = crate::fusion::custom::register(
            name,
            inputs,
            &[(out_shape, DType::F32), (state, DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let (ins, outs) = (&desc.inputs, &desc.outputs);
                let ops: Vec<TtTensor> = ins
                    .iter()
                    .map(|i| h.get_float_tensor::<crate::TtBackend>(i))
                    .collect();
                let refs: Vec<&TtTensor> = ops.iter().collect();
                // Checked before it was queued: the same shapes on the card.
                let (y, next) = delta_blocks_tt(&refs).unwrap_or_else(|| {
                    crate::unsupported::fail(
                        what,
                        crate::TtError::unsupported("the delta rule blocks' operands on the card"),
                    )
                });
                h.register_float_tensor::<crate::TtBackend>(&outs[0].id, y);
                h.register_float_tensor::<crate::TtBackend>(&outs[1].id, next);
            }),
        );
        let mut out = out.into_iter();
        let y = Tensor::<crate::Tt, 4>::from_primitive(TensorPrimitive::Float(out.next()?));
        let next = Tensor::<crate::Tt, 4>::from_primitive(TensorPrimitive::Float(out.next()?));
        return Some((cast(y)?, cast(next)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    fn tt<B: burn_backend::Backend, const D: usize>(t: &Tensor<B, D>) -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, D> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    }
    let ops = all
        .iter()
        .map(|t| tt(t))
        .collect::<Option<Vec<TtTensor>>>()?;
    let refs: Vec<&TtTensor> = ops.iter().collect();
    let (y, next) = delta_blocks_tt(&refs)?;
    let y = Tensor::<crate::TtBackend, 4>::from_primitive(TensorPrimitive::Float(y));
    let next = Tensor::<crate::TtBackend, 4>::from_primitive(TensorPrimitive::Float(next));
    Some((cast(y)?, cast(next)?))
}
