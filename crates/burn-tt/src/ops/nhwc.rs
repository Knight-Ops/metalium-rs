//! Chunk-free convolution and max pooling over NHWC tables.
//!
//! A 2-D convolution's patch matrix `[P, taps x C]` -- row `p` an output
//! position, each tap's `C` channels side by side, Flex's im2col order -- is
//! made on the card by `Session::select_taps` from the activation's NHWC table
//! `[N H W, C]` and a resident `[taps, P]` index of table rows that depends on
//! the shapes alone (cached, [`geometry`]). The convolution is then one
//! product with the weights relaid to `[taps x C, O]` (kept on the weight,
//! `TtTensor::derived`), and its `[P, O]` result is the next layer's table:
//! the output is returned as an NCHW view of it ([`nhwc_strides`]), which
//! element-wise ops run on in place (`ops::view_op`). A padding tap reads the
//! select's zero row.
//!
//! Its two gradients are a select and a product as well: the patches' transpose times the output gradient's table, and
//! the output gradient's rows selected for each input cell, times the weights.
//!
//! Max pooling selects the same way, a padding tap reading its window's first
//! valid datum (the same bits, so neither the maximum nor which one is first
//! changes), and folds the taps' column blocks in window order with exact
//! compares and selects: the first NaN, else the first maximum, bit for bit.
use super::conv::Geometry;
use super::*;
use burn_backend::ops::ConvOptions;
use std::collections::HashMap;
use std::sync::Mutex;

/// The strides of the NCHW view `[n, c, h, w]` of an NHWC matrix `[n h w,
/// c]`: element `(b, k, y, x)` is at row `(b h + y) w + x`, column `k`.
pub(super) fn nhwc_strides([_, _, h, w]: [usize; 4]) -> Vec<[usize; 2]> {
    vec![[h * w, 0], [0, 1], [w, 0], [1, 0]]
}

fn shape4(x: &TtTensor) -> Option<[usize; 4]> {
    x.shape().to_vec().try_into().ok()
}

/// The NCHW tensor of `shape` that is a view of `matrix`, `[n h w, c]`.
fn nhwc_view(matrix: &TtTensor, shape: [usize; 4]) -> TtTensor {
    let src = plain_dram(matrix);
    TtTensor::view(
        crate::views::Strided {
            src,
            base: [0, 0],
            strides: nhwc_strides(shape),
        },
        shape.to_vec().into(),
        matrix.dtype(),
        matrix.device,
    )
}

/// `x`'s NHWC table `[n h w, c]`: the buffer under `x` when `x` is an NHWC
/// view of it (a convolution's output: nothing moves), else `x` relaid on the
/// card (one repack, a datum an entry: a network's input).
fn table(x: &TtTensor, [n, c, h, w]: [usize; 4]) -> TtTensor {
    if let Some(v) = x.as_strided() {
        let strides = nhwc_strides([n, c, h, w]);
        let nhwc = v.base == [0, 0]
            && !v.src.transposed
            && v.src.buffer.storage == crate::storage::StorageFormat::F32
            && [v.src.buffer.rows, v.src.buffer.cols] == [n * h * w, c]
            && [n, c, h, w]
                .iter()
                .zip(v.strides.iter().zip(&strides))
                .all(|(&k, (s, t))| k == 1 || s == t);
        if nhwc {
            return TtTensor::on_device(v.src, vec![n * h * w, c].into(), x.dtype(), x.device);
        }
    }
    let plane = h * w;
    let sources = (0..n * plane * c)
        .map(|i| {
            let (row, k) = (i / c, i % c);
            (0, ((row / plane) * c + k) * plane + row % plane)
        })
        .collect();
    mapped_native(&[x], sources, vec![n * plane, c])
}

type Key = (TtDevice, &'static str, Vec<usize>);

/// Geometry tensors made on each attachment, with the attachment's number
/// (`server::attachment`): a later attachment's lookups drop them.
static GEOMETRY: Mutex<Option<HashMap<Key, (u64, TtTensor)>>> = Mutex::new(None);

/// The `[rows, cols]` I32 tensor `values` makes, which depends on the shapes in
/// `key` alone: made once on the card (descriptor immediates,
/// `server::metadata`, which a trace replays without an upload) and kept for
/// the device's attachment.
fn geometry(
    device: TtDevice,
    what: &'static str,
    key: Vec<usize>,
    dims: [usize; 2],
    values: impl FnOnce() -> Vec<u32>,
) -> TtTensor {
    cached_metadata(
        device,
        what,
        key,
        dims,
        burn_backend::Shape::new(dims),
        DType::I32,
        values,
    )
}

/// The tensor of `shape` (stored `dims`, of `dtype`: I32 or Bool) that `values`
/// makes, which depends on the shapes in `key` alone: made once on the card
/// (descriptor immediates, `server::metadata`, which a trace replays without
/// an upload) and kept for the device's attachment -- a convolution's tap
/// index, attention's causal mask.
pub(crate) fn cached_metadata(
    device: TtDevice,
    what: &'static str,
    key: Vec<usize>,
    dims: [usize; 2],
    shape: burn_backend::Shape,
    dtype: DType,
    values: impl FnOnce() -> Vec<u32>,
) -> TtTensor {
    let serial = crate::server::attachment(device);
    let key = (device, what, key);
    let mut stale = Vec::new();
    if let Some(serial) = serial {
        let mut guard = GEOMETRY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let map = guard.get_or_insert_with(HashMap::new);
        if let Some((s, t)) = map.get(&key) {
            if *s == serial {
                return t.clone();
            }
        }
        let old: Vec<Key> = map
            .iter()
            .filter(|((d, ..), (s, _))| *d == device && *s != serial)
            .map(|(k, _)| k.clone())
            .collect();
        stale.extend(old.into_iter().filter_map(|k| map.remove(&k)));
    }
    // Outside the lock: a dropped buffer is freed through the server.
    drop(stale);
    let elem = if matches!(dtype, DType::Bool(_)) {
        Elem::Bool
    } else {
        Elem::I32
    };
    let id = crate::server::metadata(device, values(), dims, elem);
    let t = device_result_shaped(device, id, dims, shape, dtype);
    if let Some(serial) = serial {
        GEOMETRY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_or_insert_with(HashMap::new)
            .insert(key, (serial, t.clone()));
    }
    t
}

/// The input row under tap `(ky, kx)` of output position `(y, x)` along each
/// axis, or `None` in the padding.
fn tap_at(
    out: usize,
    tap: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
    len: usize,
) -> Option<usize> {
    (out * stride + tap * dilation)
        .checked_sub(padding)
        .filter(|&i| i < len)
}

/// `table`'s rows for each tap of `indices`, side by side
/// (`Session::select_taps`).
fn select_taps(table: &TtTensor, indices: &TtTensor, zero_row: bool) -> TtTensor {
    let (t, i) = (plain_dram(table), plain_dram(indices));
    let [taps, n] = [i.buffer.rows, i.buffer.cols];
    let dims = [n, tt_kernels::index::select_taps_cols(t.buffer.cols, taps)];
    let (id, dims) =
        crate::server::select_taps(table.device, t.buffer.id, i.buffer.id, zero_row, dims);
    device_result_shaped(
        table.device,
        id,
        dims,
        burn_backend::Shape::new(dims),
        table.dtype(),
    )
}

/// Whether a `conv2d` of these `tensors`, or its backward pass, runs without chunks: ungrouped, float tensors of one
/// device that keeps them, and [`MatmulMode::Fast`](crate::MatmulMode) (another mode's products are refused past a size
/// that the chunks stay under).
fn is_chunkless(tensors: &[&TtTensor], options: &ConvOptions<2>) -> bool {
    let device = tensors[0].device;
    let float = |t: &&TtTensor| {
        matches!(t.dtype(), DType::F32 | DType::BF16 | DType::F16)
            && t.is_storable()
            && t.device == device
    };
    options.groups == 1
        && tensors.iter().all(float)
        && crate::server::supports_dram(device)
        && crate::matmul_mode::effective(device) == crate::MatmulMode::Fast
}

/// A chunkless convolution's sizes.
struct Conv {
    /// `[n, c, h, w]`.
    x: [usize; 4],
    /// `[n, o, oh, ow]`.
    y: [usize; 4],
    kernel: [usize; 2],
    options: ConvOptions<2>,
}

impl Conv {
    /// `None` for a table too long for I32 indices.
    fn new(x: &TtTensor, weight: &TtTensor, options: &ConvOptions<2>) -> Option<Self> {
        let g = Geometry::<2>::new(x, weight, options.clone());
        let conv = Self {
            x: shape4(x)?,
            y: g.y.try_into().ok()?,
            kernel: [g.w[2], g.w[3]],
            options: options.clone(),
        };
        let short = |rows: usize| rows < i32::MAX as usize;
        (short(conv.cells()) && short(conv.positions())).then_some(conv)
    }

    /// The input's rows as an NHWC table.
    fn cells(&self) -> usize {
        self.x[0] * self.x[2] * self.x[3]
    }

    /// The output's.
    fn positions(&self) -> usize {
        self.y[0] * self.y[2] * self.y[3]
    }

    fn taps(&self) -> usize {
        self.kernel[0] * self.kernel[1]
    }

    fn key(&self) -> Vec<usize> {
        let ([n, _, h, w], [kh, kw]) = (self.x, self.kernel);
        let o = &self.options;
        let steps = [o.stride, o.padding, o.dilation].concat();
        [&[n, h, w, kh, kw][..], &steps].concat()
    }

    /// The patches `[positions, taps x c]` of `x`: each tap's row of its table, a padding tap's zeros.
    fn patches(&self, x: &TtTensor) -> TtTensor {
        let ([_, _, h, w], [_, _, oh, ow], [_, kw]) = (self.x, self.y, self.kernel);
        let (taps, positions, rows) = (self.taps(), self.positions(), self.cells());
        let [s, p, d] = [
            self.options.stride,
            self.options.padding,
            self.options.dilation,
        ];
        let indices = geometry(
            x.device,
            "conv2d taps",
            self.key(),
            [taps, positions],
            || {
                let mut v = Vec::with_capacity(taps * positions);
                for t in 0..taps {
                    let (ky, kx) = (t / kw, t % kw);
                    for q in 0..positions {
                        let (b, y, xo) = (q / (oh * ow), q / ow % oh, q % ow);
                        let at = tap_at(y, ky, s[0], d[0], p[0], h)
                            .zip(tap_at(xo, kx, s[1], d[1], p[1], w))
                            .map_or(rows, |(iy, ix)| (b * h + iy) * w + ix);
                        v.push(at as u32);
                    }
                }
                v
            },
        );
        select_taps(&table(x, self.x), &indices, p.iter().any(|&p| p > 0))
    }

    /// The gradients `[cells, taps x o]` that reach each input cell: each tap's row of `grad`'s table, of the one
    /// output position whose tap the cell is, zeros where there is none.
    fn gradients(&self, grad: &TtTensor) -> TtTensor {
        let ([_, _, h, w], [_, _, oh, ow], [_, kw]) = (self.x, self.y, self.kernel);
        let (taps, positions, cells) = (self.taps(), self.positions(), self.cells());
        let [s, p, d] = [
            self.options.stride,
            self.options.padding,
            self.options.dilation,
        ];
        let indices = geometry(
            grad.device,
            "conv2d cells",
            self.key(),
            [taps, cells],
            || {
                let mut v = Vec::with_capacity(taps * cells);
                for t in 0..taps {
                    let (ky, kx) = (t / kw, t % kw);
                    for cell in 0..cells {
                        let (b, iy, ix) = (cell / (h * w), cell / w % h, cell % w);
                        let at = position_of(iy, ky, s[0], d[0], p[0], oh)
                            .zip(position_of(ix, kx, s[1], d[1], p[1], ow))
                            .map_or(positions, |(y, xo)| (b * oh + y) * ow + xo);
                        v.push(at as u32);
                    }
                }
                v
            },
        );
        let every_tap_is_read = taps == 1 && s == [1, 1] && p == [0, 0];
        select_taps(&table(grad, self.y), &indices, !every_tap_is_read)
    }
}

/// The output place whose tap `tap` reads input place `at` along an axis: [`tap_at`]'s inverse.
fn position_of(
    at: usize,
    tap: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
    len: usize,
) -> Option<usize> {
    let from = (at + padding).checked_sub(tap * dilation)?;
    Some(from / stride).filter(|&y| from % stride == 0 && y < len)
}

/// A weight `[o, c, taps]` as the `[taps x width, other]` operand of a product with selected rows: row `t width' + i`
/// (`width'` whole tiles) is channel `i` of tap `t`, `at(t, i, j)` its datum in column `j`, and zero in the columns that
/// a tap's channels do not fill.
fn tapped_weight(
    weight: &TtTensor,
    [taps, width, other]: [usize; 3],
    at: impl Fn(usize, usize, usize) -> usize,
) -> TtTensor {
    let rows = tt_kernels::index::select_taps_cols(width, taps);
    let stride = width.div_ceil(32) * 32;
    let weight = float_compute_input(weight.clone());
    let zero = super::conv::zero(weight.device);
    let sources = (0..rows * other)
        .map(|k| {
            let (r, j) = (k / other, k % other);
            let (t, i) = (r / stride, r % stride);
            if i < width {
                (0, at(t, i, j))
            } else {
                (1, 0)
            }
        })
        .collect();
    mapped_native(&[&weight, &zero], sources, vec![rows, other])
}

/// `conv2d` as one product over the NHWC table, its output an NCHW view of
/// the `[P, O]` result. BF16 and F16 operands are widened, as the chunked path
/// widens them, and the result rounded once (then no longer a view), so every
/// dtype sums in the same order. `None` where it does not apply, for the
/// chunked path ([`is_chunkless`]).
pub(super) fn conv2d(
    x: &TtTensor,
    weight: &TtTensor,
    bias: Option<&TtTensor>,
    options: &ConvOptions<2>,
) -> Option<TtTensor> {
    let tensors: Vec<&TtTensor> = [x, weight].into_iter().chain(bias).collect();
    if !is_chunkless(&tensors, options) {
        return None;
    }
    let conv = Conv::new(x, weight, options)?;
    let dtype = float_compute_dtype(&[x, weight]);
    let ([_, c, ..], o, taps) = (conv.x, conv.y[1], conv.taps());
    let patches = conv.patches(&float_compute_input(x.clone()));
    let k = tt_kernels::index::select_taps_cols(c, taps);
    let weights = weight.derived(crate::tensor::DerivedKey::NhwcWeights([k, o]), |weight| {
        tapped_weight(weight, [taps, c, o], |t, ch, oc| (oc * c + ch) * taps + t)
    });
    let mut out = float::float_matmul(patches, weights);
    if let Some(bias) = bias {
        let bias = float_compute_input(bias.clone());
        out = float::float_add(out, reshaped(bias, [1, o].into()));
    }
    Some(cast_native(nhwc_view(&out, conv.y), dtype))
}

/// `conv2d`'s weight gradient as one product: the forward pass's patches, transposed, times the output gradient's table.
/// Each datum is summed over the output positions in order. `None` as [`conv2d`]'s.
pub(super) fn conv2d_weight_backward(
    x: &TtTensor,
    weight: &TtTensor,
    grad: &TtTensor,
    options: &ConvOptions<2>,
) -> Option<TtTensor> {
    if !is_chunkless(&[x, weight, grad], options) {
        return None;
    }
    let conv = Conv::new(x, weight, options)?;
    assert_eq!(grad.shape().to_vec(), conv.y);
    let dtype = float_compute_dtype(&[x, weight, grad]);
    let patches = conv.patches(&float_compute_input(x.clone()));
    let grads = table(&float_compute_input(grad.clone()), conv.y);
    let product = float::float_matmul(float::float_transpose(patches), grads);
    let ([_, c, ..], o, taps) = (conv.x, conv.y[1], conv.taps());
    let stride = c.div_ceil(32) * 32;
    let sources = (0..o * c * taps)
        .map(|i| {
            let (oc, ch, t) = (i / (c * taps), i / taps % c, i % taps);
            (0, (t * stride + ch) * o + oc)
        })
        .collect();
    let dw = mapped_native(&[&product], sources, weight.shape().to_vec());
    Some(cast_native(dw, dtype))
}

/// `conv2d`'s input gradient as one product: for each input cell the output gradients of the positions that read it, a
/// tap each ([`Conv::gradients`]), times the weights, an NCHW view of the result. Each datum is summed over the taps in
/// order. A cell that a tap of no position reads gets a zero times that tap's weights: a NaN where one of them is
/// infinite or a NaN. `None` as [`conv2d`]'s.
pub(super) fn conv2d_x_backward(
    x: &TtTensor,
    weight: &TtTensor,
    grad: &TtTensor,
    options: &ConvOptions<2>,
) -> Option<TtTensor> {
    if !is_chunkless(&[x, weight, grad], options) {
        return None;
    }
    let conv = Conv::new(x, weight, options)?;
    assert_eq!(grad.shape().to_vec(), conv.y);
    let dtype = float_compute_dtype(&[x, weight, grad]);
    let ([_, c, ..], o, taps) = (conv.x, conv.y[1], conv.taps());
    let grads = conv.gradients(&float_compute_input(grad.clone()));
    let weights = tapped_weight(weight, [taps, o, c], |t, oc, ch| (oc * c + ch) * taps + t);
    let dx = float::float_matmul(grads, weights);
    Some(cast_native(nhwc_view(&dx, conv.x), dtype))
}

/// `max_pool2d` as one select and a fold over the taps, its output an NCHW
/// view of the `[P, C]` result. `None` where it does not apply: not F32, not on
/// a device that keeps tensors, or `C` not a whole number of tile columns (a
/// tap's block is then not whole tiles).
pub(super) fn max_pool2d(
    x: &TtTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    ceil: bool,
) -> Option<TtTensor> {
    let device = x.device;
    if x.dtype() != DType::F32 || !x.is_storable() || !crate::server::supports_dram(device) {
        return None;
    }
    let [n, c, h, w] = shape4(x)?;
    if c % 32 != 0 || n * h * w >= i32::MAX as usize {
        return None;
    }
    let [oh, ow] = [0, 1].map(|a| {
        super::pool::pooled_len(
            [h, w][a],
            kernel[a],
            stride[a],
            padding[a],
            dilation[a],
            ceil,
        )
    });
    let (taps, positions) = (kernel[0] * kernel[1], n * oh * ow);
    let indices = geometry(
        device,
        "max_pool2d taps",
        vec![
            n,
            h,
            w,
            kernel[0],
            kernel[1],
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            oh,
            ow,
        ],
        [taps, positions],
        || {
            let mut v = vec![0u32; taps * positions];
            for q in 0..positions {
                let (b, y, xo) = (q / (oh * ow), q / ow % oh, q % ow);
                let at = |t: usize| {
                    tap_at(y, t / kernel[1], stride[0], dilation[0], padding[0], h)
                        .zip(tap_at(
                            xo,
                            t % kernel[1],
                            stride[1],
                            dilation[1],
                            padding[1],
                            w,
                        ))
                        .map(|(iy, ix)| (b * h + iy) * w + ix)
                };
                let first = (0..taps)
                    .find_map(at)
                    .expect("pooling window contains only padding");
                for t in 0..taps {
                    v[t * positions + q] = at(t).unwrap_or(first) as u32;
                }
            }
            v
        },
    );
    let patches = select_taps(&table(x, [n, c, h, w]), &indices, false);
    let src = plain_dram(&patches);
    let block = |t: usize| {
        let (id, dims) = crate::server::copy_blocks(
            device,
            src.buffer.id,
            vec![crate::BlockMove {
                from: [0, t * c],
                to: [0, 0],
                extent: [positions, c],
                transposed: false,
            }],
            [positions, c],
        );
        device_result(device, id, dims)
    };
    let bools = burn_backend::BoolDType::Native;
    let mut best = block(0);
    let mut nan = float::float_is_nan(best.clone(), bools);
    for t in 1..taps {
        let b = block(t);
        let b_nan = float::float_is_nan(b.clone(), bools);
        // The first NaN, else the first maximum: `b` replaces the best so far
        // only if that is not a NaN and `b` is one or is greater.
        let take = super::bool::bool_and(
            super::bool::bool_not(nan.clone()),
            super::bool::bool_or(
                float::float_greater(b.clone(), best.clone(), bools),
                b_nan.clone(),
            ),
        );
        best = float::float_mask_where(best, take, b);
        nan = super::bool::bool_or(nan, b_nan);
    }
    Some(nhwc_view(&best, [n, c, oh, ow]))
}
