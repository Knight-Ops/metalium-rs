//! Rotary position embedding in the rotate-half layout as one op (`Session::rope`), for a model
//! to call where burn-fusion's blocks keep a fuser from seeing it: `rotate_half`'s `cat` ends the
//! block before the products, so on `Tt` RoPE was a copy and two ops. One op here, bit for bit the
//! composition `x cos + cat(x2, x1) sin` (`sin` carrying `rotate_half`'s sign): the product, then
//! `MUL_ADD`'s product and sum, `rotate(x)` read as `x`'s own tiles across each head's halves.

use crate::server::Float;
use burn_backend::DType;
use burn_tensor::Tensor;

use super::card_op::{card_op_always, float, on_card};
use super::differentiated::{differentiated, primitive, tensor, Differentiated, Made};
use super::*;
use crate::server::BlockArg;
use crate::TtTensor;

/// RoPEs run as the native op since the process started ([`rope_count`]).
static NATIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many RoPEs have run as one native op in this process: what a gate reads to see the op
/// taken on `Tt`, whose fusion stream runs off the caller's thread. Dev-facing.
#[doc(hidden)]
pub fn rope_count() -> u64 {
    NATIVE.load(std::sync::atomic::Ordering::SeqCst)
}

/// `x cos + rotate(x) sin` for `x` `[n, heads, t, head]` (F32, a view or plain) and tables
/// `[1, 1, t, head]` (or `x`'s shape), on the device as one op, where `head / 2` is whole tiles
/// and `x`'s heads are column blocks of its buffer. `None` otherwise: the caller composes it. The
/// result is `out`: F32, or BF16 rounded once at the pack (a BF16 KV cache's keys).
pub(crate) fn rope_native(
    x: &TtTensor,
    cos: &TtTensor,
    sin: &TtTensor,
    out: DType,
) -> Option<TtTensor> {
    let sa = x.shape().to_vec();
    if sa.len() != 4 || sa.contains(&0) {
        return None;
    }
    let head = sa[3];
    let device = x.device;
    if head % 64 != 0
        || [x.dtype(), cos.dtype(), sin.dtype()] != [DType::F32; 3]
        || !matches!(out, DType::F32 | DType::BF16)
        || cos.shape() != sin.shape()
        || cos.device != device
        || sin.device != device
        || !crate::server::supports_dram(device)
        || matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let (v, [rows, cols]) = match block_view(x) {
        Some(l) => l,
        None => {
            let d = plain_dram(x);
            if d.transposed || d.buffer.storage != crate::storage::StorageFormat::F32 {
                return None;
            }
            let dims = [d.buffer.rows, d.buffer.cols];
            (crate::views::Strided::of(&d, &sa), dims)
        }
    };
    // Heads as column blocks: the last dimension along columns, consecutive, and every other
    // dimension moving whole heads (or whole rows).
    if v.strides[3] != [0, 1]
        || cols % head != 0
        || v.base[1] % 32 != 0
        || (0..3).any(|d| sa[d] > 1 && v.strides[d][1] % head != 0)
    {
        return None;
    }
    // The tables laid out as `x` is (each head's row), kept beside them as the composition's
    // product keeps them.
    let laid = |t: &TtTensor| -> Option<crate::tensor::DramRef> {
        let t = if t.shape().to_vec() == sa {
            t.clone()
        } else {
            relaid(t, &sa, &v.strides)?
        };
        let d = match block_view(&t) {
            Some((w, dims))
                if w.base == [0, 0] && dims == [w.src.buffer.rows, w.src.buffer.cols] =>
            {
                w.src
            }
            Some(_) => return None,
            None => plain_dram(&t),
        };
        ([d.buffer.rows, d.buffer.cols] == [rows, cols] && !d.transposed).then_some(d)
    };
    let (dc, ds) = (laid(cos)?, laid(sin)?);
    let whole = |d: &crate::tensor::DramRef| BlockArg {
        id: d.buffer.id,
        at: [0, 0],
        dims: [rows, cols],
    };
    let xa = BlockArg {
        id: v.src.buffer.id,
        at: v.base,
        dims: [rows, cols],
    };
    let _held = (&v.src, &dc, &ds);
    let _part = crate::report::part("rope/native");
    NATIVE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let (id, dims) =
        crate::server::rope_blocks(device, xa, whole(&dc), whole(&ds), head, Float::of(out));
    let made = device_view(device, id, dims, None, out).to_dram().clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src: made,
            base: [0, 0],
            strides: v.strides,
        },
        x.shape(),
        out,
        device,
    ))
}

/// The composition on this backend: `x cos + cat(x2, x1) sin`, through the backend's own ops, so
/// each takes any dtype as Burn's composition would (a half dtype widened and rounded op by op).
pub(crate) fn rope_composed(x: TtTensor, cos: TtTensor, sin: TtTensor) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    type B = crate::TtBackend;
    let shape = x.shape().to_vec();
    let (n, h, t, d) = (shape[0], shape[1], shape[2], shape[3]);
    let half = d / 2;
    let x1 = B::float_slice(
        x.clone(),
        &[
            (0..n).into(),
            (0..h).into(),
            (0..t).into(),
            (0..half).into(),
        ],
    );
    let x2 = B::float_slice(
        x.clone(),
        &[
            (0..n).into(),
            (0..h).into(),
            (0..t).into(),
            (half..d).into(),
        ],
    );
    let swapped = B::float_cat(vec![x2, x1], 3);
    B::float_add(B::float_mul(x, cos), B::float_mul(swapped, sin))
}

/// [`rope_native`], else [`rope_composed`] then the cast to `out`: charged to an op of its own,
/// `rope`, as Burn's ops are.
pub(crate) fn rope_tt(x: TtTensor, cos: TtTensor, sin: TtTensor, out: DType) -> TtTensor {
    let _op = crate::report::enter("rope", true);
    let out = rope_native(&x, &cos, &sin, out).unwrap_or_else(|| {
        let y = rope_composed(x, cos, sin);
        if y.dtype() == out {
            y
        } else {
            cast_native(y, out)
        }
    });
    // On the device either way (a view of the op's buffer, or the composition's tensor): never
    // ask the view for its buffer here, which would copy it out.
    crate::report::made(true);
    out
}

/// `x cos + rotate_half(x) sin` (`x` `[n, heads, t, head]`, the tables `[1, 1, t, head]` with
/// `sin`'s first half negated, the rotate-half layout) as one op on `TtBackend` and `Tt`, bit for
/// bit `x * cos + cat(x2, x1) * sin` there, and on `Autodiff` over either. `None` on any other
/// backend, and where a table wants a gradient: the caller composes it. RoPE is the manual fusion of an op every rotary model runs, where burn-fusion's blocks keep a
/// fuser from seeing it.
pub fn rope<B: burn_backend::Backend>(
    x: &Tensor<B, 4>,
    cos: &Tensor<B, 4>,
    sin: &Tensor<B, 4>,
) -> Option<Tensor<B, 4>> {
    rope_as(x, cos, sin, x.dtype())
}

/// [`rope()`] with its result in `dtype`: for an F32 `x`, BF16 rounds the result once where it is
/// made, bit for bit `rope(x, cos, sin).cast(BF16)` (a BF16 KV cache's keys: no cast op after).
/// `None` on any other backend.
pub fn rope_as<B: burn_backend::Backend>(
    x: &Tensor<B, 4>,
    cos: &Tensor<B, 4>,
    sin: &Tensor<B, 4>,
    dtype: DType,
) -> Option<Tensor<B, 4>> {
    if !on_card::<B>() {
        let inputs = [x, cos, sin].map(|t| primitive(t.clone()));
        let op = Turned {
            from: x.dtype(),
            out: dtype,
        };
        return differentiated::<B, 3>(&op, inputs).map(tensor);
    }
    let made = card_op_always(
        format_args!("tt_rope:{dtype:?}"),
        [float(x.clone())?, float(cos.clone())?, float(sin.clone())?],
        [(&x.dims(), dtype)],
        move |[x, cos, sin]| [rope_tt(x, cos, sin, dtype)],
    );
    made.map(|[y]| y.float())
}

/// [`rope_as`] and its gradient, which is a turn back: of `x cos + swap(x) sin`, `swap` changing the places of a head's
/// halves, it is `g cos + swap(g sin)`, and `swap(g sin)` is `swap(g) swap(sin)`. So it is the same op with the halves of
/// `sin` changed over, bit for bit the composition's sum in the other order of its two terms.
#[derive(Clone, Copy, Debug)]
struct Turned {
    from: DType,
    out: DType,
}

impl Differentiated<3> for Turned {
    fn forward<B: burn_backend::Backend>(&self, inputs: [FloatTensor<B>; 3]) -> Option<Made<B>> {
        let [x, cos, sin] = inputs.map(tensor::<B, 4>);
        rope_as(&x, &cos, &sin, self.out).map(|t| Made::of(primitive(t)))
    }

    fn gives(&self, [_, cos, sin]: [bool; 3]) -> bool {
        !cos && !sin
    }

    fn reads(&self, _wanted: [bool; 3]) -> [bool; 3] {
        [false, true, true]
    }

    fn backward<B: burn_backend::Backend>(
        &self,
        inputs: [Option<FloatTensor<B>>; 3],
        _kept: Vec<FloatTensor<B>>,
        grad: FloatTensor<B>,
        _wanted: [bool; 3],
    ) -> [Option<FloatTensor<B>>; 3] {
        let [_, Some(cos), Some(sin)] = inputs.map(|t| t.map(tensor::<B, 4>)) else {
            unreachable!("both tables are kept");
        };
        let grad = tensor::<B, 4>(grad);
        // The native op takes an F32 operand: a BF16 result's gradient is widened, as the cast's own is.
        let grad = match grad.dtype() == self.from {
            true => grad,
            false => grad.cast(self.from),
        };
        let half = sin.dims()[3] / 2;
        let sin = Tensor::cat(
            vec![sin.clone().narrow(3, half, half), sin.narrow(3, 0, half)],
            3,
        );
        let back = rope_as(&grad, &cos, &sin, self.from);
        let back = back.expect("the backend that ran the forward op");
        [Some(primitive(back)), None, None]
    }
}
