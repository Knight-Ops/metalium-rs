//! The gradients of this module's ops on `Autodiff` over one of the card's backends.
//!
//! A product's are the composition's that it stands for: a cast's backward pass is the cast back, and a stored weight
//! is read as the values it decodes to. The norm's and the gated activation's are their derivatives in F32, made of
//! the operands alone, where Burn's composition keeps several tensors of their size from the forward pass.

use burn_backend::tensor::FloatTensor;
use burn_backend::{Backend, DType};
use burn_tensor::{activation, Tensor};

use super::{matmul_as, matmul_wide, rounded, Kind};
use crate::ops::differentiated::{differentiated, primitive, tensor, Differentiated, Made};

/// [`rounded()`]'s op and its gradients.
#[derive(Clone, Copy, Debug)]
struct Rounded<const D: usize, const E: usize> {
    kind: Kind,
    dims: [usize; D],
    out: DType,
    /// The operands' dtypes.
    of: [DType; 2],
}

/// [`rounded()`] on `Autodiff`; `None` on another backend.
pub(super) fn tracked<A: Backend, const D: usize, const E: usize>(
    kind: Kind,
    a: &Tensor<A, D>,
    b: &Tensor<A, E>,
    dims: [usize; D],
    out: DType,
) -> Option<Tensor<A, D>> {
    let of = [a.dtype(), b.dtype()];
    let op = Rounded::<D, E> {
        kind,
        dims,
        out,
        of,
    };
    let inputs = [primitive(a.clone()), primitive(b.clone())];
    differentiated::<A, 2>(&op, inputs).map(tensor)
}

/// [`crate::rms_norm`] on `Autodiff`; `None` on another backend.
pub(crate) fn tracked_norm<A: Backend, const D: usize>(
    x: &Tensor<A, D>,
    gamma: &Tensor<A, 1>,
    eps: f32,
) -> Option<Tensor<A, D>> {
    tracked(Kind::Norm(eps), x, gamma, x.dims(), x.dtype())
}

impl<const D: usize, const E: usize> Differentiated<2> for Rounded<D, E> {
    fn forward<B: Backend>(&self, [a, b]: [FloatTensor<B>; 2]) -> Option<Made<B>> {
        let (a, b) = (tensor::<B, D>(a), tensor::<B, E>(b));
        rounded(self.kind, &a, &b, self.dims, self.out).map(|t| Made::of(primitive(t)))
    }

    fn reads(&self, [a, b]: [bool; 2]) -> [bool; 2] {
        match self.kind {
            // `x`'s gradient is made of `w`, and `w`'s of `x`.
            Kind::Matmul | Kind::MatmulWide | Kind::MatmulStored(_) => [b, a],
            // Both are made of the normed tensor or the gate, and the first of the other operand too.
            Kind::Norm(_) | Kind::SiluMul => [true, a],
        }
    }

    fn backward<B: Backend>(
        &self,
        [a, b]: [Option<FloatTensor<B>>; 2],
        _kept: Vec<FloatTensor<B>>,
        grad: FloatTensor<B>,
        [_, second]: [bool; 2],
    ) -> [Option<FloatTensor<B>>; 2] {
        let (grad, [of_a, of_b]) = (tensor::<B, D>(grad), self.of);
        let (a, wide) = (a.map(tensor::<B, D>), DType::F32);
        match (self.kind, a) {
            (Kind::Norm(eps), Some(x)) => {
                let gamma = b.map(|gamma| to(tensor(gamma), wide));
                let (x, gamma) = of_norm(to(x, wide), gamma, to(grad, wide), eps, second);
                [
                    x.map(|t| primitive(to(t, of_a))),
                    gamma.map(|t| primitive(to(t, of_b))),
                ]
            }
            (Kind::SiluMul, Some(gate)) => {
                let up = b.map(|up| to(tensor(up), wide));
                let (gate, up) = of_gated(to(gate, wide), up, to(grad, wide), second);
                [
                    gate.map(|t| primitive(to(t, of_a))),
                    up.map(|t| primitive(to(t, of_b))),
                ]
            }
            (kind, x) => {
                let exact = matches!(kind, Kind::MatmulWide);
                let of_x = b.map(|w| of_activations(&grad, tensor(w), of_a, exact));
                let of_w = x.map(|x| of_weight(x, grad, of_b, exact));
                [of_x.map(primitive), of_w.map(primitive)]
            }
        }
    }
}

/// The gradients of `x r gamma`, `r = 1 / sqrt(mean(x x) + eps)` over the last dimension. With `u = grad gamma`, `x`'s
/// is `r (u - x r^2 mean(x u))`, for a `gamma` that is given; `gamma`'s, where `of_gamma`, is the sum of `grad x r` over
/// every row.
fn of_norm<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    gamma: Option<Tensor<B, 1>>,
    grad: Tensor<B, D>,
    eps: f32,
    of_gamma: bool,
) -> (Option<Tensor<B, D>>, Option<Tensor<B, 1>>) {
    let mean = |t: Tensor<B, D>| t.mean_dim(D - 1);
    let squared = mean(x.clone() * x.clone()).add_scalar(eps).recip();
    let r = squared.clone().sqrt();
    let of_gamma = of_gamma.then(|| {
        let cols = x.dims()[D - 1];
        let rows = x.shape().num_elements() / cols;
        let each = grad.clone() * x.clone() * r.clone();
        each.reshape([rows, cols]).sum_dim(0).reshape([cols])
    });
    let of_x = gamma.map(|gamma| {
        let u = grad * gamma.unsqueeze();
        let along = mean(x.clone() * u.clone()) * squared;
        (u - x * along) * r
    });
    (of_x, of_gamma)
}

/// The gradients of `silu(gate) up`: with `s` the gate's sigmoid, the gate's is `grad up s (1 + gate (1 - s))`, for an
/// `up` that is given, and `up`'s, where `of_up`, is `grad gate s`.
fn of_gated<B: Backend, const D: usize>(
    gate: Tensor<B, D>,
    up: Option<Tensor<B, D>>,
    grad: Tensor<B, D>,
    of_up: bool,
) -> (Option<Tensor<B, D>>, Option<Tensor<B, D>>) {
    let s = activation::sigmoid(gate.clone());
    let of_up = of_up.then(|| grad.clone() * (gate.clone() * s.clone()));
    let of_gate = up.map(|up| {
        let slope = s.clone() * (gate * (s.neg().add_scalar(1.0))).add_scalar(1.0);
        grad * up * slope
    });
    (of_gate, of_up)
}

/// The gradient of `x` in `x @ w`, in `x`'s `dtype`: `grad @ w^T`, one product that reads `w` where it lies, as the
/// forward pass does.
fn of_activations<B: Backend, const D: usize>(
    grad: &Tensor<B, D>,
    w: Tensor<B, 2>,
    dtype: DType,
    exact: bool,
) -> Tensor<B, D> {
    let w = w.transpose();
    match exact {
        true => matmul_wide(grad, &w).map(|g| to(g, dtype)),
        false => matmul_as(grad, &w, dtype),
    }
    .expect("the backend that ran the forward product")
}

/// The gradient of `w` in `x @ w`, in `w`'s `dtype`: `x^T @ grad` over every row of `x`, whatever dimensions they are
/// in, as one product. Computed in F32 for a product of `exact` values, else in `w`'s dtype, as the forward pass is.
fn of_weight<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    grad: Tensor<B, D>,
    dtype: DType,
    exact: bool,
) -> Tensor<B, 2> {
    let compute = if exact { DType::F32 } else { dtype };
    let rows = |t: Tensor<B, D>| {
        let cols = t.dims()[D - 1];
        let rows = t.shape().num_elements() / cols;
        to(t, compute).reshape([rows, cols])
    };
    to(rows(x).transpose().matmul(rows(grad)), dtype)
}

/// `t` in `dtype`.
pub(crate) fn to<B: Backend, const D: usize>(t: Tensor<B, D>, dtype: DType) -> Tensor<B, D> {
    match t.dtype() == dtype {
        true => t,
        false => t.cast(dtype),
    }
}
