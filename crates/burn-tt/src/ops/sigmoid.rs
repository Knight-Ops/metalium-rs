//! `burn_tt::sigmoid`: `TtBackend`'s own sigmoid on `Tt` wherever the stream puts it.
//!
//! burn-fusion 0.21 does not forward `ActivationOps::sigmoid` to the backend: on `Tt` it reaches
//! the stream as Burn's composition (`exp(-log(exp(-x) + 1))` between two casts), which the
//! chain fusers ([`crate::fusion::chain::SILU_MUL`], the element-wise graph fuser) run as the
//! native sigmoid only where the composition opens a block they take. A block opened by an op no
//! fuser takes (a product) closes all of them at once, yet keeps taking the ops that read what it
//! made while another block is still open in the same stream: the composition after such a
//! product then runs as its eight ops, with other bits than the native sigmoid's (Qwen4's hyper
//! injection weights, `sigmoid(inject(xn) / s) * 2`, read after the streams' mean has opened a
//! graph; `docs/plans/roadmap.md`, the sigmoid item). This one op is the native sigmoid on `Tt`
//! wherever the stream puts it: a custom op, run on `TtBackend` when the stream reaches it.

#[cfg(feature = "fusion")]
use burn_backend::ops::ActivationOps;
use burn_tensor::Tensor;
#[cfg(feature = "fusion")]
use burn_tensor::TensorPrimitive;

/// `sigmoid(x)` as `TtBackend` runs it, also on `Tt` (one custom op the fusers do not see, so it
/// never joins a chain: call it where the composition would not open a block of its own, and
/// Burn's `sigmoid` where a fuser joins it to its neighbours). Burn's `sigmoid` on any other
/// backend, and for a quantised `x`.
pub fn sigmoid<B: burn_backend::Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    #[cfg(feature = "fusion")]
    if std::any::TypeId::of::<B>() == std::any::TypeId::of::<crate::Tt>() {
        fn cast<F: 'static, T: 'static>(x: F) -> Result<T, F> {
            let boxed: Box<dyn std::any::Any> = Box::new(x);
            match boxed.downcast::<T>() {
                Ok(t) => Ok(*t),
                Err(b) => Err(*b.downcast::<F>().expect("the value given")),
            }
        }
        let x: Tensor<crate::Tt, D> = cast(x).unwrap_or_else(|_| unreachable!("B is Tt"));
        let dtype = x.dtype();
        let shape = x.shape();
        let y = match x.into_primitive() {
            TensorPrimitive::Float(f) => {
                let out = crate::fusion::custom::register(
                    "burn-tt:sigmoid",
                    vec![f],
                    &[(shape, dtype)],
                    std::sync::Arc::new(|desc, h| {
                        let ([x], [out]) = desc.as_fixed::<1, 1>();
                        let x = h.get_float_tensor::<crate::TtBackend>(x);
                        let y = <crate::TtBackend as ActivationOps<crate::TtBackend>>::sigmoid(x);
                        h.register_float_tensor::<crate::TtBackend>(&out.id, y);
                    }),
                );
                Tensor::<crate::Tt, D>::from_primitive(TensorPrimitive::Float(
                    out.into_iter().next().expect("one output"),
                ))
            }
            q => burn_tensor::activation::sigmoid(Tensor::<crate::Tt, D>::from_primitive(q)),
        };
        return cast(y).unwrap_or_else(|_| unreachable!("B is Tt"));
    }
    burn_tensor::activation::sigmoid(x)
}
