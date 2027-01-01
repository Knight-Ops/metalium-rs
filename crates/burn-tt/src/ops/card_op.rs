//! One implementation of an op for both of the card's backends.
//!
//! The ops of this crate that Burn has no method for (`rope`, `matmul_grouped`, `attention_online`,
//! ..) are functions generic over Burn's backends. Each is an op on two of them: on [`TtBackend`]
//! as it is called, and on `Tt` when the fusion stream it joins reaches it. A function here checks
//! what the shapes and dtypes say, names its tensors ([`float`], [`int`], [`boolean`]), and hands
//! them to one of three with what the op does to `TtBackend`'s tensors:
//!
//! - [`card_op`]: an op of the card's or a refusal. A refusal in the stream is a failure.
//! - [`card_op_or`]: an op of the card's, or in the stream a composition where it refuses.
//! - [`card_op_always`]: always a result.
//!
//! Each is `None` on another backend, and the first two where an eager call is refused: the caller
//! composes.
//!
//! The backends are told apart by type, here and nowhere else in the ops. A trait instead would be a
//! bound on every function of every model, and would need an implementation for each backend a model
//! runs on. Tests run models on burn-flex: this crate must not depend on it, and a test may not
//! implement a trait of this crate's for a backend of burn-flex's.

use std::any::{Any, TypeId};
use std::fmt::Display;

use burn_backend::{Backend, DType};
use burn_tensor::{Bool, Int, Tensor, TensorPrimitive};

use crate::unsupported::{context, fail};
#[cfg(feature = "fusion")]
use crate::Tt;
use crate::{Numerics, TtBackend, TtDevice, TtTensor};

/// A tensor of `B` that a card op takes or gives.
pub(crate) enum Operand<B: Backend> {
    Float(B::FloatTensorPrimitive),
    Int(B::IntTensorPrimitive),
    Bool(B::BoolTensorPrimitive),
}

/// `x` as an operand; `None` for a quantized tensor, which no card op takes.
pub(crate) fn float<B: Backend, const D: usize>(x: Tensor<B, D>) -> Option<Operand<B>> {
    match x.into_primitive() {
        TensorPrimitive::Float(x) => Some(Operand::Float(x)),
        TensorPrimitive::QFloat(_) => None,
    }
}

pub(crate) fn int<B: Backend, const D: usize>(x: Tensor<B, D, Int>) -> Operand<B> {
    Operand::Int(x.into_primitive())
}

pub(crate) fn boolean<B: Backend, const D: usize>(x: Tensor<B, D, Bool>) -> Operand<B> {
    Operand::Bool(x.into_primitive())
}

/// An op's results, of the kinds it declared.
impl<B: Backend> Operand<B> {
    pub(crate) fn float<const D: usize>(self) -> Tensor<B, D> {
        match self {
            Self::Float(x) => Tensor::from_primitive(TensorPrimitive::Float(x)),
            _ => unreachable!("an op's result read as it was declared, a float"),
        }
    }

    pub(crate) fn int<const D: usize>(self) -> Tensor<B, D, Int> {
        match self {
            Self::Int(x) => Tensor::from_primitive(x),
            _ => unreachable!("an op's result read as it was declared, an int"),
        }
    }

    pub(crate) fn boolean<const D: usize>(self) -> Tensor<B, D, Bool> {
        match self {
            Self::Bool(x) => Tensor::from_primitive(x),
            _ => unreachable!("an op's result read as it was declared, a bool"),
        }
    }

    /// The tensor on the card, where `B` is one of its backends; on `Tt` what the stream makes of
    /// it, which runs the stream so far.
    pub(crate) fn resolved(self) -> Option<TtTensor> {
        #[cfg(feature = "fusion")]
        if is::<B, Tt>() {
            let x = self.on::<Tt>().primitive();
            return Some(crate::fusion::resolve_float_tensor(&x));
        }
        is::<B, TtBackend>().then(|| self.on::<TtBackend>().primitive())
    }

    /// The same operand, `C` being `B` itself.
    fn on<C: Backend>(self) -> Operand<C> {
        cast(self).expect("the caller has checked which backend it is")
    }
}

/// On the card's backends a float, an int and a bool tensor are one type.
impl<P, B> Operand<B>
where
    B: Backend<FloatTensorPrimitive = P, IntTensorPrimitive = P, BoolTensorPrimitive = P>,
{
    fn primitive(self) -> P {
        match self {
            Self::Float(x) | Self::Int(x) | Self::Bool(x) => x,
        }
    }

    /// `x`, of the kind `dtype` is.
    fn of(x: P, dtype: DType) -> Self {
        match dtype {
            DType::I32 => Self::Int(x),
            DType::Bool(_) => Self::Bool(x),
            _ => Self::Float(x),
        }
    }
}

/// Whether `B` and `C` are one backend.
pub(crate) fn is<B: Backend, C: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<C>()
}

/// `x` as the type it is; `None` if `T` is another. Nothing is allocated.
pub(crate) fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
    let mut slot = Some(x);
    let slot: &mut dyn Any = &mut slot;
    slot.downcast_mut::<Option<T>>()?.take()
}

/// Whether `B` is one of the card's backends, `TtBackend` or `Tt`.
pub(crate) fn on_card<B: Backend>() -> bool {
    #[cfg(feature = "fusion")]
    if is::<B, Tt>() {
        return true;
    }
    is::<B, TtBackend>()
}

/// `device`, if it is one of this crate's.
pub(crate) fn tt_device<B: Backend>(device: &B::Device) -> Option<TtDevice> {
    (device as &dyn Any).downcast_ref().copied()
}

/// The numeric contract an op called on `B` now is under, where the op runs on another thread than
/// its caller's and must be told ([`under`]): in `Tt`'s stream. `None` elsewhere.
pub(crate) fn callers_numerics<B: Backend>(device: &B::Device) -> Option<Numerics> {
    #[cfg(feature = "fusion")]
    if is::<B, Tt>() {
        let of = |d| crate::numerics::numerics(d).ok();
        return Some(
            tt_device::<B>(device)
                .and_then(of)
                .unwrap_or(Numerics::Reference),
        );
    }
    let _ = device;
    None
}

/// `f` under the contract [`callers_numerics`] found.
pub(crate) fn under<R>(numerics: Option<Numerics>, f: impl FnOnce() -> R) -> R {
    match numerics {
        Some(numerics) => crate::numerics::with_numerics(numerics, f),
        None => f(),
    }
}

/// Burn's tensor over one of the device's, for an op composed of Burn's operations.
pub(crate) fn burn_float<const D: usize>(x: TtTensor) -> Tensor<TtBackend, D> {
    Operand::Float(x).float()
}

pub(crate) fn burn_int<const D: usize>(x: TtTensor) -> Tensor<TtBackend, D, Int> {
    Operand::Int(x).int()
}

pub(crate) fn burn_bool<const D: usize>(x: TtTensor) -> Tensor<TtBackend, D, Bool> {
    Operand::Bool(x).boolean()
}

/// The device's tensor of a composition's result.
pub(crate) fn device_float<const D: usize>(x: Tensor<TtBackend, D>) -> TtTensor {
    match x.into_primitive() {
        TensorPrimitive::Float(x) => x,
        TensorPrimitive::QFloat(_) => unreachable!("a composition of float operations"),
    }
}

/// An op's operands: an array, or a `Vec` where their number varies.
pub(crate) trait Operands<B: Backend>: IntoIterator<Item = Operand<B>> + 'static {
    /// As many of the device's tensors.
    type Own: AsRef<[TtTensor]>;

    fn own(tensors: impl Iterator<Item = TtTensor>) -> Self::Own;
}

impl<B: Backend, const N: usize> Operands<B> for [Operand<B>; N] {
    type Own = [TtTensor; N];

    fn own(mut tensors: impl Iterator<Item = TtTensor>) -> Self::Own {
        std::array::from_fn(|_| {
            tensors
                .next()
                .expect("one of the device's for each operand")
        })
    }
}

impl<B: Backend> Operands<B> for Vec<Operand<B>> {
    type Own = Vec<TtTensor>;

    fn own(tensors: impl Iterator<Item = TtTensor>) -> Self::Own {
        tensors.collect()
    }
}

/// The op `id` on `inputs`, its results of `outputs`' shapes and dtypes: `op` runs now on
/// `TtBackend`, and on `Tt` when the stream reaches it. The stream has promised its caller a result:
/// there `op` is told `id`, and must not be `None`. `None` where an eager `op` is, and on another
/// backend.
fn dispatch<B: Backend, I: Operands<B>, const M: usize>(
    id: impl Display,
    inputs: I,
    outputs: [(&[usize], DType); M],
    op: impl Fn(I::Own, Option<&str>) -> Option<[TtTensor; M]> + Send + Sync + 'static,
) -> Option<[Operand<B>; M]> {
    let dtypes = outputs.map(|(_, dtype)| dtype);
    #[cfg(feature = "fusion")]
    if is::<B, Tt>() {
        let inputs = inputs.into_iter().map(|x| x.on::<Tt>().primitive());
        let outputs = outputs.map(|(dims, dtype)| (dims.into(), dtype));
        let run = move |desc: &burn_ir::CustomOpIr,
                        handles: &mut burn_ir::HandleContainer<crate::TtHandle>| {
            // `TtBackend` keeps a tensor of any kind by the same handle.
            let own = desc.inputs.iter();
            let own = I::own(own.map(|x| handles.get_float_tensor::<TtBackend>(x)));
            let made = op(own, Some(&desc.id)).expect("a result, or a failure that says why");
            for (out, made) in desc.outputs.iter().zip(made) {
                handles.register_float_tensor::<TtBackend>(&out.id, made);
            }
        };
        let made = crate::fusion::custom::register(
            id.to_string(),
            inputs.collect(),
            &outputs,
            std::sync::Arc::new(run),
        );
        let mut made = made.into_iter().zip(dtypes);
        return Some(std::array::from_fn(|_| {
            let (x, dtype) = made.next().expect("the stream makes each output declared");
            Operand::<Tt>::of(x, dtype).on()
        }));
    }
    let _ = id;
    if !is::<B, TtBackend>() {
        return None;
    }
    let inputs = inputs.into_iter().map(|x| x.on::<TtBackend>().primitive());
    let mut made = op(I::own(inputs), None)?.into_iter().zip(dtypes);
    Some(std::array::from_fn(|_| {
        let (x, dtype) = made.next().expect("a dtype for each output");
        Operand::<TtBackend>::of(x, dtype).on()
    }))
}

/// `native`, which is an op of the card's or refuses its operands as they lie: `None` from an eager
/// call, for the caller to compose, and a failure that names the op in the stream, whose caller has
/// gone on. So what can be known from shapes and dtypes is checked before this.
pub(crate) fn card_op<B: Backend, I: Operands<B>, const M: usize>(
    id: impl Display,
    inputs: I,
    outputs: [(&[usize], DType); M],
    native: impl Fn(&I::Own) -> Option<[TtTensor; M]> + Send + Sync + 'static,
) -> Option<[Operand<B>; M]> {
    dispatch(id, inputs, outputs, move |x, promised| {
        let made = native(&x);
        if let (None, Some(id)) = (&made, promised) {
            let x: Vec<String> = x.as_ref().iter().map(context).collect();
            fail(
                id,
                format_args!("of operands as they lie: {}", x.join("; ")),
            );
        }
        made
    })
}

/// `native`, and `composed` where it refuses its operands in the stream; an eager call that is
/// refused is `None`.
pub(crate) fn card_op_or<B: Backend, I: Operands<B>, const M: usize>(
    id: impl Display,
    inputs: I,
    outputs: [(&[usize], DType); M],
    native: impl Fn(&I::Own) -> Option<[TtTensor; M]> + Send + Sync + 'static,
    composed: impl Fn(I::Own) -> [TtTensor; M] + Send + Sync + 'static,
) -> Option<[Operand<B>; M]> {
    dispatch(id, inputs, outputs, move |x, promised| {
        native(&x).or_else(|| promised.map(|_| composed(x)))
    })
}

/// `op`, which has a result for any operands.
pub(crate) fn card_op_always<B: Backend, I: Operands<B>, const M: usize>(
    id: impl Display,
    inputs: I,
    outputs: [(&[usize], DType); M],
    op: impl Fn(I::Own) -> [TtTensor; M] + Send + Sync + 'static,
) -> Option<[Operand<B>; M]> {
    dispatch(id, inputs, outputs, move |x, _| Some(op(x)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_tensor::TensorData;

    /// A backend of this crate's device that is not one of the card's two.
    type Other = burn_autodiff::Autodiff<TtBackend>;

    /// No engine is attached to it: what is made on it stays on the host.
    const DEVICE: TtDevice = TtDevice::new(21_000);

    fn row<B: Backend<Device = TtDevice>>() -> Tensor<B, 2> {
        Tensor::from_data(TensorData::new(vec![1.0f32, 2.0], [1, 2]), &DEVICE)
    }

    fn same<B: Backend>(x: Operand<B>) -> Option<[Operand<B>; 1]> {
        card_op("same", [x], [(&[1, 2], DType::F32)], |[x]| {
            Some([x.clone()])
        })
    }

    #[test]
    fn a_cast_gives_the_value_as_its_own_type_only() {
        assert_eq!(cast::<_, String>("a".to_string()).as_deref(), Some("a"));
        assert!(cast::<_, Vec<u8>>("a".to_string()).is_none());
    }

    #[test]
    fn the_cards_backends_are_told_from_another_over_the_same_device() {
        assert!(on_card::<TtBackend>() && !on_card::<Other>());
        #[cfg(feature = "fusion")]
        assert!(on_card::<Tt>());
        assert_eq!(tt_device::<Other>(&DEVICE), Some(DEVICE));
        assert!(callers_numerics::<TtBackend>(&DEVICE).is_none());
    }

    #[test]
    fn an_op_runs_on_the_cards_backend_and_is_none_on_another() {
        let x = float(row::<TtBackend>()).expect("a float tensor");
        let [y] = same(x).expect("an op of the card's");
        let y = y.float::<2>().into_data();
        assert_eq!(y, TensorData::new(vec![1.0f32, 2.0], [1, 2]));
        assert!(same(float(row::<Other>()).expect("a float tensor")).is_none());
    }

    #[test]
    fn an_eager_refusal_is_none_and_is_not_composed() {
        let x = || float(row::<TtBackend>()).expect("a float tensor");
        let out = [(&[1usize, 2][..], DType::F32)];
        assert!(card_op("no", [x()], out, |_| None).is_none());
        let composed = |_| unreachable!("the caller of an eager op composes it");
        assert!(card_op_or("no", [x()], out, |_| None, composed).is_none());
    }

    #[test]
    fn results_are_of_the_kinds_their_dtypes_are() {
        let x = device_float(row::<TtBackend>());
        let of = |dtype| Operand::<TtBackend>::of(x.clone(), dtype);
        assert!(matches!(of(DType::BF16), Operand::Float(_)));
        assert!(matches!(of(DType::I32), Operand::Int(_)));
        assert!(matches!(
            of(DType::Bool(burn_backend::BoolStore::Native)),
            Operand::Bool(_)
        ));
    }
}
