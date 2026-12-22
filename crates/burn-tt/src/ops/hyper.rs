//! A hyper-connection boundary and the next read as one native op (`burn_tt::hyper_boundary`,
//! `tt_kernels::session::Session::hyper_boundary`): Qwen4's write of a block's output into the
//! streams, then the next block's read of them, in groups of units down the grid's columns with
//! the streams' norm kept in L1. Its results are the composition's bits (`step394`); where the
//! session does not take a shape (its units, the read's low row, a product's schedule), burn-tt
//! composes the same Burn ops the model does.

use burn_backend::{DType, TensorMetadata};
use burn_tensor::{Tensor, TensorPrimitive};

use crate::{TtBackend, TtTensor};

/// The groups' height, or 0: off (a gate's switch, [`set_hyper_boundary`]).
static GROUPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Boundaries run as one native op since the process started ([`hyper_boundary_count`]).
static NATIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Each shape's answer from the session, asked once (`server::hyper_boundary_takes`): `Err` its
/// refusal by name.
#[allow(clippy::type_complexity)]
static TAKES: std::sync::Mutex<Vec<((crate::TtDevice, [usize; 6]), Result<(), String>)>> =
    std::sync::Mutex::new(Vec::new());

/// Each reason a boundary was composed rather than run as one op while switched on, and how many
/// times ([`hyper_boundary_report`]).
static FELL_BACK: std::sync::Mutex<Vec<(String, u64)>> = std::sync::Mutex::new(Vec::new());

fn fell_back(why: String) {
    let mut all = FELL_BACK.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|(w, _)| *w == why) {
        Some((_, n)) => *n += 1,
        None => all.push((why, 1)),
    }
}

/// What the boundaries did in this process while switched on: `hyper boundary: k K, native N,
/// composed M` and each reason one composed, by count. What an A/B prints to show its arm ran (the
/// arm's op, not the composition it replaces). Dev-facing.
#[doc(hidden)]
pub fn hyper_boundary_report() -> String {
    let all = FELL_BACK.lock().unwrap_or_else(|e| e.into_inner());
    let composed: u64 = all.iter().map(|(_, n)| n).sum();
    let mut out = format!(
        "hyper boundary: k {}, native {}, composed {composed}",
        GROUPS.load(std::sync::atomic::Ordering::SeqCst),
        hyper_boundary_count()
    );
    for (why, n) in all.iter() {
        out.push_str(&format!("; fell back {n}x: {why}"));
    }
    out
}

/// Run [`hyper_boundary`] in groups of `k` units (0: off, the default; the caller composes). A
/// gate's switch (the ABBA arms k = 3 and k = 5). Dev-facing.
#[doc(hidden)]
pub fn set_hyper_boundary(k: usize) {
    GROUPS.store(k, std::sync::atomic::Ordering::SeqCst);
}

/// The groups' height [`set_hyper_boundary`] set, 0 when off: a model keeps its own composition
/// (and its profile sections) while it is off. Dev-facing.
#[doc(hidden)]
pub fn hyper_boundary_groups() -> usize {
    GROUPS.load(std::sync::atomic::Ordering::SeqCst)
}

/// How many boundaries ran as one native op in this process: what a gate reads to see the op
/// taken. Dev-facing.
#[doc(hidden)]
pub fn hyper_boundary_count() -> u64 {
    NATIVE.load(std::sync::atomic::Ordering::SeqCst)
}

/// The model's composition (`qwen4::hyper::write`, then `HyperConnection::read` from 32 rows) on
/// this backend: `[x', mixed, weights]`.
#[allow(clippy::too_many_arguments)]
fn composed(
    x: Tensor<TtBackend, 3>,
    y: Tensor<TtBackend, 3>,
    w: Tensor<TtBackend, 3>,
    scale: Tensor<TtBackend, 1>,
    down: Tensor<TtBackend, 2>,
    up: Tensor<TtBackend, 2>,
    inject: Tensor<TtBackend, 2>,
    eps: f64,
) -> [Tensor<TtBackend, 3>; 3] {
    use burn_tensor::activation::{sigmoid, silu};
    let streams = w.dims()[2];
    let [n, t, width] = x.dims();
    let hidden = width / streams;
    let injection = (0..streams)
        .map(|i| y.clone() * w.clone().narrow(2, i, 1))
        .collect();
    let x = x + Tensor::cat(injection, 2);
    let xn = match crate::rms_norm_grouped(&x, &scale, hidden, eps) {
        Some(xn) => xn,
        None => {
            let normed = (0..streams)
                .map(|g| {
                    let part = x.clone().narrow(2, g * hidden, hidden);
                    let mean_square = (part.clone() * part.clone()).mean_dim(2);
                    part * mean_square.add_scalar(eps).sqrt().recip()
                })
                .collect();
            Tensor::cat(normed, 2) * scale.unsqueeze::<3>()
        }
    };
    let m = silu(
        xn.clone()
            .matmul(down.unsqueeze())
            .div_scalar(streams as f64),
    );
    let m = sigmoid(m.matmul(up.unsqueeze()));
    let gated = m * xn.clone();
    let mixed = (1..streams)
        .fold(gated.clone().narrow(2, 0, hidden), |sum, i| {
            sum + gated.clone().narrow(2, i * hidden, hidden)
        })
        .div_scalar(streams as f64);
    let weights = sigmoid(xn.matmul(inject.unsqueeze()).div_scalar(streams as f64)).mul_scalar(2.0);
    debug_assert_eq!(mixed.dims(), [n, t, hidden]);
    [x, mixed, weights]
}

/// The buffers the native op reads, where each input is stored as it takes it: F32 rows of
/// their own width (`x`, `y`, `w`, `scale`) and untransposed weights, all on `x`'s card.
fn native_inputs(ins: &[&TtTensor; 7]) -> Result<[crate::server::BufferId; 7], String> {
    const NAMES: [&str; 7] = ["x", "y", "w", "scale", "down", "up", "inject"];
    let device = ins[0].device;
    if !crate::server::supports_dram(device) {
        return Err("the device keeps no GDDR tensors".into());
    }
    let mut ids = [0; 7];
    for (i, t) in ins.iter().enumerate() {
        let name = NAMES[i];
        if t.device != device || t.dtype() != DType::F32 || !t.is_storable() {
            return Err(format!(
                "{name} is {:?} on {:?}{}",
                t.dtype(),
                t.device,
                if t.is_storable() {
                    ""
                } else {
                    ", not storable"
                }
            ));
        }
        let d = if i < 4 {
            if t.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(format!("{name} is stored {:?}", t.storage_format()));
            }
            super::plain_dram(t)
        } else {
            t.to_dram().clone()
        };
        let cols = *t.shape().to_vec().last().ok_or("a scalar input")?;
        if d.transposed || d.buffer.cols != cols {
            return Err(format!(
                "{name} ({:?}) is stored {}{} columns for {cols}",
                t.storage_format(),
                if d.transposed { "transposed, " } else { "" },
                d.buffer.cols
            ));
        }
        ids[i] = d.buffer.id;
    }
    Ok(ids)
}

/// The boundary as one native op where the session takes it, else [`composed`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn hyper_boundary_tt(ins: [TtTensor; 7], eps: f32, k: usize) -> [TtTensor; 3] {
    let _op = crate::report::enter("hyper_boundary", true);
    let shape = ins[0].shape().to_vec();
    let (y_shape, w_shape) = (ins[1].shape().to_vec(), ins[2].shape().to_vec());
    let refs = [
        &ins[0], &ins[1], &ins[2], &ins[3], &ins[4], &ins[5], &ins[6],
    ];
    let native = native_inputs(&refs);
    if let Err(why) = &native {
        fell_back(format!("inputs: {why}"));
    }
    if let Ok(ids) = native {
        let device = ins[0].device;
        let rows = shape.iter().product::<usize>() / shape[2].max(1);
        let key = (
            device,
            [
                rows,
                shape[2],
                y_shape[2],
                ins[4].shape().to_vec()[1],
                k,
                eps.to_bits() as usize,
            ],
        );
        let known = TAKES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(q, _)| *q == key)
            .map(|(_, takes)| takes.clone());
        let takes = known.unwrap_or_else(|| {
            let takes = crate::server::hyper_boundary_takes(device, ids, eps, k);
            TAKES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((key, takes.clone()));
            takes
        });
        if let Err(why) = &takes {
            fell_back(format!(
                "the session, {} rows of {}: {why}",
                key.1[0], key.1[1]
            ));
        }
        if takes.is_ok() {
            let [x, mixed, weights] = crate::server::hyper_boundary(device, ids, eps, k);
            NATIVE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            crate::report::made(true);
            let made = |(id, dims), shape: Vec<usize>| {
                super::device_result_shaped(device, id, dims, shape.into(), DType::F32)
            };
            let mut mixed_shape = shape.clone();
            mixed_shape[2] = y_shape[2];
            return [
                made(x, shape),
                made(mixed, mixed_shape),
                made(weights, w_shape),
            ];
        }
    }
    let [x, y, w, scale, down, up, inject] = ins;
    let t3 = |t: TtTensor| Tensor::<TtBackend, 3>::from_primitive(TensorPrimitive::Float(t));
    let t2 = |t: TtTensor| Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
    let scale = Tensor::<TtBackend, 1>::from_primitive(TensorPrimitive::Float(scale));
    let out = composed(
        t3(x),
        t3(y),
        t3(w),
        scale,
        t2(down),
        t2(up),
        t2(inject),
        eps as f64,
    );
    crate::report::made(true);
    out.map(|t| match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!("an F32 composition"),
    })
}

/// The boundary's custom operation id on `Tt`: the groups and `eps`'s bits ride in it.
#[cfg(feature = "fusion")]
pub(crate) const HYPER_ID: &str = "tt_hyper_boundary";

#[cfg(feature = "fusion")]
pub(crate) mod fused {
    use burn_fusion::stream::{Operation, OperationStreams};
    use burn_fusion::FusionTensor;
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};

    use crate::fusion::TtFusionRuntime;
    use crate::{TtBackend, TtHandle};

    #[derive(Debug)]
    struct HyperOp {
        desc: CustomOpIr,
        eps: f32,
        k: usize,
    }

    impl Operation<TtFusionRuntime> for HyperOp {
        fn execute(&self, handles: &mut HandleContainer<TtHandle>) {
            let (ins, outs) = self.desc.as_fixed::<7, 3>();
            let ins = ins
                .each_ref()
                .map(|t| handles.get_float_tensor::<TtBackend>(t));
            let made = super::hyper_boundary_tt(ins, self.eps, self.k);
            for (out, t) in outs.iter().zip(made) {
                handles.register_float_tensor::<TtBackend>(&out.id, t);
            }
        }
    }

    /// The boundary in `Tt`'s fusion stream as one custom operation, run in order with the rest.
    pub(crate) fn hyper_boundary(
        ins: [FusionTensor<TtFusionRuntime>; 7],
        eps: f32,
        k: usize,
    ) -> [FusionTensor<TtFusionRuntime>; 3] {
        let client = ins[0].client.clone();
        let streams = OperationStreams::with_inputs(&ins);
        let [rows_shape, y_shape, w_shape] = [&ins[0], &ins[1], &ins[2]].map(|t| t.shape.clone());
        let mut mixed_shape = rows_shape.clone();
        mixed_shape[2] = y_shape[2];
        let outs = [rows_shape, mixed_shape, w_shape]
            .map(|s| TensorIr::uninit(client.create_empty_handle(), s, burn_backend::DType::F32));
        let ins = ins.map(|t| t.into_ir());
        let mut desc = CustomOpIr::new(super::HYPER_ID, &ins, &outs);
        desc.id = format!("{}:{k}:{:08x}", super::HYPER_ID, eps.to_bits());
        let made = client.register(
            streams,
            OperationIr::Custom(desc.clone()),
            HyperOp { desc, eps, k },
        );
        let mut made = made.into_iter();
        [(); 3].map(|_| made.next().expect("three outputs"))
    }
}

/// A hyper-connection boundary and the next read as one op: the streams `x` (`[n, t, S H]`)
/// after a block's output `y` (`[n, t, H]`) is added to each with its weight `w` (`[n, t, S]`),
/// `x' = x + cat_s(y w_s)`, then the next read of them: `xn` their grouped norm by `scale`
/// (`[S H]`, `1 + g`), `mixed = mean_s(sigmoid(up(silu(down(xn) / S))) xn)` (`[n, t, H]`) and
/// `weights = 2 sigmoid(inject(xn) / S)` (`[n, t, S]`), all F32. `[x', mixed, weights]`, bit for
/// bit the composition (Qwen4's `write` then `HyperConnection::read`, from 32 rows). On `Tt`
/// and `TtBackend` while a gate has switched it on ([`set_hyper_boundary`]); `None` otherwise
/// and below 32 rows: the caller composes.
#[allow(clippy::too_many_arguments)]
pub fn hyper_boundary<B: burn_backend::Backend>(
    x: &Tensor<B, 3>,
    y: &Tensor<B, 3>,
    w: &Tensor<B, 3>,
    scale: &Tensor<B, 1>,
    down: &Tensor<B, 2>,
    up: &Tensor<B, 2>,
    inject: &Tensor<B, 2>,
    eps: f64,
) -> Option<[Tensor<B, 3>; 3]> {
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let k = GROUPS.load(std::sync::atomic::Ordering::SeqCst);
    let [n, t, _] = x.dims();
    if k == 0 {
        return None;
    }
    if n * t < 32 {
        fell_back(format!("{} rows, under 32", n * t));
        return None;
    }
    let dtypes = [x.dtype(), y.dtype(), w.dtype(), scale.dtype()];
    let weights = [down.dtype(), up.dtype(), inject.dtype()];
    if dtypes != [DType::F32; 4] || weights != [DType::F32; 3] {
        fell_back(format!(
            "x, y, w, scale are {dtypes:?}, down, up, inject {weights:?}"
        ));
        return None;
    }
    let eps = eps as f32;
    macro_rules! on {
        ($b:ty, $run:expr) => {{
            let x: Tensor<$b, 3> = cast(x.clone())?;
            let y: Tensor<$b, 3> = cast(y.clone())?;
            let w: Tensor<$b, 3> = cast(w.clone())?;
            let scale: Tensor<$b, 1> = cast(scale.clone())?;
            let down: Tensor<$b, 2> = cast(down.clone())?;
            let up: Tensor<$b, 2> = cast(up.clone())?;
            let inject: Tensor<$b, 2> = cast(inject.clone())?;
            let float = |t: TensorPrimitive<$b>| match t {
                TensorPrimitive::Float(t) => Some(t),
                TensorPrimitive::QFloat(_) => {
                    fell_back("a quantized input".into());
                    None
                }
            };
            let ins = [
                float(x.into_primitive())?,
                float(y.into_primitive())?,
                float(w.into_primitive())?,
                float(scale.into_primitive())?,
                float(down.into_primitive())?,
                float(up.into_primitive())?,
                float(inject.into_primitive())?,
            ];
            let made = ($run)(ins);
            let mut out = Vec::with_capacity(3);
            for m in made {
                out.push(cast::<Tensor<$b, 3>, Tensor<B, 3>>(
                    Tensor::from_primitive(TensorPrimitive::Float(m)),
                )?);
            }
            let mut out = out.into_iter();
            return Some([out.next()?, out.next()?, out.next()?]);
        }};
    }
    if TypeId::of::<B>() == TypeId::of::<TtBackend>() {
        on!(TtBackend, |ins| hyper_boundary_tt(ins, eps, k));
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        on!(crate::Tt, |ins| fused::hyper_boundary(ins, eps, k));
    }
    fell_back(format!("the backend is {}", std::any::type_name::<B>()));
    None
}
