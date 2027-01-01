//! Data-parallel collectives across cards: an all-reduce in a fixed order.
//!
//! **The contract** (`docs/guide/multi-card.md`). [`all_reduce`] takes one tensor a
//! rank, each on its own card (ranks are distinct [`TtDevice`](crate::TtDevice)s, in the order given), and leaves
//! every card holding the same result:
//!
//! * [`ReduceOp::Sum`]: `((p0 + p1) + p2) + ... + p(n-1)`, left to right in rank order, each `+`
//!   this backend's own element-wise add (`float_add`), computed **on the receiving card**;
//! * [`ReduceOp::Mean`]: that sum times `fl(1/n)`, the F32 nearest `1/n` (`float_mul_scalar`):
//!   an exact halving for two cards, and *not* `sum / 3` for three.
//!
//! The host only moves bytes; the arithmetic is the kernel single-card training already
//! accumulates gradients with, so a transport that moves the bytes another way (the Ethernet
//! ring, later) computes the same bits. Every card folds all `n` parts in the same order with
//! the same op, so every card holds the same bits, run after run. On ordinary normals burn-tt's
//! F32 add and multiply are IEEE's, so a host fold in the same order is the oracle bit for bit;
//! for subnormals, signed zeros, NaN and infinities the oracle is the same fold op by op on one
//! card (`tt-tests` `step293_dp_all_reduce`). With two ranks the order is moot: IEEE addition
//! commutes, so every all-reduce algorithm over two cards gives the same bits.
//!
//! **The seam.** An all-reduce is a [`Transport`]'s all-gather (every part on every card, bit
//! for bit) followed by the fold. [`HostStaged`] downloads each part (every card at once) and
//! uploads it to every other card: `n (n - 1)` uploads, right for two cards. The Ethernet
//! transport is the tensor-parallel lane's card-to-card copy.
//!
//! **Burn's `DistributedBackend`** (feature `distributed`): `all_reduce` is called once a device
//! for each parameter by Burn's gradient sync server; the first `n - 1` calls of a group get a
//! pending tensor, which the `n`th call fulfils with the group's result. Ranks are ordered by
//! chip, whatever order the server's queue had. `sync_collective` waits for the device's groups.
//! Burn's autodiff `distributed` feature makes every autodiff backend in the build implement the
//! trait, which `burn-flex` does not: this workspace's own training uses [`all_reduce`]
//! directly (`tt_mnist::dp`).
//!
//! Only F32 parts are taken for now: BF16 gradients would round at each add, which is
//! deterministic but not yet gated. Under `ElementwiseMode::Matrix` the adds run on the FPU,
//! not the SFPU, and the IEEE oracle does not apply.

use burn_backend::ops::FloatTensorOps;
use burn_backend::{DType, Scalar, TensorMetadata};

use crate::error::TtError;
use crate::host::HostBuffer;
use crate::{TtBackend, TtTensor};

/// The all-reduce's row in `burn_tt::report`.
pub const REPORT_OP: &str = "dp_all_reduce";

/// How the parts are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// The sum, in rank order.
    Sum,
    /// The sum, in rank order, times `fl(1/n)`.
    Mean,
}

/// How a collective moves bytes between cards: an all-gather.
pub trait Transport: Send + Sync {
    /// What it is called in errors and reports.
    fn name(&self) -> &'static str;

    /// Every part on every card: `out[d][r]` is `parts[r]`'s data, bit for bit, as a tensor on
    /// `parts[d]`'s device. `out[d][d]` may be `parts[d]` itself.
    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError>;

    /// [`Transport::all_gather`] of several groups (a step's gradients, one group a parameter,
    /// each in rank order on the same cards): `out[g]` is group `g`'s all-gather. A transport
    /// with a per-exchange cost moves them together (bucketing); by default, one at a time.
    fn all_gather_many(
        &self,
        groups: &[Vec<TtTensor>],
    ) -> Result<Vec<Vec<Vec<TtTensor>>>, TtError> {
        groups.iter().map(|g| self.all_gather(g)).collect()
    }
}

/// The host as the link: each part downloaded (all cards at once, one thread a card) and
/// uploaded to every other card, through the card's own DMA.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostStaged;

impl Transport for HostStaged {
    fn name(&self) -> &'static str {
        "host-staged"
    }

    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
        // One download a card, concurrently: each card has its own server thread and DMA.
        let hosts: Vec<HostBuffer> = std::thread::scope(|s| {
            let pending: Vec<_> = parts
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        // The report is per thread: the download is charged to the collective
                        // on this thread (and in the process-wide table).
                        let _op = crate::report::enter(REPORT_OP, true);
                        current_host(p)
                    })
                })
                .collect();
            pending
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(TtError::Device(
                            "an all-gather's download thread panicked".into(),
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        Ok(parts
            .iter()
            .map(|dst| {
                parts
                    .iter()
                    .zip(&hosts)
                    .map(|(src, host)| {
                        if src.device == dst.device {
                            src.clone()
                        } else {
                            resident(TtTensor::new(host.clone(), dst.device))
                        }
                    })
                    .collect()
            })
            .collect())
    }
}

/// `p`'s data as it is now. A host copy kept from before its buffer was written in place (a
/// trace's output, a parameter a replay updated) is stale, so such a tensor is read from the card.
fn current_host(p: &TtTensor) -> Result<HostBuffer, TtError> {
    match p.dram() {
        Some(d) if crate::server::is_written_in_place(d.buffer.root().id) => {
            Ok(HostBuffer::from_data(p.download_device()))
        }
        _ => p.try_host().cloned(),
    }
}

/// `t` with its device copy made (queued, as an upload is), where the device keeps tensors.
fn resident(t: TtTensor) -> TtTensor {
    if t.is_storable() && crate::server::supports_dram(t.device) {
        let _ = t.to_dram();
    }
    t
}

/// [`all_reduce_with`] through [`HostStaged`].
pub fn all_reduce(parts: Vec<TtTensor>, op: ReduceOp) -> Result<Vec<TtTensor>, TtError> {
    all_reduce_with(&HostStaged, parts, op)
}

/// All-reduce `parts` (rank `r`'s tensor on its own card) through `transport`: the result for
/// each rank, on its card, in rank order. See the [module](self) for the contract.
///
/// Refused before anything moves: no parts, a card named twice, parts that differ in shape or
/// dtype, or a dtype other than F32. A device failure in the fold surfaces where the result is
/// next waited for, as every op's does.
pub fn all_reduce_with(
    transport: &dyn Transport,
    parts: Vec<TtTensor>,
    op: ReduceOp,
) -> Result<Vec<TtTensor>, TtError> {
    // Its transfers are the collective's, not a caller's own: charged to it in the report
    // (`burn_tt::report`), where a gate holding a model to native execution sees a hand-written
    // op rather than work "(outside an op)".
    let _op = crate::report::enter(REPORT_OP, true);
    check(&parts)?;
    let n = parts.len();
    if n == 1 {
        // `p * 1.0` is `p`: nothing to move or compute.
        return Ok(parts);
    }
    let gathered = transport.all_gather(&parts)?;
    if gathered.len() != n
        || gathered.iter().zip(&parts).any(|(row, own)| {
            row.len() != n
                || row.iter().zip(&parts).any(|(got, src)| {
                    got.device != own.device
                        || got.shape() != src.shape()
                        || got.dtype() != src.dtype()
                })
        })
    {
        return Err(TtError::Device(format!(
            "the {} transport's all-gather did not return every part on every card",
            transport.name()
        )));
    }
    Ok(gathered.into_iter().map(|row| fold(row, op)).collect())
}

/// [`all_reduce_with`] of several groups at once (a step's gradients, a group a parameter, each
/// `n` parts in rank order on the same cards), their all-gathers together
/// ([`Transport::all_gather_many`]: one exchange over Ethernet), each group folded as
/// [`all_reduce_with`] folds it: the same bits as one all-reduce a group.
pub fn all_reduce_many_with(
    transport: &dyn Transport,
    groups: Vec<Vec<TtTensor>>,
    op: ReduceOp,
) -> Result<Vec<Vec<TtTensor>>, TtError> {
    let _op = crate::report::enter(REPORT_OP, true);
    for g in &groups {
        check(g)?;
    }
    if groups.iter().all(|g| g.len() == 1) {
        return Ok(groups);
    }
    let gathered = transport.all_gather_many(&groups)?;
    if gathered.len() != groups.len() {
        return Err(TtError::Device(format!(
            "the {} transport's bucketed all-gather returned {} groups for {}",
            transport.name(),
            gathered.len(),
            groups.len()
        )));
    }
    gathered
        .into_iter()
        .zip(&groups)
        .map(|(rows, parts)| {
            let n = parts.len();
            if rows.len() != n
                || rows.iter().zip(parts).any(|(row, own)| {
                    row.len() != n
                        || row.iter().zip(parts).any(|(got, src)| {
                            got.device != own.device
                                || got.shape() != src.shape()
                                || got.dtype() != src.dtype()
                        })
                })
            {
                return Err(TtError::Device(format!(
                    "the {} transport's all-gather did not return every part on every card",
                    transport.name()
                )));
            }
            Ok(rows.into_iter().map(|row| fold(row, op)).collect())
        })
        .collect()
}

/// The contract's arithmetic on one card: `parts` (rank order, all on one device, at least one)
/// added left to right with `float_add`, then for [`ReduceOp::Mean`] multiplied by `fl(1/n)`.
/// What [`all_reduce_with`] computes on each card after its all-gather, and what a traced step
/// captures to compute the same bits (`tt_mnist::dp::TracedDp`).
///
/// # Panics
///
/// With no parts.
pub fn fold(parts: Vec<TtTensor>, op: ReduceOp) -> TtTensor {
    let n = parts.len();
    let mut parts = parts.into_iter();
    let mut acc = parts.next().expect("a fold of at least one part");
    for p in parts {
        acc = <TtBackend as FloatTensorOps<TtBackend>>::float_add(acc, p);
    }
    match op {
        ReduceOp::Mean if n > 1 => <TtBackend as FloatTensorOps<TtBackend>>::float_mul_scalar(
            acc,
            Scalar::Float(f64::from(1.0f32 / n as f32)),
        ),
        _ => acc,
    }
}

fn check(parts: &[TtTensor]) -> Result<(), TtError> {
    let Some(first) = parts.first() else {
        return Err(TtError::Device(
            "an all-reduce needs at least one part".into(),
        ));
    };
    for (r, p) in parts.iter().enumerate() {
        if parts[..r].iter().any(|q| q.device == p.device) {
            return Err(TtError::Device(format!(
                "an all-reduce takes one part a card: {} is named twice",
                p.device
            )));
        }
        if p.shape() != first.shape() {
            return Err(TtError::Device(format!(
                "all-reduce parts differ in shape: rank 0 {:?}, rank {r} {:?}",
                first.shape().to_vec(),
                p.shape().to_vec()
            )));
        }
        if p.dtype() != DType::F32 {
            return Err(TtError::unsupported(format!(
                "an all-reduce of {:?} (rank {r}): only F32 parts are reduced for now",
                p.dtype()
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "distributed")]
mod burn_distributed {
    //! `DistributedBackend for TtBackend`: see the [module](super) docs.

    use std::sync::{Condvar, Mutex};

    use burn_backend::distributed::{CollectiveTensor, DistributedBackend, ReduceOperation};
    use burn_backend::{Backend, Device, DeviceId, TensorMetadata};

    use super::{all_reduce, ReduceOp};
    use crate::{TtBackend, TtDevice, TtTensor};

    /// One parameter's all-reduce, filling as its devices' calls arrive.
    struct Group {
        op: ReduceOp,
        /// The ranks, by chip.
        ranks: Vec<TtDevice>,
        parts: Vec<Option<TtTensor>>,
        /// What each rank's call returned, to fulfil once every part is in.
        pending: Vec<Option<TtTensor>>,
    }

    /// Groups waiting for parts, oldest first, and the failures of completed ones (reported by
    /// the next `sync_collective` of a device in them).
    #[derive(Default)]
    struct State {
        open: Vec<Group>,
        failed: Vec<(Vec<TtDevice>, String)>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        open: Vec::new(),
        failed: Vec::new(),
    });
    static DONE: Condvar = Condvar::new();

    fn state() -> std::sync::MutexGuard<'static, State> {
        STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    impl DistributedBackend for TtBackend {
        fn all_reduce(
            tensor: TtTensor,
            op: ReduceOperation,
            device_ids: Vec<DeviceId>,
        ) -> CollectiveTensor<Self> {
            let op = match op {
                ReduceOperation::Sum => ReduceOp::Sum,
                ReduceOperation::Mean => ReduceOp::Mean,
            };
            let mut ranks: Vec<TtDevice> =
                device_ids.iter().map(|&id| TtDevice::from_id(id)).collect();
            ranks.sort_by_key(|d| d.chip);
            ranks.dedup();
            let rank = ranks
                .iter()
                .position(|&d| d == tensor.device)
                .unwrap_or_else(|| {
                    panic!(
                        "all_reduce: {} is not among the group's devices {ranks:?}",
                        tensor.device
                    )
                });
            let pending = TtTensor::pending(tensor.shape(), tensor.dtype(), tensor.device);
            let mut s = state();
            let at = match s
                .open
                .iter()
                .position(|g| g.op == op && g.ranks == ranks && g.parts[rank].is_none())
            {
                Some(at) => at,
                None => {
                    let n = ranks.len();
                    s.open.push(Group {
                        op,
                        ranks: ranks.clone(),
                        parts: vec![None; n],
                        pending: vec![None; n],
                    });
                    s.open.len() - 1
                }
            };
            let group = &mut s.open[at];
            group.parts[rank] = Some(tensor);
            group.pending[rank] = Some(pending.clone());
            if group.parts.iter().all(Option::is_some) {
                let group = s.open.remove(at);
                // Reduced under the lock: Burn's sync server calls from one thread, and a
                // `sync_collective` must not see the group gone before its results are in.
                let parts = group.parts.into_iter().flatten().collect();
                let outcome = all_reduce(parts, group.op).and_then(|results| {
                    results
                        .iter()
                        .zip(&group.pending)
                        .try_for_each(|(r, p)| p.as_ref().expect("every rank called").fulfil(r))
                });
                if let Err(e) = outcome {
                    s.failed.push((group.ranks, e.to_string()));
                }
                DONE.notify_all();
            }
            CollectiveTensor::new(pending)
        }

        fn sync_collective(device: &TtDevice) {
            let mut s = state();
            while s.open.iter().any(|g| g.ranks.contains(device)) {
                s = DONE
                    .wait(s)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if let Some(i) = s.failed.iter().position(|(r, _)| r.contains(device)) {
                let (_, e) = s.failed.remove(i);
                panic!("an all-reduce on {device} failed: {e}");
            }
            drop(s);
            if let Err(e) = <TtBackend as Backend>::sync(device) {
                panic!("sync_collective on {device}: {e}");
            }
        }
    }
}
