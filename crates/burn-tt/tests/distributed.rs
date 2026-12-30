//! `burn_tt::distributed`'s plumbing, on a host engine standing in for cards.
//!
//! What is claimed here: the all-reduce folds the parts in rank order (the order given), every
//! rank gets the result on its own card, Mean scales by `fl(1/n)`, bad inputs are refused before
//! anything moves, the parts are left intact, and (feature `distributed`) Burn's autodiff
//! gradient sync over two devices, each on its own thread, reaches the same bits.
//!
//! Not claimed: anything about a card's arithmetic. The engine below adds and multiplies in IEEE
//! F32 on the host, so these are tests of what moves where and in what order; the card's own
//! fold is gated on the simulator (`tt-tests` `step293_dp_all_reduce`) and on silicon.

use std::collections::HashMap;

use burn_backend::ops::FloatTensorOps;
use burn_tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::distributed::{all_reduce, all_reduce_with, ReduceOp, Transport};
use burn_tt::engine::{BufferOps, EltwiseOps, EngineInfo, StagedOps};
use burn_tt::{attach, AttachGuard, BufferId, TtBackend, TtDevice, TtError, TtTensor};
use tt_kernels::kind;
use tt_kernels::sfpu::SfpuOp;

/// Keeps tensors on the host; models `ADD`, `MUL` and `MUL_SCALAR` in IEEE F32.
#[derive(Default)]
struct HostCard {
    next: BufferId,
    live: HashMap<BufferId, (Vec<f32>, usize, usize)>,
}

impl HostCard {
    fn insert(&mut self, v: Vec<f32>, r: usize, c: usize) -> BufferId {
        self.next = self.next.next();
        self.live.insert(self.next, (v, r, c));
        self.next
    }
    fn get(&self, id: BufferId) -> Result<&(Vec<f32>, usize, usize), TtError> {
        self.live
            .get(&id)
            .ok_or_else(|| TtError::Device(format!("no buffer {id}")))
    }
}

impl EngineInfo for HostCard {
    fn supports_dram(&self) -> bool {
        true
    }
}
impl StagedOps for HostCard {
    fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Err(TtError::Device("not used".into()))
    }
}
impl BufferOps for HostCard {
    fn upload(&mut self, v: &[f32], r: usize, c: usize) -> Result<BufferId, TtError> {
        Ok(self.insert(v.to_vec(), r, c))
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        Ok(self.get(id)?.0.clone())
    }
    fn free(&mut self, id: BufferId) {
        self.live.remove(&id);
    }
}
impl EltwiseOps for HostCard {
    fn eltwise(
        &mut self,
        k: SfpuOp,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (va, r, c) = self.get(a)?.clone();
        let out: Vec<f32> = match (k, b) {
            (kind::MUL_SCALAR, None) => va.iter().map(|x| x * scalar).collect(),
            (kind::ADD, Some(b)) => {
                let vb = &self.get(b)?.0;
                va.iter().zip(vb).map(|(x, y)| x + y).collect()
            }
            (kind::MUL, Some(b)) => {
                let vb = &self.get(b)?.0;
                va.iter().zip(vb).map(|(x, y)| x * y).collect()
            }
            _ => return Err(TtError::Device(format!("kind {k:#x} not modelled"))),
        };
        Ok((self.insert(out, r, c), [r, c]))
    }
}
burn_tt::engine_defaults!(HostCard:
    PlacementOps, MatmulOps, AttentionOps, CacheOps, RowOps, RowWriteOps, ReduceOps, TopKOps,
    MoeOps, RoundedOps, CaptureOps, ReplayOps, StateOps, ProfileOps, ProbeOps
);

fn card(chip: u16) -> (TtDevice, AttachGuard) {
    let device = TtDevice::new(chip);
    let guard = attach(device, |serve| {
        serve.serve(&mut HostCard::default());
        Ok(())
    })
    .unwrap();
    (device, guard)
}

/// `values` as a tensor resident on `device` (no host copy to hide behind).
fn part(values: &[f32], device: &TtDevice) -> TtTensor {
    let t = Tensor::<TtBackend, 2>::from_data(
        TensorData::new(values.to_vec(), [2, values.len() / 2]),
        device,
    )
    .mul_scalar(1.0);
    t.into_primitive().tensor()
}

fn read(t: TtTensor) -> Vec<f32> {
    Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(t))
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Rank order is the order given, not chip order: with `1 + 2^-24 + 2^-24`, left to right
/// rounds both small terms away (ties to even), right to left keeps their sum.
#[test]
fn the_fold_is_in_rank_order_and_every_rank_gets_it_on_its_card() {
    let (d0, _g0) = card(300);
    let (d1, _g1) = card(301);
    let (d2, _g2) = card(302);
    let tiny = 2f32.powi(-24);
    // Ranks: chip 302 first, then 300, then 301.
    let parts = vec![
        part(&[1.0, 3.0, -0.0, 5.0], &d2),
        part(&[tiny, 0.5, -0.0, -5.0], &d0),
        part(&[tiny, 0.25, 0.0, 7.5], &d1),
    ];
    let left_to_right = [1.0f32, 3.75, 0.0, 7.5];
    assert_ne!(
        ((1.0f32 + tiny) + tiny).to_bits(),
        (1.0f32 + (tiny + tiny)).to_bits(),
        "the operands must tell the two orders apart"
    );
    let out = all_reduce(parts, ReduceOp::Sum).unwrap();
    let devices: Vec<TtDevice> = out.iter().map(TtBackend::float_device).collect();
    assert_eq!(devices, [d2, d0, d1], "each rank's result on its own card");
    for t in out {
        assert_eq!(bits(&read(t)), bits(&left_to_right));
    }
}

#[test]
fn mean_is_the_sum_times_the_nearest_reciprocal() {
    let (d0, _g0) = card(310);
    let (d1, _g1) = card(311);
    let (d2, _g2) = card(312);
    let a = [1.0f32, 2.0, 3.0, 1e-3];
    let b = [4.0f32, -2.0, 0.1, 7.0];
    let c = [0.7f32, 1.0, 2.0, -1e-3];
    let out = all_reduce(
        vec![part(&a, &d0), part(&b, &d1), part(&c, &d2)],
        ReduceOp::Mean,
    )
    .unwrap();
    let third = 1.0f32 / 3.0;
    let want: Vec<f32> = (0..4).map(|i| ((a[i] + b[i]) + c[i]) * third).collect();
    // Not `sum / 3` in general: the contract says `fl(1/3)`, and this operand shows the difference.
    assert_ne!(
        (((a[2] + b[2]) + c[2]) * third).to_bits(),
        (((a[2] + b[2]) + c[2]) / 3.0).to_bits()
    );
    for t in out {
        assert_eq!(bits(&read(t)), bits(&want));
    }
    // Two cards: an exact halving.
    let out = all_reduce(vec![part(&a, &d0), part(&b, &d1)], ReduceOp::Mean).unwrap();
    let want: Vec<f32> = (0..4).map(|i| (a[i] + b[i]) / 2.0).collect();
    for t in out {
        assert_eq!(bits(&read(t)), bits(&want));
    }
}

#[test]
fn the_parts_are_left_as_they_were() {
    let (d0, _g0) = card(320);
    let (d1, _g1) = card(321);
    let a = part(&[1.0, 2.0, 3.0, 4.0], &d0);
    let b = part(&[10.0, 20.0, 30.0, 40.0], &d1);
    let _ = all_reduce(vec![a.clone(), b.clone()], ReduceOp::Sum).unwrap();
    assert_eq!(read(a), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(read(b), [10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn bad_inputs_are_refused_before_anything_moves() {
    let (d0, _g0) = card(330);
    let (d1, _g1) = card(331);
    let msg = |r: Result<Vec<TtTensor>, TtError>| r.expect_err("refused").to_string();
    assert!(msg(all_reduce(vec![], ReduceOp::Sum)).contains("at least one part"));
    let twice = msg(all_reduce(
        vec![part(&[1.0; 4], &d0), part(&[1.0; 4], &d0)],
        ReduceOp::Sum,
    ));
    assert!(twice.contains("named twice"), "{twice}");
    let shapes = msg(all_reduce(
        vec![part(&[1.0; 4], &d0), part(&[1.0; 6], &d1)],
        ReduceOp::Sum,
    ));
    assert!(shapes.contains("differ in shape"), "{shapes}");
    let ints = Tensor::<TtBackend, 2, burn_tensor::Int>::from_data(
        TensorData::new(vec![1i32, 2, 3, 4], [2, 2]),
        &d1,
    )
    .into_primitive();
    let dtype = msg(all_reduce(vec![part(&[1.0; 4], &d0), ints], ReduceOp::Sum));
    assert!(dtype.contains("only F32"), "{dtype}");
}

/// The collective's own transfers are charged to a hand-written op in burn-tt's report, so a
/// gate that holds a model to native execution (every op `hand_written`, as
/// `tt_tests::burn_device::assert_native_model` and `step294_dp_mnist` check) passes. Before, the
/// uploads were "(outside an op)", an entry no op claims, and `step294_dp_mnist` (then
/// `step291_dp_mnist`) failed on the cards for that alone (run `1795961060`).
#[test]
fn the_all_reduce_is_one_hand_written_op_in_the_report() {
    let (d0, _g0) = card(370);
    let (d1, _g1) = card(371);
    let a = part(&[1.0, 2.0, 3.0, 4.0], &d0);
    let b = part(&[10.0, 20.0, 30.0, 40.0], &d1);
    let (out, report) = burn_tt::with_report(|| all_reduce(vec![a, b], ReduceOp::Mean).unwrap());
    drop(out);
    for op in &report.0 {
        assert!(
            op.hand_written,
            "{} in the report is not hand-written:\n{report}",
            op.op
        );
    }
    let row = report
        .op(burn_tt::distributed::REPORT_OP)
        .unwrap_or_else(|| panic!("no {} row:\n{report}", burn_tt::distributed::REPORT_OP));
    assert_eq!(
        row.uploads, 2,
        "one upload a card, of the other card's part:\n{report}"
    );
}

/// A transport that returns too few parts is caught, not folded.
#[test]
fn a_short_all_gather_is_refused() {
    struct Short;
    impl Transport for Short {
        fn name(&self) -> &'static str {
            "short"
        }
        fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
            Ok(parts.iter().map(|p| vec![p.clone()]).collect())
        }
    }
    let (d0, _g0) = card(340);
    let (d1, _g1) = card(341);
    let refused = all_reduce_with(
        &Short,
        vec![part(&[1.0; 4], &d0), part(&[2.0; 4], &d1)],
        ReduceOp::Sum,
    )
    .expect_err("refused")
    .to_string();
    assert!(refused.contains("short transport"), "{refused}");
}

/// Burn's own path: `Autodiff<TtBackend>` with `burn-autodiff/distributed`, two devices each
/// on its own thread (Burn's sync server needs every device's backward in flight), a parameter
/// marked distributed. Each device's gradient is its own input; after the backward pass both
/// hold the mean of the two, bit for bit, in chip order.
#[cfg(feature = "distributed")]
#[test]
fn burns_autodiff_sync_reaches_the_rank_order_mean() {
    use burn_autodiff::Autodiff;
    use burn_backend::distributed::{
        DistributedBackend, DistributedConfig, DistributedParamId, ReduceOperation,
    };
    type Ad = Autodiff<TtBackend>;

    let (d0, _g0) = card(350);
    let (d1, _g1) = card(351);
    TtBackend::start_communication_server(
        &[d0, d1],
        DistributedConfig {
            all_reduce_op: ReduceOperation::Mean,
        },
    );
    let xs = [[0.5f32, 1.0, -2.0, 3.0], [0.25f32, 7.0, 2.0, 1e-3]];
    let grads: Vec<Vec<f32>> = std::thread::scope(|s| {
        let run = |device: TtDevice, x: [f32; 4]| {
            s.spawn(move || {
                let w = Tensor::<Ad, 1>::from_data(TensorData::new(vec![1.0f32; 4], [4]), &device)
                    .require_grad()
                    .set_distributed(DistributedParamId::from(7));
                let x = Tensor::<Ad, 1>::from_data(TensorData::new(x.to_vec(), [4]), &device);
                let grads = w.clone().mul(x).backward();
                w.grad(&grads)
                    .expect("a gradient")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            })
        };
        let h0 = run(d0, xs[0]);
        let h1 = run(d1, xs[1]);
        vec![h0.join().unwrap(), h1.join().unwrap()]
    });
    TtBackend::close_communication_server(&d0);
    let want: Vec<f32> = (0..4).map(|i| (xs[0][i] + xs[1][i]) * 0.5).collect();
    assert_eq!(bits(&grads[0]), bits(&want));
    assert_eq!(bits(&grads[1]), bits(&want));
}

/// The same through `Fusion<TtBackend>` ([`burn_tt::Tt`]): burn-fusion queues the all-reduce in
/// each device's stream and runs it when the stream flushes (at the backward pass's
/// `sync_collective`), so the group completes only once both threads have flushed.
#[cfg(all(feature = "distributed", feature = "fusion"))]
#[test]
fn burns_autodiff_sync_through_fusion_reaches_the_same_mean() {
    use burn_autodiff::Autodiff;
    use burn_backend::distributed::{
        DistributedBackend, DistributedConfig, DistributedParamId, ReduceOperation,
    };
    type Ad = Autodiff<burn_tt::Tt>;

    let (d0, _g0) = card(360);
    let (d1, _g1) = card(361);
    burn_tt::Tt::start_communication_server(
        &[d0, d1],
        DistributedConfig {
            all_reduce_op: ReduceOperation::Mean,
        },
    );
    let xs = [[0.5f32, 1.0, -2.0, 3.0], [0.25f32, 7.0, 2.0, 1e-3]];
    let grads: Vec<Vec<f32>> = std::thread::scope(|s| {
        let run = |device: TtDevice, x: [f32; 4]| {
            s.spawn(move || {
                let w = Tensor::<Ad, 1>::from_data(TensorData::new(vec![1.0f32; 4], [4]), &device)
                    .require_grad()
                    .set_distributed(DistributedParamId::from(8));
                let x = Tensor::<Ad, 1>::from_data(TensorData::new(x.to_vec(), [4]), &device);
                let grads = w.clone().mul(x).backward();
                w.grad(&grads)
                    .expect("a gradient")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            })
        };
        let h0 = run(d0, xs[0]);
        let h1 = run(d1, xs[1]);
        vec![h0.join().unwrap(), h1.join().unwrap()]
    });
    burn_tt::Tt::close_communication_server(&d0);
    let want: Vec<f32> = (0..4).map(|i| (xs[0][i] + xs[1][i]) * 0.5).collect();
    assert_eq!(bits(&grads[0]), bits(&want));
    assert_eq!(bits(&grads[1]), bits(&want));
}
