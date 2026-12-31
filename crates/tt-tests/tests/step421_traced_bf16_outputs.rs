//! A trace's BF16 output (`TracedInference`): read widened to F32, exactly. Before, a trace whose output
//! was BF16 (an `exp` of a BF16 tensor, `silu(x) * y` asked for BF16) failed its capture with "no device
//! buffer N": its kind was raw bits, and the raw-bits download reads the F32 buffers only, not the BF16
//! ones (found by the SFPU hollow screen's element-wise bench, its `exp BF16` case, 2026-12-22).
//!
//! Silicon only: ttsim does not run the FP32 -> BF16 pack (`tensix_pacr: pack_fmt_conv_mode=0x105`,
//! `docs/learnings/ttsim-divergence.md`), which every BF16 result is.
//!
//! The claims, on the card:
//! - **It captures and replays.** Each output is its eager op's result bit for bit (both read widened),
//!   every replay's the capture's, and every value is a BF16 one (its low 16 bits zero).
//! - **Negative control.** The BF16 output is the BF16 op's: it differs from the same op's F32 result
//!   (a trace that read an F32 intermediate instead would not).

use burn::tensor::{DType, FloatDType, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, OutputPayload, TracedInference, TtBackend};
use tt_tests::burn_device::{with_device, Config};

fn values(m: usize, n: usize, seed: usize) -> Vec<f32> {
    (0..m * n)
        .map(|i| (((i * 7 + seed) * 2_654_435_761) % 4001) as f32 / 1000.0 - 2.0)
        .collect()
}

fn bits_of(t: Tensor<TtBackend, 2>) -> Vec<u32> {
    t.into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn payload_bits(o: &[OutputPayload]) -> Vec<u32> {
    match &o[0] {
        OutputPayload::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
        other @ OutputPayload::Bits(_) => panic!("output as {other:?}"),
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "silicon only: ttsim does not run the FP32 -> BF16 pack (mode 0x105)"
)]
fn bf16_outputs_capture_replay_and_are_their_ops_results() {
    with_device(Config::default(), |d| {
        let (m, n) = (64, 96);
        let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(values(m, n, 1), [m, n]), &d);
        let y = Tensor::<TtBackend, 2>::from_data(TensorData::new(values(m, n, 2), [m, n]), &d);
        let xb = x.clone().cast(FloatDType::BF16);
        let z = Tensor::<TtBackend, 2>::zeros([32, 32], &d);
        let TensorPrimitive::Float(zp) = z.into_primitive() else {
            unreachable!()
        };
        zp.ensure_resident();
        type Case<'a> = (
            &'a str,
            Box<dyn Fn() -> Tensor<TtBackend, 2> + 'a>,
            Box<dyn Fn() -> Tensor<TtBackend, 2> + 'a>,
        );
        let cases: Vec<Case<'_>> = vec![
            (
                "exp BF16",
                Box::new(|| xb.clone().exp()),
                Box::new(|| x.clone().exp()),
            ),
            (
                "silu_mul F32 to BF16",
                Box::new(|| burn_tt::silu_mul_as(&x, &y, DType::BF16).expect("one op")),
                Box::new(|| burn_tt::silu_mul_as(&x, &y, DType::F32).expect("one op")),
            ),
        ];
        for (name, op, f32_op) in &cases {
            let eager = bits_of(op());
            assert!(
                eager.iter().all(|b| b & 0xffff == 0),
                "{name}: eager values not BF16"
            );
            let (trace, first) = TracedInference::capture(&[&zp], || {
                let TensorPrimitive::Float(c) = op().into_primitive() else {
                    unreachable!()
                };
                vec![c]
            })
            .unwrap_or_else(|e| panic!("{name}: capture: {e}"));
            let first = payload_bits(&first);
            assert_eq!(
                first, eager,
                "{name}: the capture's output is not the eager op's"
            );
            for r in 0..3 {
                let run = trace
                    .run_timed(vec![InputPayload::F32(vec![0.0; 32 * 32])])
                    .unwrap();
                assert_eq!(payload_bits(&run.outputs), first, "{name}: replay {r}");
            }
            drop(trace);
            // Negative control: the F32 op's result is not the BF16 output.
            let wide = bits_of(f32_op());
            assert_ne!(wide, first, "{name}: the BF16 output equals the F32 result");
            println!("{name}: captured, replayed, its eager op's bits");
        }
    });
}
