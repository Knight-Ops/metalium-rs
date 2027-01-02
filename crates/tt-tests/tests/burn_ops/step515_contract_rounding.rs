//! A BF16 product's rounding is its numeric contract's (`burn_tt::Numerics`): ties to even under the
//! reference contract, and ties away from zero, which the packer does, under the performance contract.
//!
//! Both are held bit for bit to the host's rounding of the F32 product of the same operands. The contracts
//! take turns in one process, and so do a trace of each, so a program of one that served the other would
//! show: the operands are of few bits, so that hundreds of the sums are ties, which the two round apart.
//!
//! Silicon: a BF16 pack.

use burn::tensor::{DType, FloatDType, Tensor, TensorData, TensorPrimitive};
use burn_tt::storage::{StorageBackend, StorageFormat, TensorStorageExt};
use burn_tt::{
    with_numerics, InputPayload, Numerics, OutputPayload, TracedInference, Tt, TtBackend, TtDevice,
};
use tt_tests::burn_device::{with_device, Config};

const CONTRACTS: [Numerics; 2] = [Numerics::Reference, Numerics::Performance];
const M: usize = 67;
const K: usize = 32;
const N: usize = 200;

/// Small whole numbers over a power of two, which BF16 holds: their sums are of few bits, and some ties.
fn values(len: usize, salt: u32) -> Vec<f32> {
    let value = |i: u32| {
        let h = (i ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(2_654_435_761);
        ((h >> 20) % 63) as f32 / 32.0 - 31.0 / 32.0
    };
    (0..len as u32).map(value).collect()
}

fn rounded(sum: u32, contract: Numerics) -> u32 {
    let half = match contract {
        Numerics::Reference => 0x7fff + (sum >> 16 & 1),
        Numerics::Performance => 0x8000,
    };
    sum.wrapping_add(half) & 0xffff_0000
}

/// The values of `t` as F32 bits.
fn bits<B: StorageBackend>(t: Tensor<B, 2>) -> Vec<u32> {
    let data = t.into_data().convert::<f32>();
    data.iter::<f32>().map(f32::to_bits).collect()
}

/// `x`, BF16, by a weight: one of BF16, or one of F32 stored in BFP8.
struct Product<B: StorageBackend> {
    what: &'static str,
    x: Tensor<B, 2>,
    w: Tensor<B, 2>,
}

impl<B: StorageBackend<Device = TtDevice>> Product<B> {
    fn both(d: &TtDevice) -> [Self; 2] {
        let tensor = |[m, n]: [usize; 2], salt| {
            Tensor::<B, 2>::from_data(TensorData::new(values(m * n, salt), [m, n]), d)
        };
        let x = tensor([M, K], 1).cast(FloatDType::BF16);
        let w = tensor([K, N], 2);
        [
            Product {
                what: "BF16 operands",
                x: x.clone(),
                w: w.clone().cast(FloatDType::BF16),
            },
            Product {
                what: "a weight stored in BFP8",
                x,
                w: w.with_storage(StorageFormat::Bfp8),
            },
        ]
    }

    /// The BF16 result.
    fn narrow(&self) -> Tensor<B, 2> {
        let made = match self.w.dtype() {
            DType::BF16 => self.x.clone().matmul(self.w.clone()),
            _ => burn_tt::matmul_as(&self.x, &self.w, DType::BF16).expect("one op"),
        };
        assert_eq!(made.dtype(), DType::BF16);
        made
    }

    /// The sums: the F32 result of the same operands.
    fn sums(&self) -> Vec<u32> {
        let wide = |t: &Tensor<B, 2>| t.clone().cast(FloatDType::F32);
        bits(match self.w.dtype() {
            DType::BF16 => wide(&self.x).matmul(wide(&self.w)),
            _ => burn_tt::matmul_as(&self.x, &self.w, DType::F32).expect("one op"),
        })
    }

    /// What the contracts make of the sums, in [`CONTRACTS`]' order.
    fn want(&self) -> [Vec<u32>; 2] {
        let sums = self.sums();
        let want = CONTRACTS.map(|c| sums.iter().map(|&x| rounded(x, c)).collect::<Vec<_>>());
        let apart = want[0].iter().zip(&want[1]).filter(|(a, b)| a != b);
        let apart = apart.count();
        assert!(apart > 100, "{}: {apart} ties that round apart", self.what);
        println!(
            "MEASURE {}: {apart} of {} round apart",
            self.what,
            sums.len()
        );
        want
    }
}

fn each_contract_rounds<B: StorageBackend<Device = TtDevice>>(d: &TtDevice) {
    for product in Product::<B>::both(d) {
        let want = product.want();
        for turn in 0..2 {
            for (contract, want) in CONTRACTS.iter().zip(&want) {
                let got = with_numerics(*contract, || bits(product.narrow()));
                let what = product.what;
                assert!(got == *want, "{what}, {contract:?}, turn {turn}");
            }
        }
        // The attachment's own contract is the reference one.
        assert!(bits(product.narrow()) == want[0], "{}", product.what);
    }
}

#[test]
fn a_bf16_product_rounds_as_its_contract_does() {
    with_device(Config::default(), |d| {
        each_contract_rounds::<TtBackend>(&d);
        each_contract_rounds::<Tt>(&d);
    });
}

#[test]
fn a_trace_of_each_contract_keeps_its_rounding() {
    let primitive = |t: Tensor<TtBackend, 2>| match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!("a float tensor"),
    };
    let values = |outputs: &[OutputPayload]| -> Vec<u32> {
        let values = outputs[0].as_f32().expect("widened to F32");
        values.iter().map(|x| x.to_bits()).collect()
    };
    with_device(Config::default(), |d| {
        // A trace has an input: nothing here reads it.
        let input = primitive(Tensor::zeros([32, 32], &d));
        input.ensure_resident();
        for product in Product::<TtBackend>::both(&d) {
            let want = product.want();
            let traces = CONTRACTS.map(|contract| {
                let capture =
                    || TracedInference::capture(&[&input], || vec![primitive(product.narrow())]);
                with_numerics(contract, capture).unwrap()
            });
            for (i, (_, first)) in traces.iter().enumerate() {
                assert!(values(first) == want[i], "{}: capture {i}", product.what);
            }
            for turn in 0..2 {
                for (i, (trace, _)) in traces.iter().enumerate() {
                    let run = trace.run(vec![InputPayload::F32(vec![0.0; 32 * 32])]);
                    let got = values(&run.unwrap());
                    let what = product.what;
                    assert!(got == want[i], "{what}: trace {i}, turn {turn}");
                }
            }
        }
    });
}
