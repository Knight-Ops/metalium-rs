//! Step 486: an element-wise op reads its number from GDDR (`Session::eltwise_with_number`), so that a number
//! that changes from step to step is in neither its programs nor a trace of it.
//!
//! The oracle is the op with the number built in, on the same card, and the specification model's run of
//! its program (`sfpu::ops::reference`). The claims, for a sum, a product and a quotient with a number:
//! - **The same bits**, whatever the number (both zeros, subnormals, infinities, NaNs) over operands that
//!   hold such values too: ragged, one row, one element, more than a run, blocks of a larger tensor, and a
//!   result rounded to BF16.
//! - **The same programs** for every number: the cache of element-wise programs does not grow.
//! - **A trace takes the number of its replay:** captured once and replayed at other numbers, a small update
//!   (`p - (g / c) * r + d`) has the bits of the ops run afresh with those numbers built in, whether each number is
//!   a tensor or all are in one (`Session::numbers`).
//! - **Refused by name:** a kind whose number stays in its program, a BF16 operand, and a number written
//!   inside a capture.
//!
//! The controls: the neighbouring number gives other bits; an op with the number built in adds programs for
//! each; and a trace of the update with its numbers built in replays the captured ones.
//!
//! Watched failing (ttsim): a number of which one tile alone was written, and a quotient that read its
//! number as a factor.

use tt_kernels::kind;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::kernel::Out;
use tt_kernels::sfpu::ops::{self, kind_sfpu};
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{self, BlockOperand, DramTensor, Elem, Eltwise, Number, TensorError};
use tt_ttsim::fork_scope;

/// More units than a number has tiles, so that some read the same one.
const UNITS: usize = 10;

#[cfg(not(feature = "silicon"))]
type Card<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Card<'a> = tt_kmd::Kmd;

#[cfg(not(feature = "silicon"))]
fn with_session(test: impl FnOnce(&mut Session<Card<'_>>)) {
    fork_scope(|| {
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        let mut s = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut s);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn with_session(test: impl FnOnce(&mut Session<Card<'_>>)) {
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut s);
    })
    .unwrap();
}

/// The ops that take a number either way.
const KINDS: [SfpuOp; 3] = [kind::ADD_SCALAR, kind::MUL_SCALAR, kind_sfpu::DIV_SCALAR];

/// A learning rate, one over one, both zeros, subnormals, the largest value, what a quotient scales by,
/// infinities and NaNs with payloads.
const NUMBERS: [u32; 14] = [
    0x3a83_126f,
    0x3f80_0000,
    0xc000_0001,
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x807f_ffff,
    0x7f7f_ffff,
    0x7180_0001,
    0x0080_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_beef,
    0xffa0_1234,
];

/// Values of several sizes, every tenth of them special.
fn values(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed | 1;
    let noise = (0..count).map(|i| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if i % 10 == 3 {
            return f32::from_bits(NUMBERS[(state >> 9) as usize % NUMBERS.len()]);
        }
        let size = [1.0e-3f32, 1.0, 37.0, 1.0e25][i % 4];
        ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * size
    });
    noise.collect()
}

fn built_in(kind: SfpuOp, number: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar: number,
        scalar2: 0.0,
    }
}

/// How many element-wise programs the process keeps.
fn kept() -> usize {
    let counts = tt_kernels::memo::counts();
    let of = |name| counts.iter().find(|c| c.0 == name).map_or(0, |c| c.1);
    of("SFPU programs")
}

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn a_number_read_gives_the_bits_and_the_programs_of_one_built_in() {
    with_session(|s| {
        let number = s.number(1.0).unwrap();
        for (seed, [rows, cols]) in [[1, 1], [1, 2048], [3, 40], [37, 70], [256, 320]]
            .into_iter()
            .enumerate()
        {
            let x = values(seed as u32 + 5, rows * cols);
            let a = s.upload(&x, rows, cols).unwrap();
            let whole = BlockOperand::whole(&a);
            for kind in KINDS {
                let read = |s: &mut Session<_>| {
                    let y = s.eltwise_with_number(kind, whole, &number, None).unwrap();
                    s.download_bits(&y).unwrap()
                };
                read(s);
                let programs = kept();
                let mut results = Vec::new();
                for &n in &NUMBERS {
                    s.write_number(&number, f32::from_bits(n)).unwrap();
                    results.push(read(s));
                }
                assert_eq!(kept(), programs, "{kind:#x}: programs by the number");
                let mut told_apart = 0;
                for (&n, got) in NUMBERS.iter().zip(&results) {
                    let what = format!("{kind:#x} of [{rows}, {cols}] by {n:#010x}");
                    let n = f32::from_bits(n);
                    let y = s.eltwise(built_in(kind, n), &a, None).unwrap();
                    assert!(*got == s.download_bits(&y).unwrap(), "{what}: built in");
                    let model = ops::reference(kind, n, &x, None, rows, cols);
                    assert!(*got == bits_of(&model), "{what}: the model");
                    let next = ops::reference(kind, n.next_up(), &x, None, rows, cols);
                    told_apart += usize::from(*got != bits_of(&next));
                }
                assert!(
                    kept() >= programs + NUMBERS.len(),
                    "{kind:#x}: each number built in has programs of its own"
                );
                // One element, a special value, tells few numbers apart.
                assert!(
                    told_apart >= 4 || rows * cols == 1,
                    "{kind:#x} of [{rows}, {cols}]: {told_apart} told apart"
                );
            }
        }
    });
}

#[test]
fn a_block_and_a_rounded_result_take_a_number_read() {
    with_session(|s| {
        let parent = s.upload(&values(3, 128 * 512), 128, 512).unwrap();
        let block = BlockOperand {
            tensor: &parent,
            at: [32, 64],
            dims: [96, 320],
        };
        for (kind, n) in KINDS.into_iter().zip([-0.1, 3.0e-4, 0.999]) {
            let number = s.number(n).unwrap();
            let got = s.eltwise_with_number(kind, block, &number, None).unwrap();
            let want = s.eltwise_blocks(built_in(kind, n), block, None, None);
            let want = want.unwrap();
            assert!(
                s.download_bits(&got).unwrap() == s.download_bits(&want).unwrap(),
                "{kind:#x} of a block"
            );
            // The simulator packs no BF16: rounded, and packed as FP32.
            let form = match cfg!(feature = "silicon") {
                true => Out::Bf16,
                false => Out::Bf16AsFp32,
            };
            tensor::probe_bf16_result(form);
            let bf16 = Some(Elem::BF16);
            let got = s.eltwise_with_number(kind, block, &number, bf16).unwrap();
            let want = s.eltwise_blocks_as(built_in(kind, n), block, None, None, bf16);
            let want = want.unwrap();
            tensor::probe_bf16_result(Out::Bf16);
            let bits = |s: &mut Session<_>, t: &DramTensor| match t.elem {
                Elem::BF16 => {
                    let wide = s.bf16_to_f32(&t.as_bf16().unwrap()).unwrap();
                    s.download_bits(&wide).unwrap()
                }
                _ => s.download_bits(t).unwrap(),
            };
            assert_eq!(got.elem, want.elem);
            assert!(bits(s, &got) == bits(s, &want), "{kind:#x} rounded to BF16");
        }
    });
}

/// `p - (g / c) * r + d`, each number read or built in.
struct Update {
    p: DramTensor,
    g: DramTensor,
}

#[derive(Copy, Clone)]
struct Numbers {
    c: f32,
    r: f32,
    d: f32,
}

impl Update {
    fn built_in(&self, s: &mut Session<Card<'_>>, n: Numbers) -> DramTensor {
        let by = |s: &mut Session<_>, kind, n, a: &DramTensor| {
            s.eltwise(built_in(kind, n), a, None).unwrap()
        };
        let q = by(s, kind_sfpu::DIV_SCALAR, n.c, &self.g);
        let q = by(s, kind::MUL_SCALAR, n.r, &q);
        let y = s.eltwise(built_in(kind::SUB, 0.0), &self.p, Some(&q));
        by(s, kind::ADD_SCALAR, n.d, &y.unwrap())
    }

    fn read(&self, s: &mut Session<Card<'_>>, [c, r, d]: &[Number; 3]) -> DramTensor {
        let by = |s: &mut Session<_>, kind, n: &Number, a: &DramTensor| {
            s.eltwise_with_number(kind, BlockOperand::whole(a), n, None)
                .unwrap()
        };
        let q = by(s, kind_sfpu::DIV_SCALAR, c, &self.g);
        let q = by(s, kind::MUL_SCALAR, r, &q);
        let y = s.eltwise(built_in(kind::SUB, 0.0), &self.p, Some(&q));
        by(s, kind::ADD_SCALAR, d, &y.unwrap())
    }
}

#[test]
fn a_trace_takes_the_numbers_of_its_replay() {
    with_session(|s| {
        let (rows, cols) = (100, 170);
        let ordinary = |seed| -> Vec<f32> {
            let v = values(seed, rows * cols).into_iter();
            v.map(|v| if v.is_normal() { v } else { 0.5 }).collect()
        };
        let update = Update {
            p: s.upload(&ordinary(1), rows, cols).unwrap(),
            g: s.upload(&ordinary(2), rows, cols).unwrap(),
        };
        let first = Numbers {
            c: 0.1,
            r: 1.0e-3,
            d: 1.0e-8,
        };
        let numbers = [first.c, first.r, first.d].map(|n| s.number(n).unwrap());
        s.begin_trace().unwrap();
        let read = update.read(s, &numbers);
        let refused = s.write_number(&numbers[0], 2.0).unwrap_err();
        assert!(matches!(refused, TensorError::Trace(_)), "{refused}");
        let reading = s.end_trace().unwrap();
        // The same numbers in one tensor, written at once.
        let together = s.numbers(&[first.c, first.r, first.d]).unwrap();
        let parts = [0, 1, 2].map(|i| together.at(i).unwrap());
        s.begin_trace().unwrap();
        let of_one = update.read(s, &parts);
        let reading_one = s.end_trace().unwrap();
        s.begin_trace().unwrap();
        let fixed = update.built_in(s, first);
        let fixed_numbers = s.end_trace().unwrap();
        let captured = s.download_bits(&read).unwrap();
        assert!(captured == s.download_bits(&fixed).unwrap(), "the capture");
        let captured_one = s.download_bits(&of_one).unwrap();
        assert!(captured == captured_one, "the capture of numbers in one");

        for (step, now) in [
            Numbers {
                c: 0.19,
                r: 9.0e-4,
                d: 1.0e-7,
            },
            Numbers {
                c: 0.271,
                r: 0.0,
                d: -0.5,
            },
            Numbers {
                c: 1.0e-30,
                r: 2.0e-3,
                d: f32::INFINITY,
            },
            first,
        ]
        .into_iter()
        .enumerate()
        {
            for (number, v) in numbers.iter().zip([now.c, now.r, now.d]) {
                s.write_number(number, v).unwrap();
            }
            s.write_numbers(&together, &[now.c, now.r, now.d]).unwrap();
            s.replay(reading).unwrap();
            s.replay(reading_one).unwrap();
            s.replay(fixed_numbers).unwrap();
            let got = s.download_bits(&read).unwrap();
            let stale = s.download_bits(&fixed).unwrap();
            let fresh = update.built_in(s, now);
            assert!(got == s.download_bits(&fresh).unwrap(), "replay {step}");
            let one = s.download_bits(&of_one).unwrap();
            assert!(got == one, "replay {step}: numbers in one tensor");
            assert!(stale == captured, "replay {step}: numbers built in stay");
            assert_eq!(got != captured, step != 3, "replay {step} tells them apart");
        }
        s.release_trace(reading).unwrap();
        s.release_trace(reading_one).unwrap();
        s.release_trace(fixed_numbers).unwrap();
    });
}

#[test]
fn what_cannot_read_its_number_is_refused_by_name() {
    with_session(|s| {
        let a = s.upload(&[1.0; 64], 2, 32).unwrap();
        let number = s.number(2.0).unwrap();
        let of = BlockOperand::whole;
        for kind in [kind_sfpu::POW_S, kind_sfpu::CLAMP_MIN, kind::ADD] {
            let refused = s.eltwise_with_number(kind, of(&a), &number, None);
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("reads its number"), "{kind:#x}: {why}");
        }
        let both = s.numbers(&[1.0, 2.0]).unwrap();
        assert_eq!(both.count(), 2);
        assert!(both.at(2).is_err(), "a third of two numbers");
        assert!(s.write_numbers(&both, &[1.0]).is_err(), "one value for two");
        let narrow = s.empty(32, 32, Elem::BF16).unwrap();
        let refused = s.eltwise_with_number(kind::MUL_SCALAR, of(&narrow), &number, None);
        assert!(matches!(refused, Err(TensorError::Elem { .. })));
    });
}
