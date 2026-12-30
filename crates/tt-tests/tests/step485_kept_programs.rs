//! Step 485: an op run again builds none of its kernels' programs again.
//!
//! An op's builder asks a cache for its programs (`tt_kernels::memo::KeptPrograms`), by a key of everything
//! that decides them, and the session encodes each it is handed once. A key that holds something more
//! (where a result lies in GDDR, a count of jobs) would build the same words anew at each run, and one that
//! holds something less would hand out another run's.
//!
//! The method: each op below runs twice, the second result elsewhere in GDDR. The claims:
//! - **Nothing built again:** the session stored no program whose words it had stored before
//!   (`tt_kernels::session::rebuilt_programs`, which knows no op by name).
//! - **Nothing lacking:** the programs found the second time are built again and are the ones kept.
//! - **The same bits** from both runs.
//!
//! The control: with every cache emptied between the runs, the count sees each op's programs again.
//!
//! The ops of many operands say the same in their own gates, by `tt_tests::kept::runs_again`: attention
//! (steps 209, 366, 397, 436), a cache in blocks (437), a causal convolution (393), the delta rule (428),
//! fused experts and hyper-connections (426, 427), grouped products (350), a weight stream (445) and a
//! grouped filter (483).

use tt_kernels::bfp::BfpFormat;
use tt_kernels::fpu::PoolOp;
use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::matrix_eltwise::{MatrixEltwiseOp, SrcPrecision};
use tt_kernels::session::{PowExponent, Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::sfpu::scan::ScanOp;
use tt_kernels::sfpu::sort::Spec;
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{BlockOperand, DramTensor, Elem, Eltwise, Number, Operand, TensorError};
use tt_tests::harness::BUDGET;
use tt_tests::kept::{runs_again, stored_again};
use tt_ttsim::fork_scope;

const UNITS: usize = 4;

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

type Made = Result<Vec<DramTensor>, TensorError>;

/// The operands of the ops below, small integers and a few ids.
struct Of {
    /// `[40, 40]`, `[32, 1024]`, `[1, 1024]`, `[2, 9600]`, `[96, 64]`, `[64, 64]` twice, `[16, 16]`, `[3, 40]`.
    ragged: DramTensor,
    rows: DramTensor,
    row: DramTensor,
    long: DramTensor,
    tall: DramTensor,
    square: [DramTensor; 2],
    block: DramTensor,
    three: DramTensor,
    /// One value a row of `tall`.
    column: DramTensor,
    /// `[1, 1024]` and `[32, 1024]` of one value.
    gamma: DramTensor,
    scale: DramTensor,
    /// `[1, 3]`, `[64, 4]`, `[32, 1]` of I32, and `[64, 64]` of Bool.
    ids: DramTensor,
    picks: DramTensor,
    limits: DramTensor,
    mask: DramTensor,
    /// `[64, 64]` of I32.
    whole: DramTensor,
    rate: Number,
}

impl Of {
    fn new(s: &mut Session<Card<'_>>) -> Self {
        let mut seed = 0usize;
        let mut up = |s: &mut Session<_>, r: usize, c: usize| {
            seed += 1;
            let hash = |i: usize| (i.wrapping_mul(2_654_435_761) ^ (seed * 40_503)) >> 7 & 3;
            let v: Vec<f32> = (0..r * c).map(|i| 1.0 + hash(i) as f32).collect();
            s.upload(&v, r, c).unwrap()
        };
        let bits =
            |s: &mut Session<_>, v: Vec<u32>, r, c, elem| s.upload_bits(&v, r, c, elem).unwrap();
        Of {
            ragged: up(s, 40, 40),
            rows: up(s, 32, 1024),
            row: up(s, 1, 1024),
            long: up(s, 2, 9600),
            tall: up(s, 96, 64),
            square: [up(s, 64, 64), up(s, 64, 64)],
            block: up(s, 16, 16),
            three: up(s, 3, 40),
            column: up(s, 96, 1),
            gamma: up(s, 1, 1024),
            scale: s.upload(&vec![2.0; 32 * 1024], 32, 1024).unwrap(),
            ids: bits(s, vec![3, 7, 3], 1, 3, Elem::I32),
            picks: bits(s, (0..256).map(|i| i % 64).collect(), 64, 4, Elem::I32),
            limits: bits(s, vec![1024; 32], 32, 1, Elem::I32),
            mask: bits(
                s,
                (0..4096).map(|i| i % 5 / 4).collect(),
                64,
                64,
                Elem::Bool,
            ),
            whole: bits(
                s,
                (0..4096).map(|i| 1 + i * 37 % 101).collect(),
                64,
                64,
                Elem::I32,
            ),
            rate: s.number(0.25).unwrap(),
        }
    }
}

/// One op of a session.
type Op<'a> = (
    &'static str,
    Box<dyn Fn(&mut Session<Card<'_>>) -> Made + 'a>,
);

/// The bits of `t`, whatever holds them.
fn bits(s: &mut Session<Card<'_>>, t: &DramTensor) -> Vec<u32> {
    match t.elem {
        Elem::BF16 => {
            let wide = s.bf16_to_f32(&t.as_bf16().unwrap()).unwrap();
            s.download_bits(&wide).unwrap()
        }
        Elem::Packed(_) => {
            let wide = s.bfp_to_f32(&t.as_bfp().unwrap()).unwrap();
            s.download_bits(&wide).unwrap()
        }
        _ => s.download_bits(t).unwrap(),
    }
}

const HOW: (SrcRoute, Fidelity) = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);

fn apply(kind: SfpuOp, scalar: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    }
}

macro_rules! ops {
    ($($what:literal: |$s:ident| $made:expr),* $(,)?) => {
        vec![$(($what, Box::new(move |$s: &mut Session<Card<'_>>| -> Made { Ok(vec![$made]) }))),*]
    };
}

fn arithmetic(x: &Of) -> Vec<Op<'_>> {
    let [a, b] = &x.square;
    ops![
        "a sum": |s| s.eltwise(apply(kind::ADD, 0.0), a, Some(b))?,
        "a sum of rows and one": |s| s.eltwise(apply(kind::ADD, 0.0), &x.rows, Some(&x.row))?,
        "a scaling": |s| s.eltwise(apply(kind::MUL_SCALAR, 0.25), &x.ragged, None)?,
        "a scaling by a number read": |s| s.eltwise_with_number(
            kind::MUL_SCALAR, BlockOperand::whole(&x.ragged), &x.rate, None)?,
        "a quotient of integers": |s| s.eltwise(apply(kind_sfpu::INT_DIV, 0.0), &x.whole, Some(&x.whole))?,
        "a power": |s| s.pow(a, PowExponent::Scalar(1.5))?,
        "a product on the Matrix Unit": |s| s.matrix_eltwise(
            MatrixEltwiseOp::Mul, a, b, SrcPrecision::Tf32, Fidelity::HiFi4)?,
        "a matrix product": |s| s.matmul_dram(a, b, HOW, BUDGET)?,
        "a product of one row": |s| s.matmul_dram(&x.three, &x.ragged, HOW, BUDGET)?,
        "a product over a long K": |s| s.matmul_dram(&x.rows, Operand::transposed(&x.rows), HOW, BUDGET)?,
        "rotary positions": |s| {
            let of = BlockOperand::whole;
            s.rope(of(a), of(b), of(b), 64)?
        },
    ]
}

fn over_rows(x: &Of) -> Vec<Op<'_>> {
    ops![
        "a sum over columns": |s| s.reduce(&x.rows, ReduceOp::Sum, Axis::Cols)?,
        "a maximum over rows": |s| s.reduce(&x.tall, ReduceOp::Max, Axis::Rows)?,
        "a sum over rows": |s| s.sum_rows(&x.tall)?,
        "a sum over split columns": |s| s.reduce_in(&x.long, ReduceOp::Sum, Axis::Cols, None, true)?,
        "a sum of products": |s| s.sum_products_rows(&x.tall, &x.column)?,
        "sums of products": |s| s.sum_products_columns(&x.tall, &x.tall)?,
        "a scan": |s| s.scan(&x.tall, ScanOp::Sum)?,
        "a split statistic": |s| s.rms(&x.long, 1e-5)?,
        "a norm": |s| s.rms_norm(&x.rows, Some(&x.gamma), 1e-5)?,
        "a norm of one row": |s| s.rms_norm(&x.row, Some(&x.gamma), 1e-5)?,
        "a norm of groups": |s| s.rms_norm_grouped_as(&x.rows, None, 256, 1e-5, Elem::F32)?,
        "a clip": |s| s.l2_clip(&x.rows, 1e-6, 1.0, 1.0)?,
        "a sum and its norm": |s| {
            let (y, _) = s.sum_norm_add([&x.rows, &x.rows], (&x.scale, 1e-5), &x.rows, None)?;
            y
        },
        "a softmax": |s| s.softmax_short(&x.ragged, Some(0.5))?,
        "a masked softmax": |s| s.softmax_rows(&x.square[0], &x.mask, 0.125)?,
        "an average pool": |s| s.fpu_pool_block(&x.block, PoolOp::Mean)?,
    ]
}

fn choices(x: &Of) -> Vec<Op<'_>> {
    let spec = Spec {
        elem: Elem::F32,
        n: 32,
        descending: true,
        indices: false,
    };
    ops![
        "an argmax": |s| s.argmax_row(&x.rows)?,
        "a top-k": |s| s.top_k_ids(&x.rows, 4)?,
        "a top-k's pairs": |s| s.top_k_pairs(&x.rows, false)?,
        "a top-k's candidates": |s| s.top_k_candidates(&x.rows)?,
        "a wide top-k": |s| s.wide_top_k_ids(&x.rows, &x.limits, 32, 9)?,
        "all but the best": |s| s.leave_out(&x.rows, &x.limits, 32)?,
        "a sort": |s| s.sort_planes(&x.rows, spec)?.keys,
        "picks normalised": |s| s.pick_normalize(&x.square[0], &x.picks, Some(1e-6), Some(2.0))?,
        "rows picked and added": |s| s.select_add_rows(&x.ragged, &x.ids, &x.three)?,
        "uniforms": |s| s.random_uniform([64, 64], 7, 0.0, 1.0)?,
        "normals": |s| s.random_normal([64, 64], 7, 0.0, 1.0)?,
        "chances": |s| s.random_bernoulli([64, 64], 7, 0.5, false)?,
        "random integers": |s| s.random_int_range([64, 64], 7, 0, 9)?,
    ]
}

fn storage(x: &Of) -> Vec<Op<'_>> {
    let stored: Vec<Op<'_>> = ops![
        "a transpose in Src": |s| s.transpose_src_block(&x.block, SrcRoute::Tf32FromFp32)?,
        "a tensor stored as BFP8": |s| s.store_bfp(&x.square[0], BfpFormat::Bfp8)?,
    ];
    // The simulator has neither the L1 mover nor a BF16 pack, and lays rows dense without a kernel.
    #[cfg(not(feature = "silicon"))]
    let on_card: Vec<Op<'_>> = vec![];
    #[cfg(feature = "silicon")]
    let on_card: Vec<Op<'_>> = ops![
        "a copy by the L1 mover": |s| s.copy_xmov(&x.ragged)?,
        "rows picked from a dense copy": |s| {
            let dense = s.dense_rows(&x.tall)?;
            s.select_dense(&dense, &x.ids)?
        },
        "a tensor stored as BF16": |s| s.store_bf16(&x.square[0])?,
        "BF16 widened": |s| {
            let stored = s.store_bf16(&x.square[0])?;
            s.widen_bf16(&stored)?
        },
    ];
    stored.into_iter().chain(on_card).collect()
}

fn check(ops: fn(&Of) -> Vec<Op<'_>>) {
    with_session(|s| {
        let of = Of::new(s);
        for (what, op) in &ops(&of) {
            let op = |s: &mut Session<_>| op(s).unwrap_or_else(|e| panic!("{what}: {e}"));
            let once: Vec<_> = op(s).iter().map(|t| bits(s, t)).collect();
            let kept: Vec<_> = runs_again(s, what, op).iter().map(|t| bits(s, t)).collect();
            assert!(kept == once, "{what}: other bits from its kept programs");
            let seen = stored_again(s, op);
            println!("{what}: {seen} programs stored again once forgotten");
            assert!(seen > 0, "{what}: its programs built again go unseen");
        }
    });
}

#[test]
fn arithmetic_builds_its_programs_once() {
    check(arithmetic);
}

#[test]
fn reductions_and_norms_build_their_programs_once() {
    check(over_rows);
}

#[test]
fn choices_and_random_numbers_build_their_programs_once() {
    check(choices);
}

#[test]
fn storage_forms_build_their_programs_once() {
    check(storage);
}

/// A number the caller changes makes other math programs and no others: the kernel's unpack and pack
/// programs go by what they depend on.
#[test]
fn a_seed_changes_one_program_of_a_kernel() {
    with_session(|s| {
        let draw = |s: &mut Session<_>, base| s.random_int_words([32, 32], base).unwrap();
        let one = draw(s, 1);
        let one = bits(s, &one);
        let seen = tt_kernels::session::rebuilt_programs();
        let other = draw(s, 2);
        assert!(bits(s, &other) != one, "another seed's words");
        assert_eq!(tt_kernels::session::rebuilt_programs(), seen);
    });
}
