//! Every SFPU program this module can build, pinned (`golden/sfpu_programs.txt`).
//!
//! One line an operation: what the tables say of it (element types, accuracy, operands, broadcasts, row limits),
//! then a hash of its programs in each way they are built -- whole tiles, fewer rows, rounded to BF16, column 0 alone,
//! exponentials of arguments known not to be positive -- over [`SCALARS`] and every broadcast, a hash of its three
//! roles, and a hash of what the interpreter computes over [`SPECIAL`] crossed with itself and random bits. Then one
//! line for each of the module's other programs (reductions, scans, sorts, choices). A program change shows as the
//! lines it changes; `TT_BLESS=1` rewrites the file for one that is meant.

use std::fmt::Write as _;

use super::kernel::{self, Formats, Input, Operands, Out};
use super::op_kind::SfpuOp;
use super::ops::{self, kind_sfpu, Broadcast};
use super::reduce::{self, Axis, ReduceOp};
use super::Scope;
use super::{
    add_by_index, chain, choose, choose_ids, expand, norm, route, scan, select, softmax, solve,
    sort, topk,
};
use crate::code::{Code, Loop, LoopedRoles};
use crate::kind;
use crate::tensor::Elem;
use tt_isa::isa::Instruction;
use tt_isa::numerics::stochastic::Rounding;

/// The scalars each operation is built with: plain ones, those a program tests for (a NaN, an infinity, a signed zero,
/// a divisor past `2^100`, crossed bounds, a denormal fill) and raw integers.
const SCALARS: [[f32; 2]; 9] = [
    [0.5, 2.0],
    [0.0, 0.0],
    [-0.0, f32::INFINITY],
    [f32::NAN, 1.0],
    [2.0e35, f32::NEG_INFINITY],
    [3.0, -3.0],
    [f32::MIN_POSITIVE, f32::MAX],
    [f32::from_bits(7), f32::from_bits(1)],
    [f32::from_bits(0xffff_fff9), 0.25],
];

const BROADCASTS: [Broadcast; 4] = [
    Broadcast::None,
    Broadcast::Row,
    Broadcast::Col,
    Broadcast::Block,
];

/// Bits each operation computes on, every pair of them for one of two operands.
const SPECIAL: [u32; 32] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x0000_0001, // the least subnormal
    0x8000_0001,
    0x007f_ffff, // the greatest
    0x807f_ffff,
    0x0080_0000, // the least normal
    0x8080_0000,
    0x7f7f_ffff, // the greatest
    0xff7f_ffff,
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // quiet NaNs
    0xffc0_0001,
    0x7f80_0001, // signalling NaNs
    0xffff_ffff,
    0x3f80_0000, // 1
    0xbf80_0000,
    0x3f7f_ffff, // beside it
    0x3f80_0001,
    0x3f00_0000, // 0.5
    0xbfc0_0000, // -1.5
    0x4020_0000, // 2.5
    0x4049_0fdb, // pi
    0xc2ae_ac50, // exp's ends
    0x42b1_7218,
    0x4b00_0000, // 2^23
    0xcf00_0000, // -2^31
    0x7180_0001, // past 2^100
    0x0d80_0000, // 2^-100
    0x3a83_126f, // 0.001
    0xc479_c000, // -999
];

fn hash(words: impl IntoIterator<Item = u32>) -> u64 {
    crate::tile_op::golden::fnv(words)
}

/// One hash of several.
fn hash_of(hashes: &[u64]) -> u64 {
    hash(hashes.iter().flat_map(|&h| [h as u32, (h >> 32) as u32]))
}

/// A program's words and loops, its parts' lengths between them.
fn code_words(code: &Code) -> Vec<u32> {
    let mut words = vec![code.ins.len() as u32, code.loops.len() as u32];
    words.extend(code.ins.iter().map(|i| i.word()));
    words.extend(
        code.loops
            .iter()
            .flat_map(|l: &Loop| [l.start, l.len, l.count]),
    );
    words
}

fn plain_words(ins: &[Instruction]) -> Vec<u32> {
    code_words(&Code::plain(ins.to_vec()))
}

fn roles_words((roles, loops): LoopedRoles) -> Vec<u32> {
    let roles = roles.into_iter().zip(loops);
    roles
        .flat_map(|(ins, loops)| code_words(&Code { ins, loops }))
        .collect()
}

fn unrolled_words(roles: [Vec<Instruction>; 3]) -> Vec<u32> {
    roles.iter().flat_map(|r| plain_words(r)).collect()
}

/// What an operand kind is, then its program; one word where there is none.
fn built(program: Option<(Operands, Code)>) -> Vec<u32> {
    match program {
        None => vec![u32::MAX],
        Some((operands, code)) => {
            let mut words = vec![operands as u32];
            words.extend(code_words(&code));
            words
        }
    }
}

/// `program` over every scalar and broadcast.
fn over_scalars(program: impl Fn([f32; 2], Broadcast) -> Option<(Operands, Code)>) -> u64 {
    let cases = SCALARS
        .iter()
        .flat_map(|&s| BROADCASTS.map(|bcast| (s, bcast)));
    hash(cases.flat_map(|(s, bcast)| built(program(s, bcast))))
}

/// Two tiles, one over the other: [`SPECIAL`] by rows (or by columns, for a second operand), then random bits; each
/// datum one `elem` holds.
fn operand(elem: Elem, second: bool, seed: u32) -> Vec<f32> {
    let mut random = seed;
    let bits = (0..64usize).flat_map(|r| (0..32usize).map(move |c| (r, c)));
    bits.map(|(r, c)| {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let bits = match (r < 32, second) {
            (true, false) => SPECIAL[r],
            (true, true) => SPECIAL[c],
            (false, _) => random ^ (random >> 13),
        };
        f32::from_bits(match elem {
            Elem::Bool => (bits ^ (bits >> 16)) & 1,
            _ => bits,
        })
    })
    .collect()
}

/// What the interpreter computes, over every broadcast the operation takes and three pairs of scalars; nothing for
/// the stochastic roundings, whose draws it does not model.
fn results(kind: SfpuOp) -> u64 {
    if matches!(kind, SfpuOp::HardwareRound(_, Rounding::Stochastic)) {
        return 0;
    }
    let sig = kind.sig();
    let operands = kind.operands();
    let arity = match operands {
        Operands::Unary => 1,
        Operands::Binary | Operands::RowBroadcast | Operands::ColBroadcast => 2,
        Operands::Ternary => 3,
    };
    let elem = |i: usize| sig.inputs.get(i).copied().unwrap_or(Elem::F32);
    let mut words = Vec::new();
    for scalars in [SCALARS[0], SCALARS[4], SCALARS[8]] {
        for bcast in BROADCASTS {
            if ops::code_for(kind, scalars, bcast).is_none() {
                continue;
            }
            let row = kind == kind::ADD_ROW || bcast == Broadcast::Row;
            let mut inputs: Vec<Vec<f32>> = (0..arity)
                .map(|i| operand(elem(i), i == 1, 77 + i as u32))
                .collect();
            if row {
                inputs[1].truncate(32);
            } else if bcast == Broadcast::Col {
                inputs[1] = inputs[1].iter().skip(5).step_by(32).copied().collect();
            }
            let inputs: Vec<&[f32]> = inputs.iter().map(|x| &x[..]).collect();
            let out = ops::reference_op(kind, scalars, bcast, &inputs, 64, 32);
            words.extend(out.into_iter().map(f32::to_bits));
        }
    }
    hash(words)
}

/// `kind`'s line, called `name`.
fn operation(name: &str, kind: SfpuOp) -> String {
    let sig = kind.sig();
    let limited = (1..=32).filter(|&r| kind.row_limited_at(r)).count();
    let staged = if kind.is_staged() { " staged" } else { "" };
    let bcast = if kind.broadcasts() { " broadcasts" } else { "" };
    let rows =
        |rows: u32, bf16: bool| over_scalars(|s, b| ops::code_for_rows_as(kind, s, b, rows, bf16));
    let whole = over_scalars(|s, b| ops::code_for(kind, s, b));
    let fewer = hash_of(&[1, 3, 5, 8, 17].map(|r| rows(r, false)));
    let rounded = hash_of(&[1, 32].map(|r| rows(r, true)));
    let forced = over_scalars(|s, b| kind.code(s, b, Scope::rows(5)));
    let over = |scope: Scope| over_scalars(|s, b| ops::code_over(kind, s, b, scope));
    let col0 = hash_of(&[Scope::rows(1), Scope::TILE].map(|s| over(s.column_zero())));
    let nonpositive =
        hash_of(&[Scope::rows(1), Scope::TILE].map(|s| over(s.nonpositive_exponents())));
    let in_place = hash(SCALARS.iter().flat_map(|&s| {
        match ops::exact_in_place(kind, s, kernel::OUT_ROW, Scope::TILE) {
            None => vec![u32::MAX],
            Some(p) => plain_words(&p),
        }
    }));
    let roles = hash(
        BROADCASTS
            .iter()
            .flat_map(|&b| match ops::code_for(kind, SCALARS[0], b) {
                None => vec![u32::MAX],
                Some((operands, code)) => {
                    let layout = kernel::plan_layout(2, operands).unwrap();
                    roles_words(kernel::roles_code(&layout, operands, &code))
                }
            }),
    );
    format!(
        "{name} {:?}->{:?} {:?} Some({:?}){bcast}{staged} limited {limited}\n  whole {whole:016x} rows {fewer:016x} forced \
         {forced:016x} bf16 {rounded:016x} col0 {col0:016x} nonpositive {nonpositive:016x} in-place {in_place:016x} \
         roles {roles:016x} results {:016x}\n",
        sig.inputs,
        sig.out,
        kind.accuracy(),
        kind.operands(),
        results(kind),
    )
}

/// Chains of each operand count, one with a row sum: `(name, kind)`.
fn chains() -> Vec<(&'static str, SfpuOp)> {
    use chain::{Chain, Link, Src};
    let link = |kind, scalars, args: &[Src]| Link::new(kind, scalars, args.to_vec());
    let (a, b, c, l) = (Src::Input(0), Src::Input(1), Src::Input(2), Src::Link);
    let none = [0.0; 2];
    let chain = |inputs, links| chain::intern(Chain::new(inputs, links).unwrap()).unwrap();
    vec![
        (
            "chain exp(a s) + a",
            chain(
                1,
                vec![
                    link(kind::MUL_SCALAR, [0.5, 0.0], &[a]),
                    link(kind_sfpu::EXP, none, &[l(0)]),
                    link(kind::ADD, none, &[l(1), a]),
                ],
            ),
        ),
        (
            "chain (a - b) (a + b)",
            chain(
                2,
                vec![
                    link(kind::SUB, none, &[a, b]),
                    link(kind::ADD, none, &[a, b]),
                    link(kind::MUL, none, &[l(0), l(1)]),
                ],
            ),
        ),
        (
            "chain sum(a b) + c",
            chain(
                3,
                vec![
                    link(kind::MUL, none, &[a, b]),
                    Link::sum_rows(4, l(0)),
                    link(kind::ADD, none, &[l(1), c]),
                ],
            ),
        ),
    ]
}

/// The kernel's roles over `operands`, each run length, `B` layout and format its packer writes.
fn kernel_roles(operands: Operands) -> u64 {
    let math = Code::plain(vec![tt_isa::sfpu::nop(); 3]);
    let mut words = Vec::new();
    let mut formats = vec![Formats::FP32];
    if kernel::widened_rows(operands).is_some() {
        for input in [Input::Fp32, Input::Bf16, Input::Bfp8] {
            for out in [Out::Fp32, Out::Bf16, Out::Bf16AsFp32, Out::Bf16Unrounded] {
                formats.push(Formats { input, out });
            }
        }
    }
    for tiles in [1, 2, 6] {
        for (b_once, b_per) in [
            (false, None),
            (true, None),
            (false, Some(3)),
            (true, Some(3)),
        ] {
            let mut layout = kernel::plan_layout(tiles, operands).unwrap();
            (layout.b_once, layout.b_per) = (b_once, b_per);
            for &f in &formats {
                words.extend(roles_words(kernel::roles_code_as(
                    &layout, operands, &math, f,
                )));
                let stretches = [(math.clone(), 1), (math.clone(), tiles - 1)];
                match kernel::roles_staged(&layout, operands, &stretches, f) {
                    None => words.push(u32::MAX),
                    Some(roles) => words.extend(roles_words(roles)),
                }
            }
        }
        if operands != Operands::Ternary {
            let mut layout = kernel::plan_layout(tiles, operands).unwrap();
            layout.c_at = Some(layout.out_at + 0x8000);
            let checked =
                kernel::roles_code_validated(&layout, operands, &math, true, Formats::FP32);
            words.extend(roles_words(checked));
        }
    }
    hash(words)
}

/// The reductions' programs and roles.
fn reductions(line: &mut impl FnMut(String, Vec<u32>)) {
    let all = [
        ReduceOp::Sum,
        ReduceOp::Max,
        ReduceOp::Prod,
        ReduceOp::All,
        ReduceOp::Any,
        ReduceOp::BitOr,
        ReduceOp::SumI32,
        ReduceOp::ProdI32,
        ReduceOp::MinI32,
        ReduceOp::MaxI32,
    ];
    for op in all {
        for axis in [Axis::Rows, Axis::Cols] {
            let mut words = Vec::new();
            for valid in [None, Some(1), Some(17), Some(32)] {
                for first in [true, false] {
                    words.extend(plain_words(&reduce::accumulate(op, axis, first, valid)));
                }
            }
            words.extend(plain_words(&reduce::finish(op, axis)));
            for per in [1, 2, 3, 5] {
                let (inputs, finish) = reduce::math_programs(op, axis, per, 7);
                let layout = reduce::plan_layout(2, per).unwrap();
                words.extend(roles_words(reduce::roles_code(&layout, &inputs, &finish)));
                words.extend(unrolled_words(reduce::roles(&layout, &inputs, &finish)));
            }
            let chunks = reduce::plan_chunk_layout(2).unwrap();
            for (prior, last) in [(false, false), (true, false), (true, true)] {
                let tiles = reduce::ROW_CHUNK;
                let roles = reduce::continuation_roles(
                    &chunks,
                    reduce::Chunk {
                        op,
                        axis,
                        prior,
                        tiles,
                        valid: 9,
                        last,
                    },
                );
                words.extend(roles_words(roles));
            }
            line(format!("reduce {op:?} {axis:?}"), words);
        }
        let mut words = Vec::new();
        for rows in [1, 5, 32] {
            words.extend(plain_words(&reduce::finish_rows(op, Axis::Cols, rows)));
            let (inputs, finish) = reduce::math_programs_rows(op, 3, 32, rows);
            words.extend(inputs.iter().chain([&finish]).flat_map(|p| plain_words(p)));
        }
        line(format!("reduce {op:?} rows"), words);
    }
    let mut words = Vec::new();
    for first in [true, false] {
        for rows in [1, 9, 32] {
            words.extend(plain_words(&reduce::accumulate_squares(first, None, rows)));
            words.extend(plain_words(&reduce::accumulate_squares(
                first,
                Some(5),
                rows,
            )));
            words.extend(plain_words(&reduce::accumulate_rows(first, rows)));
            words.extend(plain_words(&reduce::accumulate_in_order(first, rows)));
            words.extend(plain_words(&reduce::accumulate_squares_in_order(
                first, rows,
            )));
        }
    }
    line("reduce squares and rows".into(), words);
    let mut words = Vec::new();
    for (first, last) in [(true, false), (false, false), (false, true), (true, true)] {
        for column in [0, 1, 6, 17, 31] {
            for valid in [3, 32] {
                let p = reduce::accumulate_products_of_column(first, last, valid, column, None);
                words.extend(plain_words(&p));
            }
        }
    }
    let kq = 4;
    let req = std::sync::Arc::new(reduce::products_lanes_requirements(kq, 8));
    let plan = req.plan(crate::l1::arena()).unwrap();
    let layout = reduce::ProductsLayout::placed(kq, &crate::l1::Placed::new(req, plan, 0));
    let tiles: Vec<[u32; 2]> = (0..kq as u32)
        .map(|n| [layout.w_at[0] + n * 0x1100, layout.x_at[0] + n * 0x1100])
        .collect();
    let finish = reduce::finish(ReduceOp::Sum, Axis::Rows);
    let (runs, order) = reduce::lane_runs(&[3, 4, 5, 6, 7]);
    words.extend(order);
    for (prior, rows, rt) in [(false, 0..4, 4), (true, 2..6, 9), (true, 5..9, 9)] {
        let slots = layout.prior_at[0];
        let lanes = reduce::roles_products_lanes(
            &layout,
            reduce::LanesChunk {
                half: 0,
                prior,
                tiles: &tiles,
                rows,
                rt,
                valid: 9,
                fault: None,
            },
            &runs,
            slots,
            &finish,
        );
        words.extend(roles_words(lanes));
    }
    let inputs: Vec<Vec<Instruction>> = (0..4)
        .map(|n| reduce::accumulate_products_in_order(n == 0, n == 3, 32))
        .collect();
    let roles = reduce::roles_products(&layout, 0, None, &tiles, layout.out_at, &inputs, &finish);
    words.extend(roles_words(roles));
    line("reduce products".into(), words);
}

/// The programs that are no element-wise operation's.
fn others(line: &mut impl FnMut(String, Vec<u32>)) {
    for operands in [
        Operands::Unary,
        Operands::Binary,
        Operands::RowBroadcast,
        Operands::ColBroadcast,
        Operands::Ternary,
    ] {
        let h = kernel_roles(operands);
        line(
            format!("kernel {operands:?}"),
            vec![h as u32, (h >> 32) as u32],
        );
    }
    reductions(line);

    let mut words = Vec::new();
    for first in [true, false] {
        words.extend(code_words(&softmax::scale_mask_max(0.125, first)));
        words.extend(code_words(&softmax::sub_exp_sum(first)));
        words.extend(code_words(&softmax::sub_exp_sum_out(first)));
    }
    words.extend(code_words(&softmax::sub_exp_div()));
    words.extend(code_words(&softmax::div_by_sum()));
    words.extend(plain_words(&softmax::statistics(&[
        softmax::MAX_ROW,
        softmax::SUM_ROW,
    ])));
    for of in [softmax::Statistic::Max, softmax::Statistic::Sum] {
        words.extend(plain_words(&softmax::finish(of)));
    }
    line("softmax".into(), words);

    let mut words = Vec::new();
    let clip = norm::Statistic::L2Clip {
        eps: 1e-6,
        scale: 0.5,
        cap: 1.0,
    };
    for rows in [1, 32] {
        for stat in [norm::Statistic::Rms { eps: 1e-5 }, clip] {
            words.extend(plain_words(&norm::statistic_of(100, stat, rows)));
            let (inputs, finish) = norm::math_of(3, 9, stat, rows);
            words.extend(inputs.iter().chain([&finish]).flat_map(|p| plain_words(p)));
            let (inputs, finish) = norm::math_of_parts(3, 4096, stat, rows);
            words.extend(inputs.iter().chain([&finish]).flat_map(|p| plain_words(p)));
        }
    }
    line("norm".into(), words);

    let inverse = norm::Statistic::InverseRms { eps: 1e-5 };
    let words = [1, 32].map(|rows| plain_words(&norm::statistic_of(100, inverse, rows)));
    line("norm by reciprocal".into(), words.concat());

    for op in [
        scan::ScanOp::Sum,
        scan::ScanOp::Prod,
        scan::ScanOp::Min,
        scan::ScanOp::Max,
        scan::ScanOp::MinNan,
        scan::ScanOp::MaxNan,
        scan::ScanOp::ISum,
        scan::ScanOp::IProd,
        scan::ScanOp::IMin,
        scan::ScanOp::IMax,
    ] {
        let words = [true, false].map(|first| plain_words(&scan::program(op, first)));
        line(format!("scan {op:?}"), words.concat());
    }

    let mut words = Vec::new();
    for rows in [1, 6, 32] {
        for p in [
            select::prologue_rows(64, rows),
            select::accumulate_rows(32, rows),
            select::accumulate_rows(9, rows),
            select::fold_rows(rows),
            select::choice_prologue_rows(rows),
            select::combine_rows(rows),
            select::partial_out_rows(rows),
            select::fold_index_rows(rows),
            select::index_out_rows(rows),
        ] {
            words.extend(plain_words(&p));
        }
    }
    for p in [
        select::prologue(64),
        select::accumulate(9),
        select::fold(),
        select::choice_prologue(),
        select::combine(),
        select::partial_out(),
        select::index_out(),
    ] {
        words.extend(plain_words(&p));
    }
    let layout = reduce::plan_layout(1, 3).unwrap();
    let nop = [tt_isa::sfpu::nop()];
    words.extend(roles_words(select::roles(&layout, 3, &nop, &nop, &nop)));
    line("select".into(), words);

    let mut words = Vec::new();
    for (g, k) in [(0, 1), (3, 5), (7, 16)] {
        for p in [
            topk::prologue(32, k),
            topk::accumulate(g, 32, k),
            topk::accumulate(g, 9, k),
            topk::accumulate_pairs(g, k),
        ] {
            words.extend(plain_words(&p));
        }
        words.extend(code_words(&topk::partial_finish(g, k)));
        let finish = topk::finish(g, k);
        words.extend(code_words(&finish));
        let outs = [kernel::OUT_ROW];
        words.extend(roles_words(topk::roles(
            &layout, 3, &nop, &nop, &finish, &outs,
        )));
    }
    line("topk".into(), words);

    for (elem, descending, indices) in [
        (Elem::F32, false, false),
        (Elem::F32, true, true),
        (Elem::I32, false, true),
        (Elem::I32, true, false),
    ] {
        let spec = sort::Spec {
            elem,
            n: 71,
            descending,
            indices,
        };
        let mut words = Vec::new();
        for pass in sort::schedule(&spec) {
            let (inputs, outputs) = sort::tiles_io(&spec, pass.kernel());
            let math = sort::program(spec, pass.kernel()).unwrap();
            let layout = sort::plan_layout(inputs, outputs).unwrap();
            words.extend(unrolled_words(sort::roles(&layout, inputs, outputs, &math)));
        }
        line(
            format!("sort {elem:?} descending {descending} indices {indices}"),
            words,
        );
    }

    let mut words = Vec::new();
    for (cols, k) in [(32, 1), (1000, 17), (6 * 1024, 2047)] {
        words.extend(code_words(&choose::math(cols, k, 2)));
        let layout = choose::plan_layout_in(choose::tiles(cols), crate::l1::arena()).unwrap();
        words.extend(roles_words(choose::roles(&layout, cols, k, 2)));
        for (scores, last) in [(true, false), (true, true), (false, false), (false, true)] {
            let node = choose_ids::Node {
                places: cols.next_multiple_of(512),
                k,
                scores,
                last,
            };
            let layout = choose_ids::plan_layout_in(node, crate::l1::arena()).unwrap();
            words.extend(roles_words(choose_ids::roles(&layout, node)));
        }
    }
    line("choose".into(), words);

    let mut words = Vec::new();
    for block in expand::BLOCKS {
        words.extend(code_words(&expand::counts(block)));
        for (col, n) in [(0, 0), (17, 1), (31, 3)] {
            words.extend(code_words(&expand::word(block, col, n)));
        }
    }
    line("expand".into(), words);

    let mut words = Vec::new();
    for (k, experts) in [(1, 1), (8, 128), (8, 256)] {
        words.extend(code_words(&route::count(k, experts)));
        words.extend(code_words(&route::starts(experts)));
        words.extend(code_words(&route::slots(k, experts, 8191)));
    }
    line("route".into(), words);

    let mut words = plain_words(&super::candidates::prologue(5));
    for last in [None, Some(9)] {
        words.extend(plain_words(&super::candidates::accumulate(last, 65)));
    }
    words.extend(plain_words(&super::candidates::finish()));
    line("candidates".into(), words);

    line("solve, held".into(), plain_words(&solve::hold()));
    line("solve, a tile".into(), plain_words(&solve::tile()));

    line(
        "add by index".into(),
        plain_words(&add_by_index::program(super::add_by_index::N)),
    );

    let mut words = Vec::new();
    for divisor in [ops::rem::Divisor::Tile, ops::rem::Divisor::Scalar(-1.5)] {
        for variant in [
            ops::rem::Variant::Exact,
            ops::rem::Variant::TruncReduction,
            ops::rem::Variant::NoCorrection,
            ops::rem::Variant::Swapped,
        ] {
            words.extend(code_words(&ops::rem::code(variant, divisor, Scope::TILE)));
        }
    }
    line("remainder's controls".into(), words);
}

/// The record's text.
fn record() -> String {
    let each = SfpuOp::ALL.iter().map(|&op| (format!("{op:#x}"), op));
    let chains = chains().into_iter();
    let chains = chains.map(|(name, kind)| (name.to_string(), kind));
    let named: Vec<(String, SfpuOp)> = each.chain(chains).collect();

    // An operation a thread at a time: the interpreter is most of the work.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(vec![String::new(); named.len()]);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((name, kind)) = named.get(n) else {
                    return;
                };
                let line = operation(name, *kind);
                lines.lock().unwrap()[n] = line;
            });
        }
    });
    let mut out = lines.into_inner().unwrap().concat();
    others(&mut |name, words| writeln!(out, "{name} {:016x}", hash(words)).unwrap());
    out
}

#[test]
fn every_program_is_the_pinned_one() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("golden/sfpu_programs.txt");
    let built = record();
    if std::env::var_os("TT_BLESS").is_some() {
        std::fs::write(&path, &built).unwrap();
    }
    let pinned = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("{} is missing: bless it with TT_BLESS=1", path.display()));
    for (p, b) in pinned.lines().zip(built.lines()) {
        assert_eq!(p, b, "pinned, then built");
    }
    assert_eq!(pinned.lines().count(), built.lines().count());
}
