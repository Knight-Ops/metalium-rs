//! What lies between two products of a decoder with sandwich norms, or any stream of wide rows: the
//! parts of a row-parallel product summed, the sum normed, scaled and added to the stream, and the
//! new stream normed and scaled for the next product
//! ([`crate::session::Session::sum_norm_add`]).
//!
//! `s = a + b`, `y = x + (s / rms(s)) g`, and, for the next product, `n = (y / rms(y)) h`. Rows
//! wider than one job takes hold their statistic apart (`sfpu::norm::splits`); composed, that is
//! seven ops whose every intermediate crosses GDDR, some of them twice. Here each pass over a row
//! computes everything it can of the tiles it holds:
//!
//! 1. [`sum()`]: `s`, and the sums of its squares, a part of a row a job.
//! 2. [`inverse()`]: `1 / rms(s)`, a row's in every column of one tile.
//! 3. [`scaled_add()`]: `y`, and the sums of its squares.
//! 4. [`inverse()`] of those.
//! 5. `n`, by [`scaled()`].
//!
//! **A run** of a pass is one kernel over a part's tiles (`sfpu::kernel::roles_staged`): the
//! statistic, unpacked first, stays in `Dst` ([`HELD`]) for all of them, and so does the running
//! sum of squares ([`SQUARES`]), packed last. The scales are tiles, every row the same, so nothing
//! is broadcast.
//!
//! **Contract.** The performance contract (ADR 0008): deterministic, and not bit for bit the ops
//! composed. The norm multiplies by the statistic's reciprocal where the composition divides by it,
//! the parts of a row are this module's ([`part_tiles`], a function of the shape alone), and a BF16
//! result is rounded to nearest with ties away from zero. [`reference`] predicts every bit.

use std::sync::Arc;

use tt_isa::dataflow::Action;
use tt_isa::dm::{self, credit_word, op, record, TILE_SLOT};
use tt_isa::isa::Instruction;

use crate::code::Code;
use crate::l1::{Placed, Requirements};
use crate::sfpu::kernel::{
    self as sk, Formats, Input, Operands, Out, A_ROW, B_ROW, C_ROW, OUT_ROW,
};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::reduce::{self, row_offsets};
use crate::sfpu::{self, Format, LReg, LoopPolicy, Program};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, Work};
use crate::tile_op::multicast::transfer;

/// `Dst` rows of a run's sum of squares and of the tile it keeps: no operand is unpacked there.
const SQUARES: u32 = 320;
const HELD: u32 = 384;

/// The units [`part_tiles`] shares a stream between: a whole card's. A constant, as the parts are
/// part of the result.
const UNITS: usize = 120;

/// The tiles of a row one job squares and sums, for `rows` rows of `cols` columns: of the parts one
/// op of [`UNITS`] units can take ([`linked`]), those that leave a unit least to do, a tile costing
/// some 2.5 us in its three passes and a part 0.4 in the hub's two sums of them. Where none can, the
/// parts that leave the busiest unit least to do in a pass, a run costing two tiles more than it
/// has, and a part half a tile in the sum over parts.
pub fn part_tiles(rows: usize, cols: usize) -> usize {
    let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
    let cost = |n: usize| {
        let parts = ct.div_ceil(n);
        if let Some(groups) = deal(rt, parts, UNITS) {
            return (0, 25 * n * rt.div_ceil(groups.len()) + 4 * parts);
        }
        let passes = 2 * (rt * parts).div_ceil(UNITS) * (n + 2) + rt.div_ceil(UNITS) * parts;
        (1, passes)
    };
    (1..=norm::PART_TILES)
        .filter(|n| ct.div_ceil(*n) <= norm::MAX_TILES)
        .min_by_key(|&n| (cost(n), std::cmp::Reverse(n)))
        .unwrap_or(norm::PART_TILES)
}

/// Whether rows of `cols` columns can go this way: whole tiles, in no more parts than one job sums.
pub fn takes(cols: usize) -> bool {
    cols > 0 && cols % 32 == 0 && (cols / 32).div_ceil(norm::PART_TILES) <= norm::MAX_TILES
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("a stream's sum and norm: {what}"))
}

/// How a sum's two parts, both of `elem`, are read ([`Formats`]).
fn parts_input(elem: Elem) -> Result<Input> {
    match elem {
        Elem::F32 => Ok(Input::Fp32),
        Elem::BF16 => Ok(Input::Bf16),
        Elem::BFP8 => Ok(Input::Bfp8),
        _ => Err(error(format!("parts of {elem:?}"))),
    }
}

/// The reads of a part's tiles `at..at + n` into slots from `to` on. A BFP tensor's slots are none
/// a record names (`TensorRef::slot`): its tiles are read an entry each.
pub(crate) fn part_reads(t: &DramTensor, at: usize, n: usize, to: u64) -> Entries {
    if t.elem != Elem::BFP8 {
        let r = t.tensor_ref().encode();
        let ct = t.grid()[1] as u32;
        let head = [
            record::READ_RUN,
            at as u32,
            n as u32,
            to as u32,
            0,
            ct,
            0,
            0,
        ];
        return vec![head, r[0], r[1]];
    }
    let read = |k: usize| {
        let tile = t.placement.slot(at + k);
        [
            op::READ,
            tile.channel().index() as u32,
            k as u32 % tt_isa::dram::PORTS as u32,
            tile.offset() as u32,
            (to + k as u64 * TILE_SLOT) as u32,
            tile.len() as u32,
            0,
            0,
        ]
    };
    (0..n).map(read).collect()
}

/// `body` over the row groups of a tile that hold its first `rows` rows.
fn program(rows: u32, body: impl Fn(&mut Program, u32)) -> Code {
    sfpu::with_rows(rows, || {
        let mut p = Program::new();
        p.for_each_row_group(64, body);
        p.finish_code()
    })
}

/// `L` squared and added to the run's sum.
fn square(p: &mut Program, x: LReg, first: bool, o: u32) {
    if first {
        p.mul(x, x, LReg::L7);
    } else {
        p.load(LReg::L6, Format::Fp32, SQUARES + o);
        p.mad(x, x, LReg::L6, LReg::L7);
    }
    p.store(LReg::L7, Format::Fp32, SQUARES + o);
}

/// `OUT = A + B`, squared into the run's sum.
fn sum_code(rows: u32, first: bool) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        square(p, LReg::L2, first, o);
    })
}

/// The first tile of a run, kept.
fn hold_code(rows: u32) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.store(LReg::L0, Format::Fp32, HELD + o);
    })
}

/// The run's sum of squares as its last result.
fn squares_code(rows: u32) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, SQUARES + o);
        p.store(LReg::L0, Format::Fp32, OUT_ROW + o);
    })
}

/// `OUT = A held B + C`, squared into the run's sum where it has one (`Some(first)`).
fn add_code(rows: u32, squares: Option<bool>) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, HELD + o);
        p.load(LReg::L2, Format::Fp32, B_ROW + o);
        p.load(LReg::L3, Format::Fp32, C_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L4);
        p.mad(LReg::L4, LReg::L2, LReg::L3, LReg::L5);
        p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
        if let Some(first) = squares {
            square(p, LReg::L5, first, o);
        }
    })
}

/// `OUT = A held B`, rounded to BF16 where `bf16`: half a unit of its last place added to the
/// magnitude, the rest cut.
fn scale_code(rows: u32, bf16: bool) -> Code {
    let mut constants = Program::new();
    constants.loadi_bits(LReg::L6, 0x8000);
    constants.loadi_bits(LReg::L7, 0xffff_0000);
    let body = program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, HELD + o);
        p.load(LReg::L2, Format::Fp32, B_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L3);
        p.mul(LReg::L3, LReg::L2, LReg::L4);
        if bf16 {
            p.iadd(LReg::L6, LReg::L4);
            p.and(LReg::L4, LReg::L7, LReg::L4);
        }
        p.store(LReg::L4, Format::Int32, OUT_ROW + o);
    });
    match bf16 {
        true => constants.finish_code().then(body),
        false => body,
    }
}

/// A row's `1 / sqrt(mean + eps)` from its `parts` parts' sums of squares, in every column.
fn inverse_code(
    parts: usize,
    cols: usize,
    eps: f32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let (sums, fin) = norm::math_of_parts(parts, cols, Statistic::Rms { eps }, rows);
    (sums, with_reciprocal(fin, rows))
}

/// `fin`, a statistic's last program, then the statistic's reciprocal in its place.
fn with_reciprocal(mut fin: Vec<Instruction>, rows: u32) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L6, f32::MAX.to_bits());
    // A group's four stores of a statistic hold the same lanes: one is read.
    for left in row_offsets(rows).into_iter().filter(|o| o & 18 == 0) {
        p.load(LReg::L0, Format::Fp32, OUT_ROW + left);
        p.recip(LReg::L0, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        for a in [left, left | 2, left | 16, left | 18] {
            p.store(LReg::L2, Format::Fp32, OUT_ROW + a);
        }
    }
    fin.extend(p.finish());
    fin
}

/// Tensor rows of half a tile, its two faces side by side, and their bytes.
const HALF_ROWS: u32 = 16;
const HALF_BYTES: u64 = 2048;

/// [`inverse_code`] of `rows` rows, [`HALF_ROWS`] at most, whose parts' sums lie two a tile, the
/// second part's in the tile's lower half: the same additions in the same order, so its bits.
fn inverse_code_halves(
    parts: usize,
    cols: usize,
    eps: f32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    assert!(rows <= HALF_ROWS, "{rows} rows of half a tile");
    let add = |tile: usize| {
        let both = 2 * tile + 1 < parts;
        let code = program(rows, |p, o| {
            p.load(LReg::L1, Format::Fp32, A_ROW + o);
            if tile > 0 {
                p.load(LReg::L0, Format::Fp32, OUT_ROW + o);
                p.add(LReg::L1, LReg::L0, LReg::L1);
            }
            if both {
                p.load(LReg::L0, Format::Fp32, A_ROW + 32 + o);
                p.add(LReg::L0, LReg::L1, LReg::L1);
            }
            p.store(LReg::L1, Format::Fp32, OUT_ROW + o);
        });
        code.expand()
    };
    let sums = (0..parts.div_ceil(2)).map(add).collect();
    let (_, fin) = norm::math_of_parts(0, cols, Statistic::Rms { eps }, rows);
    (sums, with_reciprocal(fin, rows))
}

/// What a pass makes of a run's tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Pass {
    Sum,
    Add { squares: bool },
    Scale { bf16: bool },
}

impl Pass {
    /// Whether a run's first tile is the statistic, kept, and its last the sum of squares.
    fn ends(self) -> [bool; 2] {
        match self {
            Pass::Sum => [false, true],
            Pass::Add { squares } => [true, squares],
            Pass::Scale { .. } => [true, false],
        }
    }

    fn operands(self) -> Operands {
        match self {
            Pass::Add { .. } => Operands::Ternary,
            Pass::Sum | Pass::Scale { .. } => Operands::Binary,
        }
    }

    /// The programs of a run of `tiles` tiles of `rows` rows.
    fn math(self, tiles: usize, rows: u32) -> Vec<(Code, usize)> {
        match self {
            Pass::Sum => vec![
                (sum_code(rows, true), 1),
                (sum_code(rows, false), tiles - 1),
                (squares_code(rows), 1),
            ],
            Pass::Add { squares: true } => vec![
                (hold_code(rows), 1),
                (add_code(rows, Some(true)), 1),
                (add_code(rows, Some(false)), tiles - 1),
                (squares_code(rows), 1),
            ],
            Pass::Add { squares: false } => {
                vec![(hold_code(rows), 1), (add_code(rows, None), tiles)]
            }
            Pass::Scale { bf16 } => {
                vec![(hold_code(rows), 1), (scale_code(rows, bf16), tiles)]
            }
        }
    }
}

/// The parts of a stream's rows: `[tile row, first column tile, tiles]` each, a row's together.
fn runs(rows: usize, cols: usize) -> (Vec<[usize; 3]>, usize) {
    let (rt, ct, n) = (rows.div_ceil(32), cols / 32, part_tiles(rows, cols));
    let parts = ct.div_ceil(n);
    let runs = (0..rt * parts)
        .map(|j| [j / parts, j % parts * n, n.min(ct - j % parts * n)])
        .collect();
    (runs, parts)
}

/// Columns of the sums of squares of `rows` rows of `cols` columns.
pub fn squares_cols(rows: usize, cols: usize) -> usize {
    32 * (cols / 32).div_ceil(part_tiles(rows, cols))
}

/// A pass's role programs and their repeats, as a kernel step holds them.
type Made = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);

/// A list's entries.
type Entries = Vec<[u32; 8]>;

/// `pass` over the stream's parts, a job each: `a`, `b` and `c` its operands (`b` a scale's one tile
/// row where it is a `scale`), `held` the statistic, `out` and `squares` its results.
struct Over<'a> {
    pass: Pass,
    what: &'static str,
    a: &'a DramTensor,
    b: &'a DramTensor,
    c: Option<&'a DramTensor>,
    held: Option<&'a DramTensor>,
    squares: Option<&'a DramTensor>,
    out: Elem,
    /// Where a BF16 result of a few rows is written again stacked, for the product that reads it
    /// (`tensor::stack_rows`).
    stack: Option<&'a DramTensor>,
}

fn over(alloc: &mut DramAlloc, x: &Over<'_>) -> Result<Work> {
    let (rows, cols) = (x.a.rows, x.a.cols);
    let scaled = x.pass != Pass::Sum;
    let shape = |t: &DramTensor| [t.rows, t.cols];
    let stream = |t: &DramTensor| shape(t) == [rows, cols];
    let sound = takes(cols)
        && rows > 0
        && match scaled {
            true => shape(x.b) == [32, cols],
            false => stream(x.b),
        }
        && x.c.is_none_or(stream)
        && x.held.is_none_or(|h| shape(h) == [rows, 32])
        && x.squares
            .is_none_or(|s| shape(s) == [rows, squares_cols(rows, cols)]);
    if !sound {
        let others = [Some(x.b), x.c, x.held, x.squares].map(|t| t.map(shape));
        return Err(error(format!(
            "{} of [{rows}, {cols}] with {others:?}",
            x.what
        )));
    }
    let input = parts_input(x.a.elem)?;
    for t in [Some(x.a), Some(x.b), x.c, x.held].into_iter().flatten() {
        t.expect(x.what, x.a.elem)?;
    }
    let formats = Formats {
        input,
        out: match (x.out, tensor::bf16_result()) {
            (Elem::F32, _) => Out::Fp32,
            // Already rounded by the program.
            (Elem::BF16, Out::Bf16 | Out::Bf16Unrounded) => Out::Bf16Unrounded,
            (Elem::BF16, as_fp32) => as_fp32,
            _ => return Err(error("a result neither F32 nor BF16")),
        },
    };
    let elem = match formats.out {
        Out::Bf16Unrounded => Elem::BF16,
        _ => Elem::F32,
    };
    let operands = x.pass.operands();
    let [head, tail] = x.pass.ends().map(usize::from);
    let (runs, parts) = runs(rows, cols);
    let rt = rows.div_ceil(32);
    // A program a length of run and rows held: four at most.
    let mut made: std::collections::BTreeMap<(usize, u32), (Made, sk::Layout)> = Default::default();
    let out = DramTensor::alloc_elem(alloc, rows, cols, elem)?;
    let result = (|| {
        let mut jobs: Vec<Job> = Vec::with_capacity(runs.len());
        for (j, &[row, first, tiles]) in runs.iter().enumerate() {
            let live = (rows - 32 * row).min(32) as u32;
            if let std::collections::btree_map::Entry::Vacant(e) = made.entry((tiles, live)) {
                let layout = sk::plan_layout(head + tiles + tail, operands)
                    .map_err(|e| error(e.to_string()))?;
                // A few rows' groups are written out, and can outgrow a program's slot: then the
                // whole tile's, which compute each row the same way.
                let (roles, loops) = [live, 32]
                    .into_iter()
                    .find_map(|r| {
                        sk::roles_staged(&layout, operands, &x.pass.math(tiles, r), formats)
                    })
                    .ok_or_else(|| error(format!("{} of {tiles} tiles has no program", x.what)))?;
                e.insert(((Arc::new(roles), Arc::new(loops)), layout));
            }
            let ((roles, loops), layout) = &made[&(tiles, live)];
            let run = |t: &DramTensor, op: u32, at: usize, n: usize, slot: u64| {
                let r = t.tensor_ref().encode();
                let ct = match op {
                    record::READ_RUN => t.grid()[1] as u32,
                    _ => 0,
                };
                [
                    [op, at as u32, n as u32, slot as u32, 0, ct, 0, 0],
                    r[0],
                    r[1],
                ]
            };
            let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
            let ct = cols / 32;
            let at = row * ct + first;
            let b_at = layout.b_at.expect("two operands at least");
            let mut reads = Vec::new();
            if let Some(h) = x.held {
                reads.extend(run(h, record::READ_RUN, row, 1, layout.a_at));
            }
            reads.extend(part_reads(x.a, at, tiles, slot(layout.a_at, head)));
            let b = if scaled { first } else { at };
            reads.extend(part_reads(x.b, b, tiles, slot(b_at, head)));
            if let (Some(c), Some(c_at)) = (x.c, layout.c_at) {
                reads.extend(run(c, record::READ_RUN, at, tiles, slot(c_at, head)));
            }
            let mut writes = Vec::new();
            writes.extend(run(
                &out,
                record::WRITE_RUN,
                at,
                tiles,
                slot(layout.out_at, head),
            ));
            if let (Some(stack), Some(height)) = (x.stack, tensor::stack_height(rows)) {
                let at = slot(layout.out_at, head) + tt_isa::dm::TILE_DATA;
                let tiles = first..first + tiles;
                writes.extend(tensor::stack_writes(stack, height, tiles, at, TILE_SLOT));
            }
            if let Some(s) = x.squares {
                let from = slot(layout.out_at, head + tiles);
                writes.extend(run(s, record::WRITE_RUN, j, 1, from));
            }
            debug_assert!(j < rt * parts);
            jobs.push(vec![
                Step::List {
                    what: "stream gather",
                    entries: reads,
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: loops.clone(),
                    half: None,
                },
                Step::List {
                    what: "stream scatter",
                    entries: writes,
                },
            ]);
        }
        Ok(jobs)
    })();
    let jobs = match result {
        Ok(jobs) => jobs,
        Err(e) => {
            alloc.free(&out.placement);
            return Err(e);
        }
    };
    let reads = [Some(x.a), Some(x.b), x.c, x.held].into_iter().flatten();
    let writes = [Some(&out), x.squares, x.stack].into_iter().flatten();
    let desc = crate::graph::OpDesc::new(x.what, reads, writes);
    Ok(Work { out, jobs, desc })
}

/// `a + b`, and `squares`, the sums of its squares a part of a row.
pub fn sum(alloc: &mut DramAlloc, [a, b]: [&DramTensor; 2], squares: &DramTensor) -> Result<Work> {
    over(
        alloc,
        &Over {
            pass: Pass::Sum,
            what: "stream sum",
            a,
            b,
            c: None,
            held: None,
            squares: Some(squares),
            out: Elem::F32,
            stack: None,
        },
    )
}

/// `x + (s inverse) scale`, and `squares` of it where given.
pub fn scaled_add(
    alloc: &mut DramAlloc,
    s: &DramTensor,
    inverse: &DramTensor,
    scale: &DramTensor,
    x: &DramTensor,
    squares: Option<&DramTensor>,
) -> Result<Work> {
    over(
        alloc,
        &Over {
            pass: Pass::Add {
                squares: squares.is_some(),
            },
            what: "stream norm add",
            a: s,
            b: scale,
            c: Some(x),
            held: Some(inverse),
            squares,
            out: Elem::F32,
            stack: None,
        },
    )
}

/// `(y inverse) scale` in `out`, and in `stack` where given.
pub fn scaled(
    alloc: &mut DramAlloc,
    y: &DramTensor,
    inverse: &DramTensor,
    scale: &DramTensor,
    out: Elem,
    stack: Option<&DramTensor>,
) -> Result<Work> {
    over(
        alloc,
        &Over {
            pass: Pass::Scale {
                bf16: out == Elem::BF16,
            },
            what: "stream norm",
            a: y,
            b: scale,
            c: None,
            held: Some(inverse),
            squares: None,
            out,
            stack,
        },
    )
}

/// `1 / sqrt(mean + eps)` of each row of `cols` columns, from the sums of its squares: `[rows, 32]`,
/// a row's in every column.
pub fn inverse(alloc: &mut DramAlloc, squares: &DramTensor, cols: usize, eps: f32) -> Result<Work> {
    squares.expect("a stream's sums of squares", Elem::F32)?;
    if !takes(cols) || squares.cols != squares_cols(squares.rows, cols) {
        return Err(error(format!(
            "sums [{}, {}] of the squares of {cols} columns",
            squares.rows, squares.cols
        )));
    }
    let [rt, parts] = squares.grid();
    let out = DramTensor::alloc_elem(alloc, squares.rows, 32, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt).map(|row| [row, row * parts, parts]).collect();
    let jobs = tensor::statistic_jobs(squares, &out, &runs, |tiles, rows| {
        inverse_code(tiles, cols, eps, rows)
    });
    let jobs = match jobs {
        Ok(jobs) => jobs,
        Err(e) => {
            alloc.free(&out.placement);
            return Err(e);
        }
    };
    let desc = crate::graph::OpDesc::new("stream inverse rms", [squares], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Tile rows a unit's parts of a linked op take, at most: one of [`ready_word`]'s credit words each.
const ROWS_A_UNIT: usize = 4;

/// The credit word tile row `i` of a unit's counts its inverses in.
fn ready_word(i: usize) -> u32 {
    use crate::tile_op::reuse::{FREED, READY, READY_B};
    credit_word([READY, FREED[0], FREED[1], READY_B][i])
}

/// Hubs a norm has where the sums are sent to them: each half of a tile's rows ([`HALF_ROWS`]) its
/// own.
const HALVES: usize = 2;

/// The credit word a unit of one row learns in that the first norm's hub of `half` has started the
/// op, and the one it counts that half's inverses in: [`ready_word`]s of rows it has not.
fn half_words(half: usize) -> [u32; 2] {
    [ready_word(2 * half + 1), ready_word(2 * half)]
}

/// A rectangle of tiles by its corners ([`crate::residency::rectangles`]).
type Rect = ((u8, u8), (u8, u8));

/// `len` bytes of this unit's L1 at `from` to `to` on every tile of `rects`.
fn multicast(rects: &[Rect], to: u32, from: u32, len: u32, acks: u32) -> Vec<[u32; 8]> {
    let one = |&(s, e): &Rect| {
        let corners = dm::mcast_corners(s, e);
        [op::WRITE_L1_MCAST, corners, 0, to, from, len, acks, 0]
    };
    rects.iter().map(one).collect()
}

/// The credit words a row's hub counts its parts' sums of squares in, the first norm's and the
/// second's.
fn squares_word(norm: usize) -> u32 {
    credit_word(crate::tile_op::reuse::FREED_B[norm])
}

/// The tile rows each group of `parts` units takes, where `units` make a group at least: as many
/// groups as they make, their rows even. Unit `g parts + p` runs part `p` of group `g`'s rows.
fn deal(rows: usize, parts: usize, units: usize) -> Option<Vec<std::ops::Range<usize>>> {
    let groups = (units / parts.max(1)).min(rows);
    if parts < 2 || groups == 0 {
        return None;
    }
    let (each, over) = (rows / groups, rows % groups);
    let most = rows.div_ceil(groups);
    (most <= ROWS_A_UNIT.min(parts)).then(|| {
        let at = |g: usize| g * each + g.min(over);
        (0..groups).map(|g| at(g)..at(g + 1)).collect()
    })
}

/// The stream's sum and norms as one op ([`linked`]) to run on `units` units: its first result with
/// its jobs, and its second.
pub(crate) struct Linked {
    pub work: Work,
    pub normed: Option<DramTensor>,
    pub units: usize,
}

/// What [`linked`] reads: the parts, the first norm's scale and epsilon, the stream, and the second
/// norm's scale, epsilon and result.
pub(crate) struct Stream<'a> {
    pub parts: [&'a DramTensor; 2],
    pub scale: (&'a DramTensor, f32),
    pub x: &'a DramTensor,
    pub then: Option<(&'a DramTensor, f32, Elem)>,
    /// Where a BF16 second result of a few rows is written again stacked (`tensor::stack_rows`).
    pub stack: Option<&'a DramTensor>,
}

/// `y = x + norm(a + b) g`, and `n = norm(y) h`, as one op whose units hand each other the sums of
/// squares and the inverses: the five passes' programs over the same parts, so their bits, with what
/// stays on a unit left in its L1. `None` where a row's parts outnumber the units of `tiles`, a unit
/// would take more rows than [`ROWS_A_UNIT`], or L1 or a unit's list has no room: the passes, an op
/// each, run then.
///
/// A unit runs part `p` of each tile row `i` of its group: every row's sum, then every row's `y`,
/// then every row's `n`. A row's **hub** for a norm is one of the group's units, another each row
/// and norm:
///
/// - A part's sum of squares is packed past its tiles; RISCV NC credits the hub's
///   [`squares_word`]. The hub, once it has counted every part, copies their sums
///   ([`op::READ_L1`]), and makes the inverse. A part does not finish before that inverse reaches
///   it, so its sum is there until it is read.
/// - The hub's NC multicasts the inverse to the slot before each part's next operand, then raises
///   the row's [`ready_word`] on each: to 1 for the first norm's and 2 for the second's. Every
///   unit it writes to has started the op and is done with that slot, having sent the sum the
///   inverse is of.
///
/// **Where every group has one row** (a step's, up to two tile rows of a wide stream), a norm has two
/// hubs, one for each half of the tile's rows ([`half_words`]). A part sends each its half of the sum
/// of squares, two parts' halves a tile there, once the hub has told that it has started the op; the
/// hub makes half the inverse in a slot of its own and multicasts that. What a hub adds up is then
/// half as many tiles of half as many rows, in the same order, so the same bits.
///
/// A sum waits for nothing, a row's inverse for its sums, and its next pass for that inverse, in the
/// order each unit runs them, so the waits cannot cycle. Each unit leaves its words at zero.
///
/// **In L1**, a run of `n` tiles has two strips of `n + 2` slots. The first is the inverse, `a` and
/// then `s` in its place, and the sum of squares; then `n`. The second the inverse, `x` and then
/// `y`, and its sum of squares.
pub(crate) fn linked(
    alloc: &mut DramAlloc,
    stream: &Stream<'_>,
    tiles: &[(u8, u8)],
) -> Result<Option<Linked>> {
    let Stream {
        parts: [a, b],
        scale: (scale, eps),
        x,
        then,
        stack,
    } = *stream;
    let (rows, cols) = (x.rows, x.cols);
    let shape = |t: &DramTensor| [t.rows, t.cols];
    let scales = [Some(scale), then.map(|t| t.0)];
    let sound = takes(cols)
        && rows > 0
        && [a, b].iter().all(|t| shape(t) == [rows, cols])
        && scales.iter().flatten().all(|g| shape(g) == [32, cols]);
    if !sound {
        return Err(error(format!(
            "[{rows}, {cols}] with parts {:?} and scales {:?}",
            [a, b].map(shape),
            scales.map(|g| g.map(shape))
        )));
    }
    let input = parts_input(a.elem)?;
    b.expect("a stream's part", a.elem)?;
    for t in scales.into_iter().flatten().chain([x]) {
        t.expect("a stream", Elem::F32)?;
    }
    let (rt, ct, widest) = (rows.div_ceil(32), cols / 32, part_tiles(rows, cols));
    let parts = ct.div_ceil(widest);
    let Some(groups) = deal(rt, parts, tiles.len()) else {
        return Ok(None);
    };
    let most = groups.iter().map(|g| g.len()).max().unwrap_or(0);
    let norms = 1 + usize::from(then.is_some());
    // Each row's hubs, by the row's place in its group: one unit twice only where the rows'
    // hubs outnumber the units, their two norms' sums then in slots of their own. A row alone in its
    // group has two hubs as well: with both on one unit, its slots reached into where the product
    // after it reads its weights ahead (Muse Glimmer's step, card 0, `1798053059`: `gate|up` 351 us,
    // its units under this op reading nothing ahead).
    let hub = |norm: usize, i: usize| (norm * most + i) % parts;
    let sent = most == 1 && parts >= HALVES * norms;
    let hub_strips = if norms * most > parts { norms } else { 1 };
    // The slots of a hub's sums: two parts' halves a tile where they are sent.
    let gathered = if sent { parts.div_ceil(2) } else { parts };

    let strip = widest + 2;
    let align = tt_isa::dram::ALIGN;
    let mut req = Requirements::new(1);
    let mut scratch = |name, slots: usize| {
        req.scratch(name, slots as u64 * TILE_SLOT, align, 0..1);
    };
    scratch("stream sums", most * strip);
    scratch("stream results", most * strip);
    scratch("stream scale", strip);
    if then.is_some() {
        scratch("stream next scale", strip);
    }
    // The second part waits where the row's stream comes later. A unit reads its first row's stream
    // once its last but one sum is done (two chunks deep): a unit of one row reads it under that
    // row's sum, so where any unit has one row, the first's second part is apart.
    let apart = groups.iter().any(|g| g.len() == 1);
    if apart {
        scratch("stream second part", strip);
    }
    scratch("stream squares", hub_strips * gathered);
    if sent {
        scratch("stream inverse", 1);
    }
    req.semaphore("stream unpacked", 0, 0..1);
    req.semaphore("stream free", 1, 0..1);
    req.semaphore("stream computed", 0, 0..1);
    req.semaphore("stream packed", 1, 0..1);
    let req = Arc::new(req);
    let Ok(plan) = req.plan(crate::l1::arena()) else {
        return Ok(None);
    };
    let l1 = Placed::new(req, plan, 0);
    let init = l1.semaphore_init();
    let sems = sk::SfpuSemaphores {
        unpacked: l1.semaphore("stream unpacked"),
        computed: l1.semaphore("stream computed"),
        free: l1.semaphore("stream free"),
    };
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let sums_at = |i: usize| slot(l1.addr("stream sums"), i * strip);
    let results_at = |i: usize| slot(l1.addr("stream results"), i * strip);
    let scale_at = l1.addr("stream scale");
    let second_at = |i: usize| match i {
        0 if apart => l1.addr("stream second part"),
        _ => results_at(i),
    };
    let squares_at = |norm: usize| {
        slot(
            l1.addr("stream squares"),
            if hub_strips > 1 { norm * gathered } else { 0 },
        )
    };

    let out = then.map(|t| t.2);
    let formats = |pass: Pass| -> Result<Formats> {
        Ok(Formats {
            input: match pass {
                Pass::Sum => input,
                _ => Input::Fp32,
            },
            out: match (pass, out) {
                (Pass::Scale { bf16: true }, _) => match tensor::bf16_result() {
                    Out::Bf16 | Out::Bf16Unrounded => Out::Bf16Unrounded,
                    as_fp32 => as_fp32,
                },
                (Pass::Scale { .. }, Some(e)) if e != Elem::F32 => {
                    return Err(error("a result neither F32 nor BF16"))
                }
                _ => Out::Fp32,
            },
        })
    };
    let last = Pass::Scale {
        bf16: out == Some(Elem::BF16),
    };
    let normed_elem = match formats(last)?.out {
        Out::Bf16Unrounded => Elem::BF16,
        _ => Elem::F32,
    };
    let add = Pass::Add {
        squares: then.is_some(),
    };
    // A program a pass, a row of a unit's, a length of run and rows held.
    let mut made: std::collections::BTreeMap<(usize, usize, usize, u32), Made> = Default::default();
    let mut pass = |which: usize, i: usize, n: usize, live: u32| -> Result<Made> {
        if let Some(m) = made.get(&(which, i, n, live)) {
            return Ok(m.clone());
        }
        let (pass, a_at, b_at, c_at, out_at) = match which {
            0 => {
                let at = slot(sums_at(i), 1);
                (Pass::Sum, at, slot(second_at(i), 1), None, at)
            }
            1 => {
                let at = results_at(i);
                (add, sums_at(i), scale_at, Some(at), at)
            }
            _ => {
                let h = l1.addr("stream next scale");
                (last, results_at(i), h, None, sums_at(i))
            }
        };
        let [head, tail] = pass.ends().map(usize::from);
        let layout = sk::Layout {
            tiles: head + n + tail,
            a_at,
            b_at: Some(b_at),
            b_once: false,
            b_per: None,
            c_at,
            out_at,
            sems,
            init: init.clone(),
        };
        let formats = formats(pass)?;
        let (roles, loops) = [live, 32]
            .into_iter()
            .find_map(|r| sk::roles_staged(&layout, pass.operands(), &pass.math(n, r), formats))
            .ok_or_else(|| error(format!("a pass over {n} tiles has no program")))?;
        let m: Made = (Arc::new(roles), Arc::new(loops));
        made.insert((which, i, n, live), m.clone());
        Ok(m)
    };
    let mut inverses: std::collections::BTreeMap<(usize, usize, u32), Made> = Default::default();
    let mut inverse = |norm: usize, i: usize, live: u32| -> Made {
        let eps = [Some(eps), then.map(|t| t.1)][norm].expect("a norm's epsilon");
        let make = || {
            let layout = reduce::Layout {
                outputs: 1,
                per: gathered,
                in_at: squares_at(norm),
                out_at: match sent {
                    true => l1.addr("stream inverse"),
                    false => [sums_at(i), results_at(i)][norm],
                },
                sems: reduce::ReduceSemaphores {
                    unpacked: sems.unpacked,
                    consumed: sems.free,
                    computed: sems.computed,
                    packed: l1.semaphore("stream packed"),
                },
                init: init.clone(),
            };
            let of = |rows: u32| {
                let (sums, fin) = match sent {
                    true => inverse_code_halves(parts, cols, eps, rows),
                    false => inverse_code(parts, cols, eps, rows),
                };
                reduce::roles_code(&layout, &sums, &fin)
            };
            // Written out over a few rows' groups, a program can outgrow its slot
            // ([`tensor::statistic_jobs`]).
            let max = tt_isa::mailbox::PROGRAM_MAX as usize;
            let limited = of(live);
            let (roles, loops) = match limited.0.iter().all(|p| p.len() <= max) {
                true => limited,
                false if sent => of(HALF_ROWS),
                false => of(32),
            };
            (Arc::new(roles), Arc::new(loops))
        };
        let made = inverses.entry((norm, i, live)).or_insert_with(make);
        made.clone()
    };

    let y = DramTensor::alloc_elem(alloc, rows, cols, Elem::F32)?;
    let normed = match then.map(|_| DramTensor::alloc_elem(alloc, rows, cols, normed_elem)) {
        Some(Err(e)) => {
            alloc.free(&y.placement);
            return Err(e);
        }
        Some(Ok(n)) => Some(n),
        None => None,
    };
    let run = |t: &DramTensor, op: u32, at: usize, n: usize, slot: u64| {
        let r = t.tensor_ref().encode();
        let ct = if op == record::READ_RUN { ct as u32 } else { 0 };
        let head = [op, at as u32, n as u32, slot as u32, 0, ct, 0, 0];
        [head, r[0], r[1]]
    };
    let credit = |to: usize, word: u32, by: u32| {
        let (x, y) = tiles[to];
        [op::CREDIT, x as u32, y as u32, word, by, 0, 0, 0]
    };
    let wait = |word: u32, count: usize| [op::WAIT_CREDIT, word, count as u32, 0, 0, 0, 0, 0];
    let jobs = (|| -> Result<Vec<Job>> {
        let mut jobs = Vec::with_capacity(groups.len() * parts);
        for (g, group) in groups.iter().enumerate() {
            let unit = |p: usize| g * parts + p;
            let live = |i: usize| (rows - 32 * (group.start + i)).min(32) as u32;
            // The rows of each half of a group's one row of tiles, a hub each.
            let halves: Vec<u32> = match sent {
                true => (0..live(0))
                    .step_by(HALF_ROWS as usize)
                    .map(|at| (live(0) - at).min(HALF_ROWS))
                    .collect(),
                false => Vec::new(),
            };
            let half_hub = |norm: usize, half: usize| HALVES * norm + half;
            // Tiles of part `p`.
            let long = |p: usize| widest.min(ct - p * widest);
            for p in 0..parts {
                let (u, n, first) = (unit(p), long(p), p * widest);
                let mut job: Job = Vec::new();
                let mut chunk = |reads, (roles, loops): Made, writes| {
                    let half = Some((job.len() / 3 % 2) as u8);
                    job.extend([
                        Step::List {
                            what: "stream gather",
                            entries: reads,
                        },
                        Step::Kernel {
                            roles,
                            init: init.clone(),
                            mop: Box::new([None; 3]),
                            loops,
                            half,
                        },
                        Step::List {
                            what: "stream scatter",
                            entries: writes,
                        },
                    ]);
                };
                // The group's other units, as rectangles.
                let others = || {
                    let others = (0..parts).filter(|&q| q != p).map(|q| tiles[unit(q)]);
                    crate::residency::rectangles(&others.collect::<Vec<_>>())
                };
                // The inverse of row `i` for a norm, where this unit makes it, and what it reads
                // `ahead` of waiting for it.
                let mut invert =
                    |norm: usize,
                     ahead: &mut Entries,
                     chunk: &mut dyn FnMut(Entries, Made, Entries)| {
                        // Half a tile of the inverse, to its place on every unit of the group.
                        for (half, &rows) in halves.iter().enumerate() {
                            if half_hub(norm, half) != p {
                                continue;
                            }
                            let mut reads = std::mem::take(ahead);
                            reads.push(wait(squares_word(norm), parts));
                            let from = (l1.addr("stream inverse") + dm::TILE_DATA) as u32;
                            let to = [sums_at(0), results_at(0)][norm] + dm::TILE_DATA;
                            let to = (to + half as u64 * HALF_BYTES) as u32;
                            let (others, len) = (others(), HALF_BYTES as u32);
                            let [_, ready] = half_words(half);
                            let mut writes =
                                multicast(&others, to + skew(), from, len, dm::MCAST_RUN_ACKS);
                            let (x, y) = tiles[u];
                            writes.push([op::WRITE_L1, x as u32, y as u32, to, from, len, 0, 0]);
                            writes.push(credit(u, ready, 1));
                            writes.extend(multicast(&others, ready, ready, 16, 0));
                            chunk(reads, inverse(norm, 0, rows), writes);
                        }
                        for i in (0..group.len()).filter(|&i| !sent && hub(norm, i) == p) {
                            let from = [sums_at(i), results_at(i)][norm];
                            let mut reads = std::mem::take(ahead);
                            reads.push(wait(squares_word(norm), parts));
                            reads.extend((0..parts).map(|q| {
                                let (x, y) = tiles[unit(q)];
                                let from = slot(from, 1 + long(q)) as u32;
                                let to = slot(squares_at(norm), q) as u32;
                                let len = TILE_SLOT as u32;
                                [op::READ_L1, x as u32, y as u32, from, to, len, 0, 0]
                            }));
                            let (others, ready) = (others(), ready_word(i));
                            let (at, len) = (from as u32, TILE_SLOT as u32);
                            let mut writes =
                                multicast(&others, at + skew(), at, len, dm::MCAST_RUN_ACKS);
                            writes.push(credit(u, ready, 1));
                            writes.extend(multicast(&others, ready, ready, 16, 0));
                            chunk(reads, inverse(norm, i, live(i)), writes);
                        }
                    };
                let at = |i: usize| (group.start + i) * ct + first;
                // Row `i`'s sum of squares to its hub, before a credit of it.
                let send = |norm: usize, i: usize| -> Entries {
                    if !sent {
                        return vec![credit(unit(hub(norm, i)), squares_word(norm), 1)];
                    }
                    let own = slot([sums_at(i), results_at(i)][norm], 1 + n) + dm::TILE_DATA;
                    let at = slot(squares_at(norm), p / 2) + dm::TILE_DATA;
                    let at = (at + (p % 2) as u64 * HALF_BYTES) as u32;
                    // Every half's write before the credits, each of which waits for them all.
                    let (mut writes, mut credits) = (Vec::new(), Vec::new());
                    for half in 0..halves.len() {
                        let to = unit(half_hub(norm, half));
                        if norm == 0 && u != to {
                            writes.push(wait(half_words(half)[0], 1));
                        }
                        let from = (own + half as u64 * HALF_BYTES) as u32;
                        let ((x, y), len) = (tiles[to], HALF_BYTES as u32);
                        writes.push([op::WRITE_L1, x as u32, y as u32, at, from, len, 0, 0]);
                        credits.push(credit(to, squares_word(norm), 1));
                    }
                    writes.extend(credits);
                    writes
                };
                for i in 0..group.len() {
                    let mut reads = Vec::new();
                    reads.extend(part_reads(a, at(i), n, slot(sums_at(i), 1)));
                    reads.extend(part_reads(b, at(i), n, slot(second_at(i), 1)));
                    let mut writes = send(0, i);
                    if let Some(half) = (0..halves.len()).find(|&h| half_hub(0, h) == p) {
                        // The group told that this unit's slots are the op's, ahead of the
                        // chunk's results (`multicast::writer_list`).
                        reads.splice(0..0, [Action::Reserve, Action::Push].map(transfer));
                        let [word, _] = half_words(half);
                        let mut open = vec![transfer(Action::Wait), credit(u, word, 1)];
                        open.extend(multicast(&others(), word, word, 16, 0));
                        open.push(transfer(Action::Pop));
                        writes.splice(0..0, open);
                    }
                    chunk(reads, pass(0, i, n, live(i))?, writes);
                }
                // Waits for row `i`'s first `count` norms' inverses, whole.
                let inverses_ready = |i: usize, count: usize| -> Entries {
                    match sent {
                        true => (0..halves.len())
                            .map(|half| wait(half_words(half)[1], count))
                            .collect(),
                        false => vec![wait(ready_word(i), count)],
                    }
                };
                // The first row's stream and the scale, read before this unit waits for anything.
                let mut ahead = Vec::new();
                ahead.extend(run(x, record::READ_RUN, at(0), n, slot(results_at(0), 1)));
                ahead.extend(run(scale, record::READ_RUN, first, n, slot(scale_at, 1)));
                invert(0, &mut ahead, &mut chunk);
                for i in 0..group.len() {
                    let mut reads = std::mem::take(&mut ahead);
                    if i > 0 {
                        reads.extend(run(x, record::READ_RUN, at(i), n, slot(results_at(i), 1)));
                    }
                    reads.extend(inverses_ready(i, 1));
                    let mut writes = Vec::new();
                    if then.is_some() {
                        writes = send(1, i);
                    }
                    writes.extend(run(&y, record::WRITE_RUN, at(i), n, slot(results_at(i), 1)));
                    chunk(reads, pass(1, i, n, live(i))?, writes);
                }
                if let (Some((h, ..)), Some(normed)) = (then, normed.as_ref()) {
                    let to = slot(l1.addr("stream next scale"), 1);
                    ahead.extend(run(h, record::READ_RUN, first, n, to));
                    invert(1, &mut ahead, &mut chunk);
                    for i in 0..group.len() {
                        let mut reads = std::mem::take(&mut ahead);
                        reads.extend(inverses_ready(i, 2));
                        let from = slot(sums_at(i), 1);
                        let mut writes = run(normed, record::WRITE_RUN, at(i), n, from).to_vec();
                        if let (Some(stack), Some(height)) = (stack, tensor::stack_height(rows)) {
                            let from = from + tt_isa::dm::TILE_DATA;
                            let tiles = first..first + n;
                            writes.extend(tensor::stack_writes(
                                stack, height, tiles, from, TILE_SLOT,
                            ));
                        }
                        chunk(reads, pass(2, i, n, live(i))?, writes);
                    }
                }
                // Its words back at zero, each after its last wait on it.
                let back = |by: usize| (by as u32).wrapping_neg();
                let mut restore: Vec<[u32; 8]> = Vec::new();
                if sent {
                    for half in 0..halves.len() {
                        let [open, ready] = half_words(half);
                        restore.extend([credit(u, ready, back(norms)), credit(u, open, back(1))]);
                    }
                } else {
                    restore.extend((0..group.len()).map(|i| credit(u, ready_word(i), back(norms))));
                }
                for norm in 0..norms {
                    let hub = match sent {
                        true => (0..halves.len()).any(|half| half_hub(norm, half) == p),
                        false => (0..group.len()).any(|i| hub(norm, i) == p),
                    };
                    if hub {
                        restore.push(credit(u, squares_word(norm), back(parts)));
                    }
                }
                let Some(Step::List { entries, .. }) = job.last_mut() else {
                    unreachable!("a chunk ends with its writes")
                };
                entries.extend(restore);
                jobs.push(job);
            }
        }
        Ok(jobs)
    })();
    let jobs = match jobs {
        Ok(jobs) if jobs.iter().all(one_list) => jobs,
        made => {
            for t in [Some(&y), normed.as_ref()].into_iter().flatten() {
                alloc.free(&t.placement);
            }
            return made.map(|_| None);
        }
    };
    let reads = [a, b, x].into_iter().chain(scales.into_iter().flatten());
    let writes = std::iter::once(&y).chain(&normed).chain(stack);
    let desc = crate::graph::OpDesc::new("stream sum norms", reads, writes);
    let units = jobs.len();
    LINKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Some(Linked {
        work: Work { out: y, jobs, desc },
        normed,
        units,
    }))
}

/// Whether `job` is one list whatever a planned capture makes of it, as jobs of different chunk
/// counts must be (`session::linked_groups`): a run whose tensor is resident an entry a tile.
fn one_list(job: &Job) -> bool {
    let mut most = crate::session::LINKED_LIST + job.len() / 3 * crate::session::LINKED_CHUNK;
    for step in job {
        let Step::List { entries, .. } = step else {
            continue;
        };
        let mut i = 0;
        while let Some(e) = entries.get(i) {
            let len = record::len(e[0]).max(1);
            let moves = if record::is_record(e[0]) { e[2] } else { 1 };
            most += len.max(moves as usize);
            i += len;
        }
    }
    most <= dm::LIST_MAX as usize && job.len() / 3 <= crate::session::GROUP_MAX
}

/// Ops made by [`linked`] in this process: what a gate reads to know which way a stream went.
static LINKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many streams this process has summed and normed as one op.
pub fn linked_ops() -> u64 {
    LINKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gate's negative control: each inverse is sent 16 bytes past where its readers take it.
static MISROUTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether [`linked`]'s inverses land 16 bytes past their slots on every unit but the one that made
/// them (a gate's negative control: the results must then differ). Read as an op is built.
#[doc(hidden)]
pub fn probe_misroute(on: bool) {
    MISROUTE.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn skew() -> u32 {
    16 * u32::from(MISROUTE.load(std::sync::atomic::Ordering::Relaxed))
}

/// What the device computes, by the interpreter over the same programs.
pub mod reference {
    use super::*;
    use crate::sfpu::interp::Vector;
    use tt_isa::dm::face_index;

    /// Rows of a stream, `[rows, cols]`.
    pub struct Rows<'a>(pub &'a [f32], pub usize);

    impl Rows<'_> {
        /// Tile `(row, col)`, NaN past the last row.
        fn tile(&self, row: usize, col: usize) -> Vec<u32> {
            let mut t = vec![0x7fc0_dead_u32; 1024];
            for (r, line) in self.0.chunks(self.1).skip(32 * row).take(32).enumerate() {
                for c in 0..32 {
                    t[face_index(r, c)] = line[32 * col + c].to_bits();
                }
            }
            t
        }
    }

    fn run(v: &mut Vector, ins: &[Instruction]) {
        v.run(ins)
            .unwrap_or_else(|e| panic!("a stream's pass: {e}"));
    }

    /// `pass` over every part: its result, and the parts' sums of squares.
    fn pass(
        pass: Pass,
        [a, b, c]: [&Rows<'_>; 3],
        inverse: &[Vec<u32>],
        rows: usize,
        cols: usize,
    ) -> (Vec<f32>, Vec<Vec<u32>>) {
        let mut out = vec![0f32; rows * cols];
        let mut squares = Vec::new();
        for [row, first, tiles] in runs(rows, cols).0 {
            let live = (rows - 32 * row).min(32);
            let [head, tail] = pass.ends();
            let mut v = Vector::new();
            let programs: Vec<Vec<Instruction>> = pass
                .math(tiles, live as u32)
                .into_iter()
                .flat_map(|(code, n)| vec![code.expand(); n])
                .collect();
            let last = programs.len() - 1;
            for (n, program) in programs.iter().enumerate() {
                if head && n == 0 {
                    v.put_tile(A_ROW as usize, &inverse[row]);
                } else if !(tail && n == last) {
                    let col = first + n - usize::from(head);
                    v.put_tile(A_ROW as usize, &a.tile(row, col));
                    let scale = if pass == Pass::Sum { row } else { 0 };
                    v.put_tile(B_ROW as usize, &b.tile(scale, col));
                    v.put_tile(C_ROW as usize, &c.tile(row, col));
                }
                run(&mut v, program);
                if tail && n == last {
                    squares.push(v.tile(OUT_ROW as usize));
                } else if !(head && n == 0) {
                    let col = first + n - usize::from(head);
                    let t = v.tile(OUT_ROW as usize);
                    for r in 0..live {
                        for c in 0..32 {
                            out[(32 * row + r) * cols + 32 * col + c] =
                                f32::from_bits(t[face_index(r, c)]);
                        }
                    }
                }
            }
        }
        (out, squares)
    }

    fn inverses(squares: &[Vec<u32>], rows: usize, cols: usize, eps: f32) -> Vec<Vec<u32>> {
        let parts = squares.len() / rows.div_ceil(32);
        let each = squares.chunks(parts).enumerate();
        each.map(|(row, sums)| {
            let live = (rows - 32 * row).min(32) as u32;
            let (programs, fin) = inverse_code(parts, cols, eps, live);
            let mut v = Vector::new();
            for (t, program) in sums.iter().zip(&programs) {
                v.put_tile(A_ROW as usize, t);
                run(&mut v, program);
            }
            run(&mut v, &fin);
            v.tile(OUT_ROW as usize)
        })
        .collect()
    }

    /// `x + norm(a + b) scale` over rows of `cols`, and with `then` (its scale, its epsilon and
    /// whether it is rounded to BF16) the norm of that. The scales are `[32, cols]`.
    pub fn sum_norm_add(
        [a, b]: [&[f32]; 2],
        cols: usize,
        (scale, eps): (&[f32], f32),
        x: &[f32],
        then: Option<(&[f32], f32, bool)>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let rows = a.len() / cols;
        let none = Rows(&[], cols);
        let of = |v| Rows(v, cols);
        let (s, squares) = pass(Pass::Sum, [&of(a), &of(b), &none], &[], rows, cols);
        let inverse = inverses(&squares, rows, cols, eps);
        let add = Pass::Add {
            squares: then.is_some(),
        };
        let (y, squares) = pass(add, [&of(&s), &of(scale), &of(x)], &inverse, rows, cols);
        let normed = then.map(|(scale, eps, bf16)| {
            let inverse = inverses(&squares, rows, cols, eps);
            let scaled = Pass::Scale { bf16 };
            pass(scaled, [&of(&y), &of(scale), &none], &inverse, rows, cols).0
        });
        (y, normed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_a_row_and_share_a_chunk_evenly() {
        for (rows, cols) in [(960, 6656), (128, 6656), (4, 6656), (1, 2048), (33, 64)] {
            let (runs, parts) = runs(rows, cols);
            assert_eq!(runs.len(), rows.div_ceil(32) * parts);
            let mut next = 0;
            for [row, first, tiles] in runs {
                assert_eq!(row * cols / 32 + first, next);
                assert!((1..=norm::PART_TILES).contains(&tiles));
                next += tiles;
            }
            assert_eq!(next, rows.div_ceil(32) * cols / 32);
        }
        // Thirty tile rows of fifteen parts: eight groups of four rows at most, a whole card.
        assert_eq!(part_tiles(960, 6656), 14);
    }

    #[test]
    fn a_deal_gives_every_row_to_one_group_and_no_unit_too_many() {
        for units in [2, 8, 40, 110, 120] {
            for parts in 1..=20 {
                for rows in 1..=64 {
                    let Some(groups) = deal(rows, parts, units) else {
                        let groups = (units / parts).min(rows);
                        let most = rows.checked_div(groups).map(|_| rows.div_ceil(groups));
                        assert!(parts < 2 || most.is_none_or(|m| m > ROWS_A_UNIT.min(parts)));
                        continue;
                    };
                    assert!(groups.len() * parts <= units);
                    assert!(groups.iter().all(|g| (1..=ROWS_A_UNIT).contains(&g.len())));
                    let dealt: Vec<usize> = groups.into_iter().flatten().collect();
                    assert_eq!(dealt, (0..rows).collect::<Vec<_>>());
                }
            }
        }
        // A chunk's rows on a whole card: three or four a unit.
        let chunk = deal(30, 15, 120).unwrap();
        assert_eq!(chunk.iter().map(|g| g.len()).max(), Some(4));
        assert_eq!(chunk.len(), 8);
    }

    /// A step's rows leave the L1 their next product reads its weights ahead into alone: two halves
    /// of `[1, 64, 4]` BFP8 tiles against `DATA`'s end (`tile_op::lower`).
    #[test]
    fn a_step_s_stream_stays_below_the_next_product_s_weights() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let cols = 6656;
        let mut of = |rows, elem| DramTensor::alloc_elem(&mut alloc, rows, cols, elem).unwrap();
        let (a, b) = (of(4, Elem::BF16), of(4, Elem::BF16));
        let (x, g, h) = (of(4, Elem::F32), of(32, Elem::F32), of(32, Elem::F32));
        let stream = Stream {
            parts: [&a, &b],
            scale: (&g, 1e-6),
            x: &x,
            then: Some((&h, 1e-6, Elem::BF16)),
            stack: None,
        };
        let tiles: Vec<(u8, u8)> = (0..120).map(|u| (1 + u % 12, 2 + u / 12)).collect();
        let _ = crate::l1::take_planned();
        assert!(linked(&mut alloc, &stream, &tiles).unwrap().is_some());
        let top = crate::l1::take_planned().top;
        let weights = 2 * 64 * 4 * tt_isa::format::TileFormat::BFP8.slot_bytes();
        assert!(top > 0 && top + weights <= tt_isa::l1::DATA.end, "{top:#x}");
    }

    #[test]
    fn a_linked_op_s_credit_words_are_distinct() {
        let distinct = |mut words: Vec<u32>| {
            let n = words.len();
            words.sort_unstable();
            words.dedup();
            assert_eq!(words.len(), n, "{words:?}");
        };
        let sums = [0, 1].map(squares_word);
        distinct((0..ROWS_A_UNIT).map(ready_word).chain(sums).collect());
        distinct((0..HALVES).flat_map(half_words).chain(sums).collect());
    }
}
