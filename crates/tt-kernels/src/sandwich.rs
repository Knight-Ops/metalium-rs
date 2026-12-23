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

use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::isa::Instruction;

use crate::code::Code;
use crate::sfpu::kernel::{self as sk, Formats, Operands, Out, A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::reduce::row_offsets;
use crate::sfpu::{self, Format, LReg, LoopPolicy, Program};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, Work};

/// `Dst` rows of a run's sum of squares and of the tile it keeps: no operand is unpacked there.
const SQUARES: u32 = 320;
const HELD: u32 = 384;

/// The units [`part_tiles`] shares a stream between: a whole card's. A constant, as the parts are
/// part of the result.
const UNITS: usize = 120;

/// The tiles of a row one job squares and sums, for `rows` rows of `cols` columns: the parts that
/// leave the busiest of [`UNITS`] units least to do, a run costing two tiles more than it has, and a
/// part half a tile in the sum over parts.
pub fn part_tiles(rows: usize, cols: usize) -> usize {
    let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
    let cost = |n: usize| {
        let parts = ct.div_ceil(n);
        2 * (rt * parts).div_ceil(UNITS) * (n + 2) + rt.div_ceil(UNITS) * parts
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
    let (sums, mut fin) = norm::math_of_parts(parts, cols, Statistic::Rms { eps }, rows);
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
    (sums, fin)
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
    let bf16_in = x.a.elem == Elem::BF16;
    for t in [Some(x.a), Some(x.b), x.c, x.held].into_iter().flatten() {
        t.expect(x.what, if bf16_in { Elem::BF16 } else { Elem::F32 })?;
    }
    let formats = Formats {
        bf16_in,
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
    type Made = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);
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
            reads.extend(run(
                x.a,
                record::READ_RUN,
                at,
                tiles,
                slot(layout.a_at, head),
            ));
            let b = if scaled { first } else { at };
            reads.extend(run(x.b, record::READ_RUN, b, tiles, slot(b_at, head)));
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
    let desc = crate::graph::OpDesc::new(x.what, reads, std::iter::once(&out).chain(x.squares));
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
        },
    )
}

/// `(y inverse) scale` in `out`.
pub fn scaled(
    alloc: &mut DramAlloc,
    y: &DramTensor,
    inverse: &DramTensor,
    scale: &DramTensor,
    out: Elem,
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
        // Thirty tile rows of sixteen parts: four runs a unit of a whole card.
        assert_eq!(part_tiles(960, 6656), 13);
    }
}
