//! Element-wise chains: several SFPU kinds in one program over each tile (roadmap G2.1).
//!
//! A [`Chain`] is a list of [`Link`]s, each an operation with its scalars reading the chain's inputs or
//! earlier links' results; its result is the last link's. Its program is each link's own program
//! ([`ops::code_for`]), the links handing over in `Dst`:
//!
//! - a link reads its operands where its program reads them (`A_ROW`, `B_ROW`, `C_ROW`) and writes
//!   `OUT_ROW`, so before each link its operands are copied there, and a result read later is
//!   copied out of `OUT_ROW` to one of three rows no link program touches ([`HOLDS`]);
//! - a copy moves raw words (`Int32` loads and stores), so a link reads exactly the words the
//!   previous link stored: what the separate ops' F32 pack and unpack would hand on. The chain is
//!   therefore bit for bit its links run one by one as ops on F32 tensors (ADR 0005).
//!
//! A chain is an operation like any other: [`intern`] makes it one ([`SfpuOp::Chain`]), of which
//! [`SfpuOp::sig`], [`SfpuOp::operands`], [`ops::code_for`] and [`SfpuOp::row_limited_at`] answer,
//! so the element-wise op's runs, memos and BF16 result rounding take it unchanged. At most
//! [`MAX_INPUTS`] operands (the kernel's three); a longer graph is cut into chains by [`plan`].
//!
//! Two forms past one shape (roadmap G2.2):
//!
//! - **A row sum** ([`LinkOp::SumRows`], a link of chains alone): the column sums of a tile row's first
//!   rows into its row 0, the separate sum over rows' own program. Links after it compute on the
//!   sum's row ([`Chain::reduces`]): a depthwise convolution at a decode row, `(window taps)` summed
//!   over the window's rows, then its tail, is one chain.
//! - **A column broadcast** of a two-operand chain's second operand (`[rows, 1]`, as a separate
//!   binary op takes one: [`ops::Broadcast::Col`], the kernel's `broadcast_col0` before the program).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::kernel::{Operands, A_ROW, B_ROW, C_ROW, OUT_ROW};
use super::op_kind::SfpuOp;
use super::ops::{self, Accuracy, Broadcast, Facts, RowLimit, Sig};
use super::{Format, LReg, Program, Scope};
use crate::code::Code;
use crate::memo::MemoCache;
pub use crate::memo::Scalar;
use crate::tensor::Elem;

/// The first chain's number; [`CAPACITY`] from it.
pub const FIRST: u32 = 0x1000_0000;
/// The most distinct chains a process interns (a chain's scalars are part of it).
pub const CAPACITY: u32 = 4096;
/// The most operands a chain reads: the element-wise kernel's three.
pub const MAX_INPUTS: usize = 3;

/// `Dst` rows that hold a result across links: past `SPILL_ROW`'s 64 rows, inside 32-bit `Dst`'s
/// 512, and touched by no link program ([`SfpuOp::links`]; `links_leave_the_hold_rows_alone`).
pub const HOLDS: [u32; 3] = [320, 384, 448];
/// Where a link's operands are read from.
const POSITIONS: [u32; 3] = [A_ROW, B_ROW, C_ROW];

/// What a link reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Src {
    /// The chain's `k`th operand.
    Input(usize),
    /// Link `k`'s result (an earlier link).
    Link(usize),
}

/// What a link computes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LinkOp {
    /// An element-wise operation and its scalars.
    Each(SfpuOp, [Scalar; 2]),
    /// A link of chains alone (never an op of its own): the column sums of its operand tile's first
    /// `rows` rows (1 to 32), added in order into row 0 from `+0.0`, its other rows zero.
    /// The program is the separate sum over rows' (`reduce::accumulate_in_order`, what
    /// `Session::sum_rows` runs on a tensor of one tile row), so the link is bit for bit that op.
    SumRows { rows: u32 },
}

/// One operation of a chain, and its operands in the operation's order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Link {
    pub op: LinkOp,
    pub args: Vec<Src>,
}

impl Link {
    pub fn new(kind: SfpuOp, scalars: [f32; 2], args: Vec<Src>) -> Link {
        Link {
            op: LinkOp::Each(kind, scalars.map(Scalar::from)),
            args,
        }
    }

    /// The sum of the first `rows` rows of `of` ([`LinkOp::SumRows`]).
    pub fn sum_rows(rows: u32, of: Src) -> Link {
        Link {
            op: LinkOp::SumRows { rows },
            args: vec![of],
        }
    }

    /// Its program: its operation's own ([`SfpuOp::code`]), or a row sum's.
    fn code(&self, scope: Scope) -> Option<(Operands, Code)> {
        match self.op {
            LinkOp::Each(op, scalars) => op.code(scalars.map(Scalar::get), Broadcast::None, scope),
            LinkOp::SumRows { rows } => Some((
                Operands::Unary,
                Code::plain(super::reduce::sum_rows_in_order(rows, scope)),
            )),
        }
    }
}

impl SfpuOp {
    /// Whether it may be a link: F32 to F32 in one pass on the plain element-wise path (no staged
    /// program, no broadcast, no second element type), its program reading its operands' rows and
    /// writing only `OUT_ROW` and `SPILL_ROW`'s (`links_leave_the_hold_rows_alone` checks each).
    pub fn links(self) -> bool {
        self.facts().links
    }
}

/// A checked list of links over `inputs` operands.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Chain {
    inputs: usize,
    links: Vec<Link>,
}

/// Where a chain with a row sum reads its operands: before the sum (`before`, the window's
/// rows) or after it (`after`, the sum's row; an operand of one row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reduction {
    /// The rows summed: the rows of the operands read before.
    pub rows: u32,
    pub before: Vec<bool>,
    pub after: Vec<bool>,
}

impl Chain {
    /// Refuses a chain of no links, over no or too many operands, with an operation that is
    /// no link ([`SfpuOp::links`]), a link given the wrong number of operands, an operand it does not have or a
    /// later link's result, or an operand it never reads. With a row sum (at most one, of
    /// 1 to 32 rows): no link after it reads a result from before it, nor an operand read before.
    pub fn new(inputs: usize, links: Vec<Link>) -> Result<Chain, String> {
        if links.is_empty() {
            return Err("a chain of no links".into());
        }
        if !(1..=MAX_INPUTS).contains(&inputs) {
            return Err(format!("a chain over {inputs} operands"));
        }
        let mut read = vec![false; inputs];
        for (j, l) in links.iter().enumerate() {
            let takes = match l.op {
                LinkOp::Each(op, _) if !op.links() => {
                    return Err(format!("link {j}: kind {op:#x} is not linkable"));
                }
                LinkOp::Each(op, _) => arity_of(op.operands()),
                LinkOp::SumRows { .. } => 1,
            };
            if takes != l.args.len() {
                return Err(format!(
                    "link {j}: {:?} given {} operands",
                    l.op,
                    l.args.len()
                ));
            }
            for a in &l.args {
                match *a {
                    Src::Input(k) if k < inputs => read[k] = true,
                    Src::Link(k) if k < j => {}
                    _ => return Err(format!("link {j} reads {a:?}")),
                }
            }
        }
        if let Some(k) = read.iter().position(|r| !r) {
            return Err(format!("operand {k} is never read"));
        }
        let chain = Chain { inputs, links };
        chain.phases()?;
        Ok(chain)
    }

    /// The row sum's operands before and after it, `None` without one; `Err` where a link mixes
    /// the two sides or a sum's rows are not 1 to 32.
    fn phases(&self) -> Result<Option<Reduction>, String> {
        let mut after_link = vec![false; self.links.len()];
        let (mut before, mut after) = (vec![false; self.inputs], vec![false; self.inputs]);
        let mut rows = None;
        for (j, l) in self.links.iter().enumerate() {
            let is_after = |a: &Src| matches!(*a, Src::Link(k) if after_link[k]);
            let reads_after = l.args.iter().any(is_after);
            let (sums, late) = match l.op {
                LinkOp::SumRows { rows: r } => {
                    if rows.is_some() || !(1..=32).contains(&r) {
                        return Err(format!("link {j}: a second row sum, or one of {r} rows"));
                    }
                    if reads_after {
                        return Err(format!("link {j}: a row sum of a row sum"));
                    }
                    rows = Some(r);
                    (true, false)
                }
                LinkOp::Each(..) => (false, reads_after),
            };
            for a in &l.args {
                match *a {
                    Src::Input(k) if late => after[k] = true,
                    Src::Input(k) => before[k] = true,
                    Src::Link(k) if late && !after_link[k] => {
                        return Err(format!("link {j} reads link {k} across the row sum"))
                    }
                    Src::Link(_) => {}
                }
            }
            after_link[j] = late || sums;
        }
        if let Some(k) = (0..self.inputs).find(|&k| before[k] && after[k]) {
            return Err(format!("operand {k} read on both sides of the row sum"));
        }
        Ok(rows.map(|rows| Reduction {
            rows,
            before,
            after,
        }))
    }

    /// The row sum's operands, if the chain has one: its result is then a row.
    pub fn reduces(&self) -> Option<Reduction> {
        self.phases().ok().flatten()
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// The chain's program over what `scope` holds of a tile, as [`SfpuOp::code`] gives a kind's; `None` where its
    /// live results need more rows of `Dst` than [`HOLDS`] has.
    pub fn code(&self, scope: Scope) -> Option<Code> {
        let n = self.links.len();
        // The last link each value is read by; the result lives to the end.
        let mut last = HashMap::new();
        for (j, l) in self.links.iter().enumerate() {
            for &a in &l.args {
                last.insert(a, j);
            }
        }
        last.insert(Src::Link(n - 1), usize::MAX);
        let needed_after = |v: Src, j: usize| last.get(&v).is_some_and(|&u| u > j);
        // What each row holds: the positions, `OUT_ROW` and the holds.
        let rows: Vec<u32> = POSITIONS
            .iter()
            .chain(&[OUT_ROW])
            .chain(&HOLDS)
            .copied()
            .collect();
        let mut held: HashMap<u32, Src> = (0..self.inputs)
            .map(|k| (POSITIONS[k], Src::Input(k)))
            .collect();
        let mut code = Code::plain(Vec::new());
        // `v` copied into a free hold (one whose value is read no more, and is not one of
        // `busy`), or `None` with none free.
        let save = |held: &mut HashMap<u32, Src>, code: &mut Code, from: u32, j, busy: &[Src]| {
            let v = held[&from];
            let free = HOLDS.iter().copied().find(|h| match held.get(h) {
                None => true,
                Some(&w) => !needed_after(w, j) && !busy.contains(&w),
            })?;
            *code = std::mem::replace(code, Code::plain(Vec::new())).then(copy(from, free, scope));
            held.insert(free, v);
            Some(())
        };
        for (j, l) in self.links.iter().enumerate() {
            let targets: Vec<(u32, Src)> = l
                .args
                .iter()
                .copied()
                .zip(POSITIONS)
                .map(|(v, p)| (p, v))
                .collect();
            // The rows this link's copies will write.
            let filled: Vec<u32> = targets
                .iter()
                .filter(|(p, v)| held.get(p) != Some(v))
                .map(|(p, _)| *p)
                .collect();
            // Every value still to be read, held only in a row about to be written, saved first.
            for &r in &filled {
                let Some(&v) = held.get(&r) else { continue };
                let wanted = needed_after(v, j) || l.args.contains(&v);
                let elsewhere = rows
                    .iter()
                    .any(|&o| o != r && !filled.contains(&o) && held.get(&o) == Some(&v));
                if wanted && !elsewhere {
                    save(&mut held, &mut code, r, j, &l.args)?;
                }
            }
            for &(p, v) in &targets {
                if held.get(&p) == Some(&v) {
                    continue;
                }
                let from = rows
                    .iter()
                    .copied()
                    .find(|&o| !filled.contains(&o) && held.get(&o) == Some(&v))
                    .expect("every operand is held somewhere the copies do not write");
                code = code.then(copy(from, p, scope));
                held.insert(p, v);
            }
            // `OUT_ROW`'s value, if read later and held nowhere else, before the link writes it.
            if let Some(&v) = held.get(&OUT_ROW) {
                let elsewhere = rows
                    .iter()
                    .any(|&o| o != OUT_ROW && held.get(&o) == Some(&v));
                if needed_after(v, j) && !elsewhere {
                    save(&mut held, &mut code, OUT_ROW, j, &[])?;
                }
            }
            let (operands, link) = l.code(scope)?;
            debug_assert_eq!(arity_of(operands), l.args.len());
            code = code.then(link);
            held.insert(OUT_ROW, Src::Link(j));
        }
        Some(code)
    }
}

fn arity_of(o: Operands) -> usize {
    match o {
        Operands::Unary => 1,
        Operands::Binary => 2,
        _ => 3,
    }
}

/// `Dst`'s tile at `from` copied to `to` as raw words, what `scope` holds of it.
fn copy(from: u32, to: u32, scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, from + o);
        p.store(LReg::L0, Format::Int32, to + o);
    });
    p.finish_code()
}

/// An interned chain: only [`intern`] makes one, so there is always a chain behind it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ChainId(u32);

impl ChainId {
    /// Its number among the kinds.
    pub fn number(self) -> u32 {
        FIRST + self.0
    }

    pub fn chain(self) -> Arc<Chain> {
        self.interned().0
    }

    pub(crate) fn facts(self) -> Facts {
        self.interned().1
    }

    fn interned(self) -> (Arc<Chain>, Facts) {
        let r = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        r.chains[self.0 as usize].clone()
    }
}

/// The chains interned so far, each with what is said of it, and each one's place.
#[derive(Default)]
struct Registry {
    chains: Vec<(Arc<Chain>, Facts)>,
    places: HashMap<Chain, u32>,
}

/// `Registry::chains`' length, read without its lock ([`interned`]).
static INTERNED: AtomicU32 = AtomicU32::new(0);

fn registry() -> &'static Mutex<Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// `chain` as an operation, the same one for the same chain; `None` once [`CAPACITY`] chains are interned
/// (the caller runs the links as ops).
pub fn intern(chain: Chain) -> Option<SfpuOp> {
    let mut r = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&place) = r.places.get(&chain) {
        return Some(SfpuOp::Chain(ChainId(place)));
    }
    let place = r.chains.len() as u32;
    if place >= CAPACITY {
        return None;
    }
    let facts = chain.facts();
    r.chains.push((Arc::new(chain.clone()), facts));
    r.places.insert(chain, place);
    INTERNED.store(place + 1, Ordering::Release);
    Some(SfpuOp::Chain(ChainId(place)))
}

/// The chain whose number is `number`.
pub(crate) fn interned(number: u32) -> Option<ChainId> {
    let place = number.checked_sub(FIRST)?;
    (place < INTERNED.load(Ordering::Acquire)).then_some(ChainId(place))
}

/// The chain `kind` is, if it is one.
pub fn get(kind: SfpuOp) -> Option<Arc<Chain>> {
    match kind {
        SfpuOp::Chain(id) => Some(id.chain()),
        _ => None,
    }
}

impl Chain {
    /// What is said of it as an operation: F32 operands, an F32 result; approximate if any link is (a row sum is
    /// Flex's); built for the rows every link is, so each link computes the rows it would as an op; and, of two
    /// operands without a row sum, taking its second as a column ([`Broadcast::Col`]) or a block of rows
    /// ([`Broadcast::Block`]).
    fn facts(&self) -> Facts {
        const F32S: [Elem; MAX_INPUTS] = [Elem::F32; MAX_INPUTS];
        let mut facts = Facts {
            sig: Sig {
                inputs: &F32S[..self.inputs],
                out: Elem::F32,
            },
            accuracy: Accuracy::Exact,
            broadcasts: self.inputs == 2 && self.reduces().is_none(),
            rows: RowLimit::Any,
            links: false,
        };
        for l in &self.links {
            let LinkOp::Each(op, _) = l.op else { continue };
            let link = op.facts();
            facts.rows = facts.rows.min(link.rows);
            if link.accuracy == Accuracy::Approximate {
                facts.accuracy = Accuracy::Approximate;
            }
        }
        facts
    }
}

/// Whether `kind` (any element-wise kind) at `rows` rows a tile has a run of two tiles whose role
/// programs fit their slots, with room for a BF16 result's rounding: what the element-wise op
/// needs to run it ([`crate::tensor`]'s run sizing asserts a run's fixed program fits).
pub fn fits(kind: SfpuOp, rows: u32) -> bool {
    fits_as(kind, rows, Broadcast::None)
}

/// [`fits`] with the second operand broadcast as `bcast`; memoised (a kind's programs are fixed
/// once it is interned, and building its roles is the cost).
pub fn fits_as(kind: SfpuOp, rows: u32, bcast: Broadcast) -> bool {
    static FITS: MemoCache<(SfpuOp, u32, Broadcast), bool> = MemoCache::new("SFPU kinds that fit");
    FITS.get_or_build((kind, rows, bcast), || fits_built(kind, rows, bcast))
}

fn fits_built(kind: SfpuOp, rows: u32, bcast: Broadcast) -> bool {
    let Some((operands, math)) = ops::code_for_rows(kind, [0.0; 2], bcast, rows) else {
        return false;
    };
    let max = tt_isa::mailbox::PROGRAM_MAX - 256;
    // Runs of two and three tiles: a longer run repeats one tile's block, so these bound it. Each
    // role as its slot stores it (`Code::stored`): its block repeats within the runner's table.
    [2, 3].into_iter().all(|tiles| {
        let Ok(layout) =
            crate::l1::unnoted(|| super::kernel::plan_layout_in(tiles, operands, tt_isa::l1::DATA))
        else {
            return false;
        };
        let (roles, loops) =
            super::kernel::roles_code_as(&layout, operands, &math, super::kernel::Formats::FP32);
        roles.into_iter().zip(loops).all(|(ins, loops)| {
            Code { ins, loops }
                .stored()
                .is_ok_and(|(words, _)| words.len() as u32 <= max)
        })
    })
}

/// A graph of links over `inputs` operands, some of whose results are read outside it
/// (`outputs`, the last link's always): what a fuser found.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Graph {
    pub inputs: usize,
    pub links: Vec<Link>,
    pub outputs: Vec<usize>,
}

/// A run of a [`Graph`]'s links as one op over `args` (the graph's operands or earlier links'
/// results), its result link `links.end - 1`'s.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment<C = SfpuOp> {
    pub links: std::ops::Range<usize>,
    /// The run as a chain, as [`plan_with`]'s caller has it; `None` for a run of one link, which is
    /// that link's own op.
    pub chain: Option<C>,
    pub args: Vec<Src>,
}

/// The graph's links cut into [`Segment`]s, in order, each as long as it can be: at most
/// [`MAX_INPUTS`] operands, every result it makes but its last read only inside it (and not a
/// graph output), its program held by `Dst` ([`Chain::code`]) and accepted by `fits` (the caller's
/// slot check at its rows, [`fits`]).
pub fn plan(graph: &Graph, fits: impl Fn(SfpuOp) -> bool) -> Vec<Segment> {
    plan_with(graph, |chain| {
        chain.code(Scope::TILE)?;
        let kind = intern(chain)?;
        fits(kind).then_some(kind)
    })
}

/// [`plan`] with what accepts a run's chain said: what the run is to hold of it, or `None` to cut the
/// run shorter. A fuser's estimate passes one that accepts every chain and interns none.
pub fn plan_with<C>(graph: &Graph, accept: impl Fn(Chain) -> Option<C>) -> Vec<Segment<C>> {
    let n = graph.links.len();
    let mut out = Vec::new();
    let mut s = 0;
    while s < n {
        let single = &graph.links[s];
        let mut best = Segment {
            links: s..s + 1,
            chain: None,
            args: single.args.clone(),
        };
        for e in s + 1..n {
            // The run's operands: what its links read from before it, in first-read order.
            let mut args: Vec<Src> = Vec::new();
            for l in &graph.links[s..=e] {
                for &a in &l.args {
                    let outside = match a {
                        Src::Input(_) => true,
                        Src::Link(k) => k < s,
                    };
                    if outside && !args.contains(&a) {
                        args.push(a);
                    }
                }
            }
            if args.len() > MAX_INPUTS {
                break;
            }
            // Every result but the last read only inside the run.
            let escapes = (s..e).any(|k| {
                graph.outputs.contains(&k)
                    || graph.links[e + 1..]
                        .iter()
                        .any(|l| l.args.contains(&Src::Link(k)))
            });
            if escapes {
                continue;
            }
            let local = |a: Src| match a {
                Src::Link(k) if k >= s => Src::Link(k - s),
                a => Src::Input(args.iter().position(|&b| b == a).expect("an operand")),
            };
            let links = graph.links[s..=e]
                .iter()
                .map(|l| Link {
                    op: l.op,
                    args: l.args.iter().map(|&a| local(a)).collect(),
                })
                .collect();
            let Ok(chain) = Chain::new(args.len(), links) else {
                break;
            };
            let Some(chain) = accept(chain) else {
                break;
            };
            best = Segment {
                links: s..e + 1,
                chain: Some(chain),
                args,
            };
        }
        s = best.links.end;
        out.push(best);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::interp::Vector;
    use super::super::ops::kind_sfpu;
    use super::*;
    use crate::kind;

    /// A tile of special values (signed zeros, subnormals, infinities, NaNs, extremes) among
    /// ordinary ones in `[-6, 6)`.
    fn tile(seed: u32) -> Vec<f32> {
        const SPECIAL: [u32; 12] = [
            0x0000_0000,
            0x8000_0000,
            0x0000_0001,
            0x807f_ffff,
            0x0080_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7fc1_2345,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x3f80_0000,
        ];
        let mut s = seed | 1;
        (0..1024)
            .map(|i| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if i % 7 == 0 {
                    f32::from_bits(SPECIAL[(s >> 8) as usize % SPECIAL.len()])
                } else {
                    (s >> 8) as f32 / (1u32 << 24) as f32 * 12.0 - 6.0
                }
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The operation and the scalars of a link that is no row sum.
    fn each(l: &Link) -> (SfpuOp, [f32; 2]) {
        match l.op {
            LinkOp::Each(op, scalars) => (op, scalars.map(Scalar::get)),
            LinkOp::SumRows { .. } => panic!("a row sum"),
        }
    }

    /// The chain's links run one by one, each as its own kind's program (the oracle).
    fn one_by_one(c: &Chain, inputs: &[Vec<f32>]) -> Vec<f32> {
        let mut results: Vec<Vec<f32>> = Vec::new();
        for l in c.links() {
            let ins: Vec<&[f32]> = l
                .args
                .iter()
                .map(|a| match *a {
                    Src::Input(k) => inputs[k].as_slice(),
                    Src::Link(k) => results[k].as_slice(),
                })
                .collect();
            let (kind, scalars) = each(l);
            let out = ops::reference_op(kind, scalars, Broadcast::None, &ins, 32, 32);
            results.push(out);
        }
        results.pop().unwrap()
    }

    /// The chain as one op: its interned kind's program (the device's) on the interpreter.
    fn fused(c: &Chain, inputs: &[Vec<f32>]) -> Vec<f32> {
        let kind = intern(c.clone()).unwrap();
        let ins: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        ops::reference_op(kind, [0.0; 2], Broadcast::None, &ins, 32, 32)
    }

    use Src::{Input as I, Link as L};

    /// Inkling's experts' activation, `softcap(g, 4) sigmoid(g) softcap(u, 25) w` (a softcap is
    /// `c tanh(x / c)`): eight links over three operands, `g` read twice, results held across
    /// links.
    fn activation() -> Chain {
        Chain::new(
            3,
            vec![
                Link::new(kind_sfpu::DIV_SCALAR, [4.0, 0.0], vec![I(0)]),
                Link::new(kind_sfpu::TANH, [0.0; 2], vec![L(0)]),
                Link::new(kind::MUL_SCALAR, [4.0, 0.0], vec![L(1)]),
                Link::new(kind_sfpu::SIGMOID, [0.0; 2], vec![I(0)]),
                Link::new(kind::MUL, [0.0; 2], vec![L(2), L(3)]),
                Link::new(kind_sfpu::DIV_SCALAR, [25.0, 0.0], vec![I(1)]),
                Link::new(kind_sfpu::TANH, [0.0; 2], vec![L(5)]),
                Link::new(kind::MUL_SCALAR, [25.0, 0.0], vec![L(6)]),
                Link::new(kind::MUL, [0.0; 2], vec![L(4), L(7)]),
                Link::new(kind::MUL, [0.0; 2], vec![L(8), I(2)]),
            ],
        )
        .unwrap()
    }

    /// A message gate's `(1 - tanh(f)) x + tanh(g) m` in two chains of three operands.
    fn gates() -> [Chain; 2] {
        [
            Chain::new(
                2,
                vec![
                    Link::new(kind_sfpu::TANH, [0.0; 2], vec![I(0)]),
                    Link::new(kind::MUL_SCALAR, [-1.0, 0.0], vec![L(0)]),
                    Link::new(kind::ADD_SCALAR, [1.0, 0.0], vec![L(1)]),
                    Link::new(kind::MUL, [0.0; 2], vec![L(2), I(1)]),
                ],
            )
            .unwrap(),
            Chain::new(
                3,
                vec![
                    Link::new(kind_sfpu::TANH, [0.0; 2], vec![I(0)]),
                    Link::new(kind_sfpu::MUL_ADD, [0.0; 2], vec![L(0), I(1), I(2)]),
                ],
            )
            .unwrap(),
        ]
    }

    /// Operands in another order than their positions, and one read in two positions (`x x`).
    fn shuffled() -> Chain {
        Chain::new(
            3,
            vec![
                Link::new(kind::SUB, [0.0; 2], vec![I(1), I(0)]),
                Link::new(kind::MUL, [0.0; 2], vec![I(2), I(2)]),
                Link::new(kind::SUB, [0.0; 2], vec![L(1), L(0)]),
                Link::new(kind_sfpu::MUL_ADD, [0.0; 2], vec![I(0), L(2), I(1)]),
                Link::new(kind_sfpu::EXP, [0.0; 2], vec![L(3)]),
            ],
        )
        .unwrap()
    }

    /// Each chain's program is its links run one by one, bit for bit, on special values.
    #[test]
    fn a_chain_is_its_links_one_by_one_bit_for_bit() {
        let [first, second] = gates();
        for (name, c) in [
            ("activation", activation()),
            ("gate, first", first),
            ("gate, second", second),
            ("shuffled", shuffled()),
        ] {
            for seed in [1, 2, 3] {
                let inputs: Vec<Vec<f32>> = (0..c.inputs())
                    .map(|k| tile(seed + 10 * k as u32))
                    .collect();
                assert_eq!(
                    bits(&fused(&c, &inputs)),
                    bits(&one_by_one(&c, &inputs)),
                    "{name}, seed {seed}"
                );
            }
        }
    }

    /// `code` over the operand tiles in their positions; `OUT_ROW`'s tile after it, over `Dst`
    /// primed with NaN.
    fn run(code: &Code, inputs: &[&[f32]]) -> Vec<u32> {
        let mut v = Vector::new();
        for row in v.dst.iter_mut().take(512) {
            *row = [0x7fc0_dead; 16];
        }
        for (k, x) in inputs.iter().enumerate() {
            v.put_tile(POSITIONS[k] as usize, &bits(x));
        }
        v.run(&code.expand()).unwrap();
        v.tile(OUT_ROW as usize)
    }

    /// Built for a decode row's rows ([`Scope::rows`]), a chain computes those rows as its
    /// links built for them do, one by one.
    #[test]
    fn a_row_limited_chain_is_its_row_limited_links() {
        use tt_isa::dm::face_index;
        let [first, second] = gates();
        for (name, c) in [
            ("activation", activation()),
            ("gate, first", first),
            ("gate, second", second),
            ("shuffled", shuffled()),
        ] {
            let kind = intern(c.clone()).unwrap();
            for rows in [1, 3, 8, 17] {
                let inputs: Vec<Vec<f32>> = (0..c.inputs()).map(|k| tile(60 + k as u32)).collect();
                let limited = kind.row_limited_at(rows);
                let build = |op: SfpuOp, s: [f32; 2]| {
                    let scope = if limited {
                        Scope::rows(rows)
                    } else {
                        Scope::TILE
                    };
                    op.code(s, Broadcast::None, scope).unwrap().1
                };
                let ins: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
                let got = run(&build(kind, [0.0; 2]), &ins);
                let mut results: Vec<Vec<f32>> = Vec::new();
                for l in c.links() {
                    let args: Vec<&[f32]> = l
                        .args
                        .iter()
                        .map(|a| match *a {
                            Src::Input(k) => inputs[k].as_slice(),
                            Src::Link(k) => results[k].as_slice(),
                        })
                        .collect();
                    let out = run(
                        &{
                            let (kind, scalars) = each(l);
                            build(kind, scalars)
                        },
                        &args,
                    );
                    results.push(out.into_iter().map(f32::from_bits).collect());
                }
                let want = bits(results.last().unwrap());
                let computed = if limited { rows as usize } else { 32 };
                for r in 0..computed {
                    for col in 0..32 {
                        let i = face_index(r, col);
                        assert_eq!(got[i], want[i], "{name}, {rows} rows, datum ({r}, {col})");
                    }
                }
            }
        }
    }

    /// Control: the comparison sees the links' operands. The shuffled chain with its first
    /// subtraction's operands swapped differs from it somewhere.
    #[test]
    fn a_link_given_its_operands_swapped_differs() {
        let c = shuffled();
        let mut links = c.links().to_vec();
        links[0].args.swap(0, 1);
        let swapped = Chain::new(3, links).unwrap();
        let inputs: Vec<Vec<f32>> = (0..3).map(|k| tile(7 + k)).collect();
        let differ = bits(&fused(&swapped, &inputs))
            .iter()
            .zip(bits(&one_by_one(&c, &inputs)))
            .filter(|(a, b)| **a != *b)
            .count();
        assert!(
            differ > 0,
            "swapping a subtraction's operands changed nothing"
        );
    }

    /// Every link's program leaves the rows a chain holds results in (and its operands'
    /// rows) as they were.
    #[test]
    fn links_leave_the_hold_rows_alone() {
        let each = SfpuOp::ALL.iter().filter(|op| op.links());
        let links = each
            .map(|&op| Link::new(op, [3.0, 0.0], vec![]))
            .chain([Link::sum_rows(3, I(0))]);
        for link in links {
            let (operands, code) = link.code(Scope::TILE).unwrap();
            let name = link.op;
            let mut v = Vector::new();
            for (k, &p) in POSITIONS.iter().enumerate().take(arity_of(operands)) {
                v.put_tile(p as usize, &bits(&tile(40 + k as u32)));
            }
            let marker: Vec<u32> = (0..1024).map(|i| 0x7fc0_0000 | i).collect();
            for &h in &HOLDS {
                v.put_tile(h as usize, &marker);
            }
            let before: Vec<Vec<u32>> = POSITIONS.iter().map(|&p| v.tile(p as usize)).collect();
            v.run(&code.expand()).unwrap();
            for &h in &HOLDS {
                assert_eq!(v.tile(h as usize), marker, "{name:?} wrote row {h}");
            }
            for (k, &p) in POSITIONS.iter().enumerate() {
                assert_eq!(v.tile(p as usize), before[k], "{name:?} wrote row {p}");
            }
        }
    }

    /// A graph past three operands is cut where its results allow, and a result read outside
    /// ends a run.
    #[test]
    fn a_graph_is_cut_into_runs_that_fit() {
        // `(1 - tanh(f)) x + tanh(g) m`: four operands.
        let g = Graph {
            inputs: 4,
            links: vec![
                Link::new(kind_sfpu::TANH, [0.0; 2], vec![I(0)]),
                Link::new(kind::MUL_SCALAR, [-1.0, 0.0], vec![L(0)]),
                Link::new(kind::ADD_SCALAR, [1.0, 0.0], vec![L(1)]),
                Link::new(kind::MUL, [0.0; 2], vec![L(2), I(1)]),
                Link::new(kind_sfpu::TANH, [0.0; 2], vec![I(2)]),
                Link::new(kind_sfpu::MUL_ADD, [0.0; 2], vec![L(4), I(3), L(3)]),
            ],
            outputs: vec![5],
        };
        let runs: Vec<_> = plan(&g, |_| true).iter().map(|s| s.links.clone()).collect();
        assert_eq!(runs, vec![0..4, 4..6]);
        // Link 1's result read outside: it ends the first run.
        let read = Graph {
            outputs: vec![1, 5],
            ..g.clone()
        };
        let runs: Vec<_> = plan(&read, |_| true)
            .iter()
            .map(|s| s.links.clone())
            .collect();
        assert_eq!(runs, vec![0..2, 2..4, 4..6]);
        // Nothing fits: every link is its own op.
        assert_eq!(plan(&g, |_| false).len(), 6);
        assert_eq!(plan(&g, |_| false)[0].chain, None);
    }

    /// A depthwise convolution's decode row as Inkling writes it, `((window taps).sum_rows + x) /
    /// sqrt(5)`, the window `rows` rows (`MUL`, a row sum, `ADD`, `DIV_SCALAR`); Qwen3.5's,
    /// `silu((window taps).sum_rows)`.
    fn convolutions(rows: u32) -> [Chain; 2] {
        let sum = |a| Link::sum_rows(rows, a);
        [
            Chain::new(
                3,
                vec![
                    Link::new(kind::MUL, [0.0; 2], vec![I(0), I(1)]),
                    sum(L(0)),
                    Link::new(kind::ADD, [0.0; 2], vec![L(1), I(2)]),
                    Link::new(kind_sfpu::DIV_SCALAR, [5f32.sqrt(), 0.0], vec![L(2)]),
                ],
            )
            .unwrap(),
            Chain::new(
                2,
                vec![
                    Link::new(kind::MUL, [0.0; 2], vec![I(0), I(1)]),
                    sum(L(0)),
                    Link::new(kind_sfpu::SILU, [0.0; 2], vec![L(1)]),
                ],
            )
            .unwrap(),
        ]
    }

    /// `t`'s first `rows` rows, row-major, from its face order.
    fn matrix(t: &[f32], rows: usize) -> Vec<f32> {
        use tt_isa::dm::face_index;
        (0..rows * 32)
            .map(|i| t[face_index(i / 32, i % 32)])
            .collect()
    }

    /// The convolution chain's ops one by one, as separate ops on tensors of the window's rows
    /// and of one row: the product (`MUL`'s program), the sum over its first `summed` rows (the
    /// separate sum's, `reduce::reference`), then the tail's ops on that row.
    fn convolution_ops(c: &Chain, inputs: &[Vec<f32>], rows: usize, summed: usize) -> Vec<u32> {
        let (a, b) = (matrix(&inputs[0], rows), matrix(&inputs[1], rows));
        let product = ops::reference_op(kind::MUL, [0.0; 2], Broadcast::None, &[&a, &b], rows, 32);
        let mut row = super::super::reduce::reference(
            super::super::reduce::ReduceOp::Sum,
            super::super::reduce::Axis::Rows,
            &product[..summed * 32],
            summed,
            32,
        );
        let x = inputs.get(2).map(|x| matrix(x, 1));
        for l in &c.links()[2..] {
            let mut ins: Vec<&[f32]> = vec![&row];
            if l.args.len() == 2 {
                ins.push(x.as_deref().unwrap());
            }
            let (kind, scalars) = each(l);
            row = ops::reference_op(kind, scalars, Broadcast::None, &ins, 1, 32);
        }
        bits(&row)
    }

    /// The chain's program as the element-wise op builds it for `rows` rows a tile
    /// (`tensor::eltwise_rows`): row 0 of its result.
    fn convolution_fused(c: &Chain, inputs: &[Vec<f32>], rows: u32) -> Vec<u32> {
        use tt_isa::dm::face_index;
        let kind = intern(c.clone()).unwrap();
        let (_, code) = ops::code_for_rows(kind, [0.0; 2], Broadcast::None, rows).unwrap();
        let ins: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let t = run(&code, &ins);
        (0..32).map(|col| t[face_index(0, col)]).collect()
    }

    /// A convolution at a decode row is one chain, bit for bit its ops run one by one, over
    /// special values, for windows of 1 to 32 rows, whole tiles and row-limited programs.
    #[test]
    fn a_row_sum_chain_is_its_ops_one_by_one() {
        for rows in [1u32, 3, 4, 8, 17, 32] {
            for (name, c) in ["inkling", "qwen"].into_iter().zip(convolutions(rows)) {
                for seed in [1, 2] {
                    let inputs: Vec<Vec<f32>> = (0..c.inputs())
                        .map(|k| tile(seed + 20 * k as u32))
                        .collect();
                    let r = rows as usize;
                    assert_eq!(
                        convolution_fused(&c, &inputs, rows),
                        convolution_ops(&c, &inputs, r, r),
                        "{name}, {rows} rows, seed {seed}"
                    );
                }
            }
        }
    }

    /// Controls: the comparison sees which rows are summed (a window one row shorter differs);
    /// and on ordinary values the link is Flex's sum, a fold from `+0.0` in row order (a column
    /// of `-0.0` products stays `-0.0`).
    #[test]
    fn a_row_sum_chain_sees_its_rows() {
        let [c, _] = convolutions(4);
        let inputs: Vec<Vec<f32>> = (0..3).map(|k| tile(5 + k)).collect();
        let fused = convolution_fused(&c, &inputs, 4);
        let shorter = convolution_ops(&c, &inputs, 4, 3);
        assert!(
            fused.iter().zip(&shorter).any(|(a, b)| a != b),
            "a sum of three rows gave the four rows' bits"
        );
        // Ordinary values, `-0.0` products in column 0: Flex's fold.
        use tt_isa::dm::face_index;
        let ord = |seed: u32| {
            let mut s = seed;
            let mut t: Vec<f32> = (0..1024)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (s >> 8) as f32 / (1u32 << 24) as f32 * 6.0 - 3.0
                })
                .collect();
            for r in 0..32 {
                t[face_index(r, 0)] = -0.0;
            }
            t
        };
        let sum_only = Chain::new(
            2,
            vec![
                Link::new(kind::MUL, [0.0; 2], vec![I(0), I(1)]),
                Link::sum_rows(4, L(0)),
                Link::new(kind::MUL_SCALAR, [1.0, 0.0], vec![L(1)]),
            ],
        )
        .unwrap();
        let (a, b) = (ord(11), ord(12));
        let got = convolution_fused(&sum_only, &[a.clone(), b.clone()], 4);
        let want: Vec<u32> = (0..32)
            .map(|col| {
                (0..4)
                    .fold(0.0f32, |s, r| {
                        s + a[face_index(r, col)] * b[face_index(r, col)]
                    })
                    .to_bits()
            })
            .collect();
        assert_eq!(got, want);
    }

    /// A two-operand chain takes its second operand as a column (`Broadcast::Col`): bit for bit
    /// the separate ops, the first of them a column's broadcast (a softmax's `exp(x - max)`).
    #[test]
    fn a_chain_takes_a_column() {
        let c = Chain::new(
            2,
            vec![
                Link::new(kind::SUB, [0.0; 2], vec![I(0), I(1)]),
                Link::new(kind_sfpu::EXP, [0.0; 2], vec![L(0)]),
            ],
        )
        .unwrap();
        let kind = intern(c).unwrap();
        assert!(kind.broadcasts());
        assert!(ops::code_for(kind, [0.0; 2], Broadcast::Row).is_none());
        let a = matrix(&tile(3), 32);
        let col: Vec<f32> = (0..32).map(|r| a[r * 32 + 5] + 0.25).collect();
        let fused = ops::reference_op(kind, [0.0; 2], Broadcast::Col, &[&a, &col], 32, 32);
        let sub = ops::reference_op(kind::SUB, [0.0; 2], Broadcast::Col, &[&a, &col], 32, 32);
        let ops = ops::reference_op(kind_sfpu::EXP, [0.0; 2], Broadcast::None, &[&sub], 32, 32);
        assert_eq!(bits(&fused), bits(&ops));
        // The column spread by hand is the same; left in column 0 alone (not broadcast) it
        // differs: the comparison sees the broadcast.
        let whole: Vec<f32> = (0..1024).map(|i| col[i / 32]).collect();
        let plain = ops::reference_op(kind, [0.0; 2], Broadcast::None, &[&a, &whole], 32, 32);
        assert_eq!(bits(&plain), bits(&ops), "the same column spread by hand");
        let alone: Vec<f32> = (0..1024)
            .map(|i| if i % 32 == 0 { col[i / 32] } else { f32::NAN })
            .collect();
        let unspread = ops::reference_op(kind, [0.0; 2], Broadcast::None, &[&a, &alone], 32, 32);
        assert_ne!(
            bits(&unspread),
            bits(&ops),
            "a column not broadcast gave its bits"
        );
        // A row sum's chain takes no broadcast.
        let [conv, _] = convolutions(4);
        assert!(!intern(conv).unwrap().broadcasts());
    }

    #[test]
    fn malformed_chains_are_refused() {
        let tanh = |a| Link::new(kind_sfpu::TANH, [0.0; 2], vec![a]);
        assert!(Chain::new(1, vec![]).is_err());
        assert!(Chain::new(4, vec![tanh(I(0))]).is_err());
        assert!(Chain::new(1, vec![tanh(L(0))]).is_err());
        assert!(Chain::new(2, vec![tanh(I(0))]).is_err(), "operand 1 unread");
        assert!(Chain::new(1, vec![Link::new(kind::MUL, [0.0; 2], vec![I(0)])]).is_err());
        assert!(Chain::new(1, vec![Link::new(kind_sfpu::GELU, [0.0; 2], vec![I(0)])]).is_err());
        let sum = Link::sum_rows;
        let add = |a, b| Link::new(kind::ADD, [0.0; 2], vec![a, b]);
        for rows in [0, 33] {
            assert!(Chain::new(1, vec![sum(rows, I(0))]).is_err(), "{rows} rows");
        }
        assert!(
            Chain::new(1, vec![sum(4, I(0)), sum(1, L(0))]).is_err(),
            "two sums"
        );
        // The sum beside a result from before it, or an operand read on both sides.
        assert!(Chain::new(1, vec![tanh(I(0)), sum(4, L(0)), add(L(1), L(0))]).is_err());
        assert!(Chain::new(1, vec![sum(4, I(0)), add(L(0), I(0))]).is_err());
        assert!(Chain::new(2, vec![sum(4, I(0)), add(L(0), I(1))]).is_ok());
    }
}
