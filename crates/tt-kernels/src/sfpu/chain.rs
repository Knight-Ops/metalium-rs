//! Element-wise chains: several SFPU kinds in one program over each tile (roadmap G2.1).
//!
//! A [`Chain`] is a list of [`Link`]s, each a kind with its scalars reading the chain's inputs or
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
//! A chain is an SFPU kind like any other: [`intern`] gives it an id from [`FIRST`], and
//! [`ops::elems`], [`ops::operands`], [`ops::code_for`] and [`ops::row_limited_at`] answer for it,
//! so the element-wise op's runs, memos and BF16 result rounding take it unchanged. At most
//! [`MAX_INPUTS`] operands (the kernel's three); a longer graph is cut into chains by [`plan`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::kernel::{Operands, A_ROW, B_ROW, C_ROW, OUT_ROW};
use super::ops::{self, kind_sfpu, Accuracy, Broadcast, Sig};
use super::{Format, LReg, Program};
use crate::code::Code;
use crate::kind;
use crate::tensor::Elem;

/// The first chain kind; [`CAPACITY`] ids from it.
pub const FIRST: u32 = 0x1000_0000;
/// The most distinct chains a process interns (a chain's scalars are part of it).
pub const CAPACITY: u32 = 4096;
/// The most operands a chain reads: the element-wise kernel's three.
pub const MAX_INPUTS: usize = 3;

/// `Dst` rows that hold a result across links: past `SPILL_ROW`'s 64 rows, inside 32-bit `Dst`'s
/// 512, and touched by no link program ([`linkable`]'s kinds; `links_leave_the_hold_rows_alone`).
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

/// One kind of a chain, its scalars, and its operands in the kind's order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Link {
    pub kind: u32,
    scalars: [u32; 2],
    pub args: Vec<Src>,
}

impl Link {
    pub fn new(kind: u32, scalars: [f32; 2], args: Vec<Src>) -> Link {
        Link {
            kind,
            scalars: scalars.map(f32::to_bits),
            args,
        }
    }

    pub fn scalars(&self) -> [f32; 2] {
        self.scalars.map(f32::from_bits)
    }
}

/// The kinds a link may be: F32 to F32 in one pass on the plain element-wise path (no staged
/// program, no broadcast, no second element type), whose program reads its operands' rows and
/// writes only `OUT_ROW` and `SPILL_ROW`'s (`links_leave_the_hold_rows_alone` checks each).
pub fn linkable(kind: u32) -> bool {
    matches!(
        kind,
        kind::ADD
            | kind::SUB
            | kind::MUL
            | kind::MUL_SCALAR
            | kind::ADD_SCALAR
            | kind_sfpu::DIV_SCALAR
            | kind_sfpu::RECIP
            | kind_sfpu::EXP
            | kind_sfpu::LOG
            | kind_sfpu::SQRT
            | kind_sfpu::TANH
            | kind_sfpu::SIGMOID
            | kind_sfpu::SILU
            | kind_sfpu::SILU_MUL
            | kind_sfpu::MUL_ADD
    ) && !ops::is_staged(kind)
}

/// The operand count `kind`'s program reads.
fn arity(kind: u32) -> Option<usize> {
    match ops::operands(kind)? {
        Operands::Unary => Some(1),
        Operands::Binary => Some(2),
        Operands::Ternary => Some(3),
        _ => None,
    }
}

/// A checked list of links over `inputs` operands.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Chain {
    inputs: usize,
    links: Vec<Link>,
}

impl Chain {
    /// Refuses a chain of no links, over no or too many operands, with a kind that is not
    /// [`linkable`], a link given the wrong number of operands, an operand it does not have or a
    /// later link's result, or an operand it never reads.
    pub fn new(inputs: usize, links: Vec<Link>) -> Result<Chain, String> {
        if links.is_empty() {
            return Err("a chain of no links".into());
        }
        if !(1..=MAX_INPUTS).contains(&inputs) {
            return Err(format!("a chain over {inputs} operands"));
        }
        let mut read = vec![false; inputs];
        for (j, l) in links.iter().enumerate() {
            if !linkable(l.kind) {
                return Err(format!("link {j}: kind {:#x} is not linkable", l.kind));
            }
            if arity(l.kind) != Some(l.args.len()) {
                return Err(format!(
                    "link {j}: kind {:#x} given {} operands",
                    l.kind,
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
        Ok(Chain { inputs, links })
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// The chain's program over one tile, as [`ops::code_for`] gives a kind's (under the row
    /// limit the caller set, `super::with_rows`); `None` where its live results need more rows
    /// of `Dst` than [`HOLDS`] has.
    pub fn code(&self) -> Option<Code> {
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
            *code = std::mem::replace(code, Code::plain(Vec::new())).then(copy(from, free));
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
                code = code.then(copy(from, p));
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
            let (operands, link) = ops::code_for(l.kind, l.scalars(), Broadcast::None)?;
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

/// `Dst`'s tile at `from` copied to `to` as raw words, over the rows the caller's row limit
/// computes.
fn copy(from: u32, to: u32) -> Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, from + o);
        p.store(LReg::L0, Format::Int32, to + o);
    });
    p.finish_code()
}

type Registry = Mutex<(Vec<Arc<Chain>>, HashMap<Chain, u32>)>;

fn registry() -> &'static Registry {
    static R: OnceLock<Registry> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// `chain`'s kind, the same id for the same chain; `None` once [`CAPACITY`] chains are interned
/// (the caller runs the links as ops).
pub fn intern(chain: Chain) -> Option<u32> {
    let mut r = registry().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&k) = r.1.get(&chain) {
        return Some(k);
    }
    let index = r.0.len() as u32;
    if index >= CAPACITY {
        return None;
    }
    let k = FIRST + index;
    r.0.push(Arc::new(chain.clone()));
    r.1.insert(chain, k);
    Some(k)
}

/// Whether `kind` is in the chains' range.
pub const fn is_chain(kind: u32) -> bool {
    kind >= FIRST && kind < FIRST + CAPACITY
}

/// The chain interned as `kind`.
pub fn get(kind: u32) -> Option<Arc<Chain>> {
    if !is_chain(kind) {
        return None;
    }
    let r = registry().lock().unwrap_or_else(|p| p.into_inner());
    r.0.get((kind - FIRST) as usize).cloned()
}

/// [`ops::elems`] of a chain kind: F32 operands, an F32 result.
pub(crate) fn sig(kind: u32) -> Option<Sig> {
    const F32S: [Elem; MAX_INPUTS] = [Elem::F32; MAX_INPUTS];
    let c = get(kind)?;
    Some(Sig {
        inputs: &F32S[..c.inputs],
        out: Elem::F32,
    })
}

/// [`ops::operands`] of a chain kind.
pub(crate) fn operands(kind: u32) -> Option<Operands> {
    Some(match get(kind)?.inputs {
        1 => Operands::Unary,
        2 => Operands::Binary,
        _ => Operands::Ternary,
    })
}

/// [`ops::accuracy`] of a chain kind: approximate if any link is.
pub(crate) fn accuracy(kind: u32) -> Option<Accuracy> {
    let c = get(kind)?;
    Some(
        if c.links
            .iter()
            .any(|l| ops::accuracy(l.kind) == Accuracy::Approximate)
        {
            Accuracy::Approximate
        } else {
            Accuracy::Exact
        },
    )
}

/// [`ops::row_limited_at`] of a chain kind: where every link is, so each link computes the rows
/// it would as an op.
pub(crate) fn row_limited_at(kind: u32, rows: u32) -> Option<bool> {
    let c = get(kind)?;
    Some(c.links.iter().all(|l| ops::row_limited_at(l.kind, rows)))
}

/// [`ops::code_for`]'s program of a chain kind.
pub(crate) fn code(kind: u32) -> Option<(Operands, Code)> {
    let c = get(kind)?;
    Some((operands(kind)?, c.code()?))
}

/// Whether `kind` (any element-wise kind) at `rows` rows a tile has a run of two tiles whose role
/// programs fit their slots, with room for a BF16 result's rounding: what the element-wise op
/// needs to run it ([`crate::tensor`]'s run sizing asserts a run's fixed program fits).
pub fn fits(kind: u32, rows: u32) -> bool {
    let Some((operands, math)) = ops::code_for_rows(kind, [0.0; 2], Broadcast::None, rows) else {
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

/// A run of a [`Graph`]'s links as one op: one kind (the link's own for a run of one, else an
/// interned chain's) over `args` (the graph's operands or earlier links' results), its result
/// link `links.end - 1`'s.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub links: std::ops::Range<usize>,
    pub kind: u32,
    pub scalars: [f32; 2],
    pub args: Vec<Src>,
}

/// The graph's links cut into [`Segment`]s, in order, each as long as it can be: at most
/// [`MAX_INPUTS`] operands, every result it makes but its last read only inside it (and not a
/// graph output), its program held by `Dst` ([`Chain::code`]) and accepted by `fits` (the caller's
/// slot check at its rows, [`fits`]).
pub fn plan(graph: &Graph, fits: impl Fn(u32) -> bool) -> Vec<Segment> {
    plan_with(graph, |chain| {
        chain.code()?;
        let kind = intern(chain)?;
        fits(kind).then_some(kind)
    })
}

/// [`plan`] with what accepts a run's chain said: its kind, or `None` to cut the run shorter.
/// A fuser's estimate passes one that accepts every chain and interns none.
pub fn plan_with(graph: &Graph, accept: impl Fn(Chain) -> Option<u32>) -> Vec<Segment> {
    let n = graph.links.len();
    let mut out = Vec::new();
    let mut s = 0;
    while s < n {
        let single = &graph.links[s];
        let mut best = Segment {
            links: s..s + 1,
            kind: single.kind,
            scalars: single.scalars(),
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
                    args: l.args.iter().map(|&a| local(a)).collect(),
                    ..l.clone()
                })
                .collect();
            let Ok(chain) = Chain::new(args.len(), links) else {
                break;
            };
            let Some(kind) = accept(chain) else { break };
            best = Segment {
                links: s..e + 1,
                kind,
                scalars: [0.0; 2],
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
    use super::*;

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
            results.push(ops::reference_op(
                l.kind,
                l.scalars(),
                Broadcast::None,
                &ins,
                32,
                32,
            ));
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

    /// Built for a decode row's rows (`super::with_rows`), a chain computes those rows as its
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
                let limited = ops::row_limited_at(kind, rows);
                let build = |k: u32, s: [f32; 2]| {
                    let f = || ops::code_for(k, s, Broadcast::None).unwrap().1;
                    if limited {
                        super::super::with_rows(rows, f)
                    } else {
                        f()
                    }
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
                    let out = run(&build(l.kind, l.scalars()), &args);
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

    /// Every linkable kind's program leaves the rows a chain holds results in (and its operands'
    /// rows) as they were.
    #[test]
    fn links_leave_the_hold_rows_alone() {
        for kind in (0..0x200).filter(|&k| linkable(k)) {
            let (operands, code) = ops::code_for(kind, [3.0, 0.0], Broadcast::None).unwrap();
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
                assert_eq!(v.tile(h as usize), marker, "kind {kind:#x} wrote row {h}");
            }
            for (k, &p) in POSITIONS.iter().enumerate() {
                assert_eq!(
                    v.tile(p as usize),
                    before[k],
                    "kind {kind:#x} wrote row {p}"
                );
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
        assert_eq!(plan(&g, |_| false)[0].kind, kind_sfpu::TANH);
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
    }
}
