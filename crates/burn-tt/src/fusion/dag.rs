//! A fuser for graphs of element-wise ops (roadmap G2.1, G2.2): the ops of a burn-fusion block
//! that each have an SFPU kind, over operands of one shape, as one op where that removes ops.
//!
//! burn-fusion does the finding: a block is the graph-connected ops, reordered past unrelated
//! ones, and the fuser whose match scores highest runs it. This fuser follows the block while
//! each op is an element-wise op on F32 tensors of the block's shape and records the graph
//! ([`tt_kernels::sfpu::chain::Graph`]): one link an op, Burn's default `sigmoid` (and `silu`,
//! `silu(x) * y`) one link as [`super::chain`]'s pattern recognises it, an F32 cast to F32 none.
//! Every result read after the block (not read for the last time inside it, nor dropped) is an
//! output.
//!
//! At execution ([`execute`](super::execute)) the graph is cut into runs ([`tt_kernels::sfpu::chain::plan`]:
//! at most three operands, a result read outside ends a run, a run's program fits its slot at the
//! rows it runs), each run one op: its link's own kind for a run of one, a chain kind for more.
//! Only on plain F32 storage in `ElementwiseMode::Sfpu`, where the separate ops are SFPU ops on
//! F32 and a chain is bit for bit them; elsewhere the block's ops run as themselves.
//!
//! The SFPU only where it pays: the fuser is ready only when its estimate removes an op, and on a
//! tie it scores below the fixed patterns ([`super::chain`]), whose native ops then run.
//!
//! Past one shape (G2.2; `TT_CHAIN_REACH=0` keeps G2.1's graphs):
//!
//! - **A row sum**: `sum_dim` over the second-to-last dimension of a tensor whose earlier
//!   dimensions are 1 (the rows of one tile row at a decode row) is a link
//!   ([`DagOp::SumRows`]), its rows read at execution; the links after it are on its row,
//!   their operands rows too. A depthwise convolution's `(window taps).sum_dim(1)` and its tail.
//! - **A column**: an addition, subtraction or product may read an operand that is a column of
//!   the graph's tensors (`[.., 1]`), as a separate op broadcasts it.
//!
//! - **Column blocks** (`docs/learnings/performance-log.md`): a reshape that
//!   splits the graph's last dimension in two (`[.., k w]` to `[.., k, w]`) or joins it back is
//!   an alias, the graph's tensors staying stored as they are; an addition, subtraction or product
//!   of such a split tensor may then read `s.reshape([.., k, 1])`, `s` an operand `[.., k]` from
//!   outside, as a column-block operand: at execution `s` is spread
//!   ([`tt_kernels::tensor::spread_cols`]) and read beside each of `w`'s blocks of tiles
//!   ([`tt_kernels::tile_op::eltwise_spread`]), the same op over `s` broadcast. A mixture of
//!   experts' `act(g, u).reshape([t, k, ff]) * w.reshape([t, k, 1])` and the reshape back are then
//!   one op with the activation, which writes what the `down` product reads. A split is taken only
//!   after a graph that already pays and only where column blocks read it next; otherwise the
//!   block ends at the split as it did without them (taking every split broke the QK L2 clips'
//!   fusion on the card: failed-approaches).
//!
//! - **A rounded end**: a cast to BF16 of the last link's result, read by nothing else, ends a
//!   graph that already pays: its last run rounds the result once before its pack
//!   (`Session::eltwise3_as`), bit for bit the run and then the cast. An activation's or a
//!   gate's output that a product reads as its BF16 `A`.
//!
//! No lead, but for one: a fuser that stays open past a block's first op it cannot take changes
//! which ops burn-fusion's other fusers see (G2.2, failed-approaches), so a graph behind a product
//! (a message gate's second half) is still not found. The exception is a block's first op that
//! another fuser already holds the block open on, so the block ends where it ended without the
//! lead: a `max_dim` over the last dimension, which [`super::chain::SOFTMAX`] begins on
//! ([`passes`]). It runs as its own op before the graph, which reads its result as a column: a
//! softmax's numerator `exp(x - max)` whose sum and division are not Burn's `softmax`.
//!
//! The fuser reads shapes as burn-fusion's relative ones, where id 0 is a dimension of 1; the real
//! shapes are checked at execution, where a run that does not hold runs its links as the separate
//! ops.

use burn_backend::DType;
use burn_fusion::{FuserProperties, FuserStatus, OperationFuser};
use burn_ir::{
    BaseOperationIr, BinaryOpIr, CastOpIr, FloatOperationIr, NumericOperationIr, OperationIr,
    ScalarOpIr, ShapeOpIr, TensorIr, TensorStatus, UnaryOpIr,
};
use serde::{Deserialize, Serialize};
use tt_kernels::kind;
use tt_kernels::sfpu::chain::{self as sfpu_chain, Graph, Link, LinkOp, Src};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::{Scope, SfpuOp};

use super::chain::{scalar_ref, ChainFuser, ChainKind, Expect, ScalarRef, SILU_MUL};
use super::TtOptimization;

/// A link's scalar: none, or one the stream binds (negated for `sub_scalar`, which the backend
/// runs as `ADD_SCALAR` of `-s`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LinkScalar {
    None,
    Of(ScalarRef),
    Negated(ScalarRef),
}

/// What a link computes ([`LinkOp`], what it takes of the stream not read yet).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DagOp {
    Each(#[serde(with = "by_number")] SfpuOp, LinkScalar),
    /// A row sum, of its operand's rows.
    SumRows,
}

/// An operation in a fuser's saved state: its number.
mod by_number {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
    use tt_kernels::sfpu::SfpuOp;

    pub fn serialize<S: Serializer>(op: &SfpuOp, to: S) -> Result<S::Ok, S::Error> {
        op.number().serialize(to)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<SfpuOp, D::Error> {
        SfpuOp::try_from(u32::deserialize(from)?).map_err(D::Error::custom)
    }
}

/// A link as the fuser saw it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DagLink {
    pub op: DagOp,
    pub args: Vec<DagSrc>,
    /// Its result as the stream names it (its real shape at execution).
    pub out: TensorIr,
}

/// [`Src`] as the state holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DagSrc {
    Input(usize),
    Link(usize),
}

impl From<DagSrc> for Src {
    fn from(s: DagSrc) -> Src {
        match s {
            DagSrc::Input(k) => Src::Input(k),
            DagSrc::Link(k) => Src::Link(k),
        }
    }
}

/// A complete graph: what [`TtOptimization::Dag`] executes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DagMatch {
    /// Each operand as last read inside the block.
    pub inputs: Vec<TensorIr>,
    pub links: Vec<DagLink>,
    /// The tensors read after the block, and what each is.
    pub outputs: Vec<(TensorIr, DagSrc)>,
    /// Scalars a recognised `sigmoid` takes to be exact values.
    pub exact: Vec<(ScalarRef, f64)>,
    /// Positions of the `Drop`s, run after the outputs are registered.
    pub drops: Vec<usize>,
    pub num_ops: usize,
    /// A tensor of the graph's shape (`[.., c]`), and one of its split view (`[.., k, w]`, a
    /// reshape's alias), where a reshape split it: the real shapes are read off them.
    #[serde(default)]
    pub split: Option<(TensorIr, TensorIr)>,
    /// The operands read as column blocks (`[.., k]`, reshaped to `[.., k, 1]` in the block).
    #[serde(default)]
    pub blocks: Vec<usize>,
    /// Ops before the graph, run as themselves ([`passes`]): 0 or 1, counted in `num_ops`.
    #[serde(default)]
    pub lead: usize,
    /// The BF16 cast of the last link's result that ends the graph (also in `outputs`).
    #[serde(default)]
    pub rounded: Option<TensorIr>,
}

/// How a tensor meets the graph's (relative) shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Full,
    /// `[.., 1]`: a column of the graph's matrix.
    Col,
    /// Every dimension but the last 1: a row sum's result, and its operands after it.
    Row,
    /// `[.., k, 1]` against the split view `[.., k, w]`: an operand `[.., k]` from outside,
    /// reshaped, read as column blocks.
    Blocks,
}

/// `t`'s form against `full`, relative shapes (id 0 a dimension of 1, burn-fusion's
/// `OperationConverter`); `None` where it is none of them, or past one shape where G2.2 is off.
fn form(full: &[usize], t: &[usize]) -> Option<Form> {
    if t == full {
        return Some(Form::Full);
    }
    if !super::chain_reach() || t.len() != full.len() || t.is_empty() {
        return None;
    }
    let r = t.len() - 1;
    if t[..r] == full[..r] && t[r] == 0 {
        return Some(Form::Col);
    }
    if t[..r].iter().all(|&d| d == 0) && t[r] == full[r] {
        return Some(Form::Row);
    }
    None
}

#[derive(Clone, Debug, Default)]
struct State {
    inputs: Vec<TensorIr>,
    links: Vec<DagLink>,
    /// Every tensor the graph made (a link's result or a cast's alias): what it is, as last
    /// seen, and whether it died inside the block.
    made: Vec<(TensorIr, DagSrc, bool)>,
    exact: Vec<(ScalarRef, f64)>,
    drops: Vec<usize>,
    ops: usize,
    /// The graph's shape (relative): its first link's result's, a row sum's operand's.
    full: Option<Vec<usize>>,
    /// A row sum is taken: the links after it are on its row.
    summed: bool,
    /// The full tensor first seen (its shape `full`), and the split view's first alias.
    full_ir: Option<TensorIr>,
    split: Option<TensorIr>,
    blocks: Vec<usize>,
    /// The ops passed over before the graph ([`passes`]).
    lead: usize,
    /// A split taken whose column blocks are not read yet: only the operand's reshape, a link
    /// reading it and drops may follow, and the graph is not recorded (`DagFuser::record`), so a
    /// graph without column blocks ends where it ended without them.
    pending: bool,
    /// The fuser's best graph so far pays (`DagFuser::paying`): set before each operation. A
    /// split is taken only then, so the block, should no column blocks follow, still ends on a
    /// ready graph of the same operations: burn-fusion runs an unready block's explored
    /// operations as themselves, which would take the operations after the split from the
    /// fusers that begin there (the L2 clip's square, `tt_l2_clip`; G2.2's pattern).
    ready: bool,
    /// A cast to BF16 of the last link's result, which ends the graph ([`State::round`]).
    rounded: Option<TensorIr>,
}

/// A block's first op the fuser passes over, to run before the graph: a `max_dim` over the last
/// dimension of an F32 tensor where [`super::chain::SOFTMAX`] is on, which holds the block open
/// on it (its first step), so the block ends as without the lead.
fn passes(operation: &OperationIr) -> bool {
    matches!(
        operation,
        OperationIr::NumericFloat(
            DType::F32,
            NumericOperationIr::MaxDim(burn_ir::ReduceDimOpIr { input, axis, .. }),
        ) if *axis + 1 == input.shape.rank() && input.dtype == DType::F32
    ) && crate::switches::softmax_short()
}

/// Fuser for element-wise graphs.
#[derive(Clone, Debug, Default)]
pub(crate) struct DagFuser {
    state: State,
    /// The last state that was a whole graph: every op taken.
    best: Option<DagMatch>,
    /// A `sigmoid` being recognised, the ops it has taken.
    pattern: Option<(ChainFuser, Vec<OperationIr>)>,
    /// The next op is not to begin a `sigmoid` (it is being taken again, one by one, after a
    /// recognition that failed).
    no_pattern: bool,
    closed: bool,
}

impl State {
    fn form_of(&self, t: &TensorIr) -> Option<Form> {
        if t.dtype != DType::F32 {
            return None;
        }
        let full = self.full.as_deref()?;
        let shape = t.shape.to_vec();
        if let Some(v) = &self.split {
            let v = v.shape.to_vec();
            if shape == v {
                return Some(Form::Full);
            }
            let r = full.len();
            if shape.len() == r + 1 && shape[..r] == v[..r] && shape[r] == 0 {
                return Some(Form::Blocks);
            }
        }
        form(full, &shape)
    }

    fn set_full(&mut self, t: &TensorIr) {
        if self.full.is_none() {
            self.full = Some(t.shape.to_vec());
            self.full_ir = Some(t.clone());
        }
    }

    /// `t` as a link's operand: a tensor the graph made, an operand already read, or a new
    /// operand, with its form. `None` where it is not an F32 tensor of a [`Form`].
    fn read(&mut self, t: &TensorIr) -> Option<(DagSrc, Form)> {
        let f = self.form_of(t)?;
        if let Some(m) = self.made.iter_mut().find(|(m, ..)| m.id == t.id) {
            m.0 = t.clone();
            if t.status == TensorStatus::ReadWrite {
                m.2 = true;
            }
            return Some((m.1, f));
        }
        if let Some(k) = self.inputs.iter().position(|i| i.id == t.id) {
            self.inputs[k] = t.clone();
            return Some((DagSrc::Input(k), f));
        }
        // An operand from outside is stored as its own shape: one of the split view's (`[.., k,
        // w]` stored `[.. k, w]`), or a column as `[.., k, 1]`, is not the graph's matrix.
        let split = self.split.as_ref().is_some_and(|v| v.shape == t.shape);
        if f == Form::Blocks || split {
            return None;
        }
        self.inputs.push(t.clone());
        Some((DagSrc::Input(self.inputs.len() - 1), f))
    }

    /// `out` made as `src`, of form `f`.
    fn make(&mut self, out: &TensorIr, src: DagSrc, f: Form) -> bool {
        if self.form_of(out) != Some(f) {
            return false;
        }
        self.made.push((out.clone(), src, false));
        true
    }

    /// A reshape as an alias, where it splits the graph's last dimension in two (`[.., c]` to `[..,
    /// k, w]`, the split view: one a graph), joins it back, or makes an operand `[.., k]` from
    /// outside the split view's column blocks (`[.., k, 1]`). The shapes are relative (each id a
    /// dimension's value): `k w = c` is checked at execution, which runs the ops as themselves
    /// where it does not hold.
    fn reshape(&mut self, input: &TensorIr, out: &TensorIr) -> bool {
        if input.dtype != DType::F32 || out.dtype != DType::F32 || self.summed {
            return false;
        }
        let Some(full) = self.full.clone() else {
            return false;
        };
        let (from, to, r) = (input.shape.to_vec(), out.shape.to_vec(), full.len());
        if r == 0 {
            return false;
        }
        let split = self.split.as_ref().map(|v| v.shape.to_vec());
        let whole = |s: &mut State| match s.read(input) {
            Some((src, Form::Full)) => s.make(out, src, Form::Full),
            _ => false,
        };
        // Split: the graph's shape into `[.., k, w]`.
        if from == full && to.len() == r + 1 && to[..r - 1] == full[..r - 1] {
            if !self.ready {
                return false;
            }
            match &split {
                Some(v) if *v != to => return false,
                Some(_) => {}
                None => self.split = Some(out.clone()),
            }
            self.pending |= self.blocks.is_empty();
            return whole(self);
        }
        // Joined back.
        if split.as_ref() == Some(&from) && to == full {
            return whole(self);
        }
        // An operand from outside as column blocks: `[.., k]` into `[.., k, 1]`.
        if let Some(v) = &split {
            let col = to.len() == r + 1 && to[..r] == v[..r] && to[r] == 0 && from == v[..r];
            if !col || self.made.iter().any(|(m, ..)| m.id == input.id) {
                return false;
            }
            let k = match self.inputs.iter().position(|i| i.id == input.id) {
                Some(k) => {
                    self.inputs[k] = input.clone();
                    k
                }
                None => {
                    self.inputs.push(input.clone());
                    self.inputs.len() - 1
                }
            };
            self.made.push((out.clone(), DagSrc::Input(k), false));
            return true;
        }
        false
    }

    /// A cast to BF16 as the graph's end: of the last link's result, read here for the last time, in
    /// a graph of one shape that already pays (so a block it ends is ready without it too).
    fn round(&mut self, input: &TensorIr, out: &TensorIr) -> bool {
        let last = self.links.len().checked_sub(1).map(DagSrc::Link);
        let made = self.made.iter().position(|(m, ..)| m.id == input.id);
        let ends = made.is_some_and(|i| Some(self.made[i].1) == last)
            && (self.made.iter())
                .filter(|m| Some(m.1) == last && !m.2)
                .count()
                == 1
            && input.status == TensorStatus::ReadWrite;
        if !(self.ready && ends) || self.summed || self.split.is_some() || self.pending {
            return false;
        }
        self.made[made.expect("found above")].2 = true;
        self.rounded = Some(out.clone());
        true
    }

    /// `op` over `args` making `out`, if the forms hold: a row sum of a whole tensor whose
    /// dimensions before the summed one are 1, once; after it, rows alone; otherwise whole
    /// tensors, an addition, subtraction or product reading one column among them.
    fn link(&mut self, op: DagOp, args: &[&TensorIr], out: &TensorIr) -> bool {
        let sum = op == DagOp::SumRows;
        self.set_full(if sum { args[0] } else { out });
        let Some(out_form) = self.form_of(out) else {
            return false;
        };
        let mut srcs = Vec::new();
        let mut forms = Vec::new();
        for a in args {
            let Some((s, f)) = self.read(a) else {
                return false;
            };
            srcs.push(s);
            forms.push(f);
        }
        let full = self.full.as_deref().expect("set above");
        let ok = if sum {
            let r = full.len();
            !self.summed
                && r >= 2
                && full[..r - 2].iter().all(|&d| d == 0)
                && forms == [Form::Full]
                && out_form == Form::Row
        } else if out_form == Form::Row {
            self.summed && forms.iter().all(|&f| f == Form::Row)
        } else {
            let cols = forms
                .iter()
                .filter(|&&f| f == Form::Col || f == Form::Blocks)
                .count();
            // The graph's shape or its split view, every whole operand the result's (no mix of
            // the two, which Burn would broadcast to neither).
            let whole = args
                .iter()
                .zip(&forms)
                .all(|(a, &f)| f != Form::Full || a.shape == out.shape);
            let blocks = forms.contains(&Form::Blocks);
            let split = self.split.as_ref().is_some_and(|v| v.shape == out.shape);
            let takes_column = matches!(op, DagOp::Each(kind::ADD | kind::SUB | kind::MUL, _));
            out_form == Form::Full
                && whole
                && (!blocks || split)
                && forms.iter().all(|&f| f != Form::Row)
                && (cols == 0 || (cols == 1 && takes_column))
        };
        if !ok {
            return false;
        }
        let j = self.links.len();
        if !self.make(out, DagSrc::Link(j), out_form) {
            return false;
        }
        for (s, &f) in srcs.iter().zip(&forms) {
            if let (DagSrc::Input(k), Form::Blocks) = (s, f) {
                if !self.blocks.contains(k) {
                    self.blocks.push(*k);
                }
                self.pending = false;
            }
        }
        self.links.push(DagLink {
            op,
            args: srcs,
            out: out.clone(),
        });
        self.summed |= sum;
        true
    }

    /// [`State::link`] of an operation without a scalar.
    fn plain(&mut self, kind: SfpuOp, args: &[&TensorIr], out: &TensorIr) -> bool {
        self.link(DagOp::Each(kind, LinkScalar::None), args, out)
    }

    /// [`State::link`] of an operation with one, `as_link` how it is taken.
    fn with_scalar(
        &mut self,
        kind: SfpuOp,
        as_link: fn(ScalarRef) -> LinkScalar,
        ScalarOpIr { lhs, rhs, out }: &ScalarOpIr,
    ) -> bool {
        scalar_ref(rhs).is_some_and(|s| self.link(DagOp::Each(kind, as_link(s)), &[lhs], out))
    }

    /// Takes `operation` as a link (or a cast's alias, or a drop), or returns `false`: the
    /// state is then stale.
    fn take(&mut self, operation: &OperationIr) -> bool {
        let was_pending = self.pending;
        let ok = match operation {
            OperationIr::Drop(t) => {
                if let Some(m) = self.made.iter_mut().find(|(m, ..)| m.id == t.id) {
                    m.2 = true;
                } else if !self.inputs.iter().any(|i| i.id == t.id) {
                    return false;
                }
                self.drops.push(self.ops);
                true
            }
            OperationIr::BaseFloat(BaseOperationIr::Cast(CastOpIr { input, out }))
                if input.dtype == DType::F32 && out.dtype == DType::F32 =>
            {
                self.set_full(input);
                match self.read(input) {
                    Some((src, f)) => self.make(out, src, f),
                    None => false,
                }
            }
            OperationIr::BaseFloat(BaseOperationIr::Cast(CastOpIr { input, out }))
                if input.dtype == DType::F32 && out.dtype == DType::BF16 =>
            {
                self.round(input, out)
            }
            OperationIr::BaseFloat(BaseOperationIr::Reshape(ShapeOpIr { input, out }))
                if tt_kernels::tensor::column_blocks() =>
            {
                self.reshape(input, out)
            }
            OperationIr::NumericFloat(_, n) => match n {
                NumericOperationIr::Add(BinaryOpIr { lhs, rhs, out }) => {
                    self.plain(kind::ADD, &[lhs, rhs], out)
                }
                NumericOperationIr::Sub(BinaryOpIr { lhs, rhs, out }) => {
                    self.plain(kind::SUB, &[lhs, rhs], out)
                }
                NumericOperationIr::Mul(BinaryOpIr { lhs, rhs, out }) => {
                    self.plain(kind::MUL, &[lhs, rhs], out)
                }
                NumericOperationIr::AddScalar(o) => {
                    self.with_scalar(kind::ADD_SCALAR, LinkScalar::Of, o)
                }
                NumericOperationIr::SubScalar(o) => {
                    self.with_scalar(kind::ADD_SCALAR, LinkScalar::Negated, o)
                }
                NumericOperationIr::MulScalar(o) => {
                    self.with_scalar(kind::MUL_SCALAR, LinkScalar::Of, o)
                }
                NumericOperationIr::DivScalar(o) => {
                    self.with_scalar(kind_sfpu::DIV_SCALAR, LinkScalar::Of, o)
                }
                NumericOperationIr::SumDim(burn_ir::ReduceDimOpIr {
                    input, out, axis, ..
                }) if super::chain_reach()
                    && input.shape.num_dims() >= 2
                    && *axis == input.shape.num_dims() - 2 =>
                {
                    self.link(DagOp::SumRows, &[input], out)
                }
                _ => false,
            },
            OperationIr::Float(_, f) => {
                let unary = |k: SfpuOp, UnaryOpIr { input, out }: &UnaryOpIr, s: &mut State| {
                    s.plain(k, &[input], out)
                };
                match f {
                    FloatOperationIr::Exp(u) => unary(kind_sfpu::EXP, u, self),
                    FloatOperationIr::Log(u) => unary(kind_sfpu::LOG, u, self),
                    FloatOperationIr::Sqrt(u) => unary(kind_sfpu::SQRT, u, self),
                    FloatOperationIr::Recip(u) => unary(kind_sfpu::RECIP, u, self),
                    FloatOperationIr::Tanh(u) => unary(kind_sfpu::TANH, u, self),
                    _ => false,
                }
            }
            _ => false,
        };
        // A split's column blocks are read by the next ops, or the graph ends (without the split:
        // `DagFuser::record`), as it would end at the split with no column blocks.
        let reshape = matches!(
            operation,
            OperationIr::BaseFloat(BaseOperationIr::Reshape(_)) | OperationIr::Drop(_)
        );
        if !ok || (was_pending && self.pending && !reshape) {
            return false;
        }
        self.ops += 1;
        true
    }

    /// A recognised `sigmoid` (`silu`, `silu(x) * y`) over `ops` operations as one link.
    fn take_pattern(&mut self, m: &super::chain::ChainMatch) -> bool {
        let kind = match m.kind {
            ChainKind::Sigmoid => kind_sfpu::SIGMOID,
            ChainKind::Silu => kind_sfpu::SILU,
            ChainKind::SiluMul => kind_sfpu::SILU_MUL,
            _ => return false,
        };
        if m.lead != 0 || !m.kept.is_empty() || m.inputs.iter().any(|t| t.dtype != DType::F32) {
            return false;
        }
        for (s, e) in &m.scalars {
            match e {
                Expect::Exact(v) => self.exact.push((*s, *v)),
                Expect::Bind => return false,
            }
        }
        let args: Vec<&TensorIr> = m.inputs.iter().collect();
        let base = self.ops;
        if !self.plain(kind, &args, &m.out) {
            return false;
        }
        self.drops.extend(m.drops.iter().map(|d| base + d));
        self.ops = base + m.num_ops;
        true
    }

    /// The graph as it stands, if it is one: at least one link, every made tensor alive after
    /// the block an output.
    fn complete(&self) -> Option<DagMatch> {
        if self.links.is_empty() {
            return None;
        }
        let last = DagSrc::Link(self.links.len() - 1);
        let outputs = self
            .made
            .iter()
            .filter(|(.., dead)| !dead)
            .map(|(t, src, _)| (t.clone(), *src))
            .chain(self.rounded.clone().map(|t| (t, last)))
            .collect::<Vec<_>>();
        if outputs.is_empty() {
            return None;
        }
        Some(DagMatch {
            inputs: self.inputs.clone(),
            links: self.links.clone(),
            outputs,
            exact: self.exact.clone(),
            drops: self.drops.clone(),
            num_ops: self.ops,
            split: self.full_ir.clone().zip(self.split.clone()),
            blocks: self.blocks.clone(),
            lead: self.lead,
            rounded: self.rounded.clone(),
        })
    }
}

/// `kind` with its scalar, as a link.
fn each(kind: SfpuOp, scalar: f32) -> LinkOp {
    LinkOp::Each(kind, [scalar, 0.0].map(Into::into))
}

impl DagMatch {
    /// The graph for [`sfpu_chain::plan`], scalars bound (`None` where one is missing or a
    /// recognised `sigmoid`'s is not the value it must be), a row sum's rows `rows(link)`.
    pub fn graph(
        &self,
        lookup: impl Fn(u64) -> Option<burn_ir::ScalarIr>,
        rows: impl Fn(usize) -> Option<u32>,
    ) -> Option<Graph> {
        let value = |s: ScalarRef| -> Option<f64> {
            match s {
                ScalarRef::Value(v) => Some(v),
                ScalarRef::Id(id) => match lookup(id)? {
                    burn_ir::ScalarIr::Float(v) => Some(v),
                    _ => None,
                },
            }
        };
        for &(s, want) in &self.exact {
            if value(s)?.to_bits() != want.to_bits() {
                return None;
            }
        }
        // The scalar converted as the backend's ops convert it (`to_f64() as f32`), negated
        // for `sub_scalar` after.
        let scalar = |s: LinkScalar| {
            Some(match s {
                LinkScalar::None => 0.0,
                LinkScalar::Of(s) => value(s)? as f32,
                LinkScalar::Negated(s) => -(value(s)? as f32),
            })
        };
        let bound = |(j, l): (usize, &DagLink)| {
            Some(match l.op {
                DagOp::Each(kind, s) => each(kind, scalar(s)?),
                DagOp::SumRows => LinkOp::SumRows { rows: rows(j)? },
            })
        };
        let ops: Option<Vec<LinkOp>> = self.links.iter().enumerate().map(bound).collect();
        Some(self.graph_of(ops?))
    }

    /// The graph, its links computing `ops`.
    fn graph_of(&self, ops: Vec<LinkOp>) -> Graph {
        let link = |(op, l): (LinkOp, &DagLink)| {
            let args = l.args.iter().map(|&a| a.into()).collect();
            Link { op, args }
        };
        let output = |(_, src): &(TensorIr, DagSrc)| match src {
            DagSrc::Link(k) => Some(*k),
            DagSrc::Input(_) => None,
        };
        Graph {
            inputs: self.inputs.len(),
            links: ops.into_iter().zip(&self.links).map(link).collect(),
            outputs: self.outputs.iter().filter_map(output).collect(),
        }
    }

    /// The ops the graph runs as, estimated with every chain fitting its slot.
    fn estimated_ops(&self) -> usize {
        let any = |l: &DagLink| match l.op {
            DagOp::Each(kind, _) => each(kind, 1.0),
            DagOp::SumRows => LinkOp::SumRows { rows: 1 },
        };
        let graph = self.graph_of(self.links.iter().map(any).collect());
        sfpu_chain::plan_with(&graph, |c| c.code(Scope::TILE).map(drop)).len()
    }
}

impl DagFuser {
    /// The graph so far as the best, should the block end here -- unless a split's column blocks
    /// are still to be read: the graph before the split stays the best.
    fn record(&mut self) {
        if !self.state.pending {
            self.best = self.state.complete();
        }
    }

    /// The best graph, if it removes an op: its score.
    fn paying(&self) -> Option<u64> {
        let m = self.best.as_ref()?;
        let runs = m.estimated_ops();
        if runs >= m.links.len() {
            return None;
        }
        // Past G2.1 it scores 10 an op it removes plus 5: it still loses a tie with a fixed
        // pattern and wins where it removes more (a `sigmoid` and the product after it).
        let removed = (m.num_ops - m.lead).saturating_sub(runs) * 10;
        Some(if super::chain_reach() {
            removed + 5
        } else {
            removed.saturating_sub(5)
        } as u64)
    }

    /// Begins recognising a `sigmoid` at a cast to F32 of an F32 tensor.
    fn begins_pattern(operation: &OperationIr) -> bool {
        matches!(
            operation,
            OperationIr::BaseFloat(BaseOperationIr::Cast(CastOpIr { input, out }))
                if input.dtype == DType::F32 && out.dtype == DType::F32
        )
    }

    /// The `sigmoid` being recognised has closed: its match as one link, then any operations it
    /// took past the match one by one; with no match, all of them one by one.
    fn end_pattern(&mut self) {
        let Some((fuser, ops)) = self.pattern.take() else {
            return;
        };
        let taken = match fuser.best() {
            Some(m) if self.state.clone().take_pattern(m) => {
                let ok = self.state.take_pattern(m);
                debug_assert!(ok);
                self.record();
                m.num_ops
            }
            _ => {
                self.no_pattern = true;
                0
            }
        };
        for op in &ops[taken..] {
            self.fuse(op);
        }
    }
}

impl OperationFuser<TtOptimization> for DagFuser {
    fn fuse(&mut self, operation: &OperationIr) {
        if self.closed {
            return;
        }
        if let Some((fuser, ops)) = &mut self.pattern {
            fuser.fuse(operation);
            ops.push(operation.clone());
            if fuser.status() == FuserStatus::Closed {
                self.end_pattern();
            } else if let Some(m) = fuser.best() {
                // The match so far as the graph's, should the block end here (the operations it
                // took past the match are then not this fuser's).
                let mut state = self.state.clone();
                if state.take_pattern(m) && !state.pending {
                    self.best = state.complete();
                }
            }
            return;
        }
        if self.state.ops == 0 && passes(operation) {
            // Run before the graph; its result is read as an operand from outside.
            self.state.lead += 1;
            self.state.ops += 1;
            return;
        }
        if !std::mem::take(&mut self.no_pattern)
            && !self.state.pending
            && Self::begins_pattern(operation)
        {
            let mut fuser = ChainFuser::new(&SILU_MUL);
            fuser.fuse(operation);
            self.pattern = Some((fuser, vec![operation.clone()]));
            return;
        }
        self.state.ready = self.paying().is_some();
        if self.state.take(operation) {
            self.record();
            // The rounded result is of another element: nothing after it is the graph's.
            self.closed = self.state.rounded.is_some();
        } else {
            self.closed = true;
        }
    }

    fn finish(&mut self) -> TtOptimization {
        let best = self.best.take();
        TtOptimization::Dag(Box::new(
            best.expect("finish called on a fuser with no graph"),
        ))
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn status(&self) -> FuserStatus {
        // A `sigmoid` being recognised keeps the fuser open: the stream decides when it ends.
        if self.closed {
            FuserStatus::Closed
        } else {
            FuserStatus::Open
        }
    }

    fn properties(&self) -> FuserProperties {
        // Ready only where the graph runs as fewer ops than it has links; below a fixed pattern
        // of as many operations (their score is ten an operation).
        match self.paying() {
            Some(score) => FuserProperties { score, ready: true },
            None => FuserProperties {
                score: 0,
                ready: false,
            },
        }
    }

    fn len(&self) -> usize {
        match &self.best {
            Some(m) => m.num_ops,
            None => self.state.ops,
        }
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<TtOptimization>> {
        Box::new(self.clone())
    }
}
