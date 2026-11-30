//! A fuser for graphs of element-wise ops (roadmap G2.1): the ops of a burn-fusion block that
//! each have an SFPU kind, over operands of one shape, as one op where that removes ops.
//!
//! burn-fusion does the finding: a block is the graph-connected ops, reordered past unrelated
//! ones, and the fuser whose match scores highest runs it. This fuser follows the block while
//! each op is an element-wise op on F32 tensors of the block's shape and records the graph
//! ([`tt_kernels::sfpu::chain::Graph`]): one link an op, Burn's default `sigmoid` (and `silu`,
//! `silu(x) * y`) one link as [`super::chain`]'s pattern recognises it, an F32 cast to F32 none.
//! Every result read after the block (not read for the last time inside it, nor dropped) is an
//! output.
//!
//! At execution ([`execute`]) the graph is cut into runs ([`tt_kernels::sfpu::chain::plan`]:
//! at most three operands, a result read outside ends a run, a run's program fits its slot at the
//! rows it runs), each run one op: its link's own kind for a run of one, a chain kind for more.
//! Only on plain F32 storage in `ElementwiseMode::Sfpu`, where the separate ops are SFPU ops on
//! F32 and a chain is bit for bit them; elsewhere the block's ops run as themselves.
//!
//! The SFPU only where it pays: the fuser is ready only when its estimate removes an op, and on a
//! tie it scores below the fixed patterns ([`super::chain`]), whose native ops then run.

use burn_backend::DType;
use burn_fusion::{FuserProperties, FuserStatus, OperationFuser};
use burn_ir::{
    BaseOperationIr, BinaryOpIr, CastOpIr, FloatOperationIr, NumericOperationIr, OperationIr,
    ScalarOpIr, TensorIr, TensorStatus, UnaryOpIr,
};
use serde::{Deserialize, Serialize};
use tt_kernels::kind;
use tt_kernels::sfpu::chain::{self as sfpu_chain, Graph, Link, Src};
use tt_kernels::sfpu::ops::kind_sfpu;

use super::chain::{ChainFuser, ChainKind, Expect, ScalarRef, SILU_MUL};
use super::TtOptimization;

/// A link's scalar: none, or one the stream binds (negated for `sub_scalar`, which the backend
/// runs as `ADD_SCALAR` of `-s`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LinkScalar {
    None,
    Of(ScalarRef),
    Negated(ScalarRef),
}

/// A link as the fuser saw it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DagLink {
    pub kind: u32,
    pub scalar: LinkScalar,
    pub args: Vec<DagSrc>,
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
    shape: Option<burn_backend::Shape>,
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
    /// `t` as a link's operand: a tensor the graph made, an operand already read, or a new
    /// operand. `None` where it is not an F32 tensor of the graph's shape.
    fn read(&mut self, t: &TensorIr) -> Option<DagSrc> {
        if t.dtype != DType::F32 || self.shape.as_ref().is_some_and(|s| *s != t.shape) {
            return None;
        }
        self.shape.get_or_insert_with(|| t.shape.clone());
        if let Some(m) = self.made.iter_mut().find(|(m, ..)| m.id == t.id) {
            m.0 = t.clone();
            if t.status == TensorStatus::ReadWrite {
                m.2 = true;
            }
            return Some(m.1);
        }
        if let Some(k) = self.inputs.iter().position(|i| i.id == t.id) {
            self.inputs[k] = t.clone();
            return Some(DagSrc::Input(k));
        }
        self.inputs.push(t.clone());
        Some(DagSrc::Input(self.inputs.len() - 1))
    }

    /// `out` made as `src`.
    fn make(&mut self, out: &TensorIr, src: DagSrc) -> bool {
        if out.dtype != DType::F32 || self.shape.as_ref().is_some_and(|s| *s != out.shape) {
            return false;
        }
        self.made.push((out.clone(), src, false));
        true
    }

    fn link(&mut self, kind: u32, scalar: LinkScalar, args: &[&TensorIr], out: &TensorIr) -> bool {
        let mut srcs = Vec::new();
        for a in args {
            match self.read(a) {
                Some(s) => srcs.push(s),
                None => return false,
            }
        }
        let j = self.links.len();
        if !self.make(out, DagSrc::Link(j)) {
            return false;
        }
        self.links.push(DagLink {
            kind,
            scalar,
            args: srcs,
        });
        true
    }

    /// Takes `operation` as a link (or a cast's alias, or a drop), or returns `false`: the
    /// state is then stale.
    fn take(&mut self, operation: &OperationIr) -> bool {
        let scalar = |s: &burn_ir::ScalarIr| match s {
            burn_ir::ScalarIr::UInt(id) => Some(ScalarRef::Id(*id)),
            burn_ir::ScalarIr::Float(v) => Some(ScalarRef::Value(*v)),
            _ => None,
        };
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
                match self.read(input) {
                    Some(src) => self.make(out, src),
                    None => false,
                }
            }
            OperationIr::NumericFloat(_, n) => match n {
                NumericOperationIr::Add(BinaryOpIr { lhs, rhs, out }) => {
                    self.link(kind::ADD, LinkScalar::None, &[lhs, rhs], out)
                }
                NumericOperationIr::Sub(BinaryOpIr { lhs, rhs, out }) => {
                    self.link(kind::SUB, LinkScalar::None, &[lhs, rhs], out)
                }
                NumericOperationIr::Mul(BinaryOpIr { lhs, rhs, out }) => {
                    self.link(kind::MUL, LinkScalar::None, &[lhs, rhs], out)
                }
                NumericOperationIr::AddScalar(ScalarOpIr { lhs, rhs, out }) => match scalar(rhs) {
                    Some(s) => self.link(kind::ADD_SCALAR, LinkScalar::Of(s), &[lhs], out),
                    None => false,
                },
                NumericOperationIr::SubScalar(ScalarOpIr { lhs, rhs, out }) => match scalar(rhs) {
                    Some(s) => self.link(kind::ADD_SCALAR, LinkScalar::Negated(s), &[lhs], out),
                    None => false,
                },
                NumericOperationIr::MulScalar(ScalarOpIr { lhs, rhs, out }) => match scalar(rhs) {
                    Some(s) => self.link(kind::MUL_SCALAR, LinkScalar::Of(s), &[lhs], out),
                    None => false,
                },
                NumericOperationIr::DivScalar(ScalarOpIr { lhs, rhs, out }) => match scalar(rhs) {
                    Some(s) => self.link(kind_sfpu::DIV_SCALAR, LinkScalar::Of(s), &[lhs], out),
                    None => false,
                },
                _ => false,
            },
            OperationIr::Float(_, f) => {
                let unary = |k: u32, UnaryOpIr { input, out }: &UnaryOpIr, s: &mut State| {
                    s.link(k, LinkScalar::None, &[input], out)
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
        if ok {
            self.ops += 1;
        }
        ok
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
        if !self.link(kind, LinkScalar::None, &args, &m.out) {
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
        let outputs = self
            .made
            .iter()
            .filter(|(.., dead)| !dead)
            .map(|(t, src, _)| (t.clone(), *src))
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
        })
    }
}

impl DagMatch {
    /// The graph for [`sfpu_chain::plan`], scalars bound (`None` where one is missing or a
    /// recognised `sigmoid`'s is not the value it must be).
    pub fn graph(&self, lookup: impl Fn(u64) -> Option<burn_ir::ScalarIr>) -> Option<Graph> {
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
        let mut links = Vec::new();
        for l in &self.links {
            // The scalar converted as the backend's ops convert it (`to_f64() as f32`), negated
            // for `sub_scalar` after.
            let s = match l.scalar {
                LinkScalar::None => 0.0,
                LinkScalar::Of(s) => value(s)? as f32,
                LinkScalar::Negated(s) => -(value(s)? as f32),
            };
            links.push(Link::new(
                l.kind,
                [s, 0.0],
                l.args.iter().map(|&a| a.into()).collect(),
            ));
        }
        let outputs = self
            .outputs
            .iter()
            .filter_map(|(_, s)| match s {
                DagSrc::Link(k) => Some(*k),
                DagSrc::Input(_) => None,
            })
            .collect();
        Some(Graph {
            inputs: self.inputs.len(),
            links,
            outputs,
        })
    }

    /// The ops the graph runs as, estimated with every chain fitting its slot.
    fn estimated_ops(&self) -> usize {
        let graph = Graph {
            inputs: self.inputs.len(),
            links: self
                .links
                .iter()
                .map(|l| {
                    Link::new(
                        l.kind,
                        [1.0, 0.0],
                        l.args.iter().map(|&a| a.into()).collect(),
                    )
                })
                .collect(),
            outputs: self
                .outputs
                .iter()
                .filter_map(|(_, s)| match s {
                    DagSrc::Link(k) => Some(*k),
                    _ => None,
                })
                .collect(),
        };
        sfpu_chain::plan_with(&graph, |c| sfpu_chain::Chain::code(&c).map(|_| 0)).len()
    }
}

impl DagFuser {
    fn record(&mut self) {
        self.best = self.state.complete();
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
                if state.take_pattern(m) {
                    self.best = state.complete();
                }
            }
            return;
        }
        if !std::mem::take(&mut self.no_pattern) && Self::begins_pattern(operation) {
            let mut fuser = ChainFuser::new(&SILU_MUL);
            fuser.fuse(operation);
            self.pattern = Some((fuser, vec![operation.clone()]));
            return;
        }
        if self.state.take(operation) {
            self.record();
        } else {
            self.closed = true;
        }
    }

    fn finish(&mut self) -> TtOptimization {
        TtOptimization::Dag(
            self.best
                .take()
                .expect("finish called on a fuser with no graph"),
        )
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
        match &self.best {
            // Ready only where the graph runs as fewer ops than it has links; below a fixed
            // pattern of as many operations (their score is ten an operation).
            Some(m) => {
                let runs = m.estimated_ops();
                if runs < m.links.len() {
                    FuserProperties {
                        score: ((m.num_ops - runs) * 10).saturating_sub(5) as u64,
                        ready: true,
                    }
                } else {
                    FuserProperties {
                        score: 0,
                        ready: false,
                    }
                }
            }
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
