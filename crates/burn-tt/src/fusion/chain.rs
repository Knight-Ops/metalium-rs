//! A fuser for linear chains of operations: Burn compositions that reach the stream as a run of
//! small ops, each reading the one before (Burn's default `sigmoid`, `silu(gate) * up`).
//!
//! A [`Pattern`] is a list of [`Step`](patterns::Step)s and the step counts at which it is complete. The
//! [`ChainFuser`] follows the stream while it matches and keeps the longest complete match, so
//! `sigmoid`, `silu` and `silu(gate) * up` are one pattern with three ends. A match is only
//! complete when every tensor it made, other than its result, dies inside it: read for the last
//! time (`ReadWrite`) or dropped. A tensor read again later would otherwise have no handle,
//! since the optimization registers only its result.
//!
//! Scalars arrive as ids, bound only at execution (a plan is cached and reused with other
//! scalars), so a match records each with what it must be; [`ChainMatch::bind`] checks them.

mod patterns;
mod steps;

use patterns::Arg;
pub use patterns::{ChainKind, Expect};
pub(crate) use patterns::{
    Pattern, L2_CLIP, MUL_ADD, PICK_NORMALIZE, PICK_RENORMALIZE, RMS_NORM, SCALED_SOFTMAX,
    SILU_MUL, SOFTMAX, SUM_PRODUCTS,
};

use burn_fusion::{FuserProperties, FuserStatus, OperationFuser};
use burn_ir::{NumericOperationIr, OperationIr, ScalarIr, TensorId, TensorIr, TensorStatus};

use serde::{Deserialize, Serialize};

use super::TtOptimization;

/// Most operations a block may hold before a chain begins. burn-fusion groups an operation
/// with the block of the tensors it reads, and a block lasts while any fuser is open: a residual
/// `Add` keeps `ElementWiseFuser` open (it may be `add_relu`), so the norm that reads the sum
/// joins the `Add`'s block, one operation in. Only such an operation is passed over
/// ([`opens_another_fuser`]): passing over any other would keep blocks open that end today, and
/// a fuser that must begin a block (`ElementWiseFuser` on a matmul's bias `Add`) would never
/// begin one.
pub(crate) const MAX_LEAD: usize = 1;

/// The operations [`super::eltwise::ElementWiseFuser`] stays open on as a block's first.
fn opens_another_fuser(operation: &OperationIr) -> bool {
    matches!(
        operation,
        OperationIr::NumericFloat(
            _,
            NumericOperationIr::Add(_) | NumericOperationIr::LowerEqualElem(_)
        )
    )
}

/// A scalar operand as the fuser saw it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ScalarRef {
    /// A relative id, bound at execution.
    Id(u64),
    /// A literal value.
    Value(f64),
}

/// A complete match: what [`TtOptimization::Chain`] executes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChainMatch {
    pub kind: ChainKind,
    /// Each input as last read inside the match (its status says whether the match consumes it).
    pub inputs: Vec<TensorIr>,
    pub out: TensorIr,
    /// The results of the pattern's [`Pattern::keep`] steps, read after the match.
    pub kept: Vec<TensorIr>,
    pub scalars: Vec<(ScalarRef, Expect)>,
    /// Positions of the `Drop`s inside the match, run after the result is registered.
    pub drops: Vec<usize>,
    /// Operations before the chain, in the same block: run as themselves, first.
    pub lead: usize,
    pub num_ops: usize,
}

impl ChainMatch {
    /// The values of the bound ([`Expect::Bind`]) scalars, in order, or `None` when an exact one
    /// differs (or is missing): the chain is then not the pattern, and runs as its operations.
    /// `lookup` finds a relative id's value (`Context::scalars`).
    pub fn bind(&self, lookup: impl Fn(u64) -> Option<ScalarIr>) -> Option<Vec<f64>> {
        let mut bound = Vec::new();
        for (scalar, expect) in &self.scalars {
            let value = match scalar {
                ScalarRef::Value(v) => *v,
                ScalarRef::Id(id) => match lookup(*id)? {
                    ScalarIr::Float(v) => v,
                    _ => return None,
                },
            };
            match expect {
                Expect::Exact(e) if value.to_bits() != e.to_bits() => return None,
                Expect::Exact(_) => {}
                Expect::Bind => bound.push(value),
            }
        }
        Some(bound)
    }
}

/// A scalar operand as the stream carries it: a relative id, or a literal.
pub(super) fn scalar_ref(scalar: &ScalarIr) -> Option<ScalarRef> {
    match scalar {
        ScalarIr::UInt(id) => Some(ScalarRef::Id(*id)),
        ScalarIr::Float(v) => Some(ScalarRef::Value(*v)),
        _ => None,
    }
}

/// The match in progress.
#[derive(Clone, Debug, Default)]
struct Progress {
    /// Steps matched.
    steps: usize,
    /// Operations taken, `Drop`s included.
    ops: usize,
    /// The last step's result.
    chain: Option<TensorIr>,
    /// Each input as last read.
    inputs: Vec<TensorIr>,
    /// The tensors the chain made, a step each, and whether each has died inside it.
    made: Vec<(TensorId, bool)>,
    /// The same tensors as made.
    outs: Vec<TensorIr>,
    scalars: Vec<(ScalarRef, Expect)>,
    drops: Vec<usize>,
    /// Operations taken before the chain's first step ([`MAX_LEAD`]).
    lead: usize,
}

/// Fuser for one [`Pattern`].
#[derive(Clone, Debug)]
pub(crate) struct ChainFuser {
    pattern: &'static Pattern,
    progress: Progress,
    /// The longest complete match so far.
    best: Option<ChainMatch>,
    /// No further operation can extend the match.
    closed: bool,
}

impl ChainFuser {
    pub(crate) fn new(pattern: &'static Pattern) -> Self {
        Self {
            pattern,
            progress: Progress::default(),
            best: None,
            closed: false,
        }
    }

    /// Takes `operation` as the next step, or returns `false` (the progress is then stale and
    /// the fuser closes).
    fn step(&mut self, operation: &OperationIr) -> bool {
        let p = &mut self.progress;
        if let OperationIr::Drop(dropped) = operation {
            if let Some(made) = p.made.iter_mut().find(|(id, _)| *id == dropped.id) {
                made.1 = true;
            } else if !p.inputs.iter().any(|t| t.id == dropped.id) {
                return false;
            }
            p.drops.push(p.ops);
            p.ops += 1;
            return true;
        }
        let Some(step) = self.pattern.steps.get(p.steps) else {
            return false;
        };
        let Some(taken) = step.takes(operation, p.inputs.first().map(|x| x.dtype)) else {
            return false;
        };
        let scalar = match taken.scalar {
            None => None,
            Some((scalar, expect)) => match scalar_ref(scalar) {
                None => return false,
                Some(scalar) => Some((scalar, expect)),
            },
        };
        let mut reads = taken.reads.into_iter().flatten();
        if !reads.all(|(arg, tensor)| p.read(arg, tensor)) {
            return false;
        }
        p.scalars.extend(scalar);
        let out = taken.out;
        p.made.push((out.id, false));
        p.outs.push(out.clone());
        p.chain = Some(out.clone());
        p.steps += 1;
        p.ops += 1;
        true
    }

    /// Records a complete match if the pattern ends here and everything else the chain made
    /// is dead.
    fn record_end(&mut self) {
        let p = &self.progress;
        let Some(&(_, kind)) = self.pattern.ends.iter().find(|(n, _)| *n == p.steps) else {
            return;
        };
        let Some(out) = &p.chain else { return };
        let keep = self.pattern.keep;
        if p.made
            .iter()
            .enumerate()
            .any(|(k, (id, dead))| *id != out.id && !dead && !keep.contains(&k))
        {
            return;
        }
        self.best = Some(ChainMatch {
            kind,
            inputs: p.inputs.clone(),
            out: out.clone(),
            kept: keep.iter().map(|&k| p.outs[k].clone()).collect(),
            scalars: p.scalars.clone(),
            drops: p.drops.clone(),
            lead: p.lead,
            num_ops: p.ops,
        });
    }
}

impl Progress {
    /// Reads `tensor` as `arg`, or returns `false` when it is not that operand.
    fn read(&mut self, arg: Arg, tensor: &TensorIr) -> bool {
        let arg = match (arg, &self.chain) {
            // The first step's chain operand is input 0.
            (Arg::Chain, None) => Arg::Input(0),
            (arg, _) => arg,
        };
        match arg {
            Arg::Chain => {
                if self.chain.as_ref().map(|c| c.id) != Some(tensor.id) {
                    return false;
                }
            }
            Arg::Step(k) => {
                if self.made.get(k).map(|(id, _)| *id) != Some(tensor.id) {
                    return false;
                }
            }
            Arg::Input(k) => {
                if k < self.inputs.len() {
                    if self.inputs[k].id != tensor.id {
                        return false;
                    }
                    self.inputs[k] = tensor.clone();
                } else if k == self.inputs.len()
                    && !self.made.iter().any(|(id, _)| *id == tensor.id)
                    && !self.inputs.iter().any(|t| t.id == tensor.id)
                {
                    self.inputs.push(tensor.clone());
                } else {
                    return false;
                }
                return true;
            }
        }
        if tensor.status == TensorStatus::ReadWrite {
            if let Some(made) = self.made.iter_mut().find(|(id, _)| *id == tensor.id) {
                made.1 = true;
            }
        }
        true
    }
}

impl ChainFuser {
    /// The longest complete match so far.
    pub(crate) fn best(&self) -> Option<&ChainMatch> {
        self.best.as_ref()
    }
}

impl OperationFuser<TtOptimization> for ChainFuser {
    fn fuse(&mut self, operation: &OperationIr) {
        if self.closed {
            return;
        }
        if self.pattern.gate.is_some_and(|on| !on()) {
            self.closed = true;
            return;
        }
        if self.step(operation) {
            self.record_end();
            if self.progress.steps == self.pattern.steps.len() {
                self.closed = true;
            }
        } else if self.progress.steps == 0
            && self.progress.lead < MAX_LEAD
            && (opens_another_fuser(operation) || self.pattern.passes.is_some_and(|p| p(operation)))
        {
            // Not begun: the operation runs as itself, before the chain (a step may have bound
            // an operand before refusing, so the progress starts again).
            let (lead, ops) = (self.progress.lead + 1, self.progress.ops + 1);
            self.progress = Progress {
                lead,
                ops,
                ..Progress::default()
            };
        } else {
            self.closed = true;
        }
    }

    fn finish(&mut self) -> TtOptimization {
        let best = self.best.take();
        TtOptimization::Chain(Box::new(
            best.expect("finish called on a fuser with no match"),
        ))
    }

    fn reset(&mut self) {
        self.progress = Progress::default();
        self.best = None;
        self.closed = false;
    }

    fn status(&self) -> FuserStatus {
        if self.closed {
            FuserStatus::Closed
        } else {
            FuserStatus::Open
        }
    }

    fn properties(&self) -> FuserProperties {
        match &self.best {
            // Above `ElementWiseFuser`'s 5 a fused op: a chain replaces more dispatches. The
            // operations before it are not fused, and do not count.
            Some(m) => FuserProperties {
                score: ((m.num_ops - m.lead) * 10) as u64,
                ready: true,
            },
            None => FuserProperties {
                score: 0,
                ready: false,
            },
        }
    }

    fn len(&self) -> usize {
        match &self.best {
            Some(m) => m.num_ops,
            None => self.progress.ops,
        }
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<TtOptimization>> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests;
