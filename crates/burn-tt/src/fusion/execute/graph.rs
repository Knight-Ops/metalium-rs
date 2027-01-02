//! Running an element-wise graph ([`crate::fusion::dag`]) as the ops that
//! [`tt_kernels::sfpu::chain::plan`] cuts it into.

use std::ops::Range;

use burn_backend::ops::FloatTensorOps;
use burn_backend::{DType, Shape, TensorMetadata};
use burn_ir::TensorIr;
use tt_kernels::kind;
use tt_kernels::sfpu::chain::{self as sfpu_chain, Chain, Graph, Link, LinkOp, Segment, Src};
use tt_kernels::sfpu::Scope;
use tt_kernels::sfpu::SfpuOp;

use super::Run;
use crate::fusion::count;
use crate::fusion::dag::{DagMatch, DagSrc};
use crate::server::note;
use crate::storage::StorageFormat;
use crate::tensor::stored_dims;
use crate::{ElementwiseMode, TtBackend, TtTensor};

/// A graph's shape `[.., k w]`, and its split view's `[.., k, w]`.
struct Split {
    whole: Vec<usize>,
    view: Vec<usize>,
}

/// The real shapes of a graph's tensors: the fuser saw relative ones.
struct Shapes {
    inputs: Vec<Vec<usize>>,
    /// Each link's result's: one of the split view is the graph's matrix as it lies.
    links: Vec<Vec<usize>>,
    split: Option<Split>,
    /// Tiles in a column block; 0 in a graph without them.
    block: usize,
}

impl Shapes {
    /// `None` where the operands read as column blocks are none: the split view `[.., k, w]` is not of
    /// `[.., k w]` with `w` whole tiles, or an operand is not `[.., k]`.
    fn of(run: &Run<'_>, m: &DagMatch) -> Option<Self> {
        let real = |t: &TensorIr| run.global(t).shape.to_vec();
        let inputs: Vec<_> = m.inputs.iter().map(real).collect();
        let split = m.split.as_ref().map(|(whole, view)| Split {
            whole: real(whole),
            view: real(view),
        });
        let link = |out: &TensorIr| match (&split, real(out)) {
            (Some(split), out) if out == split.view => split.whole.clone(),
            (_, out) => out,
        };
        let links = m.links.iter().map(|l| link(&l.out)).collect();
        let block = match &split {
            Some(Split { whole, view }) if !m.blocks.is_empty() => {
                let r = whole.len();
                let holds = r >= 1
                    && view.len() == r + 1
                    && view[..r - 1] == whole[..r - 1]
                    && view[r - 1] * view[r] == whole[r - 1]
                    && view[r] % 32 == 0
                    && m.blocks.iter().all(|&k| inputs[k] == view[..r]);
                if !holds {
                    return None;
                }
                view[r] / 32
            }
            _ => 0,
        };
        Some(Self {
            inputs,
            links,
            split,
            block,
        })
    }

    /// The rows a row sum over `a` sums.
    fn rows_of(&self, a: DagSrc) -> Option<u32> {
        let shape = match a {
            DagSrc::Input(k) => &self.inputs[k],
            DagSrc::Link(k) => &self.links[k],
        };
        u32::try_from(shape[shape.len().checked_sub(2)?]).ok()
    }
}

/// Every row count a run may be built for: each tensor's rows of a tile.
struct Rows(Vec<u32>);

impl Rows {
    fn of(shapes: &Shapes) -> Self {
        let each = shapes.inputs.iter().chain(&shapes.links);
        let mut rows: Vec<u32> = each
            .filter_map(|s| stored_dims(s))
            .map(|[r, _]| r.min(32) as u32)
            .collect();
        rows.sort_unstable();
        rows.dedup();
        Self(rows)
    }

    /// Whether the chain `kind`'s program fits its slot at every row count, of a column too where it may
    /// read one.
    fn fit(&self, kind: SfpuOp) -> bool {
        let col = sfpu_chain::get(kind).is_some_and(|c| c.inputs() == 2 && c.reduces().is_none());
        self.0.iter().all(|&r| {
            let at = tt_kernels::tensor::eltwise_rows(kind, r as usize);
            sfpu_chain::fits(kind, at)
                && (!col || sfpu_chain::fits_as(kind, at, tt_kernels::sfpu::ops::Broadcast::Col))
        })
    }
}

/// Whether every one of `tensors` is plain F32 on one device whose element-wise ops are the SFPU's: where
/// a chain is bit for bit the ops it stands for.
fn on_the_sfpu(tensors: &[TtTensor]) -> bool {
    let device = tensors[0].device;
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32 && t.storage_format() == StorageFormat::F32 && t.device == device
    };
    tensors.iter().all(plain)
        && crate::server::supports_dram(device)
        && crate::server::elementwise_mode(device) == ElementwiseMode::Sfpu
}

impl Run<'_> {
    /// Runs `m` as the ops its graph is cut into, where its scalars hold and its operands are
    /// [`on_the_sfpu`]; else its operations as themselves.
    pub(in crate::fusion) fn graph(&mut self, m: &DagMatch) {
        // The ops passed over before the graph run first: the graph reads their results.
        self.as_recorded(0..m.lead);
        let Some((graph, shapes)) = self.bound(m) else {
            return self.as_recorded(m.lead..m.num_ops);
        };
        // Looked at, not taken, until the graph is known to run.
        let peeked: Vec<TtTensor> = m.inputs.iter().map(|t| self.peek(t)).collect();
        let stored = |t: &TtTensor| stored_dims(&t.shape().to_vec()).is_some();
        if !(on_the_sfpu(&peeked) && peeked.iter().all(stored)) {
            return self.as_recorded(m.lead..m.num_ops);
        }
        drop(peeked);
        let rows = Rows::of(&shapes);
        let segments = planned(&graph, &rows);
        let inputs = m.inputs.iter().map(|t| self.float(t)).collect();
        count("tt_chain");
        let mut values = Values {
            m,
            inputs,
            links: vec![None; graph.links.len()],
            graph,
            shapes,
            rows,
        };
        {
            let _op = crate::report::enter("tt_chain", true);
            for segment in &segments {
                values.run(segment);
            }
        }
        for (t, src) in &m.outputs {
            let global = self.global(t);
            let made = values.of((*src).into());
            // An alias of another shape (the split view's, a column block's) is the value reshaped.
            let made = match made.shape() == global.shape {
                true => made,
                false => TtBackend::float_reshape(made, global.shape.clone()),
            };
            self.register(&global, made);
        }
        self.drops(&m.drops);
    }

    /// `m`'s graph with its scalars and shapes, `None` where one is not what the graph needs.
    fn bound(&self, m: &DagMatch) -> Option<(Graph, Shapes)> {
        let shapes = Shapes::of(self, m)?;
        let rows = |link: usize| shapes.rows_of(m.links[link].args[0]);
        Some((m.graph(|id| self.scalar(id), rows)?, shapes))
    }
}

/// The ops `graph` runs as. In a training step that is traced, a link whose number moved from step to step is a
/// run of its own, whose op can read the number ([`note::apart`]).
fn planned(graph: &Graph, rows: &Rows) -> Vec<Segment> {
    let numbers: Vec<(usize, u32)> = (graph.links.iter().enumerate())
        .filter_map(|(k, l)| Some((k, number_of(l)?)))
        .collect();
    let bits: Vec<u32> = numbers.iter().map(|n| n.1).collect();
    let apart = note::apart(&bits);
    if !apart.contains(&true) {
        return sfpu_chain::plan(graph, |kind| rows.fit(kind));
    }
    // The planner sees links, not where they are: those kept apart are marked by their unused second scalar.
    const APART: f32 = f32::INFINITY;
    let mut marked = graph.clone();
    for ((k, _), _) in numbers.iter().zip(&apart).filter(|(_, &apart)| apart) {
        if let LinkOp::Each(kind, [number, _]) = marked.links[*k].op {
            marked.links[*k].op = LinkOp::Each(kind, [number, APART.into()]);
        }
    }
    let is_apart = |l: &Link| matches!(l.op, LinkOp::Each(_, [_, mark]) if mark.get() == APART);
    sfpu_chain::plan_with(&marked, |chain| {
        if chain.links().iter().any(is_apart) {
            return None;
        }
        chain.code(Scope::TILE)?;
        let kind = sfpu_chain::intern(chain)?;
        rows.fit(kind).then_some(kind)
    })
}

/// The bits of `link`'s number, where the op it stands for could read it from GDDR.
fn number_of(link: &Link) -> Option<u32> {
    match link.op {
        LinkOp::Each(kind, [number, second]) if second.get().to_bits() == 0 => {
            kind.with_number_read().map(|_| number.get().to_bits())
        }
        _ => None,
    }
}

/// A graph's values, as its runs make them.
struct Values<'a> {
    m: &'a DagMatch,
    graph: Graph,
    shapes: Shapes,
    rows: Rows,
    inputs: Vec<TtTensor>,
    /// The links' results that a run has left.
    links: Vec<Option<TtTensor>>,
}

impl Values<'_> {
    fn of(&self, src: Src) -> TtTensor {
        match src {
            Src::Input(k) => self.inputs[k].clone(),
            Src::Link(k) => self.links[k].clone().expect("a result read ends a run"),
        }
    }

    fn all(&self, args: &[Src]) -> Vec<TtTensor> {
        args.iter().map(|&a| self.of(a)).collect()
    }

    /// Whether `src` is an operand read as column blocks.
    fn is_block(&self, src: &Src) -> bool {
        matches!(src, Src::Input(k) if self.m.blocks.contains(k))
    }

    /// Runs `segment`: as one op, or its links one by one as the separate ops would run.
    fn run(&mut self, segment: &Segment) {
        let end = segment.links.end - 1;
        // The graph's end, rounded to BF16 as it is packed.
        let rounded = self.m.rounded.is_some() && end + 1 == self.graph.links.len();
        match self.fused(segment, rounded.then_some(DType::BF16)) {
            Some(out) => {
                count("tt_chain_ops");
                self.links[end] = Some(out);
            }
            None => self.one_by_one(segment.links.clone()),
        }
        if rounded {
            // Already BF16 where the run rounded it: no cast then.
            let made = self.links[end].take().expect("made above");
            self.links[end] = Some(crate::ops::cast_native(made, DType::BF16));
        }
    }

    /// A run as one op, if it takes the operands: several links, or one that reads column blocks.
    /// `to`: [`chain_op`]'s.
    fn fused(&self, segment: &Segment, to: Option<DType>) -> Option<TtTensor> {
        let out = Shape::from(self.shapes.links[segment.links.end - 1].clone());
        let args = self.all(&segment.args);
        let mut blocks = (0..args.len()).filter(|&p| self.is_block(&segment.args[p]));
        match (blocks.next(), blocks.next()) {
            (None, _) => chain_op(segment.chain?, &args, out, to, &self.rows),
            (Some(p), None) => {
                let kind = segment.chain.or_else(|| self.alone(segment))?;
                chain_spread_op(kind, &args, p, self.shapes.block, out, &self.rows)
            }
            _ => None,
        }
    }

    /// The chain of `segment`'s one link, which the planner leaves as the link's own op. That op has no
    /// column-block operand, and as reshapes and a broadcast it would copy the matrix twice.
    fn alone(&self, segment: &Segment) -> Option<SfpuOp> {
        let [link] = &self.graph.links[segment.links.clone()] else {
            return None;
        };
        let args = (0..link.args.len()).map(Src::Input).collect();
        let chain = Chain::new(link.args.len(), vec![Link { op: link.op, args }]);
        sfpu_chain::intern(chain.ok()?)
    }

    fn one_by_one(&mut self, links: Range<usize>) {
        for k in links {
            let link = &self.graph.links[k];
            let args = self.all(&link.args);
            let block = link.args.iter().position(|a| self.is_block(a));
            let made = match (block, &self.shapes.split) {
                (Some(p), Some(split)) => block_link_op(link, &args, p, split),
                _ => link_op(link, &args),
            };
            self.links[k] = Some(made);
            count("tt_chain_ops");
        }
    }
}

/// `chain` with its operand `k` as operand `to(k)`.
fn renumbered(chain: &Chain, to: impl Fn(usize) -> usize) -> Option<SfpuOp> {
    let operand = |a: &Src| match *a {
        Src::Input(k) => Src::Input(to(k)),
        link @ Src::Link(_) => link,
    };
    let links = chain.links().iter().map(|l| Link {
        op: l.op,
        args: l.args.iter().map(operand).collect(),
    });
    sfpu_chain::intern(Chain::new(chain.inputs(), links.collect()).ok()?)
}

/// A run of several links as one op on `args` (its result `out`): the same shape, a column as its
/// second operand (its first, the chain's operands swapped), or a row sum's rows
/// ([`crate::ops::float::float_chain_f32`]); `None` where none holds. `to`: the element type asked
/// for, which a run of one shape makes itself; another's result is F32.
fn chain_op(
    kind: SfpuOp,
    args: &[TtTensor],
    out: Shape,
    to: Option<DType>,
    rows: &Rows,
) -> Option<TtTensor> {
    let chain = sfpu_chain::get(kind)?;
    let refs: Vec<&TtTensor> = args.iter().collect();
    if chain.reduces().is_none() && args.iter().all(|t| t.shape() == out) {
        return crate::ops::float::float_eltwise_f32_as(kind, [0.0; 2], &refs, to);
    }
    if let Some(t) = crate::ops::float::float_chain_f32(kind, &refs, out.clone()) {
        return Some(t);
    }
    // A column first: the chain with its two operands swapped, the column second.
    if args.len() != 2 || chain.reduces().is_some() {
        return None;
    }
    let swapped = renumbered(&chain, |k| 1 - k)?;
    if !rows.fit(swapped) {
        return None;
    }
    crate::ops::float::float_chain_f32(swapped, &[&args[1], &args[0]], out)
}

/// A run of several links as one op on `args` (its result `out`, the graph's matrix) where
/// `args[p]` is a column-block operand (`[.., k]`, each of its columns a block of `block` tiles of
/// the others' last dimension): `args[p]` spread on the card
/// ([`crate::server::spread_cols`]), then the run's chain with it last
/// ([`crate::server::eltwise_spread`]), bit for bit the run's links over `args[p]` broadcast.
/// `None` where that does not hold: the caller runs the links.
fn chain_spread_op(
    kind: SfpuOp,
    args: &[TtTensor],
    p: usize,
    block: usize,
    out: Shape,
    rows: &Rows,
) -> Option<TtTensor> {
    let chain = sfpu_chain::get(kind)?;
    let n = args.len();
    if !(2..=3).contains(&n) || chain.inputs() != n || chain.reduces().is_some() || block == 0 {
        return None;
    }
    // The column blocks last: the chain with the operands after them one earlier.
    let kind = match p == n - 1 {
        true => kind,
        false => renumbered(&chain, |k| match k.cmp(&p) {
            std::cmp::Ordering::Less => k,
            std::cmp::Ordering::Equal => n - 1,
            std::cmp::Ordering::Greater => k - 1,
        })?,
    };
    if !rows.fit(kind) || !on_the_sfpu(args) || !args.iter().all(TtTensor::is_storable) {
        return None;
    }
    let whole: Vec<&TtTensor> = (0..n).filter(|&k| k != p).map(|k| &args[k]).collect();
    let stored = |t: &TtTensor| stored_dims(&t.shape().to_vec());
    let (dims, blocks) = (stored(whole[0])?, stored(&args[p])?);
    if whole.iter().any(|t| t.shape() != out)
        || dims[1] % 32 != 0
        || dims[1] / 32 != blocks[1] * block
        || blocks[0] != dims[0]
    {
        return None;
    }
    let device = whole[0].device;
    let spread_dims = [dims[0].div_ceil(32) * blocks[1] * 32, 32];
    let source = crate::ops::plain_dram(&args[p]);
    let (spread, _) = crate::server::spread_cols(device, source.buffer.id, spread_dims);
    drop(source);
    let drams: Vec<_> = whole.iter().map(|t| crate::ops::plain_dram(t)).collect();
    let op = tt_kernels::tensor::Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let (second, third, at) = match drams.get(1) {
        None => (spread, None, [block, 0]),
        Some(second) => (second.buffer.id, Some(spread), [0, block]),
    };
    let first = drams[0].buffer.id;
    let (id, got) = crate::server::eltwise_spread(device, op, first, Some(second), third, at, dims);
    drop(drams);
    crate::server::free(device, spread);
    count("tt_chain_blocks");
    let made = crate::ops::device_result_shaped(device, id, got, out, DType::F32);
    Some(made)
}

/// A column-block link (`args[p]` an operand `[.., k]`) as the ops it stands for: the other
/// operand (the graph's matrix) reshaped to the split view, `args[p]` to `[.., k, 1]`,
/// the backend's broadcast op in the link's operand order, and its result reshaped back.
fn block_link_op(link: &Link, args: &[TtTensor], p: usize, split: &Split) -> TtTensor {
    let Split { whole, view } = split;
    let reshaped =
        |t: &TtTensor, s: &[usize]| TtBackend::float_reshape(t.clone(), Shape::from(s.to_vec()));
    let column = [&view[..view.len() - 1], &[1]].concat();
    let shaped = |k: usize| reshaped(&args[k], if k == p { &column } else { view });
    reshaped(&broadcast(link.op, shaped(0), shaped(1)), whole)
}

/// One link as the separate op it stands for: a row sum as `sum_dim` over its rows, a broadcast
/// addition, subtraction or product as the backend's op, any other on operands of one shape.
fn link_op(link: &Link, args: &[TtTensor]) -> TtTensor {
    let shape = args[0].shape();
    let LinkOp::Each(kind, scalars) = link.op else {
        return crate::ops::float::float_sum_dim(args[0].clone(), shape.num_dims() - 2);
    };
    if args.iter().any(|t| t.shape() != shape) {
        return broadcast(link.op, args[0].clone(), args[1].clone());
    }
    let args: Vec<&TtTensor> = args.iter().collect();
    crate::ops::float::float_eltwise_f32(kind, scalars.map(tt_kernels::memo::Scalar::get), &args)
        .unwrap_or_else(|| panic!("element-wise kind {kind:#x} refused on F32 operands"))
}

/// `op` of `a` and `b`, one of them broadcast: the fuser takes a link that broadcasts only of these.
fn broadcast(op: LinkOp, a: TtTensor, b: TtTensor) -> TtTensor {
    match op {
        LinkOp::Each(kind::ADD, _) => TtBackend::float_add(a, b),
        LinkOp::Each(kind::SUB, _) => TtBackend::float_sub(a, b),
        LinkOp::Each(kind::MUL, _) => TtBackend::float_mul(a, b),
        op => panic!("{op:?} given a broadcast operand"),
    }
}
