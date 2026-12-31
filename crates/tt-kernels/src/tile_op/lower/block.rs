//! Lowering a contraction dealt in blocks ([`block_jobs`]).
//!
//! [`Contracted`] is what every block shares; a [`Block`] is one block as one unit runs it, and a
//! [`Link`] one chunk of its terms. A link's steps are its gather ([`Contracted::gather`]), the
//! body's kernel and its scatter, and before them a list of reads ahead where the unit's barrier
//! may be read past ([`Contracted::read_ahead`]).

use std::ops::Range;

use tt_isa::dm::record::{self, TensorRef};
use tt_isa::format::TileFormat;

use super::super::ahead::{self, WAIT_FOR_READS_AHEAD};
use super::super::distribute::{half_of, Deal};
use super::super::{
    allocate, Access, At, Chunk, Combine, Dim, IterKind, Layout, Microkernel, RunCode, TileMap,
    TileOp,
};
use super::{reload, tiles_of, WAIT_FOR_PARTIAL};
use crate::job::IDLE;
use crate::tensor::{self, Job, Result, Step, TensorError};

/// The contraction a domain of two parallel iterators and one reduction holds: `(a, b)`, the
/// operands of the pair, and whether each is stored transposed.
struct Contraction {
    a: usize,
    b: usize,
    transposed: [bool; 2],
}

fn contraction(op: &TileOp) -> Result<(Contraction, [usize; 3])> {
    let parallel: Vec<usize> = op.parallel().collect();
    let reductions: Vec<usize> = op.reductions().collect();
    let (&[p, q], &[k]) = (&parallel[..], &reductions[..]) else {
        return Err(TensorError::Shape(format!(
            "a contraction over parallel {parallel:?} and reductions {reductions:?}"
        )));
    };
    let plain = |i| Dim::Iter {
        iter: i,
        wrap: None,
    };
    // Each operand's map read as `[x, k]` (`A`) or `[k, y]` (`B`), either way round.
    let side = |m: TileMap, x: usize, a: bool| match (m.rows, m.cols) {
        (r, c) if r == plain(x) && c == plain(k) => Some(!a),
        (r, c) if r == plain(k) && c == plain(x) => Some(a),
        _ => None,
    };
    let find = |x: usize, a: bool| {
        op.operands
            .iter()
            .enumerate()
            .find_map(|(o, acc)| side(acc.map, x, a).map(|t| (o, t)))
    };
    match (find(p, true), find(q, false)) {
        (Some((a, ta)), Some((b, tb))) if a != b => Ok((
            Contraction {
                a,
                b,
                transposed: [ta, tb],
            },
            [p, k, q],
        )),
        _ => Err(TensorError::Shape(format!(
            "no operand pair of maps {:?} contracts iterator {k}",
            op.operands.iter().map(|a| a.map).collect::<Vec<_>>()
        ))),
    }
}

/// `record::gather_a_format` or `gather_b_format` of an edge read in its own format, 0 for FP32.
fn edge_format(a: &Access, of: fn(tt_isa::tile::L1Format) -> Option<u32>) -> Result<u32> {
    let f = a.format();
    if f == TileFormat::FP32 {
        return Ok(0);
    }
    of(f.l1()).ok_or_else(|| TensorError::Shape(format!("no gather reads a {f:?} edge")))
}

/// A gather's flags and `B` reference for a transposed `B` read a channel's run a request
/// ([`Microkernel::channel_runs`], `tensor::channel_runs`): `op(B)`'s one column is `B`'s
/// tiles `first..first + count` (`br`, the record's), and an interleaved tensor over `n` channels
/// is, slot for slot, the same tensor laid by column over a grid `n` tiles wide (`TensorRef`:
/// tile `t` on channel `t % n` at slot `t / n` either way, column `t % n` row `t / n`). With
/// `first` on a channel boundary, the record reads that grid's `n` columns, `count / n` rows each
/// from row `first / n`, by column into L1 (`record::REF_L1_BY_COLUMN`, `record::BSpan`): run
/// `c` is `K` tiles `c, c + n, ...`, which the body's pairs name there. The tiles land whole, as
/// the unpacker transposes them (so the record names `B` untransposed); `A` is the packed row's,
/// read before the gather, never by it.
fn channel_runs(
    flags: u32,
    br: TensorRef,
    n: usize,
    count: usize,
    cols: std::ops::Range<usize>,
) -> Result<(u32, [[u32; 8]; 2])> {
    let first = br.first as usize;
    if cols != (0..1)
        || br.col_tiles != 0
        || br.n as usize != n
        || n == 0
        || count % n != 0
        || first % n != 0
        || flags & record::GATHER_A_RESIDENT == 0
        || flags & record::GATHER_B_TRANSPOSED == 0
        || flags & record::GATHER_B_UNPACK_TRANSPOSE == 0
    {
        return Err(TensorError::Shape(format!(
            "a gather of `B` by channel runs takes one column of a transposed, interleaved `B` \
             whose {count} tiles from tile {first} make whole runs over its {n} channels, beside \
             a resident `A` (columns {cols:?}, flags {flags:#x})"
        )));
    }
    let run = count / n;
    let columns = TensorRef {
        ct: n as u32,
        col_tiles: (first / n + run) as u32,
        // A reference laid by column names no slot: the gather's format flags size it.
        slot: 0,
        ..br
    };
    let mut b = columns.encode();
    b[0][4] |= record::REF_L1_BY_COLUMN;
    crate::tensor::CHANNEL_RUN_GATHERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // The count of `K` tiles is the run's, `B` untransposed: bits 8-24 and its transpose flags.
    let kt_bits = ((1u32 << 25) - 1) & !0xff;
    let flags =
        (flags & !kt_bits & !record::GATHER_B_TRANSPOSED & !record::GATHER_B_UNPACK_TRANSPOSE)
            | (run as u32) << 8;
    Ok((flags, b))
}

/// The jobs of a contraction dealt in blocks: a job a block, three steps a chunk of its terms, the
/// chunks as the reduction's contract says:
/// - [`Combine::InDst`]: one chunk of every term, staged in alternating halves where the deal is
///   pipelined (a unit's runs alternate);
/// - [`Combine::L1Halves`]: chunks alternating halves, the results written by the last;
/// - [`Combine::GddrPartials`]: blocks of one tile, each chunk after the first waiting for the
///   last's write and reloading the partial from the result after its reads, every chunk written.
///
/// A held first operand ([`Microkernel::holds`]) is not read again by a unit's run that needs
/// the same tiles in the same slots: a packed one reads none, a tiled one is marked resident
/// (`GATHER_A_RESIDENT`). A unit's first run, staged in place, reads its `STREAM`ed operand
/// ahead where [`TileOp::ahead`] allows (a `BUSY_PREFETCH` list, the gather waiting for it); a unit's
/// first block of one tile row reads its first two chunks' `B`, which fill both halves.
pub(super) fn block_jobs(op: &TileOp, deal: &Deal, units: usize, first: usize) -> Result<Vec<Job>> {
    let units = units.max(1);
    let contracted = Contracted::of(op, deal, units)?;
    let mut held: Vec<Option<Held>> = vec![None; units];
    // A shared deal's order, a hole an empty job (`distribute::Shared`).
    let order: Vec<Option<usize>> = match &deal.shared {
        Some(shared) => shared.order.clone(),
        None => (0..deal.blocks.len()).map(Some).collect(),
    };
    order
        .iter()
        .enumerate()
        .map(|(r, block)| match block {
            Some(block) => {
                let [rows, cols] = &deal.blocks[*block];
                let block = contracted.block(first + r, rows, cols);
                contracted.job(&block, &mut held[block.turn % units])
            }
            None => Ok(Vec::new()),
        })
        .collect()
}

/// The first operand's tiles (rows, terms) that a unit's last run left in its slots, and the
/// first of those.
type Held = (Range<usize>, Range<usize>, u64);

/// Where a run's first operand is read from.
enum FirstOperand {
    /// Its tiles, by the gather's record.
    Tiles,
    /// The row packed `[K / 32, 32]` ([`Layout::Packed`]), before the gather.
    Packed(TensorRef),
    /// A stack ([`Layout::Stacked`]) of `terms` terms a tile, before the gather.
    Stacked { stack: TensorRef, terms: usize },
}

/// The order a run's slots hold the second operand's tiles in.
#[derive(Copy, Clone, PartialEq, Eq)]
enum SecondOrder {
    AsGathered,
    /// [`Microkernel::by_column`].
    ByColumn,
    /// [`Microkernel::channel_runs`], over this many channels.
    ChannelRuns(usize),
}

/// The development probes that skip reads (`tensor::probing_*`).
struct Probes {
    skip_a: bool,
    skip_a_rereads: bool,
    skip_b: bool,
    skip_gathers: bool,
}

/// A contraction, as each of its blocks is lowered.
struct Contracted<'a> {
    op: &'a TileOp,
    combine: Combine,
    /// The blocks' runs are staged in alternating halves of the arena.
    pipelined: bool,
    units: usize,
    pair: Contraction,
    a: TensorRef,
    a_from: FirstOperand,
    b: TensorRef,
    b_order: SecondOrder,
    /// The body transposes `B` as it unpacks it.
    unpacks_b: bool,
    /// The result's reference, as a record names it.
    result: [[u32; 8]; 2],
    /// The record's format bits, both operands'.
    formats: u32,
    /// The outer iterator's tile rows, and the rows of its last that hold data (0: all).
    rows: usize,
    ragged: usize,
    /// The result's tiles a row.
    cols: usize,
    /// Each chunk's first term and how many it has, in the order they run.
    chunks: Vec<(usize, usize)>,
    probes: Probes,
}

/// One block, as job `turn` of its deal.
struct Block<'a> {
    turn: usize,
    rows: &'a Range<usize>,
    cols: &'a Range<usize>,
    /// The rows of its last tile row that hold data.
    live: u32,
}

/// One chunk of a block's terms, its code placed.
struct Link {
    /// Its place in the block's chain, its first term and how many it has.
    c: usize,
    k0: usize,
    count: usize,
    half: Option<u8>,
    code: RunCode,
    a_at: u64,
    b_at: u64,
    /// The terms of `A` its slots hold, and the first of those slots.
    terms: Range<usize>,
    terms_at: u64,
    /// The slots hold them already.
    resident: bool,
}

/// `flag` where `on`.
fn when(on: bool, flag: u32) -> u32 {
    if on {
        flag
    } else {
        0
    }
}

impl<'a> Contracted<'a> {
    fn of(op: &'a TileOp, deal: &Deal, units: usize) -> Result<Self> {
        let (pair, [p, k, q]) = contraction(op)?;
        let combine = match op.domain[k].kind {
            IterKind::Reduction(c) => c.combine,
            IterKind::Parallel => unreachable!("a contraction's reduction"),
        };
        let (a, b) = (&op.operands[pair.a], &op.operands[pair.b]);
        let (ra, rb) = (tiles_of(a)?, tiles_of(b)?);
        let a_from = match a.layout {
            Layout::Packed { row, .. } => FirstOperand::Packed(row),
            Layout::Stacked { rows, stack, .. } => FirstOperand::Stacked {
                stack,
                terms: 32 / rows,
            },
            _ => FirstOperand::Tiles,
        };
        let result = op
            .results
            .first()
            .ok_or_else(|| TensorError::Shape("a contraction has no result".into()))?;
        let result = tiles_of(result)?.encode();
        let formats =
            edge_format(a, record::gather_a_format)? | edge_format(b, record::gather_b_format)?;
        let packed = matches!(a_from, FirstOperand::Packed(_));
        let b_order = second_order(&*op.body, &pair, rb, packed)?;
        let probes = Probes {
            skip_a: tensor::probing_skip_a(),
            skip_a_rereads: tensor::probing_skip_a_rereads(),
            skip_b: tensor::probing_skip_batched_b(),
            skip_gathers: tensor::probing_skip_block_gathers(),
        };
        let reversed = tensor::probing_reverse_chunks() && !packed;
        Ok(Contracted {
            op,
            combine,
            pipelined: deal.pipelined,
            units,
            a: ra,
            a_from,
            b: rb,
            b_order,
            unpacks_b: op.body.transposes(pair.b),
            result,
            formats,
            rows: op.domain[p].tiles(),
            ragged: op.domain[p].elems % 32,
            cols: op.domain[q].tiles(),
            chunks: chunks(combine, op.weight(), reversed),
            probes,
            pair,
        })
    }

    fn packed(&self) -> bool {
        matches!(self.a_from, FirstOperand::Packed(_))
    }

    fn block<'b>(&self, turn: usize, rows: &'b Range<usize>, cols: &'b Range<usize>) -> Block<'b> {
        let ragged = rows.end == self.rows && self.ragged != 0;
        Block {
            turn,
            rows,
            cols,
            live: if ragged { self.ragged as u32 } else { 32 },
        }
    }

    /// One block's job, `held` what its unit's slots hold of `A` before it, and then after it.
    fn job(&self, block: &Block<'_>, held: &mut Option<Held>) -> Result<Job> {
        let [gather_what, scatter_what] = self.op.body.lists(false);
        let mut steps = Vec::with_capacity(3 * self.chunks.len());
        for c in 0..self.chunks.len() {
            let link = self.link(block, c, held)?;
            let mut gather = self.gather(block, &link)?;
            self.read_ahead(block, &link, &mut gather, &mut steps);
            let scatter = self.scatter(block, &link);
            steps.extend([
                Step::List {
                    what: gather_what,
                    entries: gather,
                },
                Step::Kernel {
                    programs: link.code.programs,
                    init: link.code.init,
                    mop: Box::new(link.code.mop),
                    half: link.half,
                },
                Step::List {
                    what: scatter_what,
                    entries: scatter,
                },
            ]);
        }
        Ok(steps)
    }

    fn link(&self, block: &Block<'_>, c: usize, held: &mut Option<Held>) -> Result<Link> {
        let (k0, count) = self.chunks[c];
        let half = match self.combine {
            Combine::InDst => self.pipelined.then(|| half_of(block.turn, self.units)),
            Combine::L1Halves { .. } => Some((c % 2) as u8),
            Combine::GddrPartials { .. } => None,
        };
        let chunk = Chunk {
            c,
            k0,
            tiles: [block.rows.len(), count, block.cols.len()],
            live: block.live,
            half,
        };
        // A chain's halves are the body's own buffers; only a pipelined run is staged in a
        // half of the arena.
        let staged = match self.combine {
            Combine::InDst => half,
            Combine::L1Halves { .. } | Combine::GddrPartials { .. } => None,
        };
        let code = allocate::run(&*self.op.body, &At::Block(&chunk), staged)?;
        let (Some(a_at), Some(b_at)) = (code.operands[self.pair.a], code.operands[self.pair.b])
        else {
            return Err(TensorError::Shape(
                "a contraction's body names no slots for its pair".into(),
            ));
        };
        let (terms, terms_at) = code.resident.clone().unwrap_or((k0..k0 + count, a_at));
        let now = (block.rows.clone(), terms.clone(), terms_at);
        let holds = self.op.body.holds(self.pair.a);
        let resident = (self.skips_a(block) && self.combine == Combine::InDst)
            || (holds && held.as_ref() == Some(&now));
        *held = Some(now);
        Ok(Link {
            c,
            k0,
            count,
            half,
            code,
            a_at,
            b_at,
            terms,
            terms_at,
            resident,
        })
    }

    fn skips_a(&self, block: &Block<'_>) -> bool {
        self.probes.skip_a || (self.probes.skip_a_rereads && block.cols.start != 0)
    }

    /// What a link reads before its kernel: `A` where it is not read as its tiles, the gather's
    /// record, and between a wait and a reload where the link takes up a partial from GDDR.
    fn gather(&self, block: &Block<'_>, link: &Link) -> Result<Vec<[u32; 8]>> {
        if matches!(self.combine, Combine::L1Halves { .. })
            && !self.packed()
            && self.probes.skip_gathers
        {
            return Ok(vec![IDLE]);
        }
        let resumes = link.c > 0 && matches!(self.combine, Combine::GddrPartials { .. });
        let mut gather = Vec::new();
        if resumes {
            gather.push(WAIT_FOR_PARTIAL);
        }
        // The tiles that hold the link's terms, `each` a tile.
        let mut read_run = |tiles: Range<usize>, of: TensorRef, ct: u32| {
            let (first, count) = (tiles.start as u32, tiles.len() as u32);
            let to = link.terms_at as u32;
            gather.push([record::READ_RUN, first, count, to, 0, ct, 0, 0]);
            gather.extend(of.encode());
        };
        match self.a_from {
            FirstOperand::Packed(row) if !link.resident => {
                let (lo, hi) = (link.terms.start / 32, (link.terms.end - 1) / 32);
                read_run(lo..hi + 1, row, 1);
            }
            FirstOperand::Stacked { stack, terms } => {
                let (lo, end) = (link.k0 / terms, (link.k0 + link.count).div_ceil(terms));
                read_run(lo..end, stack, stack.ct);
            }
            FirstOperand::Packed(_) | FirstOperand::Tiles => {}
        }
        let mut gather =
            tensor::probe_gather(gather, self.gather_record(block, link)?, self.packed());
        if let (true, Some(prior)) = (resumes, link.code.prior) {
            let tile = block.rows.start * self.cols + block.cols.start;
            gather.extend(reload(tile, prior, &self.result));
        }
        Ok(gather)
    }

    /// The `GATHER` of a link's terms, and its two references.
    fn gather_record(&self, block: &Block<'_>, link: &Link) -> Result<[[u32; 8]; 5]> {
        let [ta, tb] = self.pair.transposed;
        // The record names `A` from the first term its slots hold, `B` from the chunk's.
        let (mut a, mut b) = (self.a, self.b);
        let (a0, b0) = (link.terms.start, link.k0);
        a.first += if ta { a0 * a.ct as usize } else { a0 } as u32;
        b.first += if tb { b0 } else { b0 * b.ct as usize } as u32;
        let tiled = matches!(self.a_from, FirstOperand::Tiles);
        // `A` read to its live rows: one row of each tile for a one-row product.
        let live_rows = self.op.operands[self.pair.a].live_rows;
        let thin = if live_rows && tiled && !ta && block.live <= 16 {
            block.live
        } else {
            0
        };
        let flags = when(ta, record::GATHER_A_TRANSPOSED)
            | when(tb, record::GATHER_B_TRANSPOSED)
            | record::gather_rows(thin)
            | (link.count as u32) << 8
            | when(
                !tiled || link.resident || self.skips_a(block),
                record::GATHER_A_RESIDENT,
            )
            | when(self.packed(), record::GATHER_STREAM)
            | when(
                self.probes.skip_b && !self.packed(),
                record::GATHER_B_RESIDENT,
            )
            | when(self.unpacks_b, record::GATHER_B_UNPACK_TRANSPOSE)
            | self.formats;
        let cols = [block.cols.start as u32, block.cols.len() as u32];
        let (flags, b, cols) = match self.b_order {
            SecondOrder::AsGathered => (flags, b.encode(), cols),
            // A body that takes a `B` laid by column into L1 by column (`Mma`'s one-row pairs,
            // its blocks) has its gathers read it so, a column a request (`record::BSpan`).
            SecondOrder::ByColumn => {
                let mut b = b.encode();
                b[0][4] |= record::REF_L1_BY_COLUMN;
                (flags, b, cols)
            }
            // A body that takes a transposed `B` a channel's run after another has its gather
            // read the same tiles as a `B` laid by column, a run a request (`channel_runs`).
            SecondOrder::ChannelRuns(n) => {
                let (flags, b) = channel_runs(flags, b, n, link.count, block.cols.clone())?;
                (flags, b, [0, n as u32])
            }
        };
        let a = a.encode();
        Ok([
            [
                record::GATHER,
                flags,
                link.a_at as u32,
                link.b_at as u32,
                block.rows.start as u32,
                block.rows.len() as u32,
                cols[0],
                cols[1],
            ],
            a[0],
            a[1],
            b[0],
            b[1],
        ])
    }

    /// What a link writes after its kernel: nothing before the last of a chain in L1.
    fn scatter(&self, block: &Block<'_>, link: &Link) -> Vec<[u32; 8]> {
        if matches!(self.combine, Combine::L1Halves { .. }) && link.c + 1 != self.chunks.len() {
            return Vec::new();
        }
        vec![
            [
                record::SCATTER,
                link.code.out as u32,
                link.code.stride as u32,
                block.rows.start as u32,
                block.rows.len() as u32,
                block.cols.start as u32,
                block.cols.len() as u32,
                0,
            ],
            self.result[0],
            self.result[1],
        ]
    }

    /// Move the reads of `B` that need not wait for the unit's barrier out of `gather`, into a
    /// `BUSY_PREFETCH` list at the front of `steps`.
    fn read_ahead(
        &self,
        block: &Block<'_>,
        link: &Link,
        gather: &mut Vec<[u32; 8]>,
        steps: &mut Vec<Step>,
    ) {
        // A unit's first run, if the ops it ran since all planned below `B`'s slots, and the
        // record reads plainly (a read ahead may not transpose).
        let may = block.turn < self.units
            && (!self.pair.transposed[1] || self.unpacks_b)
            && matches!(self.op.ahead.get(block.turn), Some(Some(top)) if link.b_at >= *top);
        if !may {
            return;
        }
        match self.combine {
            Combine::InDst if self.packed() && link.half.is_none() => {
                if let Some(entries) = ahead::split(gather, true) {
                    gather.push(WAIT_FOR_READS_AHEAD);
                    steps.push(Step::List {
                        what: tensor::BUSY_PREFETCH,
                        entries,
                    });
                }
            }
            Combine::L1Halves { .. } if self.leads_by_halves(block) => {
                lead_by_halves(link.c, gather, steps);
            }
            Combine::InDst | Combine::L1Halves { .. } | Combine::GddrPartials { .. } => {}
        }
    }

    /// Whether a block is a decode step's, whose first two chunks' `B` may be read ahead.
    fn leads_by_halves(&self, block: &Block<'_>) -> bool {
        !self.packed()
            && block.rows.len() == 1
            && !self.probes.skip_b
            && (self.b_order == SecondOrder::ByColumn || self.b.col_tiles == 0)
    }
}

/// `B`'s halves of a unit's first two chunks read ahead: chunk `c`'s record split in two, `B`'s
/// reads ahead and `A`'s in place. The first chunk's half is the upper one
/// (`matmul::BlockStreamLayout::placed`), so it alone may be free: the second's goes with it or not
/// at all, and only the first's list waits for the reads.
fn lead_by_halves(c: usize, gather: &mut Vec<[u32; 8]>, steps: &mut Vec<Step>) {
    let Some(at) = gather.iter().position(|e| e[0] == record::GATHER) else {
        return;
    };
    let mut split = || {
        let mut early = gather[at..at + ahead::GATHER_ENTRIES].to_vec();
        early[0][1] |= record::GATHER_A_RESIDENT | record::GATHER_PREFETCH;
        gather[at][1] |= record::GATHER_B_RESIDENT;
        early
    };
    match (c, steps.first_mut()) {
        (0, _) => {
            let entries = split();
            // It drains both chunks' reads: they share the prefetch's transaction ID.
            gather.push(WAIT_FOR_READS_AHEAD);
            steps.push(Step::List {
                what: tensor::BUSY_PREFETCH,
                entries,
            });
        }
        (1, Some(Step::List { what, entries })) if *what == tensor::BUSY_PREFETCH => {
            entries.extend(split());
        }
        _ => {}
    }
}

/// The chunks a block's `weight` terms run in, each its first term and how many it has.
/// `reversed`, a probe, takes those of a chain in L1 from the last.
fn chunks(combine: Combine, weight: usize, reversed: bool) -> Vec<(usize, usize)> {
    let (chunk, reversed) = match combine {
        Combine::InDst => return vec![(0, weight)],
        Combine::L1Halves { chunk } => (chunk, reversed),
        Combine::GddrPartials { chunk } => (chunk, false),
    };
    let n = weight.div_ceil(chunk.max(1));
    (0..n)
        .map(|c| {
            let k0 = if reversed { n - 1 - c } else { c } * chunk;
            (k0, chunk.min(weight - k0))
        })
        .collect()
}

/// The order `body` takes `B` in, refused where `B` does not lie as that needs.
fn second_order(
    body: &dyn Microkernel,
    pair: &Contraction,
    b: TensorRef,
    a_packed: bool,
) -> Result<SecondOrder> {
    let transposed = pair.transposed[1];
    let by_column = body.by_column(pair.b);
    if by_column && (transposed || b.col_tiles == 0) {
        return Err(TensorError::Shape(
            "a body takes `B` by column, but `B` is transposed or not laid by column".into(),
        ));
    }
    let Some(channels) = body.channel_runs(pair.b) else {
        return Ok(match by_column {
            true => SecondOrder::ByColumn,
            false => SecondOrder::AsGathered,
        });
    };
    if !transposed || !body.transposes(pair.b) || b.col_tiles != 0 || !a_packed {
        return Err(TensorError::Shape(
            "a body takes `B` a channel's run after another, but `B` is not a transposed, \
             interleaved operand beside a packed `A`"
                .into(),
        ));
    }
    Ok(SecondOrder::ChannelRuns(channels))
}
