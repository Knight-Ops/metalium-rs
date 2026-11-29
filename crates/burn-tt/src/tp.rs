//! Tensor parallelism: one Burn device computing on two cards (`docs/plans/tensor-parallelism.md`
//! T4), an [`Engine`] over a [`Mesh`] of two sessions.
//!
//! **What a buffer is.** Every buffer the engine names is either *replicated* -- the same bits on
//! both cards, each card's copy in its own [`DramBuffers`] -- or a weight's *parts*: the columns of
//! a `[K, N]` matrix dealt over the cards by [`Engine::place_split`], each segment of a fused
//! matrix (`q | k | v`, `gate | up`) split on its own, so each card holds its share of every
//! segment and nothing whole.
//!
//! **What runs where (v1).** Every op runs on both cards on the same replicated inputs: the same
//! ops on the same bits make the same bits, so a replicated buffer stays one value. A product of
//! a replicated `A` (at most 32 rows: a decode row, or a chunk's) and a split `B` runs each card's
//! columns into its view of one whole-width tensor on that card ([`DramTensor::cols_view`],
//! `Session::matmul_dram_into`) and one exchange sends each card's columns into the same view on
//! the other ([`Mesh::exchange_many_into`]): the product, whole and replicated, with no join op,
//! bit for bit one card's (each output column's `K` sum whole on one unit in its single-card
//! order). A large transposed replicated `B` (a tied table read as the head) is dealt the same way
//! by row views of it: no weight moves. Any other op that reads a split buffer is refused by name.
//!
//! **Where gathers land: the cross-card rules.** A card passes exchange `i` once the other card's
//! half has arrived; the other card sends `i + 1` as soon as it has passed `i`, while this card
//! may still run ops issued after `i`. So:
//! - a gather's destination never takes slots another tensor used: destinations are runs of tiles
//!   of chunks of one tensor a card and element, never handed back to the session's allocator
//!   (whose own temporaries are freed inside ops, out of the engine's sight), grown as the work
//!   needs them with both cards idle first (no reader of the new slots outstanding) and from the
//!   allocator's free space, never a capture's pool;
//! - a destination freed (by Burn) after exchange `f` is a destination again only from exchange
//!   `f + 2`: by then its readers, issued before the free, ran before this card reached `f + 1`,
//!   and its own columns, sent at or before `f`, were read before the other card reached `f + 1`;
//! - a trace's destinations are its own until it is released (its outputs are held past its
//!   replays, so another trace may not reuse their slots), and a replay starts and ends with both
//!   cards idle, so no replay meets another's or an eager op's exchange.
//!
//! So the reserve is the eager work's runs plus each kept trace's, each bounded by its gathers in
//! flight and its held outputs: it scales with the model and the traces kept, not a fixed size. A
//! reserve that cannot grow (GDDR full) is refused by name.

// `c` names a card: it indexes the mesh and each card's buffers alike.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::{Mesh, MeshTrace};
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, BlockMove, DramTensor, Elem, Layout};

use crate::error::TtError;
use crate::server::{
    BlockArg, BufferId, DramBuffers, Engine, GenericTraceRun, InputPayload, OutputKind,
    OutputPayload, PowArg, SortedBuffers, TraceRun,
};
use crate::{ElementwiseMode, MatmulMode};

/// Tiles a card's gather reserve grows by at least, of each element (F32, BF16), unless
/// `TT_TP_RESERVE_TILES` says otherwise: 1,024 F32 tiles are ~4 MB a card. It grows by a gather's
/// own size where that is more.
pub const RESERVE_TILES: usize = 1024;

/// The narrowest transposed replicated `B` a product deals over the cards by row views (a tied
/// table read as the head): narrower ones run on both cards whole.
pub const TRANSPOSED_SPLIT_MIN: usize = 4096;

static WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REUSE_AT_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Run every product on both cards whole, a split weight's too (its parts gathered first is not
/// built: a split weight is then refused): the single card's step on each card, the reference a
/// split product is compared with. Process-wide; for gates.
#[doc(hidden)]
pub fn probe_whole_products(on: bool) {
    WHOLE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control: a freed gather destination is free again at once, not two exchanges on
/// (module docs). **The results can be wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_reuse_at_once(on: bool) {
    REUSE_AT_ONCE.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PERTURB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PARK_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A negative control: the next weight dealt over the cards has card 1's first part doubled --
/// one card's half of it corrupted. A power of two, so the corruption survives whatever format the
/// part is stored in after it is dealt (a BFP8 block's shared exponent moves by one, its
/// mantissas unchanged): `1 + 2^-8` rounded away in BFP8's 7-bit mantissas, and silicon's
/// control saw nothing (run `1795986110`). Once; process-wide; never for real work.
#[doc(hidden)]
pub fn probe_perturb_next_split() {
    PERTURB.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control: card 1's receiving E1 parked just before exchange `n` (counted from the
/// engine's start; 0 off), so that gather never arrives: the wait must be reported, not hung.
/// Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_park_receiver_at(n: u64) {
    PARK_AT.store(n, std::sync::atomic::Ordering::Relaxed);
    *PARKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

static PARKED: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// When [`probe_park_receiver_at`]'s receiver was parked, if it has been: how long the withheld
/// gather took to be reported is measured from here, not from the model's load.
#[doc(hidden)]
pub fn probe_parked_at() -> Option<std::time::Instant> {
    *PARKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// One of a split weight's parts on one card: its columns `col0..col0 + cols` of the whole.
#[derive(Clone, Copy, Debug)]
struct Part {
    id: BufferId,
    col0: usize,
    cols: usize,
}

/// A weight dealt over the cards ([`Engine::place_split`]).
#[derive(Clone, Debug)]
struct Parts {
    rows: usize,
    cols: usize,
    cards: [Vec<Part>; 2],
}

/// A result held split (v2, `docs/plans/tensor-parallelism.md` T4): card `c`'s buffer is a
/// whole-width tensor of which only its columns `cols[c]` hold the result yet. One exchange of
/// those columns ([`TpEngine::gather`]) makes it replicated, done when an op reads it whole; an
/// element-wise op on alike splits runs on each card's columns and stays split.
#[derive(Clone, Debug)]
struct Pending {
    ids: [BufferId; 2],
    cols: [Vec<(usize, usize)>; 2],
}

#[derive(Clone, Debug)]
enum Placed {
    /// The same bits on both cards: card `c`'s buffer.
    Rep([BufferId; 2]),
    Parts(Parts),
    Pending(Pending),
}

static AT_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// v1: every split result gathered at once, by the op that made it, whoever reads it. Off (the
/// default), a split result is gathered only when an op reads it whole (v2). Process-wide; set
/// by `TT_TP_GATHER=at-once` when an engine starts, for the ABBA against v2.
#[doc(hidden)]
pub fn probe_gather_at_once(on: bool) {
    AT_ONCE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Card `c`'s columns of a split of `widths` (segments side by side): `(first column, width)` a
/// segment. Card 0 takes each segment's first half, rounded up to a tile column; card 1 the rest.
pub fn deal(widths: &[usize], c: usize) -> Vec<(usize, usize)> {
    let mut at = 0;
    let mut out = Vec::new();
    for &w in widths {
        let h = (w / 2).div_ceil(32) * 32;
        let h = h.min(w);
        let (first, width) = if c == 0 { (at, h) } else { (at + h, w - h) };
        if width > 0 {
            out.push((first, width));
        }
        at += w;
    }
    out
}

/// Who may take a free run of a reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    /// Eager work, or a capture (which then keeps it).
    Eager,
    /// Capture (then trace) `k` alone, until it is released: its replays write it. Not shared
    /// between traces: a trace's outputs are held past its replays, and another trace's replay
    /// reusing their slots as a temporary would overwrite them. So the reserve is the eager
    /// work's plus each kept trace's own, each bounded by its gathers in flight (a run is free
    /// again two exchanges on) and its outputs.
    Trace(u64),
}

/// A free run of tiles of a reserve, `t0` counted over its chunks end to end.
#[derive(Clone, Copy, Debug)]
struct Run {
    t0: usize,
    n: usize,
    /// The first exchange count at which it may be a destination again.
    ready: u64,
    owner: Owner,
}

/// One element's gather destinations: chunks of `[1, tiles * 32]` a card, never freed, grown as
/// the work needs them (a full sync of both cards first: the new slots have no reader on
/// either), whose runs of tiles are handed out by the cross-card rules (module docs).
struct Reserve {
    elem: Elem,
    /// Each chunk's first tile and tiles.
    chunks: Vec<(usize, usize)>,
    free: Vec<Run>,
}

impl Reserve {
    fn new(elem: Elem) -> Self {
        Reserve {
            elem,
            chunks: Vec::new(),
            free: Vec::new(),
        }
    }

    fn tiles(&self) -> usize {
        self.chunks.iter().map(|c| c.1).sum()
    }

    /// The chunk tile `t` is in, and its place there.
    fn chunk_of(&self, t: usize) -> (usize, usize) {
        let i = self
            .chunks
            .iter()
            .position(|&(s, n)| (s..s + n).contains(&t))
            .expect("a tile of the reserve");
        (i, t - self.chunks[i].0)
    }

    fn grow(&mut self, tiles: usize) -> usize {
        let start = self.tiles();
        self.chunks.push((start, tiles));
        self.free.push(Run {
            t0: start,
            n: tiles,
            ready: 0,
            owner: Owner::Eager,
        });
        self.merge();
        self.chunks.len() - 1
    }

    /// A run of `n` tiles at exchange count `now`, for eager work or capture `capture`.
    fn take(&mut self, n: usize, now: u64, capture: Option<u64>) -> Option<usize> {
        let i = self.free.iter().position(|r| {
            r.n >= n
                && r.ready <= now
                && (r.owner == Owner::Eager || capture.is_some_and(|k| r.owner == Owner::Trace(k)))
        })?;
        let r = self.free[i];
        if r.n == n {
            self.free.remove(i);
        } else {
            self.free[i].t0 += n;
            self.free[i].n -= n;
        }
        Some(r.t0)
    }

    fn give(&mut self, t0: usize, n: usize, ready: u64, owner: Owner) {
        self.free.push(Run {
            t0,
            n,
            ready,
            owner,
        });
        self.merge();
    }

    /// Adjacent free runs of one chunk, one owner and one readiness made one (a run's readiness is
    /// never raised to its neighbour's: the whole reserve would wait for its last freed run).
    fn merge(&mut self) {
        self.free.sort_by_key(|r| r.t0);
        let mut merged: Vec<Run> = Vec::new();
        for r in std::mem::take(&mut self.free) {
            match merged.last_mut() {
                Some(m)
                    if m.t0 + m.n == r.t0
                        && m.owner == r.owner
                        && m.ready == r.ready
                        && self.chunk_of(m.t0).0 == self.chunk_of(r.t0).0 =>
                {
                    m.n += r.n;
                }
                _ => merged.push(r),
            }
        }
        self.free = merged;
    }
}

/// A gather's destination: a run of a reserve.
#[derive(Clone, Copy, Debug)]
struct Gather {
    reserve: usize,
    t0: usize,
    n: usize,
    /// Made in capture `k`: trace `k`'s, which its replays write.
    trace: Option<u64>,
}

/// Each buffer id of one card, for an op's arguments.
struct Map<'a> {
    placed: &'a HashMap<BufferId, Placed>,
    card: usize,
    op: &'static str,
    /// Split results the op asked for whole: gathered, and the op run again ([`TpEngine::each`]).
    missing: &'a std::cell::RefCell<Vec<BufferId>>,
}

impl Map<'_> {
    fn id(&self, id: BufferId) -> Result<BufferId, TtError> {
        match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => Ok(ids[self.card]),
            Some(Placed::Pending(_)) => {
                self.missing.borrow_mut().push(id);
                Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split (gathered before {})",
                    self.op
                )))
            }
            Some(Placed::Parts(p)) => Err(TtError::unsupported(format!(
                "{}: a weight split over the cards ([{}, {}], `place_split`) is read only by a \
                 product of a replicated row of at most 32 rows, not by {}",
                "tensor parallelism", p.rows, p.cols, self.op
            ))),
            None => Err(TtError::Device(format!("no device buffer {id}"))),
        }
    }
    fn opt(&self, id: Option<BufferId>) -> Result<Option<BufferId>, TtError> {
        id.map(|i| self.id(i)).transpose()
    }
    fn blk(&self, a: BlockArg) -> Result<BlockArg, TtError> {
        Ok(BlockArg {
            id: self.id(a.id)?,
            ..a
        })
    }
    fn oblk(&self, a: Option<BlockArg>) -> Result<Option<BlockArg>, TtError> {
        a.map(|b| self.blk(b)).transpose()
    }
    fn ids(&self, ids: &[BufferId]) -> Result<Vec<BufferId>, TtError> {
        ids.iter().map(|&i| self.id(i)).collect()
    }
    fn pow(&self, p: PowArg) -> Result<PowArg, TtError> {
        Ok(match p {
            PowArg::Tensor(i) => PowArg::Tensor(self.id(i)?),
            PowArg::Int(i) => PowArg::Int(self.id(i)?),
            PowArg::Scalar(s) => PowArg::Scalar(s),
        })
    }
}

/// The engine (module docs).
pub struct TpEngine<T: Transport> {
    mesh: Mesh<T>,
    bufs: [DramBuffers; 2],
    route: SrcRoute,
    fidelity: Fidelity,
    budget: u64,
    placed: HashMap<BufferId, Placed>,
    next: BufferId,
    reserves: Vec<Reserve>,
    /// Each reserve's chunks on each card, never freed.
    parents: Vec<Vec<[DramTensor; 2]>>,
    /// Tiles a reserve grows by at least.
    step: usize,
    gathers: HashMap<BufferId, Gather>,
    /// The math mode both sessions run in.
    mode: tt_kernels::sfpu::approx::MathMode,
    /// Exchanges enqueued so far, eager and captured.
    exchanges: u64,
    /// The capture open, by its number.
    capturing: Option<u64>,
    next_capture: u64,
    traces: HashMap<u64, MeshTrace>,
}

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// Over `mesh` (both sessions with GDDR enabled), its gather reserve growing by
    /// `reserve_tiles` tiles at least.
    pub fn new(
        mut mesh: Mesh<T>,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        reserve_tiles: usize,
    ) -> Result<Self, TtError> {
        let reserves = vec![Reserve::new(Elem::F32), Reserve::new(Elem::BF16)];
        match std::env::var("TT_TP_GATHER").as_deref() {
            Ok("at-once") => probe_gather_at_once(true),
            Ok("lazy") => probe_gather_at_once(false),
            Ok(other) => {
                return Err(TtError::Device(format!(
                    "TT_TP_GATHER={other}: `lazy` (the default) or `at-once` (v1)"
                )))
            }
            Err(_) => {}
        }
        mesh.sync()?;
        Ok(TpEngine {
            mesh,
            bufs: [DramBuffers::default(), DramBuffers::default()],
            route,
            fidelity,
            budget,
            placed: HashMap::new(),
            next: 0,
            reserves,
            parents: vec![Vec::new(), Vec::new()],
            step: reserve_tiles,
            gathers: HashMap::new(),
            mode: Default::default(),
            exchanges: 0,
            capturing: None,
            next_capture: 0,
            traces: HashMap::new(),
        })
    }

    /// The mesh underneath: its cards' sessions.
    pub fn mesh(&mut self) -> &mut Mesh<T> {
        &mut self.mesh
    }

    /// Exchanges enqueued so far.
    pub fn exchanges(&self) -> u64 {
        self.exchanges
    }

    fn name(&mut self, p: Placed) -> BufferId {
        self.next += 1;
        self.placed.insert(self.next, p);
        self.next
    }

    /// `f` on both cards, each with its own ids (refusing a split buffer by `op`'s name).
    fn each<R>(
        &mut self,
        op: &'static str,
        mut f: impl FnMut(&mut DramBuffers, &mut Session<T>, &Map<'_>) -> Result<R, TtError>,
    ) -> Result<[R; 2], TtError> {
        // A split result read whole is gathered first, and the op run again: ids are mapped as
        // arguments, before an op does any work.
        loop {
            let missing = std::cell::RefCell::new(Vec::new());
            let Self {
                placed, bufs, mesh, ..
            } = self;
            let m0 = Map {
                placed,
                card: 0,
                op,
                missing: &missing,
            };
            let r0 = f(&mut bufs[0], mesh.card(0), &m0);
            let missing = missing.into_inner();
            if !missing.is_empty() {
                for id in missing {
                    self.gather(id)?;
                }
                continue;
            }
            let r0 = r0?;
            let none = std::cell::RefCell::new(Vec::new());
            let m1 = Map {
                placed,
                card: 1,
                op,
                missing: &none,
            };
            let r1 = f(&mut bufs[1], mesh.card(1), &m1)?;
            return Ok([r0, r1]);
        }
    }

    /// A split result made whole on both cards: each card's columns sent into the same columns
    /// of the other's tensor, one exchange. Nothing for any other buffer.
    fn gather(&mut self, id: BufferId) -> Result<(), TtError> {
        let Some(Placed::Pending(p)) = self.placed.get(&id).cloned() else {
            return Ok(());
        };
        let whole = [
            self.bufs[0].operand(p.ids[0])?,
            self.bufs[1].operand(p.ids[1])?,
        ];
        // Card `c`'s columns from its tensor into the same columns of the other's.
        let views = |c: usize, of: usize| -> Result<Vec<DramTensor>, TtError> {
            p.cols[of]
                .iter()
                .map(|&(col0, w)| whole[c].cols_view(col0, w).map_err(TtError::from))
                .collect()
        };
        let (sent0, sent1) = (views(0, 0)?, views(1, 1)?);
        let (into0, into1) = (views(0, 1)?, views(1, 0)?);
        let s0: Vec<&DramTensor> = sent0.iter().collect();
        let s1: Vec<&DramTensor> = sent1.iter().collect();
        let i0: Vec<&DramTensor> = into0.iter().collect();
        let i1: Vec<&DramTensor> = into1.iter().collect();
        if PARK_AT.load(std::sync::atomic::Ordering::Relaxed) == self.exchanges + 1 {
            self.mesh.park_receiver(1)?;
            *PARKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        }
        self.mesh.exchange_many_into([&s0, &s1], [&i0, &i1])?;
        self.exchanges += 1;
        self.placed.insert(id, Placed::Rep(p.ids));
        Ok(())
    }

    /// Every split result gathered (in the order they were made): before a capture opens or
    /// closes, so that no trace reads a result its replays do not complete.
    fn gather_all(&mut self) -> Result<(), TtError> {
        let mut pending: Vec<BufferId> = self
            .placed
            .iter()
            .filter(|(_, p)| matches!(p, Placed::Pending(_)))
            .map(|(&id, _)| id)
            .collect();
        pending.sort_unstable();
        for id in pending {
            self.gather(id)?;
        }
        Ok(())
    }

    /// [`TpEngine::rep_ids`], a split result gathered first.
    fn whole_ids(&mut self, id: BufferId) -> Result<[BufferId; 2], TtError> {
        self.gather(id)?;
        self.rep_ids(id)
    }

    /// Both cards' results of one op, one replicated buffer.
    fn rep(&mut self, r: [(BufferId, [usize; 2]); 2]) -> Result<(BufferId, [usize; 2]), TtError> {
        if r[0].1 != r[1].1 {
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made [{}, {}] and [{}, {}] of one op",
                r[0].1[0], r[0].1[1], r[1].1[0], r[1].1[1]
            )));
        }
        let id = self.name(Placed::Rep([r[0].0, r[1].0]));
        Ok((id, r[0].1))
    }

    /// An op replicated on both cards.
    fn rep_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let r = self.each(op, f)?;
        self.rep(r)
    }

    fn rep_ids(&self, id: BufferId) -> Result<[BufferId; 2], TtError> {
        match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => Ok(*ids),
            Some(Placed::Pending(_)) => Err(TtError::Device(format!(
                "tensor parallelism: buffer {id} is split (gather it first)"
            ))),
            Some(Placed::Parts(_)) => Err(TtError::unsupported(
                "tensor parallelism: a weight split over the cards (`place_split`) cannot be read \
                 back whole",
            )),
            None => Err(TtError::Device(format!("no device buffer {id}"))),
        }
    }

    /// A unary op on a buffer that may be split: each part on its card (a split weight cast to
    /// its stored format), else replicated.
    fn per_part(
        &mut self,
        op: &'static str,
        id: BufferId,
        mut f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            BufferId,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let Some(Placed::Parts(p)) = self.placed.get(&id).cloned() else {
            return self.rep_op(op, |b, s, m| f(b, s, m.id(id)?));
        };
        let mut cards: [Vec<Part>; 2] = Default::default();
        for c in 0..2 {
            for part in &p.cards[c] {
                let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), part.id)?;
                if dims != [p.rows, part.cols] {
                    return Err(TtError::Device(format!(
                        "tensor parallelism: {op} of a [{}, {}] part made [{}, {}]",
                        p.rows, part.cols, dims[0], dims[1]
                    )));
                }
                cards[c].push(Part { id: pid, ..*part });
            }
        }
        let dims = [p.rows, p.cols];
        let id = self.name(Placed::Parts(Parts {
            rows: p.rows,
            cols: p.cols,
            cards,
        }));
        Ok((id, dims))
    }

    /// A gather destination `[rows, cols]` of `elem` on both cards (module docs' rules), named.
    fn destination(
        &mut self,
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<(BufferId, [DramTensor; 2]), TtError> {
        let Some(r) = self.reserves.iter().position(|r| r.elem == elem) else {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a {elem:?} product split over the cards (F32 and BF16 only)"
            )));
        };
        let n = cols.div_ceil(32);
        let capture = self.capturing;
        let now = self.exchanges;
        let t0 = match self.reserves[r].take(n, now, capture) {
            Some(t0) => t0,
            None => {
                // Grown: both cards idle first, so no reader of the new slots is outstanding on
                // either, and from the allocator's free space, never a capture's pool.
                self.mesh.sync()?;
                let tiles = n.max(self.step);
                let mut chunk = Vec::new();
                for c in 0..2 {
                    let t = self
                        .mesh
                        .card(c)
                        .empty_outside_pool(1, tiles * 32, elem)
                        .map_err(|e| {
                            TtError::Device(format!(
                                "tensor parallelism: the gather reserve could not grow by {tiles} \
                                 {elem:?} tiles ({} now, a destination free again two exchanges \
                                 after it is freed): {e}",
                                self.reserves[r].tiles()
                            ))
                        })?;
                    chunk.push(t);
                }
                self.reserves[r].grow(tiles);
                self.parents[r].push(chunk.try_into().map_err(|_| unreachable!()).unwrap());
                self.reserves[r]
                    .take(n, now, capture)
                    .expect("a chunk of at least the run")
            }
        };
        let (chunk, at) = self.reserves[r].chunk_of(t0);
        let mut views = Vec::new();
        let mut ids = [0; 2];
        for c in 0..2 {
            let v = self.parents[r][chunk][c]
                .run_view(at * 32, rows, cols)
                .map_err(TtError::from)?;
            ids[c] = self.bufs[c].insert_any(v.clone()).0;
            views.push(v);
        }
        let id = self.name(Placed::Rep(ids));
        self.gathers.insert(
            id,
            Gather {
                reserve: r,
                t0,
                n,
                trace: capture,
            },
        );
        Ok((id, views.try_into().map_err(|_| unreachable!()).unwrap()))
    }

    /// Both cards idle: every reserve run freed so far may be a destination again (outside a
    /// capture, whose replays will not sync where its own run did).
    fn idle(&mut self) -> Result<(), TtError> {
        self.mesh.sync()?;
        if self.capturing.is_none() {
            for r in &mut self.reserves {
                for run in &mut r.free {
                    run.ready = 0;
                }
                r.merge();
            }
        }
        Ok(())
    }

    /// An element-wise op on blocks of split results held alike (each card's columns at the same
    /// places in each block, the blocks of one shape): run on each card's columns into a new split
    /// result, no exchange (v2: `silu(gate) * up` on a split `gate|up`). `None` where the operands
    /// are not split alike, or v1 gathers at once: the op then runs whole (each gathers first).
    fn split_eltwise(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        if AT_ONCE.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }
        let pending = |id: BufferId| match self.placed.get(&id) {
            Some(Placed::Pending(p)) => Some(p.clone()),
            _ => None,
        };
        let Some(pa) = pending(a.id) else {
            return Ok(None);
        };
        let pb = match b {
            Some(b) => match pending(b.id) {
                Some(p) if b.dims == a.dims && b.at[0] == a.at[0] => Some((b, p)),
                _ => return Ok(None),
            },
            None => None,
        };
        // Each card's columns inside a block, relative to its first column; `None` unless every
        // one lies wholly inside it.
        let inside = |p: &Pending, x: BlockArg, c: usize| -> Option<Vec<(usize, usize)>> {
            let (lo, hi) = (x.at[1], x.at[1] + x.dims[1]);
            let mut out = Vec::new();
            for &(c0, w) in &p.cols[c] {
                if c0 + w <= lo || c0 >= hi {
                    continue;
                }
                if c0 < lo || c0 + w > hi {
                    return None;
                }
                out.push((c0 - lo, w));
            }
            Some(out)
        };
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for c in 0..2 {
            let Some(ca) = inside(&pa, a, c) else {
                return Ok(None);
            };
            if let Some((b, pb)) = &pb {
                if inside(pb, *b, c).as_ref() != Some(&ca) {
                    return Ok(None);
                }
            }
            cols[c] = ca;
        }
        let covered: usize = cols.iter().flatten().map(|&(_, w)| w).sum();
        if covered != a.dims[1] {
            return Ok(None);
        }
        let elem_of = |id: BufferId| self.bufs[0].operand(id).map(|t| t.elem);
        let f32_in = elem_of(pa.ids[0])? == Elem::F32
            && pb
                .as_ref()
                .map_or(Ok(true), |(_, p)| elem_of(p.ids[0]).map(|e| e == Elem::F32))?;
        let out = match (bf16, f32_in) {
            (true, _) => Elem::BF16,
            (false, true) => Elem::F32,
            (false, false) => return Ok(None),
        };
        let [rows, width] = a.dims;
        let (id, whole) = self.destination(rows, width, out)?;
        let result = (|| -> Result<(), TtError> {
            use tt_kernels::tensor::BlockOperand;
            for c in 0..2 {
                let ta = self.bufs[c].operand(pa.ids[c])?;
                let tb = pb
                    .as_ref()
                    .map(|(_, p)| self.bufs[c].operand(p.ids[c]))
                    .transpose()?;
                for &(o, w) in &cols[c] {
                    let view = whole[c].cols_view(o, w).map_err(TtError::from)?;
                    fn block(
                        t: &DramTensor,
                        x: BlockArg,
                        o: usize,
                        dims: [usize; 2],
                    ) -> BlockOperand<'_> {
                        BlockOperand {
                            tensor: t,
                            at: [x.at[0], x.at[1] + o],
                            dims,
                        }
                    }
                    let block = |t, x| block(t, x, o, [rows, w]);
                    let bo = tb.as_ref().zip(pb.as_ref()).map(|(t, (x, _))| block(t, *x));
                    self.mesh
                        .card(c)
                        .eltwise_blocks_into(op, block(&ta, a), bo, None, &view)
                        .map_err(TtError::from)?;
                }
            }
            let ids = self.rep_ids(id)?;
            self.placed
                .insert(id, Placed::Pending(Pending { ids, cols }));
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, [rows, width])))
    }

    /// `op(A) @ op(B)` with a result of `out`: split over the cards where `B` is (module docs),
    /// else on both cards whole.
    fn product(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, budget) = (self.route, self.budget);
        let a_ids = self.whole_ids(a).map_err(|_| {
            TtError::unsupported(
                "tensor parallelism: a product's `A` split over the cards (only `B` is dealt)",
            )
        })?;
        let ta0 = self.bufs[0].operand(a_ids[0])?;
        let m = if ta { ta0.cols } else { ta0.rows };
        // Each card's `B` parts: (its tensor, first output column, width).
        let mut dealt: [Vec<(DramTensor, usize, usize)>; 2] = Default::default();
        let n;
        self.gather(b)?;
        match self.placed.get(&b).cloned() {
            Some(Placed::Parts(p)) => {
                if tb {
                    return Err(TtError::unsupported(
                        "tensor parallelism: a split weight read transposed",
                    ));
                }
                if m > 32 {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a split weight's product of {m} rows (at most 32: a \
                         decode row or a chunk's)"
                    )));
                }
                n = p.cols;
                for c in 0..2 {
                    for part in &p.cards[c] {
                        dealt[c].push((self.bufs[c].operand(part.id)?, part.col0, part.cols));
                    }
                }
            }
            Some(Placed::Rep(b_ids)) => {
                let tb0 = self.bufs[0].operand(b_ids[0])?;
                let (rows_b, cols_b) = (tb0.rows, tb0.cols);
                let wide = tb
                    && rows_b >= TRANSPOSED_SPLIT_MIN
                    && !WHOLE.load(std::sync::atomic::Ordering::Relaxed);
                if !(wide && m <= 32 && tb0.placement.layout() == Layout::Interleaved) {
                    let r = self.each("float_matmul", |bf, s, mp| {
                        bf.matmul_as(
                            s,
                            mp.id(a)?,
                            ta,
                            mp.id(b)?,
                            tb,
                            route,
                            fidelity,
                            budget,
                            out,
                        )
                    })?;
                    return self.rep(r);
                }
                // The transposed table's rows are the product's columns: each card's rows as a
                // view, no weight moved.
                n = rows_b;
                let _ = cols_b;
                for c in 0..2 {
                    let whole = self.bufs[c].operand(b_ids[c])?;
                    for (r0, w) in deal(&[rows_b], c) {
                        dealt[c].push((whole.rows_view(r0, w).map_err(TtError::from)?, r0, w));
                    }
                }
            }
            Some(Placed::Pending(_)) => unreachable!("gathered above"),
            None => return Err(TtError::Device(format!("no device buffer {b}"))),
        }
        let (id, whole) = self.destination(m, n, out)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let a_c = self.bufs[c].operand(a_ids[c])?;
                for (bt, col0, w) in &dealt[c] {
                    let route = match (a_c.elem, bt.elem) {
                        (Elem::Packed(_), _) | (_, Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
                        _ => route,
                    };
                    let view = whole[c].cols_view(*col0, *w).map_err(TtError::from)?;
                    self.mesh
                        .card(c)
                        .matmul_dram_into(&a_c, ta, bt, tb, route, fidelity, budget, &view)
                        .map_err(TtError::from)?;
                }
            }
            // Held split: gathered when an op reads it whole (v2), or now (v1).
            let ids = self.rep_ids(id)?;
            let cols = [0, 1].map(|c| dealt[c].iter().map(|(_, c0, w)| (*c0, *w)).collect());
            self.placed
                .insert(id, Placed::Pending(Pending { ids, cols }));
            if AT_ONCE.load(std::sync::atomic::Ordering::Relaxed) {
                self.gather(id)?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok((id, [m, n]))
    }
}

impl<T: Transport> Engine for TpEngine<T>
where
    Session<T>: Send,
{
    fn matmul_mode(&self) -> MatmulMode {
        MatmulMode::Fast
    }
    fn elementwise_mode(&self) -> ElementwiseMode {
        ElementwiseMode::Sfpu
    }
    fn supports_dram(&self) -> bool {
        true
    }
    fn supports_batched_layout(&self) -> bool {
        true
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.mode
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        self.mode = mode;
        for c in 0..2 {
            self.mesh.card(c).set_math_mode(mode);
        }
        Ok(())
    }
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        Ok(self
            .mesh
            .card(0)
            .matmul(a, b, mkn, route, fidelity, budget)?)
    }

    fn place_split(&mut self, id: BufferId, dim: usize, segments: &[usize]) -> Result<(), TtError> {
        if dim != 1 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a weight split along dimension {dim} (its columns, 1, only)"
            )));
        }
        self.gather(id)?;
        let ids = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => *ids,
            Some(Placed::Parts(_)) | Some(Placed::Pending(_)) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let [rows, cols] = {
            let t = self.bufs[0].operand(ids[0])?;
            [t.rows, t.cols]
        };
        if segments.iter().sum::<usize>() != cols || segments.contains(&0) {
            return Err(TtError::Device(format!(
                "tensor parallelism: segments {segments:?} do not make the weight's {cols} columns"
            )));
        }
        let mut cards: [Vec<Part>; 2] = Default::default();
        for c in 0..2 {
            for (col0, w) in deal(segments, c) {
                let mv = BlockMove {
                    from: [0, col0],
                    to: [0, 0],
                    extent: [rows, w],
                    transposed: false,
                };
                let (pid, _) =
                    self.bufs[c].copy_blocks(self.mesh.card(c), ids[c], &[mv], [rows, w])?;
                cards[c].push(Part {
                    id: pid,
                    col0,
                    cols: w,
                });
            }
        }
        for c in 0..2 {
            self.bufs[c].free(self.mesh.card(c), ids[c]);
        }
        if PERTURB.swap(false, std::sync::atomic::Ordering::Relaxed) {
            if let Some(part) = cards[1].first_mut() {
                let (scaled, _) = self.bufs[1].eltwise(
                    self.mesh.card(1),
                    tt_kernels::kind::MUL_SCALAR,
                    2.0,
                    part.id,
                    None,
                )?;
                self.bufs[1].free(self.mesh.card(1), part.id);
                part.id = scaled;
            }
        }
        self.placed
            .insert(id, Placed::Parts(Parts { rows, cols, cards }));
        Ok(())
    }

    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload(s, v, rows, cols).map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.metadata(s, bits, dims, elem).map(|i| (i, dims))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bf16(s, bits, rows, cols)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bits(s, v, rows, cols, elem)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download(self.mesh.card(0), ids[0])
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bits(self.mesh.card(0), ids[0])
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bf16(self.mesh.card(0), ids[0])
    }
    fn free(&mut self, id: BufferId) {
        let Some(p) = self.placed.remove(&id) else {
            return;
        };
        let card_ids: Vec<(usize, BufferId)> = match &p {
            Placed::Rep(ids) | Placed::Pending(Pending { ids, .. }) => {
                vec![(0, ids[0]), (1, ids[1])]
            }
            Placed::Parts(parts) => (0..2)
                .flat_map(|c| parts.cards[c].iter().map(move |part| (c, part.id)))
                .collect(),
        };
        for (c, i) in card_ids {
            self.bufs[c].free(self.mesh.card(c), i);
        }
        if let Some(g) = self.gathers.remove(&id) {
            // Free for exchange `exchanges + 2` on (module docs); a kept trace's stays its own.
            let owner = match g.trace {
                Some(k) if self.traces.contains_key(&k) || self.capturing == Some(k) => {
                    Owner::Trace(k)
                }
                _ => Owner::Eager,
            };
            let ready = match REUSE_AT_ONCE.load(std::sync::atomic::Ordering::Relaxed) {
                true => self.exchanges,
                false => self.exchanges + 1,
            };
            self.reserves[g.reserve].give(g.t0, g.n, ready, owner);
        }
    }

    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pool", |b, s, m| {
            b.pool_bf16(s, m.id(a)?, windows, divisors, dims)
        })
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_float(s, i, bf16))
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16))
    }
    fn cast_bfp(
        &mut self,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bfp(s, i, format))
    }
    fn cast_bf16_storage(
        &mut self,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bf16_storage(s, i, store))
    }
    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("cast", |b, s, m| b.cast_f16(s, m.id(id)?, to_f16))
    }

    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, self.fidelity, Elem::F32)
    }
    fn matmul_dram_bf16(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, self.fidelity, Elem::BF16)
    }
    fn matmul_dram_at(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, fidelity, Elem::F32)
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, budget) = (self.route, self.budget);
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                BatchedLayout::STACKED,
            )
        })
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let fidelity = self.fidelity;
        self.matmul_dram_batched_at(a, b, items, mkn, fidelity)
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                layout,
            )
        })
    }
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        self.rep_op("matmul_routed", |bf, s, m| {
            bf.matmul_routed(s, m.id(a)?, m.id(b)?, m.id(ids)?, row_k, block, mode, f)
        })
    }

    fn eltwise(
        &mut self,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("eltwise", |bf, s, m| {
            bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
        })
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("eltwise", |bf, s, m| {
            bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
        })
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("eltwise", |bf, s, m| {
            bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
        })
    }
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if c.is_none() {
            let whole = |id: BufferId| -> Result<Option<BlockArg>, TtError> {
                match self.placed.get(&id) {
                    Some(Placed::Pending(p)) => {
                        let t = self.bufs[0].operand(p.ids[0])?;
                        Ok(Some(BlockArg {
                            id,
                            at: [0, 0],
                            dims: [t.rows, t.cols],
                        }))
                    }
                    _ => Ok(None),
                }
            };
            let (ba, bb) = (whole(a)?, b.map(whole).transpose()?);
            if let (Some(ba), true) = (ba, b.is_none() || bb.flatten().is_some()) {
                if let Some(r) = self.split_eltwise(op, ba, bb.flatten(), bf16)? {
                    return Ok(r);
                }
            }
        }
        self.rep_op("eltwise", |bf, s, m| {
            bf.eltwise_op_as(
                s,
                op,
                m.id(a)?,
                m.opt(b)?,
                m.opt(c)?,
                bf16.then_some(Elem::BF16),
            )
        })
    }
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if c.is_none() {
            if let Some(r) = self.split_eltwise(op, a, b, bf16)? {
                return Ok(r);
            }
        }
        self.rep_op("eltwise", |bf, s, m| {
            bf.eltwise_blocks_as(
                s,
                op,
                m.blk(a)?,
                m.oblk(b)?,
                m.oblk(c)?,
                bf16.then_some(Elem::BF16),
            )
        })
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rope", |bf, s, m| {
            bf.rope_blocks(s, m.blk(x)?, m.blk(cos)?, m.blk(sin)?, head, bf16)
        })
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pow", |bf, s, m| bf.pow(s, m.id(x)?, m.pow(y)?))
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("sum", |bf, s, m| bf.sum_rows(s, m.id(a)?))
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("reduce", |bf, s, m| bf.reduce(s, m.id(a)?, op, axis, then))
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms", |bf, s, m| bf.rms(s, m.id(a)?, eps))
    }
    fn l2_clip_factor(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("l2_clip_factor", |bf, s, m| {
            bf.l2_clip_factor(s, m.id(a)?, eps, scale, cap)
        })
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("softmax", |bf, s, m| {
            bf.softmax_rows(s, m.id(x)?, m.id(mask)?, scale)
        })
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm(s, m.id(a)?, m.opt(gamma)?, eps)
        })
    }
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm_as(s, m.id(a)?, m.opt(gamma)?, eps, out)
        })
    }
    fn add_rms_norm(
        &mut self,
        a: BufferId,
        b: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let [r0, r1] = self.each("add_rms_norm", |bf, s, m| {
            bf.add_rms_norm(s, m.id(a)?, m.id(b)?, m.opt(gamma)?, eps)
        })?;
        Ok([self.rep([r0[0], r1[0]])?, self.rep([r0[1], r1[1]])?])
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("argmax", |bf, s, m| bf.argmax_row(s, m.id(a)?))
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_ids(s, m.id(a)?, k))
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("scan", |bf, s, m| bf.scan(s, m.id(a)?, op))
    }
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("slice", |bf, _, m| bf.slice_rows(m.id(a)?, first, rows))
    }
    fn attention_rows(
        &mut self,
        buffers: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        self.rep_op("attention", |bf, s, m| {
            let b = [
                m.id(buffers[0])?,
                m.id(buffers[1])?,
                m.id(buffers[2])?,
                m.id(buffers[3])?,
            ];
            let k = match sinks {
                Some([x, y]) => Some([m.id(x)?, m.id(y)?]),
                None => None,
            };
            bf.attention_rows(s, b, items, place, dims, scale, route, fidelity, budget, k)
        })
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims))
    }
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims))
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("zeros", |bf, s, _| bf.zeros(s, dims, elem, bf16))
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_indexed(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select", |bf, s, m| {
            bf.select_rows(s, m.id(table)?, m.id(indices)?)
        })
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select", |bf, s, m| {
            bf.select_taps(s, m.id(table)?, m.id(indices)?, zero_row)
        })
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("repack", |bf, s, m| {
            bf.repack_many(s, &m.ids(inputs)?, sources, dims)
        })
    }
    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_rows(s, &m.ids(sources)?, rows, cols)
        })
    }
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rows_add", |bf, s, m| {
            bf.rows_add(s, m.id(t)?, indices, m.id(value)?)
        })
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select_add", |bf, s, m| {
            bf.select_add_rows(s, m.id(t)?, m.id(indices)?, m.id(value)?)
        })
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pick", |bf, s, m| {
            bf.pick_columns(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("assign", |bf, s, m| {
            bf.assign_rows(s, m.id(t)?, m.id(value)?, rows)
        })
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("scatter", |bf, s, m| {
            bf.scatter_rows(s, m.id(table)?, m.id(indices)?, m.id(values)?, column)
        })
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
    ) -> Result<(), TtError> {
        self.each("scatter", |bf, s, m| {
            bf.scatter_rows_into(s, m.id(table)?, m.id(indices)?, m.blk(values)?, column)
        })?;
        Ok(())
    }
    fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
        self.each("copy", |bf, s, m| bf.copy_into(s, m.id(src)?, m.id(dst)?))?;
        Ok(())
    }
    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let [r0, r1] = self.each("sort", |bf, s, m| bf.sort_planes(s, m.id(a)?, spec))?;
        let keys = self.rep([r0.keys, r1.keys])?;
        let indices = match (r0.indices, r1.indices) {
            (Some(x), Some(y)) => Some(self.rep([x, y])?),
            _ => None,
        };
        Ok(SortedBuffers { keys, indices })
    }
    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("random", |bf, s, _| bf.random(s, dims, draw, base))
    }

    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.mesh.card(0).device().traffic())
    }
    fn set_op_label(&mut self, label: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_label(label);
        }
    }
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        self.mesh.card(0).sync().map_err(TtError::from)?;
        self.mesh
            .card(0)
            .dram_free_bytes_by_channel()
            .ok_or_else(|| TtError::Device("no GDDR attached".into()))
    }
    fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
        let was = self.mesh.card(0).capture_reuse();
        for c in 0..2 {
            self.mesh.card(c).set_capture_reuse(on);
        }
        Ok(was)
    }

    fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_count_trace_bytes(on);
        }
        Ok(())
    }
    fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
        if bytes != 0 {
            return Err(TtError::unsupported(
                "tensor parallelism: planned L1 residency (each card would plan its own)",
            ));
        }
        for c in 0..2 {
            self.mesh.card(c).set_residency(0);
        }
        Ok(())
    }
    fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_l1_region(bytes);
        }
        Ok(())
    }
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).clear_unprotected_programs()?;
        }
        Ok(())
    }
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Ok(self.mesh.card(0).probe_captures())
    }
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Ok(self.mesh.card(0).probe_nc_waits()?)
    }
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        let s = self.mesh.card(0);
        Ok((s.restored_bytes(), s.mover_restored_bytes()))
    }
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Ok(self
            .mesh
            .card(0)
            .host_times()
            .stages
            .iter()
            .map(|(stage, t)| {
                (
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.write_calls,
                )
            })
            .collect())
    }
    fn trace_footprint(
        &mut self,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        self.mesh.card(0).trace_footprint(id).map_err(TtError::from)
    }

    fn begin_trace(&mut self) -> Result<(), TtError> {
        if self.capturing.is_some() {
            return Err(TtError::Device(
                "tensor parallelism: a capture is open".into(),
            ));
        }
        self.gather_all()?;
        self.idle()?;
        self.mesh.begin_trace()?;
        self.next_capture += 1;
        self.capturing = Some(self.next_capture);
        Ok(())
    }
    fn begin_trace_plan_pass(&mut self) -> Result<(), TtError> {
        self.begin_trace()
    }
    fn end_trace(&mut self) -> Result<u64, TtError> {
        let k = self
            .capturing
            .ok_or_else(|| TtError::Device("tensor parallelism: no capture is open".into()))?;
        // No trace leaves a result split: its replays would not complete it for a reader after.
        let gathered = self.gather_all();
        let t = self.mesh.end_trace();
        if let Err(e) = gathered {
            self.capturing = None;
            return Err(e);
        }
        self.capturing = None;
        let t = t?;
        self.traces.insert(k, t);
        Ok(k)
    }
    fn run_trace(
        &mut self,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        let run = self.run_generic_trace(
            trace,
            &[(input, InputPayload::F32(values.to_vec()))],
            &[(output, OutputKind::F32)],
        )?;
        let output = match run.outputs.into_iter().next() {
            Some(OutputPayload::F32(v)) => v,
            _ => {
                return Err(TtError::Device(
                    "tensor parallelism: no trace output".into(),
                ))
            }
        };
        Ok(TraceRun {
            output,
            write: run.write,
            replay: run.replay,
            read: run.read,
        })
    }
    fn run_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        if !self.traces.contains_key(&trace) {
            return Err(TtError::Device(format!("no trace {trace}")));
        }
        // A replay starts and ends with both cards idle (module docs).
        self.idle()?;
        let t0 = Instant::now();
        for c in 0..2 {
            let mapped: Vec<(BufferId, InputPayload)> = inputs
                .iter()
                .map(|(i, p)| Ok((self.rep_ids(*i)?[c], p.clone())))
                .collect::<Result<_, TtError>>()?;
            self.bufs[c].write_trace_inputs(self.mesh.card(c), &mapped)?;
        }
        let t1 = Instant::now();
        let t = self.traces.get(&trace).expect("checked above");
        self.mesh.replay(t)?;
        self.idle()?;
        let t2 = Instant::now();
        let mapped: Vec<(BufferId, OutputKind)> = outputs
            .iter()
            .map(|(i, k)| Ok((self.rep_ids(*i)?[0], *k)))
            .collect::<Result<_, TtError>>()?;
        let outputs = self.bufs[0].read_trace_outputs(self.mesh.card(0), &mapped)?;
        Ok(GenericTraceRun {
            outputs,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }
    fn release_trace(&mut self, trace: u64) {
        if let Some(t) = self.traces.remove(&trace) {
            let _ = self.idle();
            let _ = self.mesh.release(t);
        }
        for r in &mut self.reserves {
            for run in &mut r.free {
                if run.owner == Owner::Trace(trace) {
                    run.owner = Owner::Eager;
                }
            }
            r.merge();
        }
        for g in self.gathers.values_mut() {
            if g.trace == Some(trace) {
                g.trace = None;
            }
        }
    }
    fn trace_ops(&mut self, trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        Ok(self
            .mesh
            .card(0)
            .trace_ops(id)
            .map_err(TtError::from)?
            .to_vec())
    }
}

/// The silicon tensor-parallel engine on `cards` (card 0 first): a session on every tile of each,
/// configured as every silicon engine is (`server::configure_session`), both links found (waiting
/// up to 10 s for them to come up), the E1 mover started on both ends, and a gather reserve
/// growing by `TT_TP_RESERVE_TILES` tiles ([`RESERVE_TILES`]) at least.
pub(crate) fn kmd_tp_engine(
    cards: [u16; 2],
    route: SrcRoute,
    fidelity: Fidelity,
) -> impl FnOnce(crate::server::Serve) -> Result<(), TtError> + Send + 'static {
    use tt_device::tlb::WindowKind;
    move |serve| {
        let mut sessions = Vec::new();
        for card in cards {
            let mut s = Session::open_card(
                card,
                tt_firmware_images::ROLES,
                tt_kernels::session::TileChoice::All,
            )
            .map_err(|e| crate::error::open_error(card, e))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(TtError::from)?;
            crate::server::configure_session(&mut s)?;
            s.set_spread(crate::server::EAGER_SPREAD);
            s.set_capture_spread(Some(tt_kernels::session::Spread::All));
            sessions.push(s);
        }
        let links = {
            let [a, b] = &mut sessions[..] else {
                unreachable!()
            };
            let (da, db) = (a.device(), b.device());
            let wa = da.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
            let wb = db.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
            let (ga, gb) = (
                da.ethernet_grid(&wa).map_err(TtError::from)?,
                db.ethernet_grid(&wb).map_err(TtError::from)?,
            );
            let started = std::time::Instant::now();
            loop {
                let found = tt_kernels::link::discover(da, &wa, &ga, db, &wb, &gb)
                    .map_err(TtError::from)?;
                if found.len() >= 2 {
                    break [found[0], found[1]];
                }
                if started.elapsed() > std::time::Duration::from_secs(10) {
                    return Err(TtError::Device(format!(
                        "tensor parallelism: {} of 2 links between cards {} and {} up after 10 s \
                         (a link that stays down needs a card reset, `tt-smi -r`)",
                        found.len(),
                        cards[0],
                        cards[1]
                    )));
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        };
        let sessions: [Session<tt_kmd::Kmd>; 2] =
            sessions.try_into().map_err(|_| unreachable!()).unwrap();
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1)?;
        let tiles = match std::env::var("TT_TP_RESERVE_TILES") {
            Err(_) => RESERVE_TILES,
            Ok(v) => v.parse().map_err(|_| {
                TtError::Device(format!("TT_TP_RESERVE_TILES={v}: expected a tile count"))
            })?,
        };
        let mut engine = TpEngine::new(mesh, route, fidelity, 400_000, tiles)?;
        serve.serve(&mut engine);
        Ok(())
    }
}

/// Deal `weight` (a `[K, N]` linear weight, as Burn's `Linear` keeps it) over a tensor-parallel
/// device's cards along `dim` (1, its columns: the outputs), `segments` the widths of the matrices
/// fused side by side in it (`[q, k, v]`; `[gate, up]`; `[N]` for one), each split on its own
/// (`docs/plans/tensor-parallelism.md` T4): what a model's loader calls on each projection, the
/// same call for any model. On one card it does nothing. A weight that is not a plain device or
/// host matrix (a view, a transposed one) is refused by name.
pub fn place_split<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    segments: &[usize],
) -> Result<(), TtError> {
    use burn_tensor::TensorPrimitive;
    use std::any::{Any, TypeId};
    fn cast<F: 'static, X: 'static>(x: F) -> Option<X> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<X>()
            .ok()
            .map(|b| *b)
    }
    let t: crate::TtTensor = if TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
        let w: burn_tensor::Tensor<crate::TtBackend, 2> =
            cast(weight.clone()).expect("checked above");
        match w.into_primitive() {
            TensorPrimitive::Float(t) => t,
            TensorPrimitive::QFloat(_) => {
                return Err(TtError::unsupported(
                    "tensor parallelism: a quantized weight split over the cards",
                ))
            }
        }
    } else {
        #[cfg(feature = "fusion")]
        if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
            let w: burn_tensor::Tensor<crate::Tt, 2> = cast(weight.clone()).expect("checked above");
            match w.into_primitive() {
                TensorPrimitive::Float(t) => crate::fusion::resolve_float_tensor(&t),
                TensorPrimitive::QFloat(_) => {
                    return Err(TtError::unsupported(
                        "tensor parallelism: a quantized weight split over the cards",
                    ))
                }
            }
        } else {
            return Ok(());
        }
        #[cfg(not(feature = "fusion"))]
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: a weight split over the cards must be a plain matrix, not a view",
        ));
    }
    let d = t.to_dram();
    crate::server::place_split(t.device, d.buffer.id, dim, segments.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_are_dealt_whole_tile_columns_first() {
        // `q | k | v` of 2048 each: card 0 the first half of each.
        assert_eq!(
            deal(&[2048, 2048, 2048], 0),
            [(0, 1024), (2048, 1024), (4096, 1024)]
        );
        assert_eq!(
            deal(&[2048, 2048, 2048], 1),
            [(1024, 1024), (3072, 1024), (5120, 1024)]
        );
        // A ragged segment: card 0 rounds up to a tile column.
        assert_eq!(deal(&[100], 0), [(0, 64)]);
        assert_eq!(deal(&[100], 1), [(64, 36)]);
        // Too narrow to share: card 0 alone.
        assert_eq!(deal(&[20], 0), [(0, 20)]);
        assert!(deal(&[20], 1).is_empty());
    }

    fn reserve(tiles: usize) -> Reserve {
        let mut r = Reserve::new(Elem::F32);
        r.grow(tiles);
        r
    }

    #[test]
    fn a_freed_destination_waits_two_exchanges() {
        let mut r = reserve(4);
        assert_eq!(r.take(4, 0, None), Some(0));
        // Freed after exchange 3: free again for exchange 5, not 4.
        r.give(0, 4, 4, Owner::Eager);
        assert!(r.take(4, 3, None).is_none(), "the next exchange");
        assert!(r.take(4, 4, None).is_some(), "the one after");
    }

    #[test]
    fn a_freed_run_holds_back_only_itself() {
        let mut r = reserve(8);
        r.take(2, 0, None).unwrap();
        r.give(0, 2, 5, Owner::Eager);
        assert_eq!(r.take(6, 1, None), Some(2));
    }

    #[test]
    fn a_traces_runs_are_its_own() {
        let mut r = reserve(4);
        let t0 = r.take(2, 0, Some(1)).unwrap();
        r.give(t0, 2, 0, Owner::Trace(1));
        // Eager work takes the other two tiles, never the trace's; nor does another capture.
        assert!(
            r.take(4, 9, Some(1)).is_none(),
            "two runs of two owners stay two"
        );
        assert_eq!(r.take(2, 9, None), Some(2));
        assert!(r.take(2, 9, None).is_none());
        assert!(r.take(2, 9, Some(2)).is_none(), "another trace's");
        assert_eq!(r.take(2, 9, Some(1)), Some(0));
    }

    #[test]
    fn runs_never_span_chunks() {
        let mut r = reserve(2);
        r.grow(2);
        assert_eq!(r.chunks, [(0, 2), (2, 2)]);
        assert!(
            r.take(3, 0, None).is_none(),
            "two chunks of two are not three tiles"
        );
        assert_eq!(r.chunk_of(3), (1, 1));
    }
}
