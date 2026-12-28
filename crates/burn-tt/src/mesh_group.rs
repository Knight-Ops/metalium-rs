//! Cards joined by their Ethernet, each its own Burn device: two, or a ring of more
//! (`docs/guide/multi-card.md`).
//!
//! **What it is.** A [`tt_kernels::mesh::Mesh`] (a session on each card, a link each way between
//! neighbours, card-to-card transfers the cards start themselves) owns the cards' sessions, so
//! their devices are attached together ([`crate::attach_together`]): each [`TtDevice`] is a
//! [`CardEngine`] whose session is its card of the mesh ([`MeshCard`]). Every burn-tt op runs on
//! its card as on a card alone.
//!
//! **What it adds.** [`all_gather`]: each card's tensors copied, as their stored tile slots, into
//! new tensors on the other cards of a group, device-driven and ordered after each card's earlier
//! ops ([`Mesh::all_gather`]). Nothing crosses PCIe and nothing is tilized. [`Ethernet`] is a
//! [`crate::distributed::Transport`] of it; the fold that follows is the contract's, so the bits
//! are the host-staged all-reduce's. [`GroupTrace`] captures every card's work and their exchanges
//! as one trace a card (`Mesh::begin_trace`), replayed together (`Mesh::replay`).
//!
//! **Threads.** Each card is served by its own thread, so what they run apart (an upload, an
//! op, a capture's analysis and its store) runs at once. What several take part in ([`GroupOps`])
//! is a job of card 0's: it waits for the other cards' jobs to end and keeps their next from
//! starting ([`Turns`]). Its caller has had the cards it is about answer first, so what was queued
//! there before it is done. On a simulator, one library in the process, one thread serves them all.
//!
//! **Safety.** The mesh and its engines are reached through raw pointers: a card's session and
//! buffers by its own thread during its jobs, all of the mesh by card 0's while it holds the other
//! cards' turns. No reference into the mesh outlives a job.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};

use burn_backend::{DType, TensorMetadata};
use tt_device::Transport as Bus;
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::mesh::{Mesh, MeshTrace, Move};
use tt_kernels::session::Session;

use crate::error::TtError;
use crate::server::{
    self, BufferId, CardEngine, DramBuffers, Engine, GenericTraceRun, InputPayload, OutputKind,
    OutputPayload, Serve, SessionSlot,
};
use crate::{ElementwiseMode, Fidelity, MatmulMode, SrcRoute, TtDevice, TtTensor};

/// One replay of a [`GroupTrace`]: each card's run (its inputs written, its outputs read; `replay`
/// the whole of every card's), and the replay split in two on the host: `issue`, the senders'
/// lists reloaded and the cards' traces started (`Mesh::replay`), and `wait`, the cards' work
/// and the senders waited for (`Mesh::sync`).
#[derive(Clone, Debug)]
pub struct GroupRun {
    pub runs: Vec<GenericTraceRun>,
    pub issue: std::time::Duration,
    pub wait: std::time::Duration,
}

pub use tt_kernels::mesh::Begin;

/// Tensors copied into a neighbour's existing ones ([`GroupOps::send_into`]): from card, to card,
/// what is sent and what takes it, as the engines number them.
pub type EngineSend = (usize, usize, Vec<BufferId>, Vec<BufferId>);

/// What a job on a card of a group can ask of the group: a job of card 0's, but for
/// [`GroupOps::card`] and [`GroupOps::devices`]. Buffers are the engines' numbers.
pub trait GroupOps {
    /// Which card of the mesh this engine is.
    fn card(&self) -> usize;
    /// The mesh's devices, in its order.
    fn devices(&self) -> &[TtDevice];
    /// The buffers `parts[i]` of card `group[i]`, on every card of `group` (`Mesh::all_gather`):
    /// `[i][j]` are card `group[i]`'s new buffers of card `group[j]`'s, in order and in their
    /// own dtypes, none where `i == j`. Outside a capture the senders are settled before it
    /// returns, so the sent buffers may be freed.
    fn all_gather(
        &mut self,
        group: &[usize],
        parts: Vec<Vec<BufferId>>,
    ) -> Result<Vec<Vec<Vec<BufferId>>>, TtError>;
    /// Buffers copied between neighbours in one exchange (`Mesh::move_into`). Settled before it
    /// returns.
    fn send_into(&mut self, sends: Vec<EngineSend>) -> Result<(), TtError>;
    /// Each card's own trace replayed at once, from its inputs written to its outputs read: a
    /// slot of a layer pipeline. The traces hold no exchange, so no card waits for another.
    /// `jobs[c]` is card `c`'s.
    fn run_slot(
        &mut self,
        jobs: Vec<Option<SlotJob>>,
    ) -> Result<Vec<Option<GenericTraceRun>>, TtError>;
    /// Open a capture on `cards` as `begin` says; `false`, opening nothing, where it applies a
    /// residency plan and none of them has one (`Mesh::begin_trace_as`).
    fn begin_trace(&mut self, cards: &[usize], begin: Begin) -> Result<bool, TtError>;
    /// Each of `cards`' plan captured under `key` kept for later processes as `name`
    /// (`Mesh::keep_plan_as`).
    fn keep_plan_as(&mut self, cards: &[usize], key: u64, name: &str);
    /// Whether the last plan pass of any of `cards` made a plan (`Mesh::has_pending_plan`).
    fn has_pending_plan(&mut self, cards: &[usize]) -> bool;
    /// The program caches of `cards` cleared of what no trace holds, and their next captures' small
    /// ops spread over the units or not (`Session::set_spread_capture`).
    fn repack_programs(&mut self, cards: &[usize], spread: bool) -> Result<(), TtError>;
    fn set_spread_capture(&mut self, cards: &[usize], on: bool);
    /// [`crate::server::Engine::set_scratch_sharing`], on `cards`.
    fn set_scratch_sharing(&mut self, cards: &[usize], on: bool);
    /// Close it: the trace's number.
    fn end_trace(&mut self) -> Result<u64, TtError>;
    /// Write each card's inputs, replay `jobs`' traces at once with their exchanges, wait for
    /// them all, read each card's outputs back. No two traces are of the same card.
    fn replay(&mut self, jobs: &[GroupJob]) -> Result<Vec<GroupRun>, TtError>;
    /// Release a trace.
    fn release(&mut self, trace: u64);
    /// [`crate::server::Engine::snapshot_state`] of each of `cards`, how the mesh is joined, and the
    /// number its next trace gets.
    fn snapshot_state(&mut self, cards: &[usize]) -> Result<Vec<u8>, TtError>;
    /// What was made on `cards` since they were `start`, by card in their order. Refused where a trace
    /// is on one of them and on another card.
    fn take_snapshot(&mut self, cards: &[usize], start: &[u8]) -> Result<GroupSnapshot, TtError>;
    /// Let `cards` be those a snapshot was taken of, its build begun at `start`: each card's `state` and
    /// `contents`, and the group's `traces`. Refused, and no card changed, where one of them is not
    /// as it was.
    fn put_snapshot(
        &mut self,
        on: &[usize],
        start: &[u8],
        state: &[&[u8]],
        traces: &[u8],
        contents: &[&[u8]],
    ) -> Result<(), TtError>;
}

/// A trace of several cards to replay ([`GroupOps::replay`]): its number, and each of its cards'
/// inputs to write and outputs to read, in the order of the trace's cards.
#[derive(Clone, Debug)]
pub struct GroupJob {
    pub trace: u64,
    pub inputs: Vec<Vec<(BufferId, InputPayload)>>,
    pub outputs: Vec<Vec<(BufferId, OutputKind)>>,
}

/// What a build added to a group ([`GroupOps::take_snapshot`]).
pub struct GroupSnapshot {
    pub cards: Vec<crate::server::EngineSnapshot>,
    /// The traces of those cards, by number, with their exchanges.
    pub traces: Vec<u8>,
}

fn not_a_group() -> TtError {
    TtError::Device("not a mesh card".into())
}

/// `f` on the mesh of `devices`, some of its cards or all, given which cards of it they are: every
/// card's queue drained first.
pub(crate) fn on_some<R: Send + 'static>(
    devices: &[TtDevice],
    f: impl FnOnce(&mut dyn GroupOps, &[usize]) -> Result<R, TtError> + Send + 'static,
) -> Result<R, TtError> {
    Members::of(devices, "a snapshot")?.run(f)
}

/// `f` on the group whose cards are `devices`, all of them in its order: the other cards' queues
/// drained first.
fn on_group<R: Send + 'static>(
    devices: &[TtDevice],
    f: impl FnOnce(&mut dyn GroupOps) -> Result<R, TtError> + Send + 'static,
) -> Result<R, TtError> {
    let Some((first, others)) = devices.split_first() else {
        return Err(not_a_group());
    };
    for d in others {
        server::try_run(*d, |_, _| ())?;
    }
    server::try_run(*first, move |e, _| {
        f(e.mesh_group().ok_or_else(not_a_group)?)
    })?
}

/// The mesh `device` is a card of: which card, and every card's device. `None` if it is of none.
fn mesh_of(device: TtDevice) -> Result<Option<(usize, Vec<TtDevice>)>, TtError> {
    server::try_run(device, |e, _| {
        e.mesh_group().map(|g| (g.card(), g.devices().to_vec()))
    })
}

/// Which card of one mesh each of `devices` is, and the mesh's devices; `what` needs them.
fn cards_of(devices: &[TtDevice], what: &str) -> Result<(Vec<usize>, Vec<TtDevice>), TtError> {
    let mut cards = Vec::with_capacity(devices.len());
    let mut mesh: Option<Vec<TtDevice>> = None;
    for d in devices {
        let of = mesh_of(*d)?.filter(|(_, all)| mesh.as_ref().is_none_or(|m| m == all));
        let Some((card, all)) = of else {
            return Err(TtError::Device(format!(
                "{what} needs cards of one mesh: {devices:?}"
            )));
        };
        cards.push(card);
        mesh = Some(all);
    }
    Ok((cards, mesh.unwrap_or_default()))
}

/// Some cards of one mesh, or all, in an order of their own.
#[derive(Clone, Debug)]
struct Members {
    devices: Vec<TtDevice>,
    /// Which cards of the mesh they are, and all its devices.
    cards: Vec<usize>,
    mesh: Vec<TtDevice>,
}

impl Members {
    fn of(devices: &[TtDevice], what: &str) -> Result<Self, TtError> {
        let (cards, mesh) = cards_of(devices, what)?;
        if (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
            return Err(TtError::Device(format!(
                "{what} on cards {devices:?}: each card once"
            )));
        }
        Ok(Self {
            devices: devices.to_vec(),
            cards,
            mesh,
        })
    }

    /// `f` on the mesh, given which cards of it these are.
    fn run<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut dyn GroupOps, &[usize]) -> Result<R, TtError> + Send + 'static,
    ) -> Result<R, TtError> {
        let cards = self.cards.clone();
        on_group(&self.mesh, move |g| f(g, &cards))
    }
}

/// What one card replays in a slot ([`GroupOps::run_slot`]): its engine's trace number, the
/// inputs the host writes, and the outputs it reads.
#[derive(Clone, Debug)]
pub struct SlotJob {
    pub trace: u64,
    pub inputs: Vec<(BufferId, InputPayload)>,
    pub outputs: Vec<(BufferId, OutputKind)>,
}

/// Whose turn it is on the cards but card 0: their own threads', a job at a time, or that of what
/// card 0's thread runs on several. One that waits for them all goes before their next jobs,
/// however many wait.
#[derive(Default)]
struct Turns {
    state: Mutex<TurnState>,
    changed: Condvar,
}

#[derive(Default)]
struct TurnState {
    /// How many cards run a job of their own.
    alone: usize,
    /// Card 0's thread holds every card, or waits to.
    all: bool,
    /// Why the mesh runs nothing more (`Mesh::usable`), as the last job of all the cards left it:
    /// any card may ask, and none reads the mesh itself for it.
    stopped: Option<TtError>,
}

impl Turns {
    /// The state once `free` holds of it, then changed by `take`.
    fn wait(&self, free: impl Fn(&TurnState) -> bool, take: impl FnOnce(&mut TurnState)) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while !free(&s) {
            s = self.changed.wait(s).unwrap_or_else(|p| p.into_inner());
        }
        take(&mut s);
    }

    /// Change the state and wake who waits on it.
    fn set(&self, f: impl FnOnce(&mut TurnState)) {
        f(&mut self.state.lock().unwrap_or_else(|p| p.into_inner()));
        self.changed.notify_all();
    }

    /// The turn of one card past card 0, until dropped.
    fn alone(&self) -> Turn<'_> {
        self.wait(|s| !s.all, |s| s.alone += 1);
        Turn(self, |s| s.alone -= 1)
    }

    /// Every card's, until dropped.
    fn all(&self) -> Turn<'_> {
        self.set(|s| s.all = true);
        self.wait(|s| s.alone == 0, |_| ());
        Turn(self, |s| s.all = false)
    }
}

/// A turn held, and how it is given back.
struct Turn<'a>(&'a Turns, fn(&mut TurnState));

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// The mesh and its engines' buffers.
struct Group<T: Bus> {
    mesh: Mesh<T>,
    buffers: CardBuffers,
    traces: HashMap<u64, MeshTrace>,
    next: u64,
}

/// The group, every card held for one of its jobs ([`MeshCard::all`]).
struct All<'a, T: Bus> {
    group: &'a mut Group<T>,
    turn: Turn<'a>,
}

impl<T: Bus> Drop for All<'_, T> {
    fn drop(&mut self) {
        // What it queued or opened on a card is not in the layouts that card's thread holds.
        for c in 0..self.group.mesh.len() {
            self.group.mesh.card(c).unclaim();
        }
        let stopped = self.group.mesh.usable().map_err(mesh_err).err();
        self.turn.0.set(|s| s.stopped = stopped);
    }
}

/// The engines' buffers, by card. A borrow of these is a borrow of the cards' buffers: whoever
/// holds the group holds every card ([`MeshCard::all`]), so what reads them needs `&self`, and what
/// changes them `&mut self`.
#[derive(Default)]
struct CardBuffers(Vec<NonNull<Option<DramBuffers>>>);

impl CardBuffers {
    /// # Safety
    ///
    /// Each of `cards` points to another engine's buffers, which stay where they are until this was
    /// last borrowed, and which nothing else reaches while this, or what it gave, is borrowed.
    unsafe fn new(cards: Vec<NonNull<Option<DramBuffers>>>) -> Self {
        Self(cards)
    }

    /// Card `c`'s.
    fn card(&self, c: usize) -> Result<&DramBuffers, TtError> {
        let of = self.0.get(c);
        // SAFETY: valid and not changed elsewhere (`new`), and what changes them here takes
        // `&mut self`.
        let of = of.and_then(|of| unsafe { of.as_ref() }.as_ref());
        of.ok_or_else(no_buffers)
    }

    /// Card `c`'s, to change.
    fn card_mut(&mut self, c: usize) -> Result<&mut DramBuffers, TtError> {
        let of = self.0.get_mut(c);
        // SAFETY: valid and reached by nothing else (`new`), and `&mut self` is the only borrow
        // here.
        let of = of.and_then(|of| unsafe { of.as_mut() }.as_mut());
        of.ok_or_else(no_buffers)
    }

    /// Every card's at once, for the threads of `Mesh::each_card`: each locks its own card's.
    fn split(&mut self) -> SplitBuffers<'_> {
        // SAFETY: as `card_mut`, and no two point to the same engine's (`new`).
        let cards = self.0.iter_mut().map(|of| unsafe { of.as_mut() });
        SplitBuffers(cards.map(Mutex::new).collect())
    }
}

/// [`CardBuffers`], each card's behind a lock of its own. The locks are never waited for: a card is
/// one thread's.
struct SplitBuffers<'a>(Vec<Mutex<&'a mut Option<DramBuffers>>>);

impl SplitBuffers<'_> {
    /// `f` on card `c`'s.
    fn with<R>(
        &self,
        c: usize,
        f: impl FnOnce(&mut DramBuffers) -> Result<R, TtError>,
    ) -> Result<R, TtError> {
        let of = self.0.get(c).ok_or_else(no_buffers)?;
        let mut of = of.lock().unwrap_or_else(|p| p.into_inner());
        f(of.as_mut().ok_or_else(no_buffers)?)
    }
}

fn no_buffers() -> TtError {
    TtError::unsupported("a mesh card without resident buffers")
}

/// One card of a group: what a [`CardEngine`] holds as its session.
pub struct MeshCard<T: Bus> {
    group: *mut Group<T>,
    /// This card's session, in the group's mesh.
    session: *mut Session<T>,
    turns: Arc<Turns>,
    card: usize,
    devices: Arc<[TtDevice]>,
}

// SAFETY: the pointers are followed only during a job of this card's, on whichever thread runs
// them: `session` with the card's turn held or on card 0's thread, `group` with every card held
// (`MeshCard::all`). What they point to is `Send` and outlives the engines (`serve`).
unsafe impl<T: Bus + Send> Send for MeshCard<T> {}

impl<T: Bus> MeshCard<T> {
    /// The group, once the other cards' jobs have ended and until this is dropped. Card 0's to
    /// ask: another card's thread would wait for its own job.
    fn all(&mut self) -> All<'_, T> {
        assert_eq!(self.card, 0, "what several cards do is a job of card 0's");
        let turn = self.turns.all();
        All {
            // SAFETY: the group outlives its engines (`serve`); the other cards' threads run no
            // job while `turn` is held, and this one runs this job, so no other reference is live.
            group: unsafe { &mut *self.group },
            turn,
        }
    }
}

impl<T: Bus> Deref for MeshCard<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        // SAFETY: as the `Send` above: this card's jobs alone reach its session, or all the
        // cards' while none has one.
        unsafe { &*self.session }
    }
}

impl<T: Bus> DerefMut for MeshCard<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        // SAFETY: as `deref`.
        unsafe { &mut *self.session }
    }
}

impl<T: Bus + Send> SessionSlot for MeshCard<T> {
    fn mesh_group(&mut self) -> Option<&mut dyn GroupOps> {
        Some(self)
    }
    fn usable(&mut self) -> Result<(), TtError> {
        let state = self.turns.state.lock().unwrap_or_else(|p| p.into_inner());
        state.stopped.clone().map_or(Ok(()), Err)
    }
}

pub(crate) fn mesh_err(e: tt_kernels::mesh::MeshError) -> TtError {
    TtError::Device(format!("mesh: {e}"))
}

/// Every card's result, or the first card's failure.
fn each<R>(of: Vec<Result<R, TtError>>) -> Result<Vec<R>, TtError> {
    of.into_iter().collect()
}

/// `t`, received from another card, among `b`'s buffers: its BF16 ones where the sender's was.
fn received(b: &mut DramBuffers, t: tt_kernels::tensor::DramTensor, bf16: bool) -> BufferId {
    match t.as_bf16().filter(|_| bf16) {
        Some(half) => b.insert_bf16(half).0,
        None => b.insert(t).0,
    }
}

impl<T: Bus + Send> GroupOps for MeshCard<T> {
    fn card(&self) -> usize {
        self.card
    }

    fn devices(&self) -> &[TtDevice] {
        &self.devices
    }

    fn all_gather(
        &mut self,
        members: &[usize],
        parts: Vec<Vec<BufferId>>,
    ) -> Result<Vec<Vec<Vec<BufferId>>>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        if let Some(c) = members.iter().find(|&&c| c >= group.mesh.len()) {
            return Err(TtError::Device(format!("no card {c} in the mesh")));
        }
        let mut halves = Vec::with_capacity(parts.len());
        let mut held = Vec::with_capacity(parts.len());
        for (&c, ids) in members.iter().zip(&parts) {
            let b = group.buffers.card(c)?;
            halves.push(ids.iter().map(|&i| b.is_bf16(i)).collect::<Vec<_>>());
            let of = ids.iter().map(|&i| b.operand(i));
            held.push(of.collect::<Result<Vec<_>, _>>()?);
        }
        let refs: Vec<Vec<_>> = held.iter().map(|ts| ts.iter().collect()).collect();
        let refs: Vec<_> = refs.iter().map(Vec::as_slice).collect();
        let got = group.mesh.all_gather(members, &refs).map_err(mesh_err)?;
        // Outside a capture the sources may be freed right after; inside one the trace holds
        // them. Settled either way: the capture runs the exchange now.
        group.mesh.settle().map_err(mesh_err)?;
        let mut out = Vec::with_capacity(got.len());
        for (&c, of) in members.iter().zip(got) {
            let b = group.buffers.card_mut(c)?;
            let named = of.into_iter().zip(&halves).map(|(ts, halves)| {
                let each = ts.into_iter().zip(halves);
                each.map(|(t, &half)| received(b, t, half)).collect()
            });
            out.push(named.collect());
        }
        Ok(out)
    }

    fn send_into(&mut self, sends: Vec<EngineSend>) -> Result<(), TtError> {
        let all = self.all();
        let group = &mut *all.group;
        let mut held = Vec::with_capacity(sends.len());
        for (from, to, sent, into) in &sends {
            let (src, dst) = (group.buffers.card(*from)?, group.buffers.card(*to)?);
            let src = sent.iter().map(|&i| src.get(i));
            let dst = into.iter().map(|&i| dst.get(i));
            held.push((
                src.collect::<Result<Vec<_>, _>>()?,
                dst.collect::<Result<Vec<_>, _>>()?,
            ));
        }
        let each = sends.iter().zip(&held);
        let moves = each.map(|(&(from, to, ..), (sent, into))| Move {
            from,
            to,
            sent,
            into,
        });
        let moves: Vec<_> = moves.collect();
        group.mesh.move_into(&moves).map_err(mesh_err)?;
        group.mesh.settle().map_err(mesh_err)
    }

    fn run_slot(
        &mut self,
        jobs: Vec<Option<SlotJob>>,
    ) -> Result<Vec<Option<GenericTraceRun>>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let buffers = group.buffers.split();
        each(group.mesh.each_card(|c, s| {
            let Some(job) = jobs.get(c).and_then(Option::as_ref) else {
                return Ok(None);
            };
            buffers.with(c, |b| {
                b.run_generic_trace(s, job.trace, &job.inputs, &job.outputs)
                    .map(Some)
            })
        }))
    }

    fn begin_trace(&mut self, cards: &[usize], begin: Begin) -> Result<bool, TtError> {
        let mesh = &mut self.all().group.mesh;
        mesh.begin_trace_as(cards, begin).map_err(mesh_err)
    }

    fn keep_plan_as(&mut self, cards: &[usize], key: u64, name: &str) {
        self.all().group.mesh.keep_plan_as(cards, key, name);
    }

    fn has_pending_plan(&mut self, cards: &[usize]) -> bool {
        self.all().group.mesh.has_pending_plan(cards)
    }

    fn repack_programs(&mut self, cards: &[usize], spread: bool) -> Result<(), TtError> {
        let all = self.all();
        for &c in cards {
            let session = all.group.mesh.card(c);
            session.set_spread_capture(spread);
            session
                .clear_unprotected_programs()
                .map_err(TtError::from)?;
        }
        Ok(())
    }

    fn set_scratch_sharing(&mut self, cards: &[usize], on: bool) {
        let all = self.all();
        for &c in cards {
            all.group.mesh.card(c).set_scratch_sharing(on);
        }
    }

    fn set_spread_capture(&mut self, cards: &[usize], on: bool) {
        let all = self.all();
        for &c in cards {
            all.group.mesh.card(c).set_spread_capture(on);
        }
    }

    fn end_trace(&mut self) -> Result<u64, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        let t = group.mesh.end_trace().map_err(mesh_err)?;
        group.next += 1;
        group.traces.insert(group.next, t);
        Ok(group.next)
    }

    fn replay(&mut self, jobs: &[GroupJob]) -> Result<Vec<GroupRun>, TtError> {
        use std::time::Instant;
        let all = self.all();
        let group = &mut *all.group;
        let mut traces = Vec::with_capacity(jobs.len());
        // Which job each card is in, and its place there.
        let mut at: Vec<Option<(usize, usize)>> = vec![None; group.mesh.len()];
        for (j, job) in jobs.iter().enumerate() {
            let t = group.traces.get(&job.trace);
            let t =
                t.ok_or_else(|| TtError::Device(format!("no trace of a group {}", job.trace)))?;
            for (i, &c) in t.cards().iter().enumerate() {
                at[c] = Some((j, i));
            }
            traces.push(t);
        }
        group.mesh.sync().map_err(mesh_err)?;
        // Each card's inputs written and outputs read on its own thread where the transports
        // allow it (`Mesh::each_card`): the cards' host work at once. Each call touches
        // only its own card's buffers.
        let buffers = group.buffers.split();
        let writes = group.mesh.each_card(|c, s| {
            let w = Instant::now();
            if let Some((j, i)) = at[c] {
                buffers.with(c, |b| b.write_trace_inputs(s, &jobs[j].inputs[i]))?;
            }
            Ok::<_, TtError>(w.elapsed())
        });
        let write = each(writes)?;
        let t1 = Instant::now();
        group.mesh.replay_all(&traces).map_err(mesh_err)?;
        let issue = t1.elapsed();
        let t2 = Instant::now();
        group.mesh.sync().map_err(mesh_err)?;
        let wait = t2.elapsed();
        let replay = t1.elapsed();
        let reads = group.mesh.each_card(|c, s| {
            let Some((j, i)) = at[c] else {
                return Ok(None);
            };
            let r = Instant::now();
            let out = buffers.with(c, |b| b.read_trace_outputs(s, &jobs[j].outputs[i]))?;
            Ok::<_, TtError>(Some(GenericTraceRun {
                outputs: out,
                write: write[c],
                replay,
                read: r.elapsed(),
            }))
        });
        let mut reads = each(reads)?;
        let runs = traces.iter().map(|t| GroupRun {
            runs: (t.cards().iter())
                .map(|&c| reads[c].take().expect("a run a card"))
                .collect(),
            issue,
            wait,
        });
        Ok(runs.collect())
    }

    fn release(&mut self, trace: u64) {
        let all = self.all();
        let group = &mut *all.group;
        if let Some(t) = group.traces.remove(&trace) {
            let _ = group.mesh.release(t);
        }
    }

    fn snapshot_state(&mut self, cards: &[usize]) -> Result<Vec<u8>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let mut w = Writer::default();
        w.text(&group.mesh.joined());
        w.u64(group.next);
        for &c in cards {
            let b = group.buffers.card(c)?;
            w.bytes(&b.snapshot_state(group.mesh.card(c))?);
        }
        Ok(w.0)
    }

    fn take_snapshot(&mut self, on: &[usize], start: &[u8]) -> Result<GroupSnapshot, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let (_, start) = group_start(start, &group.mesh.joined(), on.len())?;
        let mut numbers = Vec::new();
        for (&n, t) in &group.traces {
            let inside = t.cards().iter().filter(|c| on.contains(c)).count();
            if inside == t.cards().len() {
                numbers.push(n);
            } else if inside > 0 {
                return Err(TtError::Device(format!(
                    "a snapshot of cards {on:?} with a trace of cards {:?}",
                    t.cards()
                )));
            }
        }
        numbers.sort_unstable();
        let mut w = Writer::default();
        w.len(numbers.len());
        for n in &numbers {
            w.u64(*n);
            let written = group.mesh.write_trace(&group.traces[n], &mut w);
            written.map_err(mesh_err)?;
        }
        let of = |c: usize| group.traces.values().filter_map(move |t| t.on(c));
        let meshed: Vec<Vec<_>> = on.iter().map(|&c| of(c).collect()).collect();
        let buffers = group.buffers.split();
        let cards = group.mesh.each_card(|c, s| {
            let Some(i) = on.iter().position(|&of| of == c) else {
                return Ok(None);
            };
            buffers.with(c, |b| b.take_snapshot(s, start[i], &meshed[i]).map(Some))
        });
        let mut cards = each(cards)?;
        Ok(GroupSnapshot {
            cards: on.iter().filter_map(|&c| cards[c].take()).collect(),
            traces: w.0,
        })
    }

    fn put_snapshot(
        &mut self,
        on: &[usize],
        start: &[u8],
        state: &[&[u8]],
        traces: &[u8],
        contents: &[&[u8]],
    ) -> Result<(), TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let (next, start) = group_start(start, &group.mesh.joined(), on.len())?;
        // A trace of the snapshot would take the number of one that lives.
        if next != group.next {
            return Err(TtError::Device(format!(
                "a snapshot begun at trace {next} of a mesh at trace {}",
                group.next
            )));
        }
        let whole = || TtError::Device("a group's snapshot that is not whole".into());
        if [state.len(), contents.len()] != [on.len(); 2] {
            return Err(whole());
        }
        let mut r = Reader(traces);
        let mut read = Vec::new();
        for _ in 0..r.size().ok_or_else(whole)? {
            let n = r.u64().ok_or_else(whole)?;
            let t = group.mesh.read_trace(&mut r).map_err(mesh_err)?;
            read.push((n, t.ok_or_else(whole)?));
        }
        let mut ready = Vec::new();
        for (i, &c) in on.iter().enumerate() {
            let meshed: Vec<_> = read.iter().filter_map(|(_, t)| t.on(c)).collect();
            let (b, s) = (group.buffers.card(c)?, group.mesh.card(c));
            let bytes = contents[i].len();
            let card = b.read_snapshot(s, start[i], state[i], bytes, &meshed)?;
            ready.push(Mutex::new(Some(card)));
        }
        let buffers = group.buffers.split();
        let put = group.mesh.each_card(|c, s| {
            let Some(i) = on.iter().position(|&of| of == c) else {
                return Ok(());
            };
            let read = ready[i].lock().unwrap_or_else(|p| p.into_inner()).take();
            let read = read.expect("read above, taken once");
            buffers.with(c, |b| b.put_read(s, read, contents[i]))
        });
        each(put)?;
        group.next = read.iter().map(|t| t.0).max().unwrap_or(0).max(group.next);
        group.traces.extend(read);
        Ok(())
    }
}

/// What [`GroupOps::snapshot_state`] gave of `cards` of a mesh joined as `joined` says: the number of its
/// next trace, and each card's part.
fn group_start<'a>(
    start: &'a [u8],
    joined: &str,
    cards: usize,
) -> Result<(u64, Vec<&'a [u8]>), TtError> {
    let mut r = Reader(start);
    if r.text() != Some(joined) {
        return Err(TtError::Device(
            "a snapshot of cards joined by other links".into(),
        ));
    }
    let next = r.u64();
    let parts: Option<Vec<_>> = (0..cards).map(|_| r.bytes()).collect();
    let whole = next.zip(parts);
    whole.ok_or_else(|| TtError::Device("a group's start that is not whole".into()))
}

/// How each card of a group computes: [`CardEngine`]'s fields.
#[derive(Clone, Copy, Debug)]
pub struct GroupConfig {
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Per-role budget for each run (`tt_kernels::runtime::run`).
    pub budget: u64,
    pub matmul: MatmulMode,
    pub elementwise: ElementwiseMode,
}

impl Default for GroupConfig {
    /// What a card on its own runs by default (`crate::TtConfig::default`).
    fn default() -> Self {
        GroupConfig {
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            budget: 400_000,
            matmul: MatmulMode::Fast,
            elementwise: ElementwiseMode::Sfpu,
        }
    }
}

/// Serve `serves` (the devices of `mesh`'s cards, in its order; from [`crate::attach_together`]),
/// a thread a card, until every device is detached.
pub fn serve<T: Bus + Send>(
    serves: Vec<Serve>,
    mesh: Mesh<T>,
    config: GroupConfig,
) -> Result<(), TtError> {
    if serves.len() != mesh.len() {
        return Err(TtError::Device(format!(
            "a mesh of {} cards serves as many devices, not {}",
            mesh.len(),
            serves.len()
        )));
    }
    let devices: Arc<[TtDevice]> = serves.iter().map(Serve::device).collect();
    let mut group = Box::new(Group {
        mesh,
        buffers: CardBuffers::default(),
        traces: HashMap::new(),
        next: 0,
    });
    let simulated = group.mesh.card(0).device().transport().is_simulated();
    let cards = 0..group.mesh.len();
    let sessions = cards.map(|c| group.mesh.card(c) as *mut Session<T>);
    let sessions: Vec<_> = sessions.collect();
    let turns = Arc::new(Turns::default());
    let at: *mut Group<T> = &mut *group;
    let mut engines = Vec::with_capacity(sessions.len());
    for (card, session) in sessions.into_iter().enumerate() {
        engines.push(
            CardEngine {
                session: MeshCard {
                    group: at,
                    session,
                    turns: turns.clone(),
                    card,
                    devices: devices.clone(),
                },
                route: config.route,
                fidelity: config.fidelity,
                budget: config.budget,
                buffers: Some(DramBuffers::default()),
                matmul: config.matmul,
            }
            .with_elementwise_mode(config.elementwise)?,
        );
    }
    let buffers = engines.iter_mut().map(|e| NonNull::from(&mut e.buffers));
    // SAFETY: an engine each, in a `Vec` that no longer grows and outlives the group's last job
    // (both are dropped below); a borrow of the group is a job's that holds every card
    // (`MeshCard::all`), so no engine reaches its own meanwhile.
    group.buffers = unsafe { CardBuffers::new(buffers.collect()) };
    // `TT_PROFILE=<dir>`: the profile mode on every card (as a card on its own,
    // `crate::profile`), written to `<dir>/card<N>/` (N the mesh's card) when the group detaches.
    let profile_dir = std::env::var_os("TT_PROFILE").map(std::path::PathBuf::from);
    if profile_dir.is_some() {
        for e in &mut engines {
            e.profile_mode(Some(crate::profile::options_from_env()))
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
    }
    let mut served = serves.into_iter().zip(engines.iter_mut());
    if simulated {
        Serve::serve_together(served.map(|(s, e)| (s, e as &mut dyn Engine)).collect());
    } else {
        let (serve0, e0) = served.next().expect("a mesh has cards");
        std::thread::scope(|scope| {
            let turns = &turns;
            for (serve, e) in served {
                let device = serve.device();
                std::thread::Builder::new()
                    .name(format!("burn-tt {device}"))
                    .spawn_scoped(scope, move || {
                        serve.serve_in_turns(e, |e| {
                            let turn = turns.alone();
                            e.claim_thread();
                            turn
                        })
                    })
                    .map_err(|e| {
                        TtError::Device(format!("could not start {device}'s thread: {e}"))
                    })?;
            }
            serve0.serve_in_turns(e0, |e| e.claim_thread());
            Ok::<_, TtError>(())
        })?;
    }
    if let Some(dir) = profile_dir {
        for (card, e) in engines.iter_mut().enumerate() {
            let dir = dir.join(format!("card{card}"));
            match e.profile_mode(None) {
                Ok(Some(profile)) => match profile.write(&dir) {
                    Ok(()) => eprintln!("burn-tt: profile written to {}", dir.display()),
                    Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
                },
                Ok(None) => {}
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
    }
    // The engines (and their buffers) go before the mesh, which parks its movers.
    drop(engines);
    drop(group);
    Ok(())
}

/// Silicon: attach `devices` (each the card its `chip` numbers), neighbours in this order, as a mesh
/// on `tiles`, its links discovered. The guards detach them all.
pub fn attach_kmd(
    devices: &[TtDevice],
    tiles: tt_kernels::session::TileChoice,
    config: GroupConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    attach_with_opener(crate::opener::KmdOpener, devices, tiles, config)
}

/// [`attach_kmd`], the cards opened and their links found by `opener`.
pub fn attach_with_opener<O: crate::opener::CardOpener>(
    opener: O,
    devices: &[TtDevice],
    tiles: tt_kernels::session::TileChoice,
    config: GroupConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    let cards: Vec<u16> = devices.iter().map(|d| d.chip).collect();
    server::attach_together(devices, move |serves| {
        let open = |&card: &u16| {
            let mut s = opener
                .open(card, tiles)
                .map_err(|e| TtError::Device(format!("card {card}: {e}")))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| TtError::Device(e.to_string()))?;
            Ok::<_, TtError>(s)
        };
        let mut sessions = cards.iter().map(open).collect::<Result<Vec<_>, _>>()?;
        let topology = opener.topology(&cards, &mut sessions)?;
        let mesh = Mesh::new_ring(sessions, &topology, tt_firmware_images::ETH_E1);
        serve(serves, mesh.map_err(mesh_err)?, config)
    })
}

/// `t`'s buffer as a plain matrix it owns: a transposed or row view copied first (by a
/// multiply by one, which flushes a subnormal as every fold's add does anyway).
fn plain(t: &TtTensor) -> TtTensor {
    let d = t.to_dram();
    if d.transposed || d.buffer.parent.is_some() {
        use burn_backend::ops::FloatTensorOps;
        <crate::TtBackend as FloatTensorOps<crate::TtBackend>>::float_mul_scalar(
            t.clone(),
            burn_backend::Scalar::Float(1.0),
        )
    } else {
        t.clone()
    }
}

/// A tensor on `device` naming the caller's buffer `id` of `like`'s shape and dtype.
fn adopt(id: BufferId, like: &TtTensor, device: TtDevice) -> TtTensor {
    let d = like.to_dram();
    let (rows, cols) = (d.buffer.rows, d.buffer.cols);
    TtTensor::on_device(
        crate::tensor::DramRef {
            buffer: Arc::new(crate::tensor::Buffer {
                id,
                device,
                rows,
                cols,
                parent: None,
                storage: d.buffer.storage,
                plain: Default::default(),
            }),
            transposed: false,
            generation: 0,
        },
        like.shape(),
        like.dtype(),
        device,
    )
}

/// Each card's tensors on the others, over their Ethernet: `parts[i]`, all on one card, and
/// `[i][j]` of what is returned `parts[j]` on `parts[i]`'s card, in order and bit for bit, F32 or
/// BF16; its own where `i == j`. The cards are of one mesh, in an order in which each is a
/// neighbour of the one before, and all their tensors go in as few exchanges as bring them there
/// ([`Mesh::all_gather`]): a step's gradients cost one exchange's fixed cost, not one a gradient.
pub fn all_gather(parts: &[&[TtTensor]]) -> Result<Vec<Vec<Vec<TtTensor>>>, TtError> {
    let devices = parts.iter().map(|ps| ps.first().map(|t| t.device));
    let Some(devices) = devices.collect::<Option<Vec<_>>>() else {
        return Err(TtError::Device(
            "an Ethernet exchange sends at least one tensor from each card".into(),
        ));
    };
    let (members, mesh) = cards_of(&devices, "an Ethernet exchange")?;
    for (ps, device) in parts.iter().zip(&devices) {
        for p in *ps {
            if p.device != *device {
                return Err(TtError::Device(format!(
                    "{device}'s list holds a tensor on {}",
                    p.device
                )));
            }
            if !matches!(p.dtype(), DType::F32 | DType::BF16) || !p.is_storable() {
                return Err(TtError::unsupported(format!(
                    "an Ethernet exchange of {:?}: F32 and BF16 tensors only",
                    p.dtype()
                )));
            }
        }
    }
    let sent: Vec<Vec<TtTensor>> = parts
        .iter()
        .map(|ps| ps.iter().map(plain).collect())
        .collect();
    // The engines' numbers: each card's job runs after every op queued on it before, so the
    // exchange, queued next on card 0, follows them all.
    let ids = devices.iter().zip(&sent).map(|(&d, ts)| engine_ids(d, ts));
    let ids = ids.collect::<Result<Vec<_>, _>>()?;
    let made = server::try_run(mesh[0], move |e, _| {
        let group = e.mesh_group().ok_or_else(not_a_group)?;
        group.all_gather(&members, ids)
    })??;
    let mut out = Vec::with_capacity(sent.len());
    for (i, (made, &device)) in made.into_iter().zip(&devices).enumerate() {
        let likes = sent.iter().zip(&made);
        let likes: Vec<&TtTensor> = likes
            .flat_map(|(ts, ids)| ts.iter().take(ids.len()))
            .collect();
        let dims = likes.iter().map(|t| {
            let d = t.to_dram();
            [d.buffer.rows, d.buffer.cols]
        });
        let dims: Vec<_> = dims.collect();
        let ids: Vec<BufferId> = made.into_iter().flatten().collect();
        let named = server::try_run(device, move |_, names| {
            let each = ids.into_iter().zip(dims).map(|(made, dims)| {
                let id = server::name_buffer(dims);
                names.bind(id, made);
                id
            });
            each.collect::<Vec<_>>()
        })?;
        let each = named.into_iter().zip(likes);
        let mut got = each.map(|(id, like)| adopt(id, like, device));
        let of = sent.iter().enumerate().map(|(j, ts)| match i == j {
            true => parts[j].to_vec(),
            false => got.by_ref().take(ts.len()).collect(),
        });
        out.push(of.collect());
    }
    Ok(out)
}

/// Each pair of `sends` copied bit for bit, the first's tensors, all of one card, into as many of a
/// neighbouring card, each of its source's shape: a pipeline stage's results handed to the next.
/// They go in one exchange, at most one of `sends` from a card to the same other. Nothing
/// is allocated. It runs after each card's earlier ops and
/// is over when this returns, so a replay may overwrite the sources next. Both sides own their
/// buffers, in F32.
///
/// A tensor written into that was made from host values still reads back those values; what the card
/// holds is [`TtTensor::download_device`]'s.
pub fn send_into(sends: &[(&[TtTensor], &[TtTensor])]) -> Result<(), TtError> {
    let mut devices = Vec::with_capacity(2 * sends.len());
    for (sent, into) in sends {
        let (Some(src), Some(dst)) = (sent.first(), into.first()) else {
            return Err(TtError::Device(
                "a send between cards takes at least one tensor".into(),
            ));
        };
        if src.device == dst.device || sent.len() != into.len() {
            return Err(TtError::Device(format!(
                "a send of {} tensors from {} into {} on {}",
                sent.len(),
                src.device,
                into.len(),
                dst.device
            )));
        }
        devices.extend([src.device, dst.device]);
        for (device, ts) in [(src.device, sent), (dst.device, into)] {
            for t in *ts {
                let owned = t.is_storable() && {
                    let d = t.to_dram();
                    !d.transposed && d.buffer.parent.is_none()
                };
                if t.device != device || t.dtype() != DType::F32 || !owned {
                    return Err(TtError::unsupported(format!(
                        "a send between cards of a {:?} tensor on {}: both sides are F32 tensors \
                         that own their buffers, each side on one card",
                        t.dtype(),
                        t.device
                    )));
                }
            }
        }
    }
    if sends.is_empty() {
        return Ok(());
    }
    let (cards, mesh) = cards_of(&devices, "a send between cards")?;
    let mut engine_sends: Vec<EngineSend> = Vec::with_capacity(sends.len());
    for ((sent, into), ends) in sends.iter().zip(cards.chunks_exact(2)) {
        for t in *into {
            server::written_in_place(t.to_dram().buffer.id);
        }
        let sources = engine_ids(sent[0].device, sent)?;
        let lands = engine_ids(into[0].device, into)?;
        engine_sends.push((ends[0], ends[1], sources, lands));
    }
    server::try_run(mesh[0], move |e, _| {
        let group = e.mesh_group().ok_or_else(not_a_group)?;
        group.send_into(engine_sends)
    })?
}

/// What one card runs in a slot of a layer pipeline ([`run_slot`]).
pub struct Slot<'a> {
    pub trace: &'a crate::TracedInference,
    /// One a trace input, in order: `None` leaves what the buffer holds, as [`send_into`] wrote it.
    pub inputs: Vec<Option<InputPayload>>,
    /// The outputs read back, as `TracedInference::run_outputs` names them.
    pub outputs: &'a [usize],
}

/// Replay one trace on each card of `devices`, cards of one mesh, at once, or on some of them:
/// `slots[i]` a trace captured on `devices[i]` alone. One job for them all, so they start together.
/// Returns when all are done.
pub fn run_slot<'a>(
    devices: &[TtDevice],
    slots: impl IntoIterator<Item = Option<Slot<'a>>>,
) -> Result<Vec<Option<GenericTraceRun>>, TtError> {
    let mut slots: Vec<_> = slots.into_iter().collect();
    if let (&[device], [slot]) = (devices, &mut slots[..]) {
        // A card alone is in no mesh.
        let Some(slot) = slot.take() else {
            return Ok(vec![None]);
        };
        let (trace, inputs, outputs) = slot.trace.on(device, slot.inputs, slot.outputs)?;
        return server::run_generic_trace(device, trace, inputs, outputs).map(|r| vec![Some(r)]);
    }
    let (cards, mesh) = cards_of(devices, "a slot")?;
    let mut jobs: Vec<Option<SlotJob>> = Vec::new();
    jobs.resize_with(mesh.len(), || None);
    if slots.len() != devices.len() || (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
        return Err(TtError::Device(format!(
            "a slot of {} traces on cards {devices:?}: one a card, each card once",
            slots.len()
        )));
    }
    for ((slot, &device), &card) in slots.into_iter().zip(devices).zip(&cards) {
        let Some(slot) = slot else { continue };
        let (trace, inputs, outputs) = slot.trace.on(device, slot.inputs, slot.outputs)?;
        jobs[card] = server::try_run(device, move |_, ids| {
            ids.healthy()?;
            Ok::<_, TtError>(Some(SlotJob {
                trace,
                inputs: inputs
                    .into_iter()
                    .map(|(b, p)| ids.get(b).map(|b| (b, p)))
                    .collect::<Result<_, _>>()?,
                outputs: outputs
                    .into_iter()
                    .map(|(b, k)| ids.get(b).map(|b| (b, k)))
                    .collect::<Result<_, _>>()?,
            }))
        })??;
    }
    let mut runs = server::try_run(mesh[0], move |e, _| {
        e.mesh_group().ok_or_else(not_a_group)?.run_slot(jobs)
    })??;
    Ok(cards.into_iter().map(|c| runs[c].take()).collect())
}

/// The all-gather over a mesh's Ethernet ([`all_gather`]): every part on every rank's card as its
/// stored tiles, no host copy. The ranks are cards of one mesh, each a neighbour of the one before.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ethernet;

impl crate::distributed::Transport for Ethernet {
    fn name(&self) -> &'static str {
        "Ethernet"
    }

    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
        let mut one = self.all_gather_many(&[parts.to_vec()])?;
        Ok(one.remove(0))
    }

    /// Every group's parts together ([`all_gather`]).
    fn all_gather_many(
        &self,
        groups: &[Vec<TtTensor>],
    ) -> Result<Vec<Vec<Vec<TtTensor>>>, TtError> {
        let Some(first) = groups.first() else {
            return Ok(Vec::new());
        };
        let alike = |g: &Vec<TtTensor>| {
            g.len() == first.len() && g.iter().zip(first).all(|(a, b)| a.device == b.device)
        };
        if !groups.iter().all(alike) {
            return Err(TtError::Device(
                "a bucketed all-gather's groups share their cards, rank for rank".into(),
            ));
        }
        let of = |r: usize| groups.iter().map(|g| g[r].clone()).collect();
        let ranks: Vec<Vec<TtTensor>> = (0..first.len()).map(of).collect();
        let ranks: Vec<&[TtTensor]> = ranks.iter().map(Vec::as_slice).collect();
        let got = all_gather(&ranks)?;
        // `got[d][r][g]`: group `g`'s rank `r` part on rank `d`'s card. Wanted by group first.
        let on = |g: usize| {
            let on = got
                .iter()
                .map(|on| on.iter().map(|r| r[g].clone()).collect());
            on.collect()
        };
        Ok((0..groups.len()).map(on).collect())
    }
}

/// A trace of every card's work and the exchanges between them, replayed together: one trace a
/// card, no host step between the cards' parts.
pub struct GroupTrace {
    on: Members,
    id: u64,
    inputs: Vec<Vec<BufferId>>,
    outputs: Vec<Vec<(BufferId, OutputKind)>>,
    in_tensors: Vec<Vec<TtTensor>>,
    out_tensors: Vec<Vec<TtTensor>>,
    _held: Vec<TtTensor>,
    /// Of a trace put back from a snapshot: every buffer its build made (`crate::snapshot`).
    _made: Option<Made>,
}

/// Every buffer a build made.
pub(crate) type Made = Arc<Vec<Arc<crate::tensor::Buffer>>>;

/// A card's part of a [`GroupTrace`]: its inputs, and its outputs with how each is read.
pub(crate) type GroupPart<T> = (Vec<T>, Vec<(OutputKind, T)>);

/// Each tensor's engine buffer number on its own card, in order.
fn engine_ids(device: TtDevice, ts: &[TtTensor]) -> Result<Vec<BufferId>, TtError> {
    let callers: Vec<BufferId> = ts.iter().map(|t| t.to_dram().buffer.id).collect();
    server::try_run(device, move |_, ids| {
        callers
            .iter()
            .map(|&c| ids.get(c))
            .collect::<Result<Vec<_>, _>>()
    })?
}

impl GroupTrace {
    /// Capture `f` on `devices`, cards of one mesh, all of them or some: `inputs[c]` are card `c`'s trace
    /// inputs (each owning its buffer: every replay writes it), and `f` returns each card's
    /// outputs and `(new, state)` pairs to write in place (a training step's parameters, any
    /// card's), as `crate::TracedInference::capture_training`. The capture runs `f` once: each
    /// card's outputs are returned, read back.
    #[allow(clippy::type_complexity)]
    pub fn capture<I: AsRef<[TtTensor]>, O: Into<Vec<Vec<TtTensor>>>>(
        devices: impl AsRef<[TtDevice]>,
        inputs: impl IntoIterator<Item = I>,
        f: impl FnOnce() -> (O, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<Vec<OutputPayload>>), TtError> {
        let (devices, inputs) = (devices.as_ref(), inputs.into_iter().collect::<Vec<_>>());
        let inputs: Vec<&[TtTensor]> = inputs.iter().map(I::as_ref).collect();
        let f = || {
            let (outs, updates) = f();
            (outs.into(), updates)
        };
        let taken = Self::capture_as(devices, &inputs, &[], Begin::Plain, true, f)?;
        Ok(taken.expect("a plain capture always opens"))
    }

    /// One capture opened as `begin` says, of a `training` step or of an inference step that owns
    /// `donated`, the state it writes in place while it runs ([`GroupStateTraces`]). `None` where
    /// `begin` has no plan to apply.
    #[allow(clippy::type_complexity)]
    fn capture_as(
        devices: &[TtDevice],
        inputs: &[&[TtTensor]],
        donated: &[TtTensor],
        begin: Begin,
        training: bool,
        f: impl FnOnce() -> (Vec<Vec<TtTensor>>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<Option<(Self, Vec<Vec<OutputPayload>>)>, TtError> {
        crate::trace::may_build()?;
        let on = Members::of(devices, "a group's trace")?;
        if inputs.len() != devices.len() {
            return Err(TtError::Device(format!(
                "inputs of {} cards for a trace of {}",
                inputs.len(),
                devices.len()
            )));
        }
        for (c, ins) in inputs.iter().enumerate() {
            for t in *ins {
                if t.device != devices[c] || !t.is_storable() {
                    return Err(TtError::Device(
                        "a group's trace's inputs are storable tensors on their own card".into(),
                    ));
                }
                let d = t.to_dram();
                if d.transposed || d.buffer.parent.is_some() {
                    return Err(TtError::Device(
                        "a trace input must own its buffer: not a transposed or row view".into(),
                    ));
                }
                server::written_in_place(d.buffer.id);
            }
        }
        let in_ids = devices.iter().zip(inputs);
        let in_ids = in_ids.map(|(&d, ins)| engine_ids(d, ins));
        let in_ids = in_ids.collect::<Result<Vec<_>, _>>()?;
        // One contract for the whole graph, on every card (ADR 0006).
        let numerics = devices.iter().map(|&d| crate::numerics(d));
        let numerics = numerics.collect::<Result<Vec<_>, _>>()?;
        if numerics.iter().any(|n| *n != numerics[0]) {
            return Err(TtError::Device(format!(
                "a group's trace under one numeric contract, not {numerics:?}"
            )));
        }
        let donation = crate::trace::Donation::of(donated);
        // The other cards' queues drained, then the capture opened on every card.
        let opened = on.run(move |g, cards| g.begin_trace(cards, begin))?;
        if !opened {
            return Ok(None);
        }
        // A training step's capture (as `TracedTrainingStep`'s): nothing derived from a
        // parameter is kept, since the replays write the parameters.
        let guards = devices.iter().map(|&d| {
            let mut guard = crate::trace::Capturing::new(d, training);
            guard.open = false;
            guard
        });
        let guards: Vec<_> = guards.collect();
        let end = || on.run(|g, _| g.end_trace());
        // If `f` panics (an op or an exchange failed inside the capture), the capture is ended
        // and released on the way out, so no card is left capturing: a later read (the
        // profile mode's at detach, any download) is refused while a session captures.
        struct Unwind<'a>(&'a Members);
        impl Drop for Unwind<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    for d in &self.0.mesh {
                        let _ = server::try_run(*d, |_, _| ());
                    }
                    let _ = server::try_run(self.0.mesh[0], |e, _| {
                        if let Some(g) = e.mesh_group() {
                            if let Ok(t) = g.end_trace() {
                                g.release(t);
                            }
                        }
                    });
                }
            }
        }
        let unwind = Unwind(&on);
        let open = |(&d, &n): (&TtDevice, _)| crate::numerics::Capture::open(d, n);
        let mut contracts: Vec<_> = devices.iter().zip(&numerics).map(open).collect();
        let (outs, updates) = f();
        // In the reverse order: each restores the thread's contract the one before it left.
        while contracts.pop().is_some() {}
        drop(unwind);
        drop(donation);
        let mut held = Vec::new();
        for (new, state) in updates {
            if new.device != state.device {
                let _ = end();
                return Err(TtError::Device(
                    "a state update must stay on its card".into(),
                ));
            }
            let (n, s) = (new.to_dram(), state.to_dram());
            if n.transposed || s.transposed || s.buffer.parent.is_some() {
                let _ = end();
                return Err(TtError::Device(
                    "state must own its buffer, and neither side be a transposed view".into(),
                ));
            }
            if n.buffer.id == s.buffer.id {
                server::written_in_place(s.buffer.id);
            } else {
                server::copy_into(state.device, n.buffer.id, s.buffer.id)?;
            }
            held.push(new);
            held.push(state);
        }
        if outs.len() != devices.len() {
            let _ = end();
            return Err(TtError::Device(format!(
                "outputs of {} cards from a trace of {}",
                outs.len(),
                devices.len()
            )));
        }
        for (c, os) in outs.iter().enumerate() {
            for o in os {
                let d = o.dram().ok_or_else(|| {
                    TtError::Device("a trace output must be computed on the device".into())
                })?;
                if o.device != devices[c] || d.transposed {
                    let _ = end();
                    return Err(TtError::Device(
                        "a group's trace's outputs are plain tensors on their own card".into(),
                    ));
                }
            }
        }
        let id = end()?;
        drop(guards);
        let (mut out_ids, mut first) = (Vec::new(), Vec::new());
        for (&device, outs) in devices.iter().zip(&outs) {
            let ids = engine_ids(device, outs)?;
            let ids: Vec<(BufferId, OutputKind)> = ids
                .into_iter()
                .zip(outs)
                .map(|(i, o)| {
                    let kind = if o.is_stored_f32() {
                        OutputKind::F32
                    } else {
                        OutputKind::Bits
                    };
                    (i, kind)
                })
                .collect();
            let wanted = ids.clone();
            out_ids.push(ids);
            first.push(server::try_run(device, move |e, _| {
                wanted
                    .iter()
                    .map(|&(b, kind)| match kind {
                        OutputKind::F32 => e.download(b).map(OutputPayload::F32),
                        OutputKind::Bits => e.download_bits(b).map(OutputPayload::Bits),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })??);
        }
        let out_tensors = outs.clone();
        held.extend(outs.into_iter().flatten());
        Ok(Some((
            GroupTrace {
                on,
                id,
                inputs: in_ids,
                outputs: out_ids,
                in_tensors: inputs.iter().map(|i| i.to_vec()).collect(),
                out_tensors,
                _held: held,
                _made: None,
            },
            first,
        )))
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The cards it is of, in the order its capture named them.
    pub(crate) fn devices(&self) -> &[TtDevice] {
        &self.on.devices
    }

    /// Its parts, for a snapshot (`crate::snapshot`).
    pub(crate) fn parts(&self) -> Vec<GroupPart<&TtTensor>> {
        let of = |c: usize| {
            let kinds = self.outputs[c].iter().map(|o| o.1);
            let outputs = kinds.zip(&self.out_tensors[c]).collect();
            (self.in_tensors[c].iter().collect(), outputs)
        };
        (0..self.outputs.len()).map(of).collect()
    }

    /// The trace [`Self::parts`] was of, put back on `devices` as number `id`.
    pub(crate) fn from_parts(
        devices: Vec<TtDevice>,
        id: u64,
        parts: Vec<GroupPart<TtTensor>>,
        made: Made,
    ) -> Result<Self, TtError> {
        let mut trace = GroupTrace {
            on: Members::of(&devices, "a group's trace put back")?,
            id,
            inputs: Vec::new(),
            outputs: Vec::new(),
            in_tensors: Vec::new(),
            out_tensors: Vec::new(),
            _held: Vec::new(),
            _made: Some(made),
        };
        for (c, (inputs, outputs)) in parts.into_iter().enumerate() {
            let device = devices[c];
            let (kinds, outputs): (Vec<_>, Vec<_>) = outputs.into_iter().unzip();
            trace.inputs.push(engine_ids(device, &inputs)?);
            let ids = engine_ids(device, &outputs)?;
            trace.outputs.push(ids.into_iter().zip(kinds).collect());
            trace.in_tensors.push(inputs);
            trace.out_tensors.push(outputs);
        }
        Ok(trace)
    }

    /// Output `i` of card `c` as the buffer the trace writes, holding what the last replay left
    /// there (`crate::TracedInference::output_tensor`): read-only.
    pub fn output_tensor(&self, c: usize, i: usize) -> Result<TtTensor, TtError> {
        let held = &self.out_tensors[c];
        let t = held
            .get(i)
            .ok_or_else(|| TtError::Device(format!("output {i} of {}", held.len())))?;
        let dram = t
            .dram()
            .ok_or_else(|| TtError::Device("a trace output must be on the device".into()))?
            .clone();
        Ok(TtTensor::on_device(
            dram,
            t.shape().clone(),
            t.dtype(),
            t.device,
        ))
    }

    /// Replay with card `c`'s inputs written from `inputs[c]` (one payload a trace input, in
    /// order): each card's outputs, and where its time went.
    pub fn run(
        &self,
        inputs: impl IntoIterator<Item = Vec<InputPayload>>,
    ) -> Result<GroupRun, TtError> {
        let all = self.outputs.iter().map(|o| (0..o.len()).collect());
        let all: Vec<Vec<usize>> = all.collect();
        self.run_outputs(inputs, all)
    }

    /// [`Self::run`] reading back only the outputs `which[c]` names of card `c`'s, in that order.
    pub fn run_outputs<W: AsRef<[usize]>>(
        &self,
        inputs: impl IntoIterator<Item = Vec<InputPayload>>,
        which: impl IntoIterator<Item = W>,
    ) -> Result<GroupRun, TtError> {
        let inputs = inputs.into_iter();
        let inputs = inputs.map(|of| of.into_iter().map(Some).collect());
        let which: Vec<W> = which.into_iter().collect();
        let which: Vec<&[usize]> = which.iter().map(W::as_ref).collect();
        let job = self.job(inputs.collect(), &which)?;
        let mut runs = self.on.run(move |g, _| g.replay(&[job]))?;
        Ok(runs.pop().expect("a run a trace"))
    }

    /// A replay's inputs, `None` for one that holds what it is to read already, and the outputs to
    /// read, as the engines number them.
    fn job(
        &self,
        inputs: Vec<Vec<Option<InputPayload>>>,
        which: &[&[usize]],
    ) -> Result<GroupJob, TtError> {
        let cards = self.on.devices.len();
        if inputs.len() != cards || which.len() != cards {
            return Err(TtError::Device(format!(
                "inputs of {} cards and outputs of {} for a trace of {cards}",
                inputs.len(),
                which.len()
            )));
        }
        let mut ins = Vec::with_capacity(cards);
        for (c, (given, wanted)) in inputs.into_iter().zip(&self.inputs).enumerate() {
            if given.len() != wanted.len() {
                return Err(TtError::Device(format!(
                    "card {c}: {} inputs for a trace of {}",
                    given.len(),
                    wanted.len()
                )));
            }
            let given = wanted.iter().copied().zip(given);
            ins.push(given.filter_map(|(id, x)| Some((id, x?))).collect());
        }
        let mut outs = Vec::with_capacity(cards);
        for (known, which) in self.outputs.iter().zip(which) {
            let named = which.iter().map(|&i| {
                let known = known.get(i).copied();
                known.ok_or_else(|| TtError::Device(format!("output {i} of a card's outputs")))
            });
            outs.push(named.collect::<Result<Vec<_>, _>>()?);
        }
        Ok(GroupJob {
            trace: self.id,
            inputs: ins,
            outputs: outs,
        })
    }
}

/// What a stage of several cards does in a slot ([`run_groups`]).
pub struct GroupSlot<'a> {
    pub trace: &'a GroupTrace,
    /// By card, a payload an input; `None`: what is there.
    pub inputs: Vec<Vec<Option<InputPayload>>>,
    /// By card: the outputs to read.
    pub outputs: Vec<&'a [usize]>,
}

/// [`run_slot`] of traces of several cards of one mesh, no two of the same card: all replayed at
/// once, each with its own exchanges.
pub fn run_groups(slots: Vec<GroupSlot<'_>>) -> Result<Vec<GroupRun>, TtError> {
    let Some(first) = slots.first() else {
        return Ok(Vec::new());
    };
    let on = &first.trace.on;
    let all = slots.iter().flat_map(|s| &s.trace.on.devices).copied();
    let all = Members::of(&all.collect::<Vec<_>>(), "a slot")?;
    let jobs = slots.into_iter().map(|s| s.trace.job(s.inputs, &s.outputs));
    let jobs = jobs.collect::<Result<Vec<_>, _>>()?;
    debug_assert_eq!(on.mesh, all.mesh);
    all.run(move |g, _| g.replay(&jobs))
}

impl Drop for GroupTrace {
    fn drop(&mut self) {
        let id = self.id;
        server::run_if_attached(self.on.mesh[0], move |e, _| {
            if let Some(g) = e.mesh_group() {
                g.release(id);
            }
        });
    }
}

/// Traces over a group's cards that share one state on each, written back in place by every replay:
/// [`crate::SharedStateTraces`] of a group. A step that exchanges between its cards is one trace of
/// them all ([`GroupTrace`]), and the state its replays read is each card's own.
pub struct GroupStateTraces<K: Ord + Copy + std::fmt::Debug> {
    on: Members,
    state: Vec<Vec<TtTensor>>,
    /// Each card's state as a set of its own, without traces.
    own: Vec<crate::SharedStateTraces<K>>,
    traces: std::collections::BTreeMap<K, GroupTrace>,
    /// [`GroupStateTraces::set_plan_name`].
    plan_name: Option<String>,
}

/// Each card's outputs, and each card's new state in the order of its state.
pub type GroupStep = (Vec<Vec<TtTensor>>, Vec<Vec<TtTensor>>);

impl<K: Ord + Copy + std::fmt::Debug> GroupStateTraces<K> {
    /// A set over `devices`, all the cards of a mesh or some, and each card's state, `state[c]` card
    /// `c`'s, each tensor resident and owning its buffer.
    pub fn new(
        devices: impl Into<Vec<TtDevice>>,
        state: impl Into<Vec<Vec<TtTensor>>>,
    ) -> Result<Self, TtError> {
        let (devices, state) = (devices.into(), state.into());
        if state.len() != devices.len() {
            return Err(TtError::Device(format!(
                "the state of {} cards for a set over {}",
                state.len(),
                devices.len()
            )));
        }
        let mut each = Vec::with_capacity(state.len());
        for (c, state) in state.iter().enumerate() {
            // The checks of a card's own set, which this one's state must pass as well.
            let own = crate::SharedStateTraces::<K>::new(state.clone())?;
            if own.device() != devices[c] {
                return Err(TtError::Device(format!(
                    "card {c}'s state on {}, not {}",
                    own.device(),
                    devices[c]
                )));
            }
            each.push(own);
        }
        Ok(Self {
            on: Members::of(&devices, "a group's traces")?,
            state,
            own: each,
            traces: Default::default(),
            plan_name: None,
        })
    }

    pub fn state(&self) -> &[Vec<TtTensor>] {
        &self.state
    }

    /// Card `c`'s state as a set of that card alone, which has none of the traces: to copy parts of it
    /// (`crate::SharedStateTraces::save_state`).
    pub fn card(&self, c: usize) -> &crate::SharedStateTraces<K> {
        &self.own[c]
    }

    /// The steps `traces`, put back from a snapshot (`crate::snapshot`) with the state they were
    /// captured over.
    pub fn with_traces(
        mut self,
        traces: impl IntoIterator<Item = (K, GroupTrace)>,
    ) -> Result<Self, TtError> {
        for (key, trace) in traces {
            if trace.on.devices != self.on.devices {
                return Err(TtError::Device(format!(
                    "the trace of {key:?} is on other devices than its state"
                )));
            }
            self.traces.insert(key, trace);
        }
        Ok(self)
    }

    /// Every step captured and its trace, in the order of their keys.
    pub fn traces(&self) -> impl Iterator<Item = (&K, &GroupTrace)> {
        self.traces.iter()
    }

    /// Keep these steps' residency plans for later processes, each card its own
    /// (`crate::SharedStateTraces::set_plan_name`).
    pub fn set_plan_name(&mut self, name: impl Into<String>) {
        self.plan_name = Some(name.into());
    }

    pub fn get(&self, key: K) -> Option<&GroupTrace> {
        self.traces.get(&key)
    }

    /// Block `index` of each card's state overwritten with that card's `values`
    /// (`crate::SharedStateTraces::write_state_block`).
    pub fn write_state_block(&self, index: usize, values: &[Vec<TtTensor>]) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.write_state_block(index, values)?;
        }
        Ok(())
    }

    /// Each card's `values` overwritten with block `index` of its state
    /// (`crate::SharedStateTraces::read_state_block`).
    pub fn read_state_block(&self, index: usize, values: &[Vec<TtTensor>]) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.read_state_block(index, values)?;
        }
        Ok(())
    }

    /// Capture the step keyed `key`: `f` reads the state and returns each card's outputs and new
    /// state. As a card's own set captures ([`crate::SharedStateTraces::capture`]): `f` runs once to
    /// plan which tensors live in L1 and again under the plan where residency is on, and a capture
    /// refused for room in a unit's program cache is taken again repacked, then spread.
    pub fn capture<I, O, S>(
        &mut self,
        key: K,
        inputs: impl IntoIterator<Item = I>,
        mut f: impl FnMut() -> (O, S),
    ) -> Result<Vec<Vec<OutputPayload>>, TtError>
    where
        I: AsRef<[TtTensor]>,
        O: Into<Vec<Vec<TtTensor>>>,
        S: Into<Vec<Vec<TtTensor>>>,
    {
        let inputs: Vec<I> = inputs.into_iter().collect();
        let inputs: Vec<&[TtTensor]> = inputs.iter().map(I::as_ref).collect();
        let inputs = &inputs[..];
        let mut f = || {
            let (outs, state) = f();
            (outs.into(), state.into())
        };
        if self.traces.contains_key(&key) {
            return Err(TtError::Device(format!(
                "a trace keyed {key:?} is already in the set"
            )));
        }
        let plan = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let numerics = crate::numerics(self.on.devices[0])?;
            (format!("{key:?}"), numerics).hash(&mut h);
            let state = self.state.iter().map(Vec::as_slice);
            for t in inputs.iter().copied().chain(state) {
                for t in t {
                    (t.shape(), format!("{:?}", t.dtype())).hash(&mut h);
                }
            }
            h.finish()
        };
        if let Some(name) = &self.plan_name {
            let tensors = inputs
                .iter()
                .copied()
                .flatten()
                .chain(self.state.iter().flatten());
            let numerics = crate::numerics(self.on.devices[0])?;
            let named = crate::trace::kept_plan_name(name, &key, numerics, tensors);
            self.on.run(move |g, cards| {
                g.keep_plan_as(cards, plan, &named);
                Ok(())
            })?;
        }
        self.on.run(|g, cards| {
            g.set_scratch_sharing(cards, crate::trace::shares_scratch());
            Ok(())
        })?;
        let taken = self.capture_passes(plan, inputs, &mut f);
        let unspread = self.on.run(|g, cards| {
            g.set_scratch_sharing(cards, false);
            g.set_spread_capture(cards, false);
            Ok(())
        });
        let (trace, first) = taken.map_err(|cause| TtError::Op {
            what: format!("the capture of {key:?} on {} cards", self.on.devices.len()),
            device: self.on.devices[0],
            cause: Arc::new(cause),
        })?;
        unspread?;
        self.traces.insert(key, trace);
        Ok(first)
    }

    #[allow(clippy::type_complexity)]
    fn capture_passes(
        &self,
        plan: u64,
        inputs: &[&[TtTensor]],
        f: &mut impl FnMut() -> GroupStep,
    ) -> Result<(GroupTrace, Vec<Vec<OutputPayload>>), TtError> {
        match self.capture_packed(inputs, Begin::Cached(plan), f) {
            Ok(Some(taken)) => return Ok(taken),
            Ok(None) => {}
            Err(e) => eprintln!("burn-tt: the group's kept residency plan was refused: {e}"),
        }
        let planned = self.capture_packed(inputs, Begin::Planning, f)?;
        let planned = planned.expect("a plan pass always opens");
        if !self.on.run(|g, cards| Ok(g.has_pending_plan(cards)))? {
            return Ok(planned);
        }
        // Released first: its programs and the planned capture's would both hold the cache.
        drop(planned);
        match self.capture_packed(inputs, Begin::Planned(plan), f) {
            Ok(Some(taken)) => return Ok(taken),
            Ok(None) => {}
            Err(e) => eprintln!("burn-tt: the group's planned capture was refused: {e}"),
        }
        let plain = self.capture_packed(inputs, Begin::Plain, f)?;
        Ok(plain.expect("a plain capture always opens"))
    }

    #[allow(clippy::type_complexity)]
    fn capture_packed(
        &self,
        inputs: &[&[TtTensor]],
        mut begin: Begin,
        f: &mut impl FnMut() -> GroupStep,
    ) -> Result<Option<(GroupTrace, Vec<Vec<OutputPayload>>)>, TtError> {
        let donated: Vec<TtTensor> = self.state.iter().flatten().cloned().collect();
        let (mut packed, mut spread, mut outlived) = (false, false, 0);
        loop {
            let before = self.on.devices.iter();
            let before = before.map(|&d| server::try_run(d, |_, ids| ids.first_failure()));
            let before = before.collect::<Result<Vec<_>, _>>()?;
            let mut wrong = None;
            let got =
                GroupTrace::capture_as(&self.on.devices, inputs, &donated, begin, false, || {
                    let (outs, new) = f();
                    let mut updates = Vec::new();
                    if new.len() != self.state.len() {
                        wrong = Some("a step's new state is not of its cards");
                    }
                    for (new, state) in new.into_iter().zip(&self.state) {
                        let same = new.len() == state.len()
                            && new
                                .iter()
                                .zip(state)
                                .all(|(n, s)| n.shape() == s.shape() && n.dtype() == s.dtype());
                        if !same {
                            wrong = Some("a step's new state is not of its state's shapes");
                        }
                        updates.extend(new.into_iter().zip(state.iter().cloned()));
                    }
                    if wrong.is_some() {
                        updates.clear();
                    }
                    (outs, updates)
                });
            if let Some(why) = wrong {
                return Err(TtError::Device(why.into()));
            }
            let Err(e) = got else { return got };
            // A refused capture kept nothing: what failed in it is forgotten with it.
            for (d, before) in self.on.devices.iter().zip(before) {
                server::try_run(*d, move |_, ids| ids.forget_failures_since(before))?;
            }
            match e.root() {
                TtError::Outlived { .. } if outlived < 4 => {
                    outlived += 1;
                    // Its plan held, and is kept under its key.
                    if let Begin::Planned(key) = begin {
                        begin = Begin::Cached(key);
                    }
                    continue;
                }
                TtError::ProgramsScattered { .. } if !packed => packed = true,
                TtError::ProgramsCrowded { .. } if !spread => spread = true,
                _ => return Err(e),
            }
            eprintln!("burn-tt: {e}; the group's program caches cleared, capturing again");
            self.on
                .run(move |g, cards| g.repack_programs(cards, spread))?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Long enough that a thread free to go on has.
    const SOON: Duration = Duration::from_millis(100);

    /// What all the cards do waits for the others' jobs, and their next jobs for it, though that one
    /// asked first again and again.
    #[test]
    fn a_job_of_all_cards_has_the_others_to_itself() {
        let turns = Turns::default();
        let (said, heard) = mpsc::channel();
        let first = turns.alone();
        std::thread::scope(|s| {
            let (turns, both) = (&turns, said.clone());
            let (release, held) = mpsc::channel::<()>();
            s.spawn(move || {
                let _turn = turns.all();
                both.send("both").unwrap();
                held.recv().unwrap();
                both.send("both done").unwrap();
            });
            assert!(heard.recv_timeout(SOON).is_err(), "card 1 is in a job");
            // Card 1's next job, asked for while the other waits.
            s.spawn(move || {
                drop(first);
                let _turn = turns.alone();
                said.send("alone").unwrap();
            });
            assert_eq!(heard.recv().unwrap(), "both");
            assert!(heard.recv_timeout(SOON).is_err(), "both cards are held");
            release.send(()).unwrap();
            assert_eq!(heard.recv().unwrap(), "both done");
            assert_eq!(heard.recv().unwrap(), "alone");
        });
    }

    /// Each card's thread changes its own card's buffers and no other's, and a card without any is
    /// refused by name.
    #[test]
    fn split_buffers_are_each_cards_own() {
        let mut engines = [
            Some(DramBuffers::default()),
            Some(DramBuffers::default()),
            None,
        ];
        let at = engines.iter_mut().map(NonNull::from).collect();
        // SAFETY: three places, which outlive `cards` and are read again only after it.
        let mut cards = unsafe { CardBuffers::new(at) };
        let modes = [Fidelity::HiFi2, Fidelity::HiFi4].map(|fidelity| ElementwiseMode::Matrix {
            precision: tt_kernels::matrix_eltwise::SrcPrecision::Tf32,
            fidelity,
        });
        let split = cards.split();
        std::thread::scope(|s| {
            for (c, mode) in modes.into_iter().enumerate() {
                let split = &split;
                s.spawn(move || {
                    let set = split.with(c, |b| {
                        *b = std::mem::take(b).with_elementwise_mode(mode);
                        Ok(())
                    });
                    set.unwrap();
                });
            }
        });
        for c in [2, 3] {
            assert!(split.with(c, |_| Ok(())).is_err(), "card {c} has none");
        }
        drop(split);
        for (c, mode) in modes.into_iter().enumerate() {
            assert_eq!(cards.card(c).unwrap().elementwise_mode(), mode);
        }
        assert!(cards.card(2).is_err() && cards.card_mut(3).is_err());
    }

    /// A job that panics gives its turn back.
    #[test]
    fn a_panic_gives_the_turn_back() {
        let turns = Turns::default();
        for both in [false, true] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _turn = if both { turns.all() } else { turns.alone() };
                panic!("a job's");
            }));
            assert!(r.is_err());
            drop(turns.alone());
            drop(turns.all());
        }
    }
}
