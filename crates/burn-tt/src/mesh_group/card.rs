//! One card's side of a group: whose turn the shared mesh is, the cards' buffers, [`GroupOps`] on
//! them, and the thread that serves each card.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Condvar, Mutex};

use tt_device::Transport as Bus;
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::mesh::{InTurns, Mesh, MeshTrace, Move};
use tt_kernels::profile::DeviceProfile;
use tt_kernels::session::Session;
use tt_kernels::trace::TraceId;

use super::{
    mesh_err, Begin, EngineSend, GroupConfig, GroupJob, GroupOps, GroupRun, GroupSnapshot,
    PartRecord, SlotJob,
};
use crate::error::TtError;
use crate::server::engine::ProfileOps;
use crate::server::{
    BufferId, CardEngine, DramBuffers, Engine, EngineTrace, GenericTraceRun, Serve, SessionSlot,
};
use crate::TtDevice;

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
        let mut s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !free(&s) {
            s = self
                .changed
                .wait(s)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        take(&mut s);
    }

    /// Change the state and wake who waits on it.
    fn set(&self, f: impl FnOnce(&mut TurnState)) {
        f(&mut self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner));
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

/// The mesh and its engines' buffers, which drop before it.
struct Group<T: Bus> {
    buffers: CardBuffers,
    mesh: Mesh<T>,
    traces: HashMap<EngineTrace, MeshTrace>,
    last: EngineTrace,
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

/// The engines' buffers, by card, shared with them: whoever holds the group holds every card
/// ([`MeshCard::all`]).
#[derive(Default)]
struct CardBuffers(Vec<InTurns<DramBuffers>>);

impl CardBuffers {
    /// Card `c`'s.
    fn card(&self, c: usize) -> Result<&DramBuffers, TtError> {
        self.0.get(c).map(|b| &**b).ok_or_else(|| no_card(c))
    }

    /// Card `c`'s, to change.
    fn card_mut(&mut self, c: usize) -> Result<&mut DramBuffers, TtError> {
        let of = self.0.get_mut(c).map(|b| &mut **b);
        of.ok_or_else(|| no_card(c))
    }

    /// Every card's at once, for the threads of `Mesh::each_card`: each locks its own card's.
    fn split(&mut self) -> SplitBuffers<'_> {
        let cards = self.0.iter_mut().map(|b| Mutex::new(&mut **b));
        SplitBuffers(cards.collect())
    }
}

/// [`CardBuffers`], each card's behind a lock of its own. The locks are never waited for: a card is
/// one thread's.
struct SplitBuffers<'a>(Vec<Mutex<&'a mut DramBuffers>>);

impl SplitBuffers<'_> {
    /// `f` on card `c`'s.
    fn with<R>(
        &self,
        c: usize,
        f: impl FnOnce(&mut DramBuffers) -> Result<R, TtError>,
    ) -> Result<R, TtError> {
        let of = self.0.get(c).ok_or_else(|| no_card(c))?;
        let mut of = of.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut of)
    }
}

fn no_card(c: usize) -> TtError {
    TtError::Device(format!("the mesh has no card {c}"))
}

/// One card of a group: what a [`CardEngine`] holds as its session.
pub struct MeshCard<T: Bus> {
    /// The group: every card's, borrowed by card 0's jobs with all cards held ([`MeshCard::all`]).
    group: InTurns<Group<T>>,
    /// This card's session, shared with the group's mesh.
    session: InTurns<Session<T>>,
    turns: Arc<Turns>,
    card: usize,
    devices: Arc<[TtDevice]>,
}

impl<T: Bus> MeshCard<T> {
    /// The group, once the other cards' jobs have ended and until this is dropped. Card 0's to
    /// ask: another card's thread would wait for its own job.
    fn all(&mut self) -> All<'_, T> {
        assert_eq!(self.card, 0, "what several cards do is a job of card 0's");
        let turn = self.turns.all();
        All {
            group: &mut self.group,
            turn,
        }
    }
}

impl<T: Bus + Send> MeshCard<T> {
    /// `f` on each card's part of `trace`, in the order of the trace's cards.
    fn each_part<R>(
        &mut self,
        trace: EngineTrace,
        f: impl Fn(&mut DramBuffers, &mut Session<T>, TraceId) -> Result<R, TtError>,
    ) -> Result<Vec<R>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        let t = group.traces.get(&trace);
        let t = t.ok_or_else(|| TtError::Device(format!("no trace of a group {trace}")))?;
        let parts = t.cards().iter().zip(t.traces());
        let parts = parts.map(|(&c, &id)| f(group.buffers.card_mut(c)?, group.mesh.card(c), id));
        parts.collect()
    }

    /// [`GroupOps::replay`], and where `profiled` what each card's data movers stamped.
    fn replayed(
        &mut self,
        jobs: &[GroupJob],
        profiled: bool,
    ) -> Result<(Vec<GroupRun>, Vec<DeviceProfile>), TtError> {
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
        if profiled {
            group.mesh.sync().map_err(mesh_err)?;
            each(
                group
                    .mesh
                    .each_card(|_, s| s.profile_start().map_err(TtError::from)),
            )?;
        }
        let t1 = Instant::now();
        group.mesh.replay_all(&traces).map_err(mesh_err)?;
        let issue = t1.elapsed();
        let t2 = Instant::now();
        group.mesh.sync().map_err(mesh_err)?;
        let wait = t2.elapsed();
        let replay = t1.elapsed();
        let mut profiles = Vec::new();
        if profiled {
            let stopped = group
                .mesh
                .each_card(|_, s| s.profile_stop().map_err(TtError::from));
            let mut of: Vec<_> = each(stopped)?.into_iter().map(Some).collect();
            let cards = traces.iter().flat_map(|t| t.cards());
            profiles.extend(cards.filter_map(|&c| of[c].take()));
        }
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
        Ok((runs.collect(), profiles))
    }
}

impl<T: Bus> Deref for MeshCard<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        &self.session
    }
}

impl<T: Bus> DerefMut for MeshCard<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        &mut self.session
    }
}

impl<T: Bus + Send> SessionSlot for MeshCard<T> {
    fn mesh_group(&mut self) -> Option<&mut dyn GroupOps> {
        Some(self)
    }
    fn usable(&mut self) -> Result<(), TtError> {
        let state = self
            .turns
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stopped.clone().map_or(Ok(()), Err)
    }
}

/// Every card's result, or the first card's failure.
pub(super) fn each<R>(of: Vec<Result<R, TtError>>) -> Result<Vec<R>, TtError> {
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
        for send in &sends {
            let (src, dst) = (group.buffers.card(send.from)?, group.buffers.card(send.to)?);
            let src = send.sent.iter().map(|&i| src.get(i));
            let dst = send.into.iter().map(|&i| dst.get(i));
            held.push((
                src.collect::<Result<Vec<_>, _>>()?,
                dst.collect::<Result<Vec<_>, _>>()?,
            ));
        }
        let each = sends.iter().zip(&held);
        let moves = each.map(|(send, (sent, into))| Move {
            from: send.from,
            to: send.to,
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

    fn clear_programs(&mut self, cards: &[usize]) -> Result<(), TtError> {
        let all = self.all();
        for &c in cards {
            all.group.mesh.card(c).clear_unprotected_programs()?;
        }
        Ok(())
    }

    fn clear_scattered_programs(&mut self, cards: &[usize]) -> Result<bool, TtError> {
        let all = self.all();
        let mut any = false;
        for &c in cards {
            any |= all.group.mesh.card(c).clear_scattered_programs()?;
        }
        Ok(any)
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

    fn end_trace(&mut self) -> Result<EngineTrace, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        let t = group.mesh.end_trace().map_err(mesh_err)?;
        group.last = group.last.next();
        group.traces.insert(group.last, t);
        Ok(group.last)
    }

    fn replay(&mut self, jobs: &[GroupJob]) -> Result<Vec<GroupRun>, TtError> {
        Ok(self.replayed(jobs, false)?.0)
    }

    fn replay_profiled(
        &mut self,
        job: &GroupJob,
    ) -> Result<(GroupRun, Vec<DeviceProfile>), TtError> {
        let (mut runs, profiles) = self.replayed(std::slice::from_ref(job), true)?;
        Ok((runs.pop().expect("a run a trace"), profiles))
    }

    fn trace_parts(&mut self, trace: EngineTrace) -> Result<Vec<PartRecord>, TtError> {
        self.each_part(trace, |_, s, id| {
            Ok(PartRecord {
                ops: s.trace_ops(id).map_err(TtError::from)?.to_vec(),
                footprint: s.trace_footprint(id).map_err(TtError::from)?,
            })
        })
    }

    fn set_trace_name(&mut self, trace: EngineTrace, name: &str) -> Result<(), TtError> {
        let named = self.each_part(trace, |b, _, id| {
            b.name_trace(id, name.to_string());
            Ok(())
        });
        named.map(|_| ())
    }

    fn release(&mut self, trace: EngineTrace) {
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
        group.last.write_to(&mut w);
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
            n.write_to(&mut w);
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
        let (last, start) = group_start(start, &group.mesh.joined(), on.len())?;
        // A trace of the snapshot would take the number of one that lives.
        if last != group.last {
            return Err(TtError::Device(format!(
                "a snapshot begun at trace {} of a mesh at trace {}",
                last, group.last
            )));
        }
        let whole = || TtError::Device("a group's snapshot that is not whole".into());
        if [state.len(), contents.len()] != [on.len(); 2] {
            return Err(whole());
        }
        let mut r = Reader(traces);
        let mut read = Vec::new();
        for _ in 0..r.size().ok_or_else(whole)? {
            let n = EngineTrace::read_from(&mut r).ok_or_else(whole)?;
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
            let read = ready[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            let read = read.expect("read above, taken once");
            buffers.with(c, |b| b.put_read(s, read, contents[i]))
        });
        each(put)?;
        let read_last = read.iter().map(|t| t.0).max();
        group.last = read_last.map_or(group.last, |last| last.max(group.last));
        group.traces.extend(read);
        Ok(())
    }
}

/// What [`GroupOps::snapshot_state`] gave of `cards` of a mesh joined as `joined` says: the number of its
/// last trace, and each card's part.
fn group_start<'a>(
    start: &'a [u8],
    joined: &str,
    cards: usize,
) -> Result<(EngineTrace, Vec<&'a [u8]>), TtError> {
    let mut r = Reader(start);
    if r.text() != Some(joined) {
        return Err(TtError::Device(
            "a snapshot of cards joined by other links".into(),
        ));
    }
    let last = EngineTrace::read_from(&mut r);
    let parts: Option<Vec<_>> = (0..cards).map(|_| r.bytes()).collect();
    let whole = last.zip(parts);
    whole.ok_or_else(|| TtError::Device("a group's start that is not whole".into()))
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
    let mut group = InTurns::new(Group {
        buffers: CardBuffers::default(),
        mesh,
        traces: HashMap::new(),
        last: EngineTrace::default(),
    });
    let simulated = group.mesh.card(0).device().transport().is_simulated();
    let turns = Arc::new(Turns::default());
    let mut engines = Vec::with_capacity(group.mesh.len());
    for card in 0..group.mesh.len() {
        // SAFETY: an engine borrows its session and its buffers during its own jobs, and the group,
        // whose mesh and buffers borrow every card's, only for a job of card 0's with every card
        // held (`MeshCard::all`). The turns, a lock's, keep the two apart and in order; on a
        // simulator one thread runs every job. Here, before the first job and after the last, each
        // borrow ends before the next begins.
        let (group, session) = unsafe { (group.share(), group.mesh.share_card(card)) };
        let slot = MeshCard {
            group,
            session,
            turns: turns.clone(),
            card,
            devices: devices.clone(),
        };
        let engine = CardEngine::new(
            slot,
            config.route,
            config.fidelity,
            config.budget,
            config.matmul,
        );
        engines.push(engine.with_elementwise_mode(config.elementwise));
    }
    // SAFETY: as the sessions'.
    let buffers = engines.iter().map(|e| unsafe { e.buffers.share() });
    group.buffers = CardBuffers(buffers.collect());
    // `TT_PROFILE=<dir>`: the profile mode on every card, as on a card on its own.
    let profile = crate::config::ProfileTo::mode_from_env()?;
    if profile.is_some() {
        for e in &mut engines {
            e.profile_mode(Some(crate::profile::options_from_env()?))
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
                        });
                    })
                    .map_err(|e| {
                        TtError::Device(format!("could not start {device}'s thread: {e}"))
                    })?;
            }
            serve0.serve_in_turns(e0, |e| e.claim_thread());
            Ok::<_, TtError>(())
        })?;
    }
    if let Some(dir) = profile {
        for (device, e) in devices.iter().zip(&mut engines) {
            dir.write(device.chip, e.profile_mode(None));
        }
    }
    // The engines (and their buffers) go before the mesh, which parks its movers.
    drop(engines);
    drop(group);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ElementwiseMode, Fidelity};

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

    /// Each card's thread changes its own card's buffers and no other's, and a card the mesh has not
    /// is refused by name.
    #[test]
    fn split_buffers_are_each_cards_own() {
        let own = || InTurns::new(DramBuffers::default());
        let mut cards = CardBuffers(vec![own(), own()]);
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
        assert!(split.with(2, |_| Ok(())).is_err());
        drop(split);
        for (c, mode) in modes.into_iter().enumerate() {
            assert_eq!(cards.card(c).unwrap().elementwise_mode(), mode);
        }
        assert!(cards.card(2).is_err() && cards.card_mut(2).is_err());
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
    /// The cells, the turns and the buffers of a group, made and lent to threads in [`serve`]'s
    /// order, with numbers in place of the sessions. Under Miri this checks every borrow of them.
    mod in_turns {
        use super::*;

        /// [`Group`], its mesh's sessions stood in for.
        struct Cards {
            buffers: CardBuffers,
            sessions: Vec<InTurns<u32>>,
        }

        /// [`CardEngine`] on a [`MeshCard`].
        struct OneCard {
            buffers: InTurns<DramBuffers>,
            session: InTurns<u32>,
            group: InTurns<Cards>,
            turns: Arc<Turns>,
        }

        impl OneCard {
            /// An op of this card's: its session and its buffers borrowed at once.
            fn op(&mut self) {
                let (buffers, session) = (&mut *self.buffers, &mut *self.session);
                *buffers = std::mem::take(buffers).with_elementwise_mode(MATRIX);
                *session += 1;
            }

            /// A job of all the cards, which borrows them each way that [`GroupOps`] does.
            fn all(&mut self) {
                let _turn = self.turns.all();
                let group = &mut *self.group;
                for (c, session) in group.sessions.iter_mut().enumerate() {
                    let of = group.buffers.card(c).unwrap();
                    **session += u32::from(of.elementwise_mode() == MATRIX);
                }
                let split = group.buffers.split();
                let sessions: Vec<&mut u32> = group.sessions.iter_mut().map(|s| &mut **s).collect();
                std::thread::scope(|scope| {
                    for (c, session) in sessions.into_iter().enumerate() {
                        let split = &split;
                        scope.spawn(move || {
                            *session += 1;
                            let changed = split.with(c, |b| {
                                *b = std::mem::take(b).with_elementwise_mode(MATRIX);
                                Ok(())
                            });
                            changed.unwrap();
                        });
                    }
                });
                let own = group.buffers.card_mut(0).unwrap();
                *own = std::mem::take(own).with_elementwise_mode(MATRIX);
            }
        }

        const MATRIX: ElementwiseMode = ElementwiseMode::Matrix {
            precision: tt_kernels::matrix_eltwise::SrcPrecision::Tf32,
            fidelity: Fidelity::HiFi4,
        };

        #[test]
        fn engines_and_their_group_reach_the_cards() {
            const CARDS: usize = 3;
            let jobs = if cfg!(miri) { 5 } else { 100 };
            let mut group = InTurns::new(Cards {
                buffers: CardBuffers::default(),
                sessions: (0..CARDS).map(|_| InTurns::new(0)).collect(),
            });
            *group.sessions[0] += 1;
            let turns = Arc::new(Turns::default());
            let mut engines = Vec::new();
            for c in 0..CARDS {
                // SAFETY: a card's thread borrows its own in its turn, card 0's the group with all
                // of them held, and this thread each in turn before they start and after they end.
                let (group, session) = unsafe { (group.share(), group.sessions[c].share()) };
                engines.push(OneCard {
                    buffers: InTurns::new(DramBuffers::default()),
                    session,
                    group,
                    turns: turns.clone(),
                });
            }
            // SAFETY: as above.
            let buffers = engines.iter().map(|e| unsafe { e.buffers.share() });
            group.buffers = CardBuffers(buffers.collect());
            for e in &mut engines {
                e.op();
            }
            std::thread::scope(|scope| {
                let mut lent = engines.iter_mut();
                let first = lent.next().unwrap();
                for e in lent {
                    let turns = &turns;
                    scope.spawn(move || {
                        for _ in 0..jobs {
                            let _turn = turns.alone();
                            e.op();
                        }
                    });
                }
                for _ in 0..jobs {
                    first.op();
                    first.all();
                    first.op();
                }
            });
            for e in &mut engines {
                e.op();
            }
            drop(engines);
            let ran: Vec<u32> = group.sessions.iter().map(|s| **s).collect();
            assert_eq!(ran, [3 + 4 * jobs, 2 + 3 * jobs, 2 + 3 * jobs]);
        }
    }
}
