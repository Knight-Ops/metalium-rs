//! The scheduler over a decoder whose next token is a hash of every row its sequence's cache holds:
//! a token in a wrong slot, at a wrong position, or a commit of the wrong prompt changes the reply.
//! What each request must be answered is computed apart from the scheduler ([`alone`]).

use std::cell::{Cell, RefCell};
use std::sync::mpsc;

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use super::*;

const CHUNK: Duration = Duration::from_millis(500);
const COMMIT: Duration = Duration::from_millis(100);
const STEP: Duration = Duration::from_millis(60);
const RELOAD: Duration = Duration::from_millis(100);
/// Token ids are below this; `STOP` ends a reply.
const VOCAB: u64 = 60;
const STOP: u32 = 7;
/// What a cache row holds before anything is written to it.
const UNWRITTEN: i32 = -1;

/// The token after the sequence in `rows`, and the draw it takes where it is sampled.
fn next_token(rows: &[i32], pick: &mut Pick<'_>) -> i32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |x: u64| h = (h ^ x).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
    rows.iter().for_each(|&t| mix(t as u32 as u64));
    if let Sampler::Sample { temperature, .. } = pick.sampler {
        mix(u64::from(temperature.to_bits()));
        mix(u64::from(pick.draws.draw().to_bits()));
    }
    ((h >> 17) % VOCAB) as i32
}

/// The token after the sequence in `rows` among those `allowed`.
fn among(rows: &[i32], allowed: &dyn Fn(usize) -> bool, pick: &mut Pick<'_>) -> i32 {
    let from = next_token(rows, pick) as usize;
    let mut near = (0..VOCAB as usize).map(|i| (from + i) % VOCAB as usize);
    near.find(|&t| allowed(t)).unwrap() as i32
}

/// A bug put into the decoder, as if the scheduler had it: the tests must see each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bug {
    /// A step feeds slot 0's token to slot 1 and the other way round.
    SwappedSlots,
    /// A step writes one position further than asked.
    PositionOff,
    /// A commit goes to the slot after the one asked for.
    CommitElsewhere,
    /// An idle slot's dummy is written to the next slot.
    DummyInANeighbour,
    /// A step also writes to the staging cache (several slots, one of them the staging cache).
    DummyInStaging,
    /// A commit leaves the slot's first row as it was.
    CommitKeepsARow,
    /// Every sampled slot draws from the first live one's draws.
    SharedDraws,
    /// An idle slot's dummy is written at the first position, whatever it holds.
    DummyInAKeptSlot,
    /// A slot is copied back into a staging cache from the one after it.
    ReloadElsewhere,
}

#[derive(Clone, Debug, PartialEq)]
enum Call {
    Chunk {
        staging: usize,
        start: usize,
        tokens: Vec<i32>,
        last: bool,
    },
    Commit {
        staging: usize,
        slot: usize,
        len: usize,
    },
    Reload {
        slot: usize,
        staging: usize,
        at: usize,
    },
    Recall {
        staging: usize,
        at: usize,
    },
    /// The position each live slot was fed at.
    Step(Vec<Option<usize>>),
}

type Act = Box<dyn FnOnce()>;

/// A slot, and the token and position it was fed.
type Fed = (usize, (i32, usize));

struct Script {
    chunk_rows: usize,
    max_len: usize,
    staging: RefCell<Vec<Vec<i32>>>,
    slots: RefCell<Vec<Vec<i32>>>,
    /// A prompt goes on from the last chunk boundary it shares with the one its staging cache holds.
    resumes: bool,
    /// A slot can be copied back into a staging cache.
    keeps: bool,
    /// A prompt part-way into the one staging cache can be set aside in its slot.
    parks: bool,
    /// Prompts kept beside the caches once read, where `Some`.
    recalls: Option<RefCell<Vec<Vec<i32>>>>,
    /// The one slot's cache is the staging cache, as `glimmer::traced::Traced` has it.
    one_cache: bool,
    clock: Cell<Duration>,
    calls: RefCell<Vec<Call>>,
    /// What happens during the call of that number: a request arrives, a client leaves.
    acts: RefCell<Vec<(usize, Act)>>,
    /// Calls that fail.
    fail: Vec<usize>,
    bug: Option<Bug>,
    /// The tokens of a slot a step checks: the one fed and those drafted after it, some of them wrong.
    block: usize,
    /// Prompts are read into their slots, and a step writes to no idle one.
    in_place: bool,
    /// A slot's token takes two steps, a stage of a pipeline each: the slot between them, and what it was fed.
    under_way: Option<RefCell<Option<Fed>>>,
    /// A prompt is read in one call, its chunks each a [`Call`].
    whole: bool,
    /// The slot that entered the first stage last.
    entered: Cell<usize>,
    /// The choices made again.
    again: Cell<usize>,
}

impl Script {
    fn new(slots: usize, chunk_rows: usize, stagings: &[usize], max_len: usize) -> Script {
        Script {
            chunk_rows,
            max_len,
            staging: RefCell::new(stagings.iter().map(|&n| vec![UNWRITTEN; n]).collect()),
            slots: RefCell::new(vec![vec![UNWRITTEN; max_len]; slots]),
            resumes: true,
            keeps: false,
            parks: false,
            recalls: None,
            one_cache: false,
            clock: Cell::new(Duration::ZERO),
            calls: RefCell::default(),
            acts: RefCell::default(),
            fail: Vec::new(),
            bug: None,
            block: 1,
            in_place: false,
            under_way: None,
            whole: false,
            entered: Cell::new(0),
            again: Cell::new(0),
        }
    }

    fn at(&self, call: usize, act: impl FnOnce() + 'static) {
        self.acts.borrow_mut().push((call, Box::new(act)));
    }

    /// The caches prompts are read into.
    fn read_into(&self) -> std::cell::RefMut<'_, Vec<Vec<i32>>> {
        match self.in_place {
            true => self.slots.borrow_mut(),
            false => self.staging.borrow_mut(),
        }
    }

    fn call(&self, call: Call, took: Duration) -> Result<(), GenerateError> {
        let i = self.calls.borrow().len();
        self.calls.borrow_mut().push(call);
        self.clock.set(self.clock.get() + took);
        let (now, later) = self.acts.take().into_iter().partition(|(at, _)| *at == i);
        self.acts.replace(later);
        for (_, act) in now {
            act();
        }
        if self.fail.contains(&i) {
            return Err(GenerateError::Refused(format!("call {i} was made to fail")));
        }
        Ok(())
    }

    fn serve_until(
        &self,
        jobs: mpsc::Receiver<Job>,
        policy: Policy,
        is_lost: IsLost<'_>,
    ) -> Result<(), String> {
        run_by(self, jobs, policy, &|| self.clock.get(), is_lost)
    }

    fn serve(&self, jobs: mpsc::Receiver<Job>, policy: Policy) {
        self.serve_until(jobs, policy, &|_| None).unwrap();
        assert!(self.acts.borrow().is_empty(), "an act never happened");
    }
}

impl SlotDecoder for Script {
    fn slots(&self) -> usize {
        self.slots.borrow().len()
    }
    fn max_len(&self) -> usize {
        // A step's last draft has a row too.
        self.max_len - (self.block - 1)
    }
    fn chunk_rows(&self) -> usize {
        self.chunk_rows
    }
    fn turn_rows(&self, _decoding: bool) -> usize {
        match self.whole {
            true => usize::MAX,
            false => self.chunk_rows,
        }
    }
    fn chunk_while(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        mut last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let chunks = tokens.len().div_ceil(self.chunk_rows);
        let mut next = None;
        for (i, chunk) in tokens.chunks(self.chunk_rows).enumerate() {
            if !go_on() {
                return Ok(Prompted::Part(i * self.chunk_rows));
            }
            let pick = last.take_if(|_| i + 1 == chunks);
            next = self.chunk(staging, chunk, start + i * self.chunk_rows, pick)?;
        }
        Ok(Prompted::All(next))
    }
    fn in_place(&self) -> bool {
        self.in_place
    }
    fn stagings(&self) -> usize {
        self.staging.borrow().len()
    }
    fn staging_len(&self, staging: usize) -> usize {
        self.staging.borrow()[staging].len()
    }
    fn resumes(&self, _held: usize, common: usize) -> usize {
        match self.resumes {
            true => common / self.chunk_rows * self.chunk_rows,
            false => 0,
        }
    }

    fn keeps_slots(&self) -> bool {
        self.keeps
    }

    fn parks(&self) -> bool {
        self.parks
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let Some(kept) = &self.recalls else { return 0 };
        let shared = |k: &Vec<i32>| prompt.iter().zip(k).take_while(|(a, b)| a == b).count();
        let most = kept.borrow().iter().map(shared).max().unwrap_or(0);
        most.min(common) / self.chunk_rows * self.chunk_rows
    }

    fn recall(
        &self,
        staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        let at = self.recalls(prompt, common);
        let failed = self.call(Call::Recall { staging, at }, RELOAD);
        let mut caches = self.read_into();
        caches[staging].fill(UNWRITTEN);
        failed?;
        caches[staging][..at].copy_from_slice(&prompt[..at]);
        Ok(at)
    }

    fn reload(
        &self,
        slot: usize,
        held: usize,
        staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        assert!(at > 0 && at <= held && held <= self.staging.borrow()[staging].len());
        let failed = self.call(Call::Reload { slot, staging, at }, RELOAD);
        let slots = self.slots.borrow();
        let slot = match self.bug {
            Some(Bug::ReloadElsewhere) => (slot + 1) % slots.len(),
            _ => slot,
        };
        let mut caches = self.staging.borrow_mut();
        caches[staging].fill(UNWRITTEN);
        failed?;
        caches[staging][..at].copy_from_slice(&slots[slot][..at]);
        Ok(())
    }

    fn chunk(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        let call = Call::Chunk {
            staging,
            start,
            tokens: tokens.to_vec(),
            last: last.is_some(),
        };
        if let Err(e) = self.call(call, CHUNK) {
            // Nothing is known of a staging cache after a chunk that failed.
            self.read_into()[staging].fill(UNWRITTEN);
            return Err(e);
        }
        assert_eq!(start % self.chunk_rows, 0);
        assert!(!tokens.is_empty() && tokens.len() <= self.chunk_rows);
        assert!(last.is_some() || tokens.len() == self.chunk_rows);
        if let (true, Some(under_way)) = (self.in_place, &self.under_way) {
            // Nobody waits for the pass of the sequence that was there.
            under_way.borrow_mut().take_if(|(s, _)| *s == staging);
        }
        let mut caches = self.read_into();
        let rows = &mut caches[staging];
        // Padded to a whole chunk, as a trace's fixed shape is.
        for i in 0..self.chunk_rows.min(rows.len() - start) {
            rows[start + i] = tokens.get(i).copied().unwrap_or(0);
        }
        let whole = &rows[..start + tokens.len()];
        if let (Some(kept), Some(_)) = (&self.recalls, &last) {
            kept.borrow_mut().push(whole.to_vec());
        }
        Ok(last.map(|mut p| next_token(whole, &mut p)))
    }

    fn commit(&self, staging: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.call(Call::Commit { staging, slot, len }, COMMIT)?;
        if self.one_cache || self.in_place {
            return Ok(());
        }
        let mut slots = self.slots.borrow_mut();
        let slot = match self.bug {
            Some(Bug::CommitElsewhere) => (slot + 1) % slots.len(),
            _ => slot,
        };
        let from = usize::from(self.bug == Some(Bug::CommitKeepsARow));
        // Only the prompt's rows are promised: the rest is what no one may read.
        slots[slot][from..].fill(UNWRITTEN);
        slots[slot][from..len].copy_from_slice(&self.staging.borrow()[staging][from..len]);
        Ok(())
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        mut pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.again.set(self.again.get() + 1);
        let slots = self.slots.borrow();
        let staging = self.staging.borrow();
        // A prompt's end is in the cache it was read into, until it is moved.
        let prompt = match self.calls.borrow().last() {
            Some(Call::Chunk { staging, .. }) => Some(*staging),
            _ => None,
        };
        let rows = match (prompt, self.in_place) {
            (Some(s), false) => &staging[s],
            _ if self.one_cache => &staging[0],
            _ => &slots[slot],
        };
        Ok(among(&rows[..=position], allowed, &mut pick))
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let live: Vec<bool> = picks.iter().map(Option::is_some).collect();
        let fed = live.iter().zip(positions).map(|(&l, &p)| l.then_some(p));
        let failed = self.call(Call::Step(fed.collect()), STEP);
        let mut slots = self.slots.borrow_mut();
        let n = slots.len();
        assert!(tokens.len() == n && positions.len() == n && live.contains(&true));
        // An idle slot does not make the step attend further than a live one does, unless it is told
        // where the idle one's sequence ends.
        let furthest = (0..n).filter(|&s| live[s]).map(|s| positions[s]).max();
        assert!(self.keeps || positions.iter().copied().max() == furthest);
        if failed.is_err() {
            // Nothing is known of the slots after a step that failed.
            let written = slots.iter_mut().zip(&live);
            let written = written.filter(|(_, &live)| live || !self.in_place);
            written.for_each(|(s, _)| s.fill(UNWRITTEN));
        }
        failed?;
        // Over a pipeline: the slot in the second stage has its token, and another enters the first. The
        // others are not written to, nor chosen for.
        let mut ends = vec![true; n];
        if let Some(under_way) = &self.under_way {
            let fed = |s: usize| live[s].then_some((tokens[s], positions[s]));
            let mut under_way = under_way.borrow_mut();
            let second = under_way.take().filter(|&(s, _)| live[s]);
            if let Some((s, first)) = second {
                assert_eq!(
                    Some(first),
                    fed(s),
                    "slot {s} fed otherwise the second time"
                );
            }
            let second = second.map(|(s, _)| s);
            ends = (0..n).map(|s| Some(s) == second).collect();
            let from = self.entered.get() + 1;
            let mut next = (from..from + n).map(|s| s % n);
            if let Some(s) = next.find(|&s| live[s] && Some(s) != second) {
                *under_way = Some((s, fed(s).unwrap()));
                self.entered.set(s);
            }
        }
        let mut none = None;
        let mut picks: Vec<_> = (picks.iter_mut().zip(&ends))
            .map(|(p, &ends)| if ends { p.take() } else { none.take() })
            .collect();
        let mut one = self.staging.borrow_mut();
        let caches = if self.one_cache {
            &mut *one
        } else {
            &mut *slots
        };
        let spares = self.in_place && self.bug != Some(Bug::DummyInAKeptSlot);
        for s in (0..n).filter(|&s| if live[s] { ends[s] } else { !spares }) {
            let (mut to, mut at) = (s, positions[s]);
            match self.bug {
                Some(Bug::SwappedSlots) if s < 2 && n > 1 => to = 1 - s,
                Some(Bug::PositionOff) => at = (at + 1) % self.max_len,
                Some(Bug::DummyInANeighbour) if !live[s] => to = (s + 1) % n,
                _ => {}
            }
            if self.bug == Some(Bug::DummyInAKeptSlot) && !live[s] {
                at = 0;
            }
            caches[to][at] = tokens[s];
        }
        if self.bug == Some(Bug::DummyInStaging) {
            for s in (0..n).filter(|&s| !live[s]) {
                one[0][positions[s]] = tokens[s];
            }
            let next = self.choose(&slots, positions, &mut picks)?;
            return Ok(next.into_iter().map(|t| vec![t]).collect());
        }
        let first = self.choose(caches, positions, &mut picks)?;
        let slots = first.into_iter().zip(&mut picks).enumerate();
        Ok(slots
            .map(|(s, (first, pick))| match ends[s] && (live[s] || !spares) {
                true => self.drafted(&mut caches[s], positions[s], first, pick),
                false => Vec::new(),
            })
            .collect())
    }
}

impl Script {
    /// What a slot whose token at `at` is followed by `first` goes on with: as many of the drafts as
    /// are right, each written after it, and the token after them. A wrong draft and the rows after it
    /// stay in the cache.
    fn drafted(
        &self,
        rows: &mut [i32],
        at: usize,
        first: i32,
        pick: &mut Option<Pick<'_>>,
    ) -> Vec<i32> {
        let mut next = vec![first];
        let mut right = true;
        for at in at + 1..at + self.block {
            let last = next[next.len() - 1];
            right &= at % 5 != 0;
            rows[at] = if right { last } else { last + 1 };
            if let (true, Some(pick)) = (right, pick.as_mut()) {
                next.push(next_token(&rows[..=at], pick));
            }
        }
        next
    }

    fn choose(
        &self,
        caches: &[Vec<i32>],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<i32>, GenerateError> {
        let mut shared: Option<Draws> = None;
        let mut next = Vec::new();
        for (s, pick) in picks.iter_mut().enumerate() {
            next.push(match pick {
                // An idle slot's choice: a token that would show, were it used.
                None => 1_000_000,
                Some(p) if self.bug == Some(Bug::SharedDraws) => {
                    let draws = shared.get_or_insert_with(|| p.draws.clone());
                    let sampler = p.sampler;
                    next_token(&caches[s][..=positions[s]], &mut Pick { sampler, draws })
                }
                Some(p) => next_token(&caches[s][..=positions[s]], p),
            });
        }
        Ok(next)
    }
}

/// A request to make.
#[derive(Clone, Debug)]
struct Ask {
    prompt: Vec<u32>,
    max_tokens: usize,
    sampler: Sampler,
}

/// A prompt of `n` tokens that no other seed gives.
fn ask(seed: u32, n: usize, max_tokens: usize) -> Ask {
    let token = |i: u32| (seed.wrapping_mul(31) ^ i.wrapping_mul(2_654_435_761)) % 50_000;
    let sampler = match seed % 3 {
        0 => Sampler::Greedy,
        s => Sampler::Sample {
            temperature: s as f32,
            top_k: None,
            top_p: None,
            seed: u64::from(seed),
        },
    };
    Ask {
        prompt: (0..n as u32).map(token).collect(),
        max_tokens,
        sampler,
    }
}

impl Ask {
    fn job(&self) -> (Job, UnboundedReceiver<Event>) {
        let (events, rx) = unbounded_channel();
        let job = Job {
            prompt: self.prompt.clone(),
            max_tokens: self.max_tokens,
            sampler: self.sampler,
            stops: vec![STOP],
            rules: None,
            cached: Default::default(),
            events,
        };
        (job, rx)
    }
}

/// What `ask` must be answered in a cache of `max_len` positions, whoever else is served.
fn alone(ask: &Ask, max_len: usize) -> Vec<Event> {
    let mut rows: Vec<i32> = ask.prompt.iter().map(|&t| t as i32).collect();
    let mut draws = Draws::new(match ask.sampler {
        Sampler::Sample { seed, .. } => seed,
        Sampler::Greedy => 0,
    });
    let mut events = Vec::new();
    while events.len() < ask.max_tokens && rows.len() <= max_len {
        let mut pick = Pick {
            sampler: &ask.sampler,
            draws: &mut draws,
        };
        let t = next_token(&rows, &mut pick);
        if t as u32 == STOP {
            events.push(Event::End(Finish::Stop));
            return events;
        }
        events.push(Event::Token(t as u32));
        rows.push(t);
    }
    events.push(Event::End(Finish::Length));
    events
}

fn drain(rx: &mut UnboundedReceiver<Event>) -> Vec<Event> {
    std::iter::from_fn(|| rx.try_recv().ok()).collect()
}

/// Serve `asks`, all there from the start, and return each one's events.
fn serve(d: &Script, asks: &[Ask], policy: Policy) -> Vec<Vec<Event>> {
    let (tx, jobs) = mpsc::channel();
    let mut rxs = Vec::new();
    for a in asks {
        let (job, rx) = a.job();
        tx.send(job).unwrap();
        rxs.push(rx);
    }
    drop(tx);
    d.serve(jobs, policy);
    rxs.iter_mut().map(drain).collect()
}

fn mixed_asks() -> Vec<Ask> {
    let lens = [5, 40, 1, 17, 8, 33, 16, 9, 25, 3];
    lens.iter()
        .enumerate()
        .map(|(i, &n)| ask(i as u32 + 1, n, 20 + 3 * i))
        .collect()
}

/// From the calls alone: the most chunks between two tokens of one reply (its slot fed at one
/// position, then at the next), and the most steps between two chunks of one prompt.
fn waits(calls: &[Call]) -> (usize, usize) {
    let (mut chunks, mut steps) = (0, 0);
    for (i, c) in calls.iter().enumerate() {
        let after = &calls[i + 1..];
        match c {
            Call::Step(fed) => {
                let next = after.iter().position(|c| matches!(c, Call::Step(_)));
                let Some(between) = next else { continue };
                let Call::Step(then) = &after[between] else {
                    unreachable!()
                };
                let goes_on = |s: usize| {
                    let moved = |c: &Call| matches!(c, Call::Commit { slot, .. } if *slot == s);
                    fed[s].is_some_and(|p| then[s] == Some(p + 1))
                        && !after[..between].iter().any(moved)
                };
                if (0..fed.len()).any(goes_on) {
                    let chunk = |c: &&Call| matches!(c, Call::Chunk { .. });
                    chunks = chunks.max(after[..between].iter().filter(chunk).count());
                }
            }
            Call::Chunk {
                staging,
                start,
                last: false,
                tokens,
            } => {
                // The staging cache's next chunk: another prompt's where this one's client left.
                let next = after
                    .iter()
                    .position(|c| matches!(c, Call::Chunk { staging: s, .. } if s == staging))
                    .filter(|&i| {
                        matches!(&after[i], Call::Chunk { start: t, .. }
                            if *t == start + tokens.len())
                    });
                let step = |c: &&Call| matches!(c, Call::Step(_));
                steps = steps.max(after[..next.unwrap_or(0)].iter().filter(step).count());
            }
            _ => {}
        }
    }
    (chunks, steps)
}

#[test]
fn many_requests_at_once_get_the_replies_each_gets_alone() {
    // Some short, and some long enough to fill every slot at once.
    let mut asks = mixed_asks();
    asks.extend((1..=6).map(|i| talker(1000 * i, 7 * i as usize, 50, 128)));
    for slots in 1..=4 {
        for stagings in [&[128][..], &[128, 16]] {
            for share in [0.0, 0.5] {
                let d = Script::new(slots, 8, stagings, 128);
                let got = serve(&d, &asks, Policy::new(share).unwrap());
                for (a, got) in asks.iter().zip(got) {
                    assert_eq!(got, alone(a, 128), "{slots} slots, {stagings:?}: {a:?}");
                }
                // And from a decoder that drafts, in fewer steps.
                let mut drafts = Script::new(slots, 8, stagings, 128);
                drafts.block = 4;
                let got = serve(&drafts, &asks, Policy::new(share).unwrap());
                for (a, got) in asks.iter().zip(got) {
                    assert_eq!(got, alone(a, 125), "{slots} slots, drafting: {a:?}");
                }
                let steps = |d: &Script| {
                    let calls = d.calls.borrow();
                    calls.iter().filter(|c| matches!(c, Call::Step(_))).count()
                };
                // Every fifth position's draft is wrong, so a reply's five tokens between two of them take
                // two steps, and its two ends at most one more each: with replies of 20 tokens and more,
                // at most three steps for what took five.
                let (drafted, plain) = (steps(&drafts), steps(&d));
                assert!(5 * drafted <= 3 * plain, "{drafted} steps against {plain}");
                let most = d.calls.borrow().iter().fold(0, |m, c| match c {
                    Call::Step(fed) => m.max(fed.iter().flatten().count()),
                    _ => m,
                });
                assert!(most <= slots);
                assert!(share > 0.0 || most == slots, "{most} of {slots} at once");
            }
        }
    }
}

/// A pipeline gives a slot nothing until its second stage has run, and two slots overlap on its stages: the
/// same replies, and two slots take little more than one slot's steps for each of them.
#[test]
fn slots_under_way_in_a_pipeline_get_the_replies_each_gets_alone() {
    let mut asks = mixed_asks();
    asks.extend((1..=6).map(|i| talker(1000 * i, 7 * i as usize, 50, 128)));
    let pipeline = |slots: usize, block: usize, in_place: bool| {
        let mut d = Script::new(slots, 8, &[128], 128);
        (d.block, d.in_place, d.under_way) = (block, in_place, Some(RefCell::new(None)));
        d.keeps = !in_place && block == 3;
        d
    };
    for slots in 1..=4 {
        for (block, in_place) in [(1, false), (3, false), (1, true), (3, true)] {
            let d = pipeline(slots, block, in_place);
            let got = serve(&d, &asks, Policy::default());
            for (a, got) in asks.iter().zip(got) {
                let want = alone(a, 128 - (block - 1));
                assert_eq!(
                    got, want,
                    "{slots} slots, {block} tokens, in place {in_place}: {a:?}"
                );
            }
        }
    }
    // Two replies of 50 tokens at once take the steps of one, and those the first has to itself: one after
    // each chunk of the second's prompt.
    let steps = |slots: usize, asks: &[Ask]| {
        let d = pipeline(slots, 1, false);
        serve(&d, asks, Policy::new(0.0).unwrap());
        let calls = d.calls.borrow();
        calls.iter().filter(|c| matches!(c, Call::Step(_))).count()
    };
    let two = &asks[asks.len() - 2..];
    let (one, both) = (steps(1, &two[..1]), steps(2, two));
    let chunks = two[1].prompt.len().div_ceil(8);
    assert!(both <= one + chunks, "{both} steps for two, {one} for one");
    // A client that leaves between its slot's two steps: the slot's next reply is its own.
    for call in 0..60 {
        let mut d = pipeline(2, 1, true);
        d.resumes = false;
        let (tx, rx) = mpsc::channel();
        let mut replies = Vec::new();
        for (i, a) in asks.iter().enumerate() {
            let (job, mut events) = a.job();
            tx.send(job).unwrap();
            if i == 0 {
                d.at(call, move || events.close());
            } else {
                replies.push((a, events));
            }
        }
        drop(tx);
        d.serve(rx, Policy::default());
        for (a, mut events) in replies {
            assert_eq!(
                drain(&mut events),
                alone(a, 128),
                "a client gone at call {call}: {a:?}"
            );
        }
    }
}

/// The controls of every test that compares with [`alone`]: a scheduler's mistakes, made by the
/// decoder, change some reply.
#[test]
fn a_mistake_in_a_slot_a_position_a_commit_or_a_draw_changes_a_reply() {
    let asks = mixed_asks();
    for bug in [
        Bug::SwappedSlots,
        Bug::PositionOff,
        Bug::CommitElsewhere,
        Bug::DummyInANeighbour,
        Bug::DummyInStaging,
        Bug::CommitKeepsARow,
        Bug::SharedDraws,
    ] {
        let mut d = Script::new(3, 8, &[64], 64);
        d.bug = Some(bug);
        let got = serve(&d, &asks, Policy::default());
        let wrong = asks.iter().zip(&got).filter(|(a, g)| **g != alone(a, 64));
        assert!(wrong.count() > 0, "{bug:?} was not seen");
    }
}

#[test]
fn one_slot_whose_cache_is_the_staging_cache_serves_in_turn() {
    let asks = mixed_asks();
    let mut d = Script::new(1, 8, &[64], 64);
    (d.one_cache, d.resumes) = (true, false);
    for (a, got) in asks.iter().zip(serve(&d, &asks, Policy::default())) {
        assert_eq!(got, alone(a, 64), "{a:?}");
    }
}

/// Where each prompt of `calls` began to be read, in order.
fn starts(calls: &[Call]) -> Vec<usize> {
    let mut begins = true;
    let mut out = Vec::new();
    for c in calls {
        if let Call::Chunk { start, last, .. } = c {
            out.extend(begins.then_some(*start));
            begins = *last;
        }
    }
    out
}

/// A conversation's next turn, a document asked about again, a prompt sent twice, and one cut short:
/// each reads from the last whole chunk it shares with the prompt before it, and is answered as if it
/// had read all of it.
#[test]
fn a_prompt_that_goes_on_from_the_last_one_reads_only_what_is_new() {
    let first = ask(3, 21, 5);
    let with = |keep: usize, more: u32| {
        let mut a = first.clone();
        a.prompt.truncate(keep);
        a.prompt.extend((0..more).map(|i| 100 + i));
        a
    };
    let asks = [
        first.clone(),
        with(21, 9),
        with(20, 3),
        with(20, 3),
        with(16, 0),
        ask(4, 21, 5),
    ];
    let d = Script::new(1, 8, &[64], 64);
    let (tx, jobs) = mpsc::channel();
    let (mut rxs, mut cached) = (Vec::new(), Vec::new());
    for a in &asks {
        let (job, rx) = a.job();
        cached.push(job.cached.clone());
        tx.send(job).unwrap();
        rxs.push(rx);
    }
    drop(tx);
    d.serve(jobs, Policy::default());
    for (a, rx) in asks.iter().zip(&mut rxs) {
        assert_eq!(drain(rx), alone(a, 64), "{a:?}");
    }
    // Of 16 tokens all shared the last is still read, for the reply's first token.
    let want = [0, 16, 16, 16, 8, 0];
    assert_eq!(starts(&d.calls.take()), want);
    let cached = cached.iter().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(cached.collect::<Vec<_>>(), want, "what each is told");
}

/// Two conversations taking turns over one cache, by a decoder that keeps earlier prompts: each reads
/// only what is new. The last one read is gone on from where it lies, and one that cannot be put back
/// is read whole.
#[test]
fn conversations_taking_turns_go_on_from_the_prompts_kept() {
    let more = |a: &Ask, n: u32| {
        let mut a = a.clone();
        a.prompt.extend((0..n).map(|i| 200 + i));
        a
    };
    let (a, b) = (ask(3, 21, 5), ask(4, 30, 5));
    let (a2, b2) = (more(&a, 9), more(&b, 4));
    let asks = [a, b, a2.clone(), more(&a2, 2), b2.clone(), more(&a2, 7)];
    for fail in [None, Some(())] {
        let mut d = Script::new(1, 8, &[64], 64);
        d.recalls = Some(RefCell::default());
        if fail.is_some() {
            // The first call of the third prompt.
            let calls = {
                let first = Script::new(1, 8, &[64], 64);
                serve(&first, &asks[..2], Policy::default());
                first.calls.take().len()
            };
            d.fail = vec![calls];
        }
        for (a, got) in asks.iter().zip(serve(&d, &asks, Policy::default())) {
            assert_eq!(got, alone(a, 64), "{a:?}");
        }
        let calls = d.calls.take();
        let third = if fail.is_some() { 0 } else { 16 };
        // The last begins with the whole of the fourth, 32 tokens.
        assert_eq!(starts(&calls), [0, 0, third, 24, 24, 32]);
        let recalls = calls.iter().filter(|c| matches!(c, Call::Recall { .. }));
        assert_eq!(
            recalls.count(),
            3,
            "none where the cache itself holds as much"
        );
    }
}

/// Talks of 20 tokens or so, a turn each in the order `turns` over two slots that keep what they hold:
/// how many replies were not [`alone`]'s, and each turn's calls. A turn goes on from its talk's reply.
fn talk(turns: &[usize], bug: Option<Bug>, fail: Vec<usize>) -> (usize, Vec<Vec<Call>>) {
    talk_by(1, turns, bug, fail)
}

/// [`talk`] with a decoder whose steps check `block` tokens a slot.
fn talk_by(
    block: usize,
    turns: &[usize],
    bug: Option<Bug>,
    fail: Vec<usize>,
) -> (usize, Vec<Vec<Call>>) {
    let mut d = Script::new(2, 8, &[256], 256);
    (d.keeps, d.bug, d.fail, d.block) = (true, bug, fail, block);
    talk_on(&d, turns)
}

/// `turns` of three conversations on `d`, each asked once the one before is answered: how many were not
/// answered as they are alone, and each turn's calls.
fn talk_on(d: &Script, turns: &[usize]) -> (usize, Vec<Vec<Call>>) {
    let now = || d.clock.get();
    let mut s = Scheduler::new(d, Policy::default(), &now, &|_| None);
    let mut talks: Vec<Ask> = (0..3)
        .map(|i| talker(1000 * i, 20 + i as usize, 9, 256))
        .collect();
    let (mut wrong, mut calls) = (0, Vec::new());
    for &t in turns {
        let a = &mut talks[t];
        let before = d.calls.borrow().len();
        let (job, mut rx) = a.job();
        s.arrive(job);
        loop {
            s.admit();
            match s.turn() {
                Turn::Prefill { staging } => s.prefill(staging),
                Turn::Step => s.step(),
                Turn::Nothing => break,
            }
        }
        let got = drain(&mut rx);
        wrong += usize::from(got != alone(a, 256));
        a.prompt.extend(got.iter().filter_map(|e| match e {
            Event::Token(id) => Some(*id),
            _ => None,
        }));
        a.prompt.extend([90 + t as u32; 3]);
        calls.push(d.calls.borrow()[before..].to_vec());
    }
    (wrong, calls)
}

/// Conversations that take turns, over a decoder that keeps its slots: each goes on from its own slot,
/// reads only what is new, and is answered as if it had read all of it. One more than there are slots
/// takes the one unused longest.
#[test]
fn conversations_taking_turns_go_on_from_their_slots() {
    let (wrong, calls) = talk(&[0, 1, 0, 1, 1, 2, 1, 0], None, Vec::new());
    assert_eq!(wrong, 0);
    let read = |calls: &[Call]| (starts(calls)[0], commits(calls)[0]);
    let read: Vec<_> = calls.iter().map(|c| read(c)).collect();
    // Talk 0 holds 28 tokens fed after its first turn, then goes on; talk 2 takes its slot.
    assert_eq!(
        read,
        [
            (0, 0),
            (0, 1),
            (24, 0),
            (24, 1),
            (40, 1),
            (0, 0),
            (48, 1),
            (0, 0)
        ]
    );
    let reloads = |calls: &[Call]| {
        let of = |c: &&Call| matches!(c, Call::Reload { .. });
        calls.iter().filter(of).count()
    };
    // The turn after its own finds the staging cache holding its prompt, but not the reply.
    let reloads: Vec<usize> = calls.iter().map(|c| reloads(c)).collect();
    assert_eq!(reloads, [0, 0, 1, 1, 1, 0, 1, 0]);

    // Drafting, whose steps leave refused tokens in the slots, live and idle: the same turns.
    let (wrong, drafted) = talk_by(4, &[0, 1, 0, 1, 1, 2, 1, 0], None, Vec::new());
    assert_eq!(wrong, 0);
    assert!(starts(&drafted[2])[0] >= 24 && starts(&drafted[4])[0] >= 40);

    // The controls: a slot not kept, and another copied back.
    for bug in [Bug::DummyInAKeptSlot, Bug::ReloadElsewhere] {
        for block in [1, 4] {
            let (wrong, _) = talk_by(block, &[0, 1, 0, 1], Some(bug), Vec::new());
            assert!(wrong > 0, "{bug:?} was not seen, {block} tokens a step");
        }
    }
}

/// The same where prompts are read into their slots: nothing is copied, each goes on from the last chunk
/// boundary of its last prompt, and a conversation nobody holds takes the slot unused longest.
#[test]
fn conversations_go_on_in_place() {
    for block in [1, 4] {
        let mut d = Script::new(2, 8, &[], 256);
        (d.in_place, d.block) = (true, block);
        let (wrong, calls) = talk_on(&d, &[0, 1, 0, 1, 1, 2, 1, 0]);
        assert_eq!(wrong, 0);
        let first = |calls: &Vec<Call>| match calls[0] {
            Call::Chunk { staging, start, .. } => (start, staging),
            ref c => panic!("{c:?}"),
        };
        let read: Vec<_> = calls.iter().map(first).collect();
        let want = [
            (0, 0),
            (0, 1),
            (16, 0),
            (16, 1),
            (32, 1),
            (0, 0),
            (40, 1),
            (0, 0),
        ];
        assert_eq!(read, want);
    }
    // The control: a step that wrote to an idle slot, which holds a conversation.
    let mut d = Script::new(2, 8, &[], 256);
    (d.in_place, d.bug) = (true, Some(Bug::DummyInAKeptSlot));
    assert!(talk_on(&d, &[0, 1, 0, 1]).0 > 0, "not seen");
}

/// The slots of `calls`' commits, in order.
fn commits(calls: &[Call]) -> Vec<usize> {
    let slot = |c: &Call| match c {
        Call::Commit { slot, .. } => Some(*slot),
        _ => None,
    };
    calls.iter().filter_map(slot).collect()
}

/// A slot that cannot be copied back is not gone on from: the prompt is read whole.
#[test]
fn a_failed_reload_reads_the_whole_prompt() {
    let (_, calls) = talk(&[0, 1, 0], None, Vec::new());
    assert!(matches!(calls[2][0], Call::Reload { .. }));
    let reload = calls[..2].iter().flatten().count();
    let (wrong, calls) = talk(&[0, 1, 0], None, vec![reload]);
    assert!(matches!(calls[2][0], Call::Reload { .. }));
    assert_eq!((wrong, starts(&calls[2])[0]), (0, 0));
}

/// What a failed chunk left is not gone on from, and what the chunks before a leaver's end left is.
#[test]
fn a_staging_cache_is_gone_on_from_only_as_far_as_it_is_known() {
    let a = ask(3, 40, 5);
    let mut d = Script::new(1, 8, &[64], 64);
    d.fail = vec![2];
    let got = serve(&d, &[a.clone(), a.clone()], Policy::default());
    assert!(failure(&got[0]).1.contains("call 2"));
    assert_eq!(got[1], alone(&a, 64));
    assert_eq!(starts(&d.calls.take())[0], 0);
    let calls = {
        let d = Script::new(1, 8, &[64], 64);
        let (tx, jobs) = mpsc::channel();
        let ((one, gone), (two, mut rx)) = (a.job(), a.job());
        tx.send(one).unwrap();
        tx.send(two).unwrap();
        drop(tx);
        // The first leaves while its third chunk runs.
        d.at(2, move || drop(gone));
        d.serve(jobs, Policy::default());
        assert_eq!(drain(&mut rx), alone(&a, 64));
        d.calls.take()
    };
    let read: Vec<usize> = calls
        .iter()
        .filter_map(|c| match c {
            Call::Chunk { start, .. } => Some(*start),
            _ => None,
        })
        .collect();
    assert_eq!(read, [0, 8, 16, 24, 32]);
}

/// A reply of `n` tokens that no end id cuts short, so a test can count on its length.
fn talker(from: u32, prompt: usize, n: usize, max_len: usize) -> Ask {
    (from..from + 10_000)
        .map(|seed| ask(seed, prompt, n))
        .find(|a| alone(a, max_len).len() == n + 1)
        .expect("some reply is that long")
}

#[test]
fn a_long_prompt_does_not_stall_the_others_beyond_the_policy() {
    // A reply under way when a prompt of 40 chunks arrives.
    let serve_with = |share: f64| {
        let a = talker(1, 4, 60, 1024);
        let long = ask(2, 40 * 8, 5);
        let d = Script::new(2, 8, &[1024], 1024);
        let (tx, jobs) = mpsc::channel();
        let (job, mut rx) = a.job();
        tx.send(job).unwrap();
        let (job, mut long_rx) = long.job();
        // Within the first step.
        d.at(2, move || tx.send(job).unwrap());
        d.serve(jobs, Policy::new(share).unwrap());
        assert_eq!(drain(&mut rx), alone(&a, 1024));
        assert_eq!(drain(&mut long_rx), alone(&long, 1024));
        let calls = d.calls.take();
        // While the first reply lasts.
        let end = calls
            .iter()
            .rposition(|c| matches!(c, Call::Step(live) if live[0].is_some()))
            .unwrap();
        (waits(&calls[..=end]), calls)
    };
    // Half the time: 500 ms of chunk, then 9 steps of 60 ms (540).
    assert_eq!(serve_with(0.5).0, (1, 9));
    // No share: one step.
    assert_eq!(serve_with(0.0).0, (1, 1));
    // Three quarters: 1,500 ms, 25 steps.
    assert_eq!(serve_with(0.75).0, (1, 25));

    // The control of `waits`: the same calls with the whole prompt done after the first step.
    let calls = serve_with(0.0).1;
    let first_step = calls.iter().position(|c| matches!(c, Call::Step(_)));
    let (mut stalled, rest) = (calls[..=first_step.unwrap()].to_vec(), &calls[3..]);
    let chunk = |c: &&Call| matches!(c, Call::Chunk { .. });
    let step = |c: &&Call| matches!(c, Call::Step(_));
    stalled.extend(rest.iter().filter(chunk).cloned());
    stalled.extend(rest.iter().filter(step).cloned());
    assert_eq!(waits(&stalled).0, 40);
}

#[test]
fn a_prompt_with_nobody_decoding_is_not_held_up() {
    let d = Script::new(4, 8, &[1024], 1024);
    let long = ask(2, 40 * 8, 1);
    assert_eq!(
        serve(&d, std::slice::from_ref(&long), Policy::default()),
        [alone(&long, 1024)]
    );
    // One token: 40 chunks, no commit, no step.
    assert_eq!(d.calls.borrow().len(), 40);
}

#[test]
fn a_share_of_all_the_time_is_refused() {
    for bad in [-0.1, 0.95, 1.0, f64::NAN] {
        assert!(Policy::new(bad).is_err(), "{bad}");
    }
    assert!(Policy::new(Policy::MAX_DECODE_SHARE).is_ok());
}

#[test]
fn a_second_staging_cache_lets_a_short_prompt_past_a_long_one() {
    let long = ask(1, 40 * 8, 5);
    let short = ask(2, 10, 5);
    let first_chunks = |stagings: &[usize]| {
        let d = Script::new(3, 8, stagings, 1024);
        let got = serve(&d, &[long.clone(), short.clone()], Policy::default());
        assert_eq!(got, [alone(&long, 1024), alone(&short, 1024)]);
        let calls = d.calls.take();
        let at = calls
            .iter()
            .position(|c| matches!(c, Call::Chunk { last: true, tokens, .. } if tokens.len() == 2));
        at.unwrap()
    };
    // Its two chunks take turns with the long one's; without the second cache it waits for all 40.
    assert_eq!(first_chunks(&[1024, 64]), 3);
    assert!(first_chunks(&[1024]) >= 40);
}

/// A decoder of `slots` slots with one staging cache, out of which prompts are set aside.
fn parking(slots: usize, fail: Vec<usize>) -> Script {
    let mut d = Script::new(slots, 8, &[1024], 1024);
    (d.keeps, d.parks, d.fail) = (true, true, fail);
    d
}

/// The prompt chunks among `calls`, each by the first token of its prompt, in order.
fn read(calls: &[Call], asks: &[Ask]) -> Vec<usize> {
    let of = |tokens: &[i32], start: usize| {
        let starts = |a: &Ask| {
            let its = a.prompt[start.min(a.prompt.len())..].iter();
            its.zip(tokens).filter(|(a, b)| **a as i32 == **b).count() == tokens.len()
        };
        asks.iter().position(starts).expect("a prompt's chunk")
    };
    let chunk = |c: &Call| match c {
        Call::Chunk { start, tokens, .. } => Some(of(tokens, *start)),
        _ => None,
    };
    calls.iter().filter_map(chunk).collect()
}

/// `asks` served by `d`, the first there from the start and the others from its third chunk on, the first's
/// client gone during call `leaves`.
fn joined(d: &Script, asks: &[Ask], leaves: Option<usize>) -> Vec<Vec<Event>> {
    let (tx, jobs) = mpsc::channel();
    let mut replies = Vec::new();
    for (i, a) in asks.iter().enumerate() {
        let (job, rx) = a.job();
        let tx = tx.clone();
        match i {
            0 => tx.send(job).unwrap(),
            _ => d.at(2, move || tx.send(job).unwrap()),
        }
        replies.push(Some(rx));
    }
    drop(tx);
    if let Some(call) = leaves {
        let gone = replies[0].take();
        d.at(call, move || drop(gone));
    }
    run_by(d, jobs, Policy::default(), &|| d.clock.get(), &|_| None).unwrap();
    let got = |rx: Option<UnboundedReceiver<Event>>| rx.map_or(Vec::new(), |mut rx| drain(&mut rx));
    replies.into_iter().map(got).collect()
}

#[test]
fn a_short_prompt_is_read_before_the_rest_of_a_long_one() {
    let asks = [
        ask(1, 40 * 8, 5),
        ask(2, 10, 5),
        ask(4, 70, 5),
        ask(5, 100, 5),
    ];
    let d = parking(4, Vec::new());
    for (a, got) in asks.iter().zip(joined(&d, &asks, None)) {
        assert_eq!(got, alone(a, 1024));
    }
    let order = read(&d.calls.take(), &asks);
    // 10 tokens, then 70, before the 296 left; 100 are more than a quarter of those.
    let want = [vec![0; 3], vec![1; 2], vec![2; 9], vec![0; 37], vec![3; 13]].concat();
    assert_eq!(order, want);
}

/// Short prompts without end: the long one is still read, for at most as many tokens of theirs as it has.
#[test]
fn a_long_prompt_is_not_starved_by_short_ones() {
    let long = ask(1, 64 * 8, 3);
    let mut asks = vec![long.clone()];
    asks.extend((0..200).map(|i| ask(10 + i, 16, 1)));
    let d = parking(3, Vec::new());
    assert_eq!(serve(&d, &asks, Policy::default())[0], alone(&long, 1024));
    let order = read(&d.calls.take(), &asks);
    let end = order.iter().rposition(|&i| i == 0).unwrap();
    let theirs = order[..end].iter().filter(|&&i| i != 0).count();
    assert!(
        (60..=64).contains(&theirs),
        "{theirs} chunks went ahead of 64"
    );
}

/// Whatever call fails, and whenever its client leaves, a prompt set aside is answered as if alone, or
/// told, and so are the others.
#[test]
fn a_prompt_set_aside_survives_what_happens_meanwhile() {
    let asks = [ask(1, 120, 4), ask(2, 20, 6), ask(3, 9, 12), ask(1, 100, 4)];
    let d = parking(3, Vec::new());
    joined(&d, &asks, None);
    let calls = d.calls.take();
    let aside = |c: &Call| matches!(c, Call::Commit { len: 24, .. });
    let back = |c: &Call| matches!(c, Call::Reload { at: 24, .. });
    assert!(calls.iter().any(aside) && calls.iter().any(back));
    let mut told = 0;
    // The others are there from call 2 on.
    for (i, call) in calls.iter().enumerate().skip(3) {
        for (a, got) in asks.iter().zip(joined(&parking(3, vec![i]), &asks, None)) {
            let want = alone(a, 1024);
            match got.last() {
                Some(Event::Failed(_)) => {
                    assert!(want.starts_with(&got[..got.len() - 1]));
                    told += 1;
                }
                _ => assert_eq!(got, want, "call {i} failed: {call:?}"),
            }
        }
        let d = parking(3, Vec::new());
        for (a, got) in asks.iter().zip(joined(&d, &asks, Some(i))).skip(1) {
            assert_eq!(got, alone(a, 1024), "left during call {i}");
        }
    }
    assert!(told > 0);
    // A mistake in what is brought back shows.
    let mut d = parking(3, Vec::new());
    d.bug = Some(Bug::ReloadElsewhere);
    assert_ne!(joined(&d, &asks, None)[0], alone(&asks[0], 1024));
}

#[test]
fn requests_past_the_slots_are_served_in_arrival_order() {
    // The short one is not let past the long one ahead of it, though the short cache is free.
    let asks: Vec<Ask> = [20, 9, 100, 7, 30, 6]
        .iter()
        .enumerate()
        .map(|(i, &n)| talker(100 * (i as u32 + 1), n, 12, 256))
        .collect();
    for (slots, stagings) in [(1, &[256][..]), (2, &[256]), (1, &[256, 16])] {
        let d = Script::new(slots, 8, stagings, 256);
        let got = serve(&d, &asks, Policy::default());
        for (a, got) in asks.iter().zip(got) {
            assert_eq!(got, alone(a, 256));
        }
        let started: Vec<i32> = d
            .calls
            .borrow()
            .iter()
            .filter_map(|c| match c {
                Call::Chunk {
                    start: 0, tokens, ..
                } => Some(tokens[0]),
                _ => None,
            })
            .collect();
        let want: Vec<i32> = asks.iter().map(|a| a.prompt[0] as i32).collect();
        assert_eq!(started, want, "{slots} slots, {stagings:?}");
    }
}

/// The number of calls served for `gone`, whose client leaves during call `at`, with a request
/// waiting for its slot. What the other one is answered is checked.
fn leaves_at(gone: &Ask, at: usize, seen: usize) -> Vec<Call> {
    let other = ask(5, 6, 8);
    let d = Script::new(1, 8, &[256], 256);
    let (tx, jobs) = mpsc::channel();
    let (job, mut rx) = gone.job();
    tx.send(job).unwrap();
    let (job, mut other_rx) = other.job();
    tx.send(job).unwrap();
    drop(tx);
    let got = std::rc::Rc::new(RefCell::new(Vec::new()));
    let kept = got.clone();
    d.at(at, move || kept.replace(drain(&mut rx)).clear());
    d.serve(jobs, Policy::default());
    assert_eq!(drain(&mut other_rx), alone(&other, 256));
    assert_eq!(got.borrow()[..], alone(gone, 256)[..seen]);
    d.calls.take()
}

#[test]
fn a_client_that_leaves_frees_its_slot_at_the_next_call() {
    let long = talker(1, 80, 50, 256);
    let starts_other = |c: &Call| matches!(c, Call::Chunk { tokens, .. } if tokens.len() == 6);
    // During its third chunk of ten, before its first token.
    let calls = leaves_at(&long, 2, 0);
    assert!(starts_other(&calls[3]), "{calls:?}");
    // During its last chunk: its first token goes nowhere and nothing is committed.
    let calls = leaves_at(&long, 9, 0);
    assert!(starts_other(&calls[10]), "{calls:?}");
    // During its commit.
    let calls = leaves_at(&long, 10, 1);
    assert!(starts_other(&calls[11]), "{calls:?}");
    // During its fifth step: four steps' tokens and the prompt's.
    let calls = leaves_at(&long, 15, 5);
    assert!(matches!(calls[15], Call::Step(_)));
    assert!(starts_other(&calls[16]), "{calls:?}");
}

/// A prompt read in one call whose client leaves: no chunk is begun after the one under way, and the same
/// prompt asked for again is read from there.
#[test]
fn a_prompt_nobody_waits_for_is_read_no_further_and_gone_on_from() {
    for in_place in [false, true] {
        let a = ask(1, 60, 5);
        let mut d = Script::new(2, 8, &[128], 128);
        (d.whole, d.in_place) = (true, in_place);
        let (tx, jobs) = mpsc::channel();
        let (job, mut left) = a.job();
        tx.send(job).unwrap();
        let (again, mut rx) = a.job();
        d.at(2, move || {
            left.close();
            tx.send(again).unwrap();
        });
        d.serve(jobs, Policy::default());
        assert_eq!(drain(&mut rx), alone(&a, 128));
        let calls = d.calls.borrow();
        let read = calls.iter().filter_map(|c| match c {
            Call::Chunk { start, .. } => Some(*start),
            _ => None,
        });
        assert!(read.eq([0, 8, 16, 24, 32, 40, 48, 56]), "{calls:?}");
    }
}

#[test]
fn a_client_that_leaves_the_queue_never_takes_a_slot() {
    let d = Script::new(1, 8, &[64], 64);
    let (tx, jobs) = mpsc::channel();
    let asks = [ask(1, 9, 9), ask(2, 9, 9), ask(4, 9, 9)];
    let mut rxs = Vec::new();
    for a in &asks {
        let (job, rx) = a.job();
        tx.send(job).unwrap();
        rxs.push(rx);
    }
    drop(tx);
    let second = rxs.remove(1);
    d.at(0, move || drop(second));
    d.serve(jobs, Policy::default());
    assert_eq!(drain(&mut rxs[0]), alone(&asks[0], 64));
    assert_eq!(drain(&mut rxs[1]), alone(&asks[2], 64));
    let of_second =
        |c: &Call| matches!(c, Call::Chunk { tokens, .. } if tokens[0] == asks[1].prompt[0] as i32);
    assert!(!d.calls.borrow().iter().any(of_second));
}

#[test]
fn what_cannot_be_served_is_refused_before_it_waits() {
    let d = Script::new(1, 8, &[16], 16);
    let good = talker(1, 4, 13, 16);
    let bad = [ask(2, 0, 5), ask(3, 17, 5), ask(4, 3, 0)];
    let mut asks = vec![good.clone()];
    asks.extend(bad);
    let (tx, jobs) = mpsc::channel();
    let mut rxs: Vec<_> = asks
        .iter()
        .map(|a| {
            let (job, rx) = a.job();
            tx.send(job).unwrap();
            rx
        })
        .collect();
    drop(tx);
    let mut refused = rxs.split_off(1);
    // Refused by the first card call, though the only slot is taken.
    d.at(0, move || {
        for (rx, why) in refused.iter_mut().zip(["empty", "17 tokens", "max_tokens"]) {
            match &drain(rx)[..] {
                [Event::Failed(e)] => assert!(e.contains(why), "{e}"),
                other => panic!("{other:?}"),
            }
        }
    });
    d.serve(jobs, Policy::default());
    // A prompt of 4 and the 13 tokens that 16 positions allow, the last not fed.
    assert_eq!(drain(&mut rxs[0]), alone(&good, 16));
    // A prompt that fills the cache gets its one token.
    let full = talker(1, 16, 1, 16);
    let d = Script::new(1, 8, &[16], 16);
    assert_eq!(
        serve(&d, std::slice::from_ref(&full), Policy::default()),
        [alone(&full, 16)]
    );
}

fn failure(events: &[Event]) -> (&[Event], &str) {
    match events.split_last() {
        Some((Event::Failed(e), before)) => (before, e),
        other => panic!("not a failure: {other:?}"),
    }
}

#[test]
fn a_failed_chunk_or_commit_fails_its_own_request_only() {
    // Where the second's last chunk and its commit fall, from a run where nothing fails.
    let asks = [talker(1, 4, 40, 128), ask(2, 10, 9), ask(4, 12, 9)];
    let clean = Script::new(2, 8, &[128], 128);
    serve(&clean, &asks, Policy::default());
    let calls = clean.calls.take();
    let second_chunk = calls
        .iter()
        .position(|c| matches!(c, Call::Chunk { start: 8, tokens, .. } if tokens.len() == 2))
        .unwrap();
    assert!(matches!(calls[second_chunk + 1], Call::Commit { .. }));
    for (at, sent, why) in [
        (second_chunk, 0, "prefilling the prompt"),
        (second_chunk + 1, 1, "moving the prompt into its slot"),
    ] {
        let mut d = Script::new(2, 8, &[128], 128);
        d.fail = vec![at];
        let got = serve(&d, &asks, Policy::default());
        assert_eq!(got[0], alone(&asks[0], 128));
        assert_eq!(got[2], alone(&asks[2], 128));
        let (before, e) = failure(&got[1]);
        assert_eq!(before, &alone(&asks[1], 128)[..sent]);
        assert!(e.contains(why) && e.contains(&format!("call {at}")), "{e}");
    }
}

#[test]
fn a_failed_step_fails_every_live_reply_and_no_other() {
    // Two decode, the third's long prompt is being prefilled, the fourth waits.
    let asks = [
        talker(1, 4, 100, 256),
        talker(500, 5, 100, 256),
        ask(2, 60, 9),
        ask(4, 12, 9),
    ];
    let clean = Script::new(3, 8, &[256], 256);
    serve(&clean, &asks, Policy::default());
    let calls = clean.calls.take();
    let third = calls
        .iter()
        .position(|c| matches!(c, Call::Chunk { start: 24, .. }))
        .unwrap();
    assert!(matches!(&calls[third + 1], Call::Step(fed)
            if fed[0].is_some() && fed[1].is_some() && fed[2].is_none()));
    let mut d = Script::new(3, 8, &[256], 256);
    d.fail = vec![third + 1];
    let got = serve(&d, &asks, Policy::default());
    for i in [0, 1] {
        let (before, e) = failure(&got[i]);
        assert!(!before.is_empty());
        assert_eq!(before, &alone(&asks[i], 256)[..before.len()]);
        assert!(e.contains("a decode step failed"), "{e}");
    }
    for i in [2, 3] {
        assert_eq!(got[i], alone(&asks[i], 256), "request {i}");
    }
}

/// From some call on every one fails, a chunk's, a commit's or a step's. Where the cards are said to be
/// lost, that call is the last, every request is answered, those not yet taken from the queue too, and
/// the loop ends with the reason while its clients could still send. Where they are not, it goes on.
#[test]
fn a_card_that_is_lost_fails_every_request_and_ends() {
    let asks = mixed_asks();
    let calls = {
        let d = Script::new(3, 8, &[64], 64);
        serve(&d, &asks, Policy::default());
        d.calls.take()
    };
    let mut kinds = [false; 3];
    for (at, call) in calls.iter().enumerate() {
        kinds[match call {
            Call::Chunk { .. } => 0,
            Call::Commit { .. } => 1,
            _ => 2,
        }] = true;
        let mut d = Script::new(3, 8, &[64], 64);
        d.fail = (at..1000).collect();
        let (jobs, rx) = mpsc::channel();
        let mut events = Vec::new();
        for a in &asks {
            let (job, e) = a.job();
            jobs.send(job).unwrap();
            events.push(e);
        }
        // Sent during the last call: still in the queue when the loop ends.
        let (job, late) = asks[0].job();
        events.push(late);
        let sender = jobs.clone();
        d.at(at, move || sender.send(job).unwrap());
        let is_lost = |e: &GenerateError| Some(format!("gone, says {e}"));
        let ended = d.serve_until(rx, Policy::default(), &is_lost);
        let why = ended.unwrap_err();
        assert!(
            why.contains(&format!("call {at} was made to fail")),
            "{why}"
        );
        assert_eq!(d.calls.borrow().len(), at + 1, "a call after the loss");
        for e in &mut events {
            let got = drain(e);
            let last = got.last();
            assert!(
                matches!(last, Some(Event::Failed(_) | Event::End(_))),
                "{got:?}"
            );
        }
        assert!(
            jobs.send(asks[0].job().0).is_err(),
            "nobody is left to serve"
        );
    }
    assert_eq!(kinds, [true; 3], "a call of each kind failed first");

    // The control: the same failures, each its own call's.
    let mut d = Script::new(3, 8, &[64], 64);
    d.fail = (12..1000).collect();
    let got = serve(&d, &asks, Policy::default());
    assert!(d.calls.borrow().len() > 13, "it went on");
    assert!(got
        .iter()
        .all(|g| matches!(g.last(), Some(Event::Failed(_) | Event::End(_)))));
}

/// Rules of threes: a token below 20, one below 40 and one above; the end only between two threes.
fn threes() -> Rules {
    let env = llguidance::toktrie::ApproximateTokEnv::single_byte_env();
    let of = "start: (<[0-19]> <[20-39]> <[40-59]>)*";
    Rules::of(of, &env, vec![STOP])
}

/// A turn after a reply whose drafts were refused goes on from all of it but its last chunk: what was drafted
/// after a refused token is not taken for a part of what the slot holds.
#[test]
fn a_slot_holds_a_reply_held_to_rules_and_nothing_else() {
    let mut d = Script::new(2, 8, &[256], 256);
    (d.block, d.keeps) = (4, true);
    let first = ask(3, 20, 40);
    let (tx, jobs) = mpsc::channel();
    let (mut job, mut rx) = first.job();
    // It has no end id, so the reply is as long as was asked.
    (job.rules, job.stops) = (Some(threes()), Vec::new());
    tx.send(job).unwrap();
    // Another request keeps the engine at work until the conversation goes on, the reply being whole.
    let (mut other, _other) = ask(6, 8, 200).job();
    other.stops.clear();
    tx.send(other).unwrap();
    let (tx, asked) = (Cell::new(Some(tx)), first.prompt.clone());
    // Its client stays for it.
    let (mut prompt, mut waits) = (asked, Vec::new());
    let goes_on = std::rc::Rc::new(RefCell::new(move || {
        for e in drain(&mut rx) {
            match e {
                Event::Token(t) => prompt.push(t),
                _ => {
                    assert_eq!(prompt.len(), 60);
                    prompt.extend([1, 2, 3]);
                    let next = Ask {
                        prompt: prompt.clone(),
                        ..ask(9, 1, 5)
                    };
                    let (job, its) = next.job();
                    tx.take().unwrap().send(job).unwrap();
                    waits.push(its);
                }
            }
        }
    }));
    for call in 0..200 {
        let goes_on = goes_on.clone();
        d.at(call, move || goes_on.borrow_mut()());
    }
    d.serve_until(jobs, Policy::default(), &|_| None).unwrap();
    assert!(d.again.get() > 10);
    let calls = d.calls.borrow();
    let back = calls.iter().find_map(|c| match c {
        Call::Reload { at, .. } => Some(*at),
        _ => None,
    });
    // The last token said was not fed: 59 are held.
    assert_eq!(back, Some(56));
}

/// Replies held to rules: threes of a token below 20, one below 40 and one above, a reply ending only
/// between two threes. Each is what its request gets alone by those rules written out here: where one of
/// several drafted tokens is refused, what was drafted after it is not in the reply, nor in the cache.
#[test]
fn a_reply_held_to_rules_goes_on_only_as_they_allow() {
    let allowed = |i: usize, t: usize| t / 20 == i % 3 && (t != STOP as usize || i % 3 == 0);
    let by_hand = |a: &Ask, max_len: usize| {
        let mut rows: Vec<i32> = a.prompt.iter().map(|&t| t as i32).collect();
        let mut draws = Draws::new(match a.sampler {
            Sampler::Sample { seed, .. } => seed,
            Sampler::Greedy => 0,
        });
        let mut events = Vec::new();
        while events.len() < a.max_tokens && rows.len() <= max_len {
            let i = events.len();
            let mut pick = Pick {
                sampler: &a.sampler,
                draws: &mut draws,
            };
            let mut t = next_token(&rows, &mut pick);
            if !allowed(i, t as usize) {
                t = among(&rows, &|t| allowed(i, t), &mut pick);
            }
            if t as u32 == STOP {
                events.push(Event::End(Finish::Stop));
                return events;
            }
            events.push(Event::Token(t as u32));
            rows.push(t);
        }
        events.push(Event::End(Finish::Length));
        events
    };
    for slots in 1..=3 {
        for block in [1, 4] {
            for (in_place, pipeline, keeps) in [
                (false, false, false),
                (false, false, true),
                (true, false, false),
                (true, true, false),
            ] {
                // A draft that is dropped has drawn: only greedy replies are the same with drafts as without.
                let asks = mixed_asks()
                    .into_iter()
                    .chain((1..=9).map(|i| ask(3 * i, 9, 40)));
                let asks: Vec<Ask> = asks
                    .filter(|a| block == 1 || matches!(a.sampler, Sampler::Greedy))
                    .collect();
                let mut d = Script::new(slots, 8, &[128], 128);
                (d.block, d.in_place, d.keeps) = (block, in_place, keeps);
                d.under_way = pipeline.then(|| RefCell::new(None));
                let (tx, jobs) = mpsc::channel();
                let mut replies = Vec::new();
                // Twice, half of them held to nothing: the others beside them, and those that go on from
                // what a slot holds, get what they get alone.
                for (i, a) in asks.iter().chain(&asks).enumerate() {
                    let (mut job, rx) = a.job();
                    let held = i % 2 == 0;
                    job.rules = held.then(threes);
                    tx.send(job).unwrap();
                    replies.push((a, held, rx));
                }
                drop(tx);
                d.serve(jobs, Policy::default());
                let of = format!(
                    "{slots} slots, {block} tokens, in place {in_place}, {pipeline}, {keeps}"
                );
                for (a, held, mut rx) in replies {
                    let want = match held {
                        true => by_hand(a, d.max_len()),
                        false => alone(a, d.max_len()),
                    };
                    assert_eq!(drain(&mut rx), want, "{of}: held {held}, {a:?}");
                }
                assert!(d.again.get() > 50, "{of}: {}", d.again.get());
            }
        }
    }
}

/// Random traffic: arrivals and departures during any call, any number of slots, chunk sizes, shares
/// and staging caches. Every reply is the one its request gets alone, or a beginning of it where
/// the client left; the calls keep the policy's bounds.
#[test]
fn random_traffic_gets_the_replies_each_request_gets_alone() {
    let mut state = 12_345u64;
    let mut rand = move |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % n
    };
    let (mut whole, mut left, mut parked) = (0, 0, 0);
    for round in 0..600 {
        let slots = 1 + rand(5);
        let chunk = [4, 8, 32][rand(3)];
        let stagings = [&[128][..], &[128, 32], &[128, 128], &[32, 128, 64]][rand(4)];
        let share = [0.0, 0.3, 0.5, 0.9][rand(4)];
        let mut d = Script::new(slots, chunk, stagings, 128);
        // In half the rounds prompts are often one another's beginnings, and go on from them; in half
        // of those, from what the slots hold as well.
        d.resumes = round % 2 == 0;
        d.keeps = round % 4 == 0;
        d.in_place = round % 3 == 0;
        d.parks = d.keeps && !d.in_place && stagings.len() == 1;
        parked += usize::from(d.parks);
        let (tx, jobs) = mpsc::channel();
        // A request arrives during a call that is sure to be made: one of the chunks of those before
        // it that do not leave.
        let mut sure = 0;
        let mut asked = Vec::new();
        for i in 0..1 + rand(12) {
            let seeds = if d.resumes { 3 } else { 1 << 20 };
            let a = ask(rand(seeds) as u32, 1 + rand(128), 1 + rand(60));
            let (job, rx) = a.job();
            let rx = std::rc::Rc::new(RefCell::new(Some(rx)));
            let got = std::rc::Rc::new(RefCell::new(Vec::new()));
            let tx = tx.clone();
            if i == 0 {
                tx.send(job).unwrap();
            } else {
                d.at(rand(sure), move || tx.send(job).unwrap());
            }
            let leaves = i > 0 && rand(3) == 0;
            if leaves {
                // It may come after the reply's end: then the reply is whole.
                let (rx, got) = (rx.clone(), got.clone());
                d.at(rand(60), move || {
                    let mut rx = rx.take().unwrap();
                    got.replace(drain(&mut rx));
                });
            } else {
                sure += match d.resumes {
                    true => 1,
                    false => a.prompt.len().div_ceil(chunk),
                };
            }
            asked.push((a, rx, got, leaves));
        }
        drop(tx);
        let policy = Policy::new(share).unwrap();
        run_by(&d, jobs, policy, &|| d.clock.get(), &|_| None).unwrap();
        for (a, rx, got, leaves) in asked {
            let want = alone(&a, 128);
            if let Some(mut rx) = rx.take() {
                assert_eq!(drain(&mut rx), want, "round {round}: {a:?}");
                whole += 1;
            } else {
                let got = got.borrow();
                assert!(leaves && want.starts_with(&got), "round {round}: {a:?}");
                left += usize::from(got.len() < want.len());
            }
        }
        let (chunks, steps) = waits(&d.calls.take());
        assert!(chunks <= 1, "round {round}: a stall of {chunks} chunks");
        // Between two chunks of a prompt every cache prompts are read into has at most one turn.
        // One that is set aside waits for others' as well.
        if d.parks {
            continue;
        }
        let owed = (RELOAD + CHUNK + COMMIT).mul_f64(share / (1.0 - share));
        let a_turn = (owed.as_nanos().div_ceil(STEP.as_nanos()) as usize).max(1);
        let caches = if d.in_place { slots } else { stagings.len() };
        let most = a_turn * caches;
        assert!(steps <= most, "round {round}: {steps} steps, not {most}");
    }
    assert!(
        whole > 1600 && left > 200,
        "{whole} whole, {left} cut short"
    );
    assert!(parked > 10, "{parked} rounds");
}
