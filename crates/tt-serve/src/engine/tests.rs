//! A generator of one sequence behind the scheduler: whole replies, over a decoder whose state every
//! token moves (a recurrence), so that a prompt read on from the wrong place gives another reply.

use std::cell::RefCell;

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use super::*;

const CHUNK: usize = 4;
const STOP: i32 = 0;

/// The state after `tokens`, from the state before them.
fn after(state: u64, tokens: &[i32]) -> u64 {
    tokens.iter().fold(state, |h, &t| {
        (h ^ (t as u64 + 1))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29)
    })
}

/// The token a state chooses: never [`STOP`], but every 97th.
fn chosen(state: u64) -> i32 {
    (state % 97) as i32
}

#[derive(Default)]
struct Recurrent {
    turn_rows: Option<usize>,
    /// The state, and the position it is at.
    now: RefCell<(u64, usize)>,
    /// The states kept at the last prompt's boundaries.
    kept: RefCell<Vec<(u64, usize)>>,
    /// Every call: its position and tokens.
    calls: RefCell<Vec<(usize, usize)>>,
    /// A wrong decoder: it reads on from the state as it stands, the last reply in it.
    forgets_to_restore: bool,
}

impl TracedDecoder for Recurrent {
    fn max_len(&self) -> usize {
        64
    }
    fn chunk_rows(&self) -> usize {
        CHUNK
    }
    fn turn_rows(&self, _: bool) -> usize {
        self.turn_rows.unwrap_or(CHUNK)
    }
    fn resumes(&self, _: usize, _: usize, common: usize) -> usize {
        let kept = self.kept.borrow();
        let at = kept.iter().map(|k| k.1).filter(|&at| at <= common);
        at.max().unwrap_or(0)
    }
    fn read(
        &self,
        _: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        _: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        self.calls.borrow_mut().push((start, tokens.len()));
        assert!(tokens.len() <= self.turn_rows(false) && start % CHUNK == 0);
        let (mut now, mut kept) = (self.now.borrow_mut(), self.kept.borrow_mut());
        kept.retain(|k| k.1 <= start);
        if start == 0 {
            *now = (0, 0);
        } else if now.1 != start && !self.forgets_to_restore {
            *now = *kept.iter().find(|k| k.1 == start).expect("a kept state");
        }
        for chunk in tokens.chunks(CHUNK) {
            *now = (after(now.0, chunk), now.1 + chunk.len());
            if chunk.len() == CHUNK {
                kept.push(*now);
            }
        }
        now.1 = start + tokens.len();
        Ok(Prompted::All(last.map(|_| chosen(now.0))))
    }
    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        _: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let (token, position) = (tokens[0], positions[0]);
        self.calls.borrow_mut().push((position, 1));
        let mut now = self.now.borrow_mut();
        assert_eq!(now.1, position, "a token fed out of its place");
        assert!(position < self.max_len(), "fed past the cache");
        *now = (after(now.0, &[token]), position + 1);
        Ok(vec![vec![chosen(now.0)]])
    }
}

/// The reply `prompt` gets, by the recurrence alone.
fn alone(prompt: &[i32], max_tokens: usize) -> Vec<i32> {
    let mut state = after(0, prompt);
    let mut out = Vec::new();
    while out.len() < max_tokens && chosen(state) != STOP {
        out.push(chosen(state));
        state = after(state, &out[out.len() - 1..]);
    }
    out
}

fn job(prompt: &[i32], max_tokens: usize) -> (Job, UnboundedReceiver<Event>) {
    let (events, rx) = unbounded_channel();
    let job = Job {
        prompt: prompt.iter().map(|&t| t as u32).collect(),
        max_tokens,
        sampler: Sampler::Greedy,
        stops: vec![STOP as u32],
        of_logits: Default::default(),
        rules: None,
        cached: Default::default(),
        events,
    };
    (job, rx)
}

/// Each of `prompts` asked in turn: the replies' tokens, and how each ended.
fn ask(d: &Recurrent, prompts: &[Vec<i32>], max_tokens: usize) -> Vec<(Vec<i32>, Finish)> {
    let (tx, jobs) = mpsc::channel();
    let replies: Vec<_> = (prompts.iter())
        .map(|p| {
            let (job, rx) = job(p, max_tokens);
            tx.send(job).unwrap();
            rx
        })
        .collect();
    drop(tx);
    run(d, jobs, Policy::default(), &|_| None).unwrap();
    let read = |mut rx: UnboundedReceiver<Event>| {
        let mut tokens = Vec::new();
        loop {
            match rx.try_recv().expect("a reply's end") {
                Event::Token(t) => tokens.push(t as i32),
                Event::End(finish) => return (tokens, finish),
                Event::Failed(e) => panic!("{e}"),
                Event::Likely(l) => panic!("{l:?}, and nobody asked"),
            }
        }
    };
    replies.into_iter().map(read).collect()
}

/// A conversation of three turns, each prompt the one before, its reply and a new message; then
/// another conversation; then the first again.
fn turns() -> Vec<Vec<i32>> {
    let first: Vec<i32> = (1..=18).collect();
    let mut prompts = vec![first.clone()];
    for message in [[31, 32], [41, 42]] {
        let last = prompts.last().unwrap();
        prompts.push([&last[..], &alone(last, 5), &message].concat());
    }
    prompts.push((50..=70).collect());
    prompts.push(first);
    prompts
}

#[test]
fn a_conversation_s_next_turn_reads_only_what_is_new_and_replies_as_the_whole_prompt_does() {
    for turn_rows in [None, Some(2 * CHUNK), Some(usize::MAX)] {
        let d = Recurrent {
            turn_rows,
            ..Default::default()
        };
        let prompts = turns();
        for (p, (got, _)) in prompts.iter().zip(ask(&d, &prompts, 5)) {
            assert_eq!(got, alone(p, 5), "turns of {turn_rows:?}: {p:?}");
        }
        // Each prompt's first call: 18, 25 and 32 tokens long, the first two boundaries at 16 and 24.
        let calls = d.calls.borrow();
        let mut starts = Vec::new();
        let mut fed = 0;
        for &(at, n) in calls.iter() {
            // A prompt's first call is where the position does not follow the call before.
            if at != fed || at == 0 {
                starts.push(at);
            }
            fed = at + n;
        }
        assert_eq!(
            starts,
            [0, 16, 24, 0, 0],
            "turns of {turn_rows:?}: {calls:?}"
        );
    }
}

/// The control: a decoder that does not put its state back replies otherwise.
#[test]
fn a_state_not_put_back_changes_the_reply() {
    let d = Recurrent {
        forgets_to_restore: true,
        ..Default::default()
    };
    let prompts = turns();
    let got = ask(&d, &prompts[..2], 5);
    assert_eq!(got[0].0, alone(&prompts[0], 5));
    assert_ne!(got[1].0, alone(&prompts[1], 5));
}

#[test]
fn the_cache_s_end_ends_a_reply() {
    // 64 positions, a prompt of 62: tokens at positions 62 and 63 (fed) and 64 (not fed).
    assert_eq!(room(62, 64), 3);
    let prompt: Vec<i32> = (1..=62).collect();
    let want = alone(&prompt, 3);
    assert_eq!(want.len(), 3, "no end id among them");
    assert_eq!(
        ask(&Recurrent::default(), &[prompt], 100),
        [(want, Finish::Length)]
    );
}

#[test]
fn an_end_id_ends_a_reply_and_is_not_sent() {
    let prompt = (1..200)
        .map(|t| vec![t, t])
        .find(|p| (1..8).contains(&alone(p, 8).len()))
        .expect("a prompt whose reply ends itself");
    let want = alone(&prompt, 8);
    assert_eq!(
        ask(&Recurrent::default(), &[prompt], 100),
        [(want, Finish::Stop)]
    );
}

#[test]
fn a_prompt_that_does_not_fit_is_refused_by_name() {
    let d = Recurrent::default();
    let (tx, jobs) = mpsc::channel();
    let (job, mut rx) = job(&[1; 65], 10);
    tx.send(job).unwrap();
    drop(tx);
    run(&d, jobs, Policy::default(), &|_| None).unwrap();
    match rx.try_recv() {
        Ok(Event::Failed(e)) => assert!(e.contains("65 tokens"), "{e}"),
        other => panic!("{other:?}"),
    }
    assert!(d.calls.borrow().is_empty());
}

/// A decoder of so many slots, with a staging cache or without, that notes what its staging cache is asked.
struct Shaped {
    slots: usize,
    staged: bool,
    asked: RefCell<Vec<(&'static str, usize, usize)>>,
}

impl TracedDecoder for Shaped {
    fn slots(&self) -> usize {
        self.slots
    }
    fn max_len(&self) -> usize {
        64
    }
    fn chunk_rows(&self) -> usize {
        CHUNK
    }
    fn staging(&self) -> Option<&dyn Staging> {
        self.staged.then_some(self)
    }
    fn resumes(&self, slot: usize, _: usize, _: usize) -> usize {
        10 + slot
    }
    fn read(
        &self,
        _: usize,
        _: &[i32],
        _: usize,
        _: Option<Pick<'_>>,
        _: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        Ok(Prompted::All(None))
    }
    fn step(
        &self,
        _: &[i32],
        _: &[usize],
        _: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        Ok(Vec::new())
    }
}

impl Staging for Shaped {
    fn resumes(&self, _: usize, _: usize) -> usize {
        99
    }
    fn commit(&self, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.asked.borrow_mut().push(("commit", slot, len));
        Ok(())
    }
    fn reloads(&self) -> bool {
        self.slots > 1
    }
    fn park(&self, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.asked.borrow_mut().push(("park", slot, at));
        Ok(())
    }
    fn reload(&self, slot: usize, _: usize, at: usize) -> Result<(), GenerateError> {
        self.asked.borrow_mut().push(("reload", slot, at));
        Ok(())
    }
}

/// What the scheduler is told of a decoder with a staging cache and of one without, of one slot and of two.
#[test]
fn a_decoder_is_served_by_the_staging_cache_it_has() {
    for (slots, staged, in_place, reloads) in [
        (1, false, false, false),
        (2, false, true, false),
        (1, true, false, false),
        (2, true, false, true),
    ] {
        let of = Shaped {
            slots,
            staged,
            asked: RefCell::default(),
        };
        let d = Served(&of);
        let said = (d.in_place(), d.parks(), d.keeps_slots());
        assert_eq!(said, (in_place, reloads, reloads), "{slots} {staged}");
        assert_eq!(SlotDecoder::resumes(&d, 9, 9), if staged { 99 } else { 10 });
        assert_eq!(d.resumes_slot(1, 9, 9), 11);
        d.commit(0, 1, 7).unwrap();
        assert_eq!(d.reload(1, 9, 0, 8).is_ok(), reloads);
        if reloads {
            d.park(0, 1, 4).unwrap();
        }
        let asked: &[_] = match (staged, reloads) {
            (false, _) => &[],
            (true, false) => &[("commit", 1, 7)],
            (true, true) => &[("commit", 1, 7), ("reload", 1, 8), ("park", 1, 4)],
        };
        assert_eq!(*of.asked.borrow(), asked);
    }
}
