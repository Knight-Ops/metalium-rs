//! Which request gets a free slot and a staging cache next, and what of its prompt is there already.

use std::sync::atomic::Ordering;

use super::request::{Prefill, Request};
use super::{Scheduler, SlotDecoder, SHORTER};

/// Who may have the staging cache next ([`Scheduler::choose`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    /// The prompt that has it.
    Reading,
    /// By place in [`Scheduler::parked`].
    Parked(usize),
    /// By place in [`Scheduler::waiting`].
    Waiting(usize),
}

/// One that may have the staging cache next.
struct Candidate {
    who: Who,
    order: u64,
    /// Prompt tokens it has left to read.
    left: usize,
    /// [`Request::patience`], all it has left to read where that is not known yet.
    patience: usize,
}

impl Candidate {
    fn new(who: Who, r: &Request, left: usize) -> Self {
        Candidate {
            who,
            order: r.order,
            left,
            patience: r.patience.unwrap_or(left),
        }
    }

    /// Whether it would go ahead of `o`: of the one being read, and of those here before it.
    fn passes(&self, o: &Candidate) -> bool {
        let before = o.who == Who::Reading || (self.who != Who::Reading && o.order < self.order);
        self.who != o.who && before
    }
}

impl<D: SlotDecoder + ?Sized> Scheduler<'_, D> {
    fn is_free(&self, slot: usize) -> bool {
        let mut prefills = self.prefills.iter().flatten().chain(&self.parked);
        self.live[slot].is_none() && prefills.all(|p| p.slot != slot)
    }

    /// The free slot unused longest.
    fn free_slot(&self) -> Option<usize> {
        let free = (0..self.live.len()).filter(|&s| self.is_free(s));
        free.min_by_key(|&s| self.used[s])
    }

    /// Where `prompt` may start in a cache that holds `held`, a staging cache or `slot`. At least its
    /// last token is left to read: the reply's first is chosen after it.
    fn start(&self, held: &[i32], slot: Option<usize>, prompt: &[i32]) -> usize {
        let common = prompt.iter().zip(held).take_while(|(a, b)| a == b).count();
        let common = common.min(prompt.len() - 1);
        let at = match slot {
            None => self.decoder.resumes(held.len(), common),
            Some(slot) => self.decoder.resumes_slot(slot, held.len(), common),
        };
        assert!(
            at <= common && at % self.decoder.chunk_rows() == 0,
            "a prompt sharing {common} tokens resumed at {at}"
        );
        at
    }

    /// Give waiting requests, in order, the free slots and staging caches: each the staging cache it
    /// has least left to read in, of those the smallest that holds its prompt; and what a slot holds
    /// copied there, where that leaves it less.
    pub(super) fn admit(&mut self) {
        if self.decoder.in_place() {
            return self.admit_in_place();
        }
        if self.decoder.parks() {
            return self.admit_shorter_first();
        }
        let mut i = 0;
        while let Some(Request { prompt, .. }) = self.waiting.get(i) {
            let Some(slot) = self.free_slot() else {
                return;
            };
            let n = prompt.len();
            let free = (0..self.prefills.len()).filter(|&s| self.prefills[s].is_none());
            let Some((at, staging)) = free
                .filter(|&s| self.decoder.staging_len(s) >= n)
                .map(|s| (self.start(&self.held[s], None, prompt), s))
                .min_by_key(|&(at, s)| (n - at, self.decoder.staging_len(s)))
            else {
                i += 1;
                continue;
            };
            let Some(request) = self.waiting.remove(i) else {
                return;
            };
            self.begin(request, staging, slot, at);
        }
    }

    /// The slot that leaves `prompt` least to read in `staging`, where that is less than from `at` on: where
    /// it starts there, whether the slot is free, and which.
    fn best_slot(&self, prompt: &[i32], staging: usize, at: usize) -> Option<(usize, bool, usize)> {
        let room = self.decoder.staging_len(staging);
        (0..self.kept.len())
            .filter(|&s| self.kept[s].len() <= room)
            .map(|s| {
                let there = self.start(&self.kept[s], Some(s), prompt);
                (there, self.is_free(s), s)
            })
            .max_by_key(|&(at, free, s)| (at, free, std::cmp::Reverse(s)))
            .filter(|&(there, ..)| there > at)
    }

    /// `request` given `staging`, where it can start at `at`, and `slot`, or the one it goes on from.
    fn begin(&mut self, request: Request, staging: usize, mut slot: usize, mut at: usize) {
        let prompt = &request.prompt;
        if let Some((there, free, from)) = self.best_slot(prompt, staging, at) {
            at = if self.reload(from, staging, there) {
                there
            } else {
                0
            };
            if free {
                slot = from;
            }
        }
        if self.decoder.recalls(prompt, prompt.len() - 1) > at {
            at = self.recall(staging, prompt);
        }
        request.cached.store(at, Ordering::Relaxed);
        self.prefills[staging] = Some(Prefill { request, slot, at });
    }

    /// Who has the one staging cache next, those it goes ahead of charged for it. Everyone it could be,
    /// with what is left to read; a prompt being read goes on unless another may go ahead of it.
    fn choose(&mut self) -> Option<Who> {
        let mut all: Vec<Candidate> = Vec::new();
        let reading = self.prefills[0].as_ref();
        all.extend(reading.map(|p| Candidate::new(Who::Reading, &p.request, p.left())));
        let parked = self.parked.iter().enumerate();
        all.extend(parked.map(|(i, p)| Candidate::new(Who::Parked(i), &p.request, p.left())));
        if self.free_slot().is_some() {
            for (i, r) in self.waiting.iter().enumerate() {
                let at = self.start(&self.held[0], None, &r.prompt);
                let from = self.best_slot(&r.prompt, 0, at).map_or(at, |f| f.0);
                let at = from.max(self.decoder.recalls(&r.prompt, r.prompt.len() - 1));
                all.push(Candidate::new(Who::Waiting(i), r, r.prompt.len() - at));
            }
        }
        let may = |c: &&Candidate| {
            all.iter()
                .filter(|o| c.passes(o))
                .all(|o| c.left * SHORTER <= o.left && c.left <= o.patience)
        };
        let next = all.iter().filter(may).min_by_key(|c| (c.left, c.order))?;
        for o in all.iter().filter(|o| next.passes(o)) {
            let request = match o.who {
                Who::Reading => self.prefills[0].as_mut().map(|p| &mut p.request),
                Who::Parked(i) => self.parked.get_mut(i).map(|p| &mut p.request),
                Who::Waiting(i) => self.waiting.get_mut(i),
            };
            if let Some(r) = request {
                r.patience = Some(o.patience - next.left);
            }
        }
        Some(next.who)
    }

    /// [`Self::admit`] for a decoder that [parks](SlotDecoder::parks): the staging cache to whom
    /// [`Self::choose`] says, the prompt in it set aside first.
    fn admit_shorter_first(&mut self) {
        match self.choose() {
            None | Some(Who::Reading) => {}
            Some(Who::Parked(i)) => {
                self.park();
                // Those parked since are behind it.
                let mut p = self.parked.remove(i);
                // A failed step says nothing of what its slot holds.
                let there = self.kept[p.slot].len() >= p.at;
                if p.at > 0 && !(there && self.reload(p.slot, 0, p.at)) {
                    p.at = 0;
                }
                self.prefills[0] = Some(p);
            }
            Some(Who::Waiting(i)) => {
                self.park();
                let Some(slot) = self.free_slot() else {
                    return;
                };
                let Some(request) = self.waiting.remove(i) else {
                    return;
                };
                let at = self.start(&self.held[0], None, &request.prompt);
                self.begin(request, 0, slot, at);
            }
        }
    }

    /// The prompt in the staging cache, if there is one, set aside in its slot.
    fn park(&mut self) {
        let Some(p) = self.prefills[0].take() else {
            return;
        };
        let t0 = (self.now)();
        if p.at > 0 {
            self.kept[p.slot].clear();
            if let Err(e) = self.decoder.park(0, p.slot, p.at) {
                p.request.fail("setting the prompt aside", &e);
                return self.failed(&e);
            }
            self.kept[p.slot].extend(&p.request.prompt[..p.at]);
        }
        self.parked.push(p);
        if self.decoding() {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
    }

    /// [`Self::admit`] where a prompt is read into its slot: the free one that leaves it least to read, of
    /// those alike the one unused longest.
    fn admit_in_place(&mut self) {
        while let Some(Request { prompt, .. }) = self.waiting.front() {
            let free = (0..self.live.len()).filter(|&s| self.is_free(s));
            let best = free
                .map(|s| (self.start(&self.held[s], Some(s), prompt), s))
                .max_by_key(|&(at, s)| (at, std::cmp::Reverse((self.used[s], s))));
            let (Some((mut at, mut slot)), Some(longest)) = (best, self.free_slot()) else {
                return;
            };
            let Some(request) = self.waiting.pop_front() else {
                return;
            };
            let prompt = &request.prompt;
            if self.decoder.recalls(prompt, prompt.len() - 1) > at {
                slot = longest;
                at = self.recall(slot, prompt);
            }
            request.cached.store(at, Ordering::Relaxed);
            self.prefills[slot] = Some(Prefill { request, slot, at });
        }
    }

    /// `slot`'s sequence copied into `staging` for a prompt that starts at `at`. False where that
    /// failed: the staging cache then holds nothing known.
    fn reload(&mut self, slot: usize, staging: usize, at: usize) -> bool {
        let t0 = (self.now)();
        // Past `at` nothing says that the staging cache holds what the slot does; the one token more
        // says that it was written past it.
        let kept = &self.kept[slot];
        let held = kept[..kept.len().min(at + 1)].to_vec();
        self.held[staging].clear();
        match self.decoder.reload(slot, kept.len(), staging, at) {
            Ok(()) => self.held[staging] = held,
            // The prompt can still be read whole.
            Err(e) => {
                tracing::warn!("slot {slot} not gone on from: {e}");
                self.failed(&e);
            }
        }
        if self.decoding() {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
        !self.held[staging].is_empty()
    }

    /// What the decoder keeps of `prompt` put into `staging`: where it starts, 0 where that failed, the
    /// staging cache then holding nothing known.
    fn recall(&mut self, staging: usize, prompt: &[i32]) -> usize {
        let t0 = (self.now)();
        self.held[staging].clear();
        let at = match self.decoder.recall(staging, prompt, prompt.len() - 1) {
            Ok(at) => at,
            // The prompt can still be read whole.
            Err(e) => {
                tracing::warn!("an earlier prompt not gone on from: {e}");
                self.failed(&e);
                0
            }
        };
        self.held[staging].extend(&prompt[..at]);
        if self.decoding() {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
        at
    }
}
