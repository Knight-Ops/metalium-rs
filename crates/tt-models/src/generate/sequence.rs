//! The sequence in a decoder's caches as the host knows it ([`History`]), and the earlier ones kept
//! beside it ([`Earlier`]).

use std::cell::{Cell, RefCell, RefMut};

use burn_tt::{SharedStateTraces, TtDevice};

use super::kept::sequence;
#[cfg(doc)]
use super::kept::Kept;
use super::shapes::Shapes;
use super::trace_io::TracedBackend;
use super::traced::Key;
#[cfg(doc)]
use super::traced::TracedGenerator;
use super::GenerateError;
use crate::saved::{self, Of, PageShapes, Saved};

/// The tokens fed into a cache, and the round among them that is not settled yet.
#[derive(Default)]
pub(crate) struct History {
    /// The sequence's tokens as far as they were fed: what a pass's host rows are computed after.
    tokens: RefCell<Vec<i32>>,
    /// Where the last round's tokens begin, until they are settled.
    pending: Cell<Option<usize>>,
}

impl History {
    /// The sequence that `tokens`, fed from `start` on, are to make ([`sequence`] says what is
    /// refused). Until [`Self::is_now`] says that they were fed, it is the one before `start`.
    pub(crate) fn begin(
        &self,
        tokens: &[i32],
        start: usize,
        shapes: &Shapes,
    ) -> Result<Vec<i32>, GenerateError> {
        let mut fed = self.tokens.borrow_mut();
        let whole = sequence(&fed, tokens, start, shapes)?;
        fed.truncate(start);
        Ok(whole)
    }

    pub(crate) fn is_now(&self, whole: Vec<i32>) {
        *self.tokens.borrow_mut() = whole;
    }

    pub(crate) fn len(&self) -> usize {
        self.tokens.borrow().len()
    }

    /// The tokens before `position`, all there are from here on, for a pass there that needs each
    /// of them: refused where fewer were fed. The pass's own are the caller's to add.
    pub(crate) fn before(&self, position: usize) -> Result<RefMut<'_, Vec<i32>>, GenerateError> {
        let mut fed = self.tokens.borrow_mut();
        if fed.len() < position {
            return Err(GenerateError::Refused(format!(
                "a pass at position {position} after {} tokens, which needs every earlier one",
                fed.len()
            )));
        }
        fed.truncate(position);
        Ok(fed)
    }

    pub(crate) fn extend(&self, tokens: &[i32]) {
        self.tokens.borrow_mut().extend_from_slice(tokens);
    }

    /// A round's tokens lie from `at` on, not settled; `None`: there is no such round, or nothing is
    /// known of one.
    pub(crate) fn set_pending(&self, at: Option<usize>) {
        self.pending.set(at);
    }

    /// How many tokens of the pending round, one of `rows`, lie before `position`, the ones kept; 0
    /// without one.
    pub(crate) fn kept_before(&self, position: usize, rows: usize) -> Result<usize, GenerateError> {
        let Some(start) = self.pending.get() else {
            return Ok(0);
        };
        let kept = position.checked_sub(start).filter(|&k| k <= rows);
        kept.ok_or_else(|| {
            GenerateError::Refused(format!(
                "a pass at position {position} after a round of {rows} tokens from {start}"
            ))
        })
    }

    /// Before a step at `position`: how many tokens of the pending round, which is none from here on,
    /// are to be settled ([`Self::kept_before`]). `None` without one.
    pub(crate) fn settle(
        &self,
        position: usize,
        rows: usize,
    ) -> Result<Option<usize>, GenerateError> {
        let kept = self.kept_before(position, rows)?;
        Ok(self.pending.take().map(|_| kept))
    }
}

/// Earlier sequences kept beside the caches, on the cards and in the host's memory
/// ([`TracedGenerator::keep_sequences`], [`TracedGenerator::keep_on_host`]).
#[derive(Default)]
pub(crate) struct Earlier(RefCell<Saved>);

impl Earlier {
    /// Keep the prompts read from here on in `bytes` of each of `devices`, whose caches have the pages
    /// `pages`: the positions there is room for, 0 and nothing kept where that is less than one whole
    /// cache of `shapes`. What was kept on the cards is dropped.
    pub(crate) fn keep_on_cards<B: TracedBackend>(
        &self,
        shapes: &Shapes,
        pages: Vec<Option<PageShapes>>,
        devices: impl IntoIterator<Item = TtDevice>,
        bytes: u64,
    ) -> Result<usize, GenerateError> {
        let chunk = shapes.largest_chunk();
        let mut saved = self.0.borrow_mut();
        // Its room is part of `bytes`.
        saved.leave_card();
        let Some(room) = saved::room(&pages, bytes, shapes.max_len / chunk) else {
            return Ok(0);
        };
        let caches = pages.into_iter().flatten().zip(devices);
        let caches = caches
            .map(|(p, d)| p.make::<B>(room, &d))
            .collect::<Result<_, _>>()?;
        saved.keep_on_card(chunk, caches);
        Ok(room[0] * chunk)
    }

    /// [`Self::keep_on_cards`] in `bytes` of the host's memory for them all, the caches those of the
    /// sets `of`.
    pub(crate) fn keep_on_host(
        &self,
        shapes: &Shapes,
        pages: Vec<Option<PageShapes>>,
        bytes: u64,
        of: &[&SharedStateTraces<Key>],
    ) -> Result<usize, GenerateError> {
        let chunk = shapes.largest_chunk();
        let least = shapes.max_len / chunk;
        let mut saved = self.0.borrow_mut();
        Ok(saved.keep_on_host(chunk, pages, bytes, least, of)? * chunk)
    }

    /// The furthest position, within its first `common` tokens, that `prompt` can go on from.
    pub(crate) fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.0.borrow().furthest(prompt, common)
    }

    /// Put what is kept of `prompt` within its first `common` tokens into the caches `of` in place of
    /// what was `fed`: the position it goes on from. After an error, only from 0.
    pub(crate) fn recall(
        &self,
        prompt: &[i32],
        common: usize,
        fed: &History,
        of: &mut [Of<'_>],
    ) -> Result<usize, GenerateError> {
        let mut saved = self.0.borrow_mut();
        if saved.is_empty() {
            return Ok(0);
        }
        // Until it is there, nothing is known of the caches.
        let live = fed.tokens.take();
        let live = live.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let loaded = saved.load(prompt, common, live, of);
        match loaded {
            Ok(at) => fed.is_now(prompt[..at].to_vec()),
            Err(_) => of.iter_mut().for_each(|(_, kept)| kept.forget()),
        }
        loaded
    }

    /// Keep the sequence `fed` into the caches `of`, as far as it can be gone on from ([`Kept`]).
    pub(crate) fn save(&self, fed: &History, of: &mut [Of<'_>]) {
        self.0.borrow_mut().save(&fed.tokens.borrow(), of);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a round leaves is settled once, by how many of its tokens lie before the next pass.
    #[test]
    fn a_round_is_settled_once_by_the_tokens_kept_of_it() {
        let fed = History::default();
        assert!(matches!(fed.settle(7, 4), Ok(None)));
        fed.set_pending(Some(5));
        assert!(matches!(fed.kept_before(7, 4), Ok(2)));
        for outside in [4, 10] {
            assert!(fed.settle(outside, 4).is_err());
        }
        // A refusal settles nothing.
        assert!(matches!(fed.settle(9, 4), Ok(Some(4))));
        assert!(matches!(fed.settle(9, 4), Ok(None)));
    }

    /// Until a prompt's tokens are fed, the sequence is the one before them.
    #[test]
    fn a_sequence_is_the_one_before_a_prompt_until_that_is_fed() {
        let shapes = Shapes::new(64, &[8]);
        let fed = History::default();
        fed.is_now((0..16).collect());
        let whole = fed.begin(&[90, 91], 8, &shapes).unwrap();
        assert_eq!(whole[6..], [6, 7, 90, 91]);
        assert_eq!(fed.len(), 8);
        assert!(fed.before(9).is_err());
        fed.is_now(whole);
        fed.extend(&[92]);
        assert_eq!(fed.before(10).unwrap()[8..], [90, 91]);
        assert_eq!(fed.len(), 10);
    }
}
