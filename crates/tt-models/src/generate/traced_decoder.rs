//! What a server drives a traced decoder by, whatever the model and the cards it is on
//! ([`TracedDecoder`]).
//!
//! | | [`TracedGenerator`] | [`TracedPipeline`] | [`Traced`] |
//! |---|---|---|---|
//! | Slots | One | Any number, a stage of each at once | Any number, all in one pass |
//! | A prompt is read into | Its slot | Its slot | A staging cache, then copied ([`Staging`]) |
//! | Given together, chunks | Make the next one's host rows meanwhile | Overlap on the cards | Gain nothing |
//! | A step gives a slot | A token | A token, or none yet, or a round's | A token, or a round's |
//! | Earlier prompts are kept | On the card, on the host | On the cards, on the host | On the host |

use std::ops::Range;

use super::sampler::{Draws, Sampler};
#[cfg(doc)]
use super::traced::TracedGenerator;
use super::GenerateError;
#[cfg(doc)]
use crate::glimmer::traced::Traced;
#[cfg(doc)]
use crate::pipeline::TracedPipeline;

/// How a sequence's next token is chosen: its sampler, and the draws it reads on.
pub type Pick<'a> = (&'a Sampler, &'a mut Draws);

/// What became of a prompt's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prompted<T> {
    /// All were read, and this came of them.
    All(T),
    /// The first so many were, whole chunks; nobody waits for the rest.
    Part(usize),
}

/// A decoder captured as traces that decodes a sequence in each of its slots. What a decoder has no
/// use for has a default that says so.
///
/// A slot, a position or a prompt that does not fit is refused, never a panic: they come from
/// requests.
pub trait TracedDecoder {
    /// Sequences decoded at once; at least 1.
    fn slots(&self) -> usize {
        1
    }

    /// Positions a slot holds: a prompt and its reply together fit in them.
    fn max_len(&self) -> usize;

    /// The most prompt tokens a chunk takes: a prompt is gone on from multiples of it.
    fn chunk_rows(&self) -> usize;

    /// The most prompt tokens worth giving [`Self::read`] at once, whole chunks: more than one where
    /// they gain by it, the fewer where replies are `decoding`, which wait for them all.
    /// `usize::MAX` is the whole prompt.
    fn turn_rows(&self, decoding: bool) -> usize {
        let _ = decoding;
        self.chunk_rows()
    }

    /// The staging cache prompts are read into, for a decoder that has one. `None`: each is read into
    /// the slot that decodes it, and a step writes to no slot without a pick.
    fn staging(&self) -> Option<&dyn Staging> {
        None
    }

    /// The position a prompt may be read on from that shares its first `common` tokens with the `held`
    /// that `slot` holds: a multiple of [`Self::chunk_rows`], at most `common`. 0 is always right.
    fn resumes(&self, slot: usize, held: usize, common: usize) -> usize {
        let _ = (slot, held, common);
        0
    }

    /// Keep the prompts read from here on beside the caches, as many as fit in `bytes` of each card:
    /// the positions there is room for, 0 where nothing is kept.
    fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let _ = bytes;
        Ok(0)
    }

    /// [`Self::keep_sequences`] in `bytes` of the host's memory, as well or instead.
    fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        let _ = bytes;
        Ok(0)
    }

    /// The furthest position, within its first `common` tokens, that `prompt` can be read on from by
    /// what is kept of earlier ones, once [`Self::recall`] has put it back.
    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let _ = (prompt, common);
        0
    }

    /// Put what [`Self::recalls`] found into `slot`, or into the staging cache of a decoder that has
    /// one, in place of what that held: the position to read on from. After an error, only from 0.
    fn recall(&self, slot: usize, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        let _ = (slot, prompt, common);
        Ok(0)
    }

    /// Read a prompt's `tokens` into `slot`, or into the staging cache of a decoder that has one, from
    /// position `start` on: 0, where the call before ended, or where one of [`Self::resumes`],
    /// [`Self::recall`] and [`Staging::resumes`] said. With `last` they are the prompt's last, and the
    /// token it chooses after them is returned. `go_on` is asked between two chunks of a call, and once
    /// it says no the rest are not read.
    fn read(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError>;

    /// Feed `tokens[s]` at `positions[s]` to every slot `s` that has a pick: the tokens after it in
    /// each, a draw a token. Of several the slot has been fed all but the last. Of none its pass is
    /// still under way, and the next step is given the same token for it again. What is said of a slot
    /// without a pick means nothing.
    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError>;

    /// The logits after the tokens `slot` was fed at `positions`, a row of the whole vocabulary each, in one
    /// read: positions of the slot's last step that gave tokens, or its prompt's last. They are the model's
    /// own, whatever that step chose from: a short list of candidates is never what comes back.
    fn logits_after(
        &self,
        slot: usize,
        positions: Range<usize>,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let _ = (slot, positions);
        Err(GenerateError::Refused(
            "this model's decoder gives no logits".into(),
        ))
    }

    /// Another token than the one chosen after the token `slot` was fed at `position`, by `pick` from
    /// those `allowed`: a position of the slot's last step that gave tokens, or its prompt's last. The
    /// next step is given it at `position + 1`.
    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        let _ = (slot, position, allowed, pick);
        Err(GenerateError::Refused(
            "this model's decoder cannot choose again among some tokens".into(),
        ))
    }

    /// Sampled picks replay their captured choices (the default), or run them eagerly: for gates that
    /// compare the two. Nothing for a decoder that captures none.
    fn set_sampler_capture(&self, on: bool) {
        let _ = on;
    }

    /// `steps` greedy tokens after `prompt` by the decoder's own loop, which a gate holds a server's
    /// replies to. `None` for a decoder without one.
    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        let _ = (prompt, steps);
        None
    }
}

/// The cache of one sequence that a [`TracedDecoder`] reads prompts into, beside its slots' own.
pub trait Staging {
    /// [`TracedDecoder::resumes`] for a prompt that shares its first `common` tokens with the `held`
    /// the staging cache holds.
    fn resumes(&self, held: usize, common: usize) -> usize;

    /// Make the staging cache's prompt, of `len` tokens, `slot`'s sequence, whatever that held.
    fn commit(&self, slot: usize, len: usize) -> Result<(), GenerateError>;

    /// Whether a slot's sequence can come back ([`Self::reload`]). Not of one slot, whose cache is the
    /// staging cache.
    fn reloads(&self) -> bool;

    /// [`Self::commit`] of the first `at` tokens of a prompt that is not at its end, set aside in
    /// `slot` while another is read.
    fn park(&self, slot: usize, at: usize) -> Result<(), GenerateError>;

    /// Copy `slot`'s sequence of `held` tokens back for a prompt that is read on from `at`, which
    /// [`TracedDecoder::resumes`] gave.
    fn reload(&self, slot: usize, held: usize, at: usize) -> Result<(), GenerateError>;
}

/// The token, the position and the pick of a step of a decoder of one slot.
pub(crate) fn only_slot<'a, 'p>(
    tokens: &[i32],
    positions: &[usize],
    picks: &'a mut [Option<Pick<'p>>],
) -> Result<(i32, usize, &'a mut Pick<'p>), GenerateError> {
    match (tokens, positions, picks) {
        (&[token], &[position], [Some(pick)]) => Ok((token, position, pick)),
        _ => Err(GenerateError::Refused("a step of no sequence".into())),
    }
}
