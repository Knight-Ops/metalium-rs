//! A [`TracedPipeline`] as a [`TracedDecoder`], whose slots each have their prompts read into their own
//! caches.

use std::ops::Range;

use super::{ShardedDecoder, TracedPipeline};
use crate::generate::{only_slot, GenerateError, Pick, Prompted, TracedBackend, TracedDecoder};

/// The chunks of a prompt read in one turn beside replies: together they overlap on the cards, all but
/// the first's and the last's ends, and a reply waits for them all.
const TURN_CHUNKS: usize = 4;

impl<B: TracedBackend, M: ShardedDecoder<B>> TracedDecoder for TracedPipeline<'_, M, B> {
    fn slots(&self) -> usize {
        self.slots()
    }

    fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    fn chunk_rows(&self) -> usize {
        self.shapes.largest_chunk()
    }

    fn turn_rows(&self, decoding: bool) -> usize {
        // The chunks of one call overlap on the cards. With one slot no reply waits for them.
        match decoding && self.slots() > 1 {
            true => TURN_CHUNKS * self.shapes.largest_chunk(),
            false => usize::MAX,
        }
    }

    fn resumes(&self, slot: usize, _held: usize, common: usize) -> usize {
        self.resumes_slot(slot, common)
    }

    fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        self.keep_sequences(bytes)
    }

    fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        self.keep_on_host(bytes)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.recalls(prompt, common)
    }

    fn recall(&self, slot: usize, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        self.recall_slot(slot, prompt, common)
    }

    fn read(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        self.prefill_while(slot, tokens, start, last, go_on)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        if self.slots() == 1 {
            let (token, position, (sampler, draws)) = only_slot(tokens, positions, picks)?;
            let next = self.decode_token_with(token, position, sampler, draws)?;
            return Ok(vec![vec![next]]);
        }
        if tokens.len() != picks.len() || positions.len() != picks.len() {
            return Err(GenerateError::Refused(format!(
                "{} tokens at {} positions for {} picks",
                tokens.len(),
                positions.len(),
                picks.len()
            )));
        }
        // An idle slot is fed nothing: what it holds stays as it is.
        let fed = tokens.iter().zip(positions).zip(&*picks);
        let fed = fed.map(|((&token, &position), pick)| pick.as_ref().map(|_| (token, position)));
        self.step_slots(&fed.collect::<Vec<_>>(), picks)
    }

    fn logits_after(
        &self,
        slot: usize,
        positions: Range<usize>,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        self.logits_after(slot, positions)
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        (sampler, draws): Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.choose_again(slot, position, allowed, sampler, draws)
    }

    fn set_sampler_capture(&self, on: bool) {
        self.set_sampler_capture(on);
    }

    /// [`TracedPipeline::generate_tokens`], in slot 0.
    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        Some(self.generate_tokens(prompt, steps).map(|t| t.tokens))
    }
}
