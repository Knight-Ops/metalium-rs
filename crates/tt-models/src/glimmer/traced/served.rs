//! A [`Traced`] model as a [`TracedDecoder`] whose prompts are read into its staging cache.

use std::ops::Range;

use super::{Pick, Traced};
use crate::generate::{GenerateError, Prompted, Staging, TracedBackend, TracedDecoder};

impl<B: TracedBackend> TracedDecoder for Traced<'_, B> {
    fn slots(&self) -> usize {
        self.plan.slots
    }

    fn max_len(&self) -> usize {
        // A round's last draft has a row too.
        self.plan.max_len + 1 - self.step_rows()
    }

    fn chunk_rows(&self) -> usize {
        self.largest()
    }

    fn staging(&self) -> Option<&dyn Staging> {
        Some(self)
    }

    fn resumes(&self, slot: usize, held: usize, common: usize) -> usize {
        self.resumes(slot, held, common)
    }

    fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        self.keep_on_host(bytes)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.recalls(prompt, common)
    }

    fn recall(&self, _slot: usize, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        self.recall(prompt, common)
    }

    fn read(
        &self,
        _slot: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        _go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        self.chunk(tokens, start, last).map(Prompted::All)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        if !self.plan.rounds.is_empty() {
            return self.round(self.step_rows(), tokens, positions, picks);
        }
        let next = self.step(tokens, positions, picks)?;
        Ok(next.into_iter().map(|t| vec![t]).collect())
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
}

impl<B: TracedBackend> Staging for Traced<'_, B> {
    fn resumes(&self, held: usize, common: usize) -> usize {
        // One slot's own cache is the staging cache, and its replies are written round the rings.
        match self.plan.slots {
            1 => 0,
            _ => self.resumes_staged(held, common),
        }
    }

    fn commit(&self, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.commit(slot, len)
    }

    fn reloads(&self) -> bool {
        self.plan.slots > 1
    }

    fn park(&self, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.park(slot, at)
    }

    fn reload(&self, slot: usize, held: usize, at: usize) -> Result<(), GenerateError> {
        self.reload(slot, held, at)
    }
}
