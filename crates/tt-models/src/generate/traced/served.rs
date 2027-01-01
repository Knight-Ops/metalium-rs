//! A [`TracedGenerator`] as a [`TracedDecoder`] of one slot, whose cache prompts are read into.

use std::ops::Range;

use super::super::decoder::FixedShapeDecoder;
use super::super::shapes::check_slot;
use super::super::trace_io::TracedBackend;
use super::super::traced_decoder::{only_slot, Pick, Prompted, TracedDecoder};
use super::super::GenerateError;
use super::TracedGenerator;

impl<B: TracedBackend, M: FixedShapeDecoder<B>> TracedDecoder for TracedGenerator<'_, M, B> {
    fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    fn chunk_rows(&self) -> usize {
        self.shapes.largest_chunk()
    }

    fn turn_rows(&self, _decoding: bool) -> usize {
        // A chunk's host rows are made while the chunk before it runs, within one call.
        match self.model.host_rows() {
            0 => self.shapes.largest_chunk(),
            _ => usize::MAX,
        }
    }

    fn resumes(&self, slot: usize, _held: usize, common: usize) -> usize {
        match slot {
            0 => self.resumes(common),
            _ => 0,
        }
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
        check_slot(slot, 1)?;
        self.recall(prompt, common)
    }

    fn read(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        _go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        check_slot(slot, 1)?;
        self.prefill_on(tokens, start, last).map(Prompted::All)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let (token, position, (sampler, draws)) = only_slot(tokens, positions, picks)?;
        let next = self.decode_token_with(token, position, sampler, draws)?;
        Ok(vec![vec![next]])
    }

    fn logits_after(
        &self,
        slot: usize,
        positions: Range<usize>,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        check_slot(slot, 1)?;
        let rows = positions.map(|p| self.logits_after(p));
        rows.collect()
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        (sampler, draws): Pick<'_>,
    ) -> Result<i32, GenerateError> {
        check_slot(slot, 1)?;
        self.choose_again(position, allowed, sampler, draws)
    }

    fn set_sampler_capture(&self, on: bool) {
        self.set_sampler_capture(on);
    }

    /// [`TracedGenerator::generate_tokens`], greedy unless the generator was made with a sampler
    /// ([`TracedGenerator::with_sampler`]): then there is none.
    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        let greedy = !self.sampler.draws();
        greedy.then(|| self.generate_tokens(prompt, steps).map(|t| t.tokens))
    }
}
