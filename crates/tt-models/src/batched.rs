//! Batched decode: `n` sequences decoded together, a token of each a step, so each step reads the
//! weights once for all of them (`docs/plans/batched-decode.md`, roadmap W3).
//!
//! The sequences are the rows of the step's activations (`[n, 1, hidden]`), so every product sees
//! `m = n` and reads each weight tile once for the batch. Their caches are the blocks of one
//! batched cache ([`FixedShapeDecoder::new_batched_cache`]), and attention reads each sequence's
//! own block.
//!
//! This first form (the plan's P1) decodes every sequence at **one shared position**:
//! - the prompts have one length;
//! - the prompts are prefilled together, a chunk of each a replay (`[n, c]` tokens, the products
//!   on all `n c` rows together), each sequence's keys and values written into its own block of
//!   the batch's cache. Each sequence takes the chunks its batch-1 prefill would
//!   ([`crate::generate::schedule`]), so each row attends to what it would alone. A chunk too
//!   large for the batch ([`BATCHED_CHUNK_ROWS`], [`BATCHED_CHUNK_SCORES`]) prefills each prompt
//!   through a batch-1 [`TracedGenerator`]'s chunk traces instead, its cache then copied into its
//!   sequence's block;
//! - then each step is one replay for the batch.
//!
//! Per-sequence positions, a paged cache and slots that join and leave come after the plan's first
//! measurement.
//!
//! **Bit for bit, per sequence.** Each row of a batched step is the batch-1 step of its own
//! sequence, under the same contract. Every op keeps a row to itself, and attention reads only
//! its sequence's block (`step277_batched_decode`).

use std::time::Instant;

use burn::tensor::{DType, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, Tt, TtBackend, TtDevice, TtTensor};

use crate::generate::{
    argmax, check_request, chunk_inputs, float, greedy, index, input, padded, schedule,
    with_chunk_reuse, FixedShapeCache, FixedShapeDecoder, GenerateError, Generation, Key, Shapes,
    TracedBackend, TracedGenerator,
};

/// The most rows a chunk of every sequence's prompt takes, `n c` (`n` sequences of `c` tokens).
/// Measured on the 1.7B (W3, 2026-11-23, card 0, the performance contract, every tile): 4,096
/// rows (32 x 128) capture; 8,192 (32 x 256) do not, a unit's share of the trace's programs past
/// its program cache (programs that grow with rows, roadmap W7). It also bounds the activations'
/// GDDR (the `gate|up` output is 256 MB at 4,096 F32 rows).
pub const BATCHED_CHUNK_ROWS: usize = 4096;

/// The most attention scores a chunk of every sequence's prompt holds a key/value head, `n c len`
/// (`len` the positions it attends to): [`crate::generate::score_cap`]'s budget for one sequence,
/// so a batch's chunk never holds more than a batch-1 chunk may.
pub const BATCHED_CHUNK_SCORES: usize = 512 * 8192;

/// Whether `batch` sequences take their chunks of `c` tokens attending to `len` positions
/// together ([`BATCHED_CHUNK_ROWS`], [`BATCHED_CHUNK_SCORES`]). One sequence never does: its
/// chunks are the batch-1 generator's.
pub fn chunk_together(batch: usize, c: usize, len: usize) -> bool {
    batch > 1 && batch * c <= BATCHED_CHUNK_ROWS && batch * c * len <= BATCHED_CHUNK_SCORES
}

/// A decoder's step at each attended length and its prefill chunks, captured once for a batch of
/// `n` sequences over one batched cache on the card, beside a batch-1 [`TracedGenerator`] that
/// prefills a sequence whose chunks are too large to take together (and is each sequence's
/// reference): see the module documentation.
pub struct TracedBatch<'m, M: FixedShapeDecoder<B>, B: TracedBackend = Tt> {
    single: TracedGenerator<'m, M, B>,
    /// The batch's steps and chunks, over the batched cache.
    traces: SharedStateTraces<Key>,
    batch: usize,
    vocab: usize,
}

/// `n` prompts' rows (`[n, c]` ids, one row a sequence) as a chunk input.
fn rows<B: burn::tensor::backend::Backend>(
    n: usize,
    c: usize,
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(vec![0; n * c], [n, c]), device)
}

/// `n` token ids, one a sequence, as a `[n, 1]` step input.
fn column<B: burn::tensor::backend::Backend>(
    tokens: &[i32],
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [tokens.len(), 1]), device)
}

/// A state tensor as an eager device tensor (`TtBackend`, outside any fusion stream).
fn eager(t: &TtTensor) -> Tensor<TtBackend, 4> {
    Tensor::from_primitive(TensorPrimitive::Float(t.clone()))
}

fn native(t: Tensor<TtBackend, 4>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!("a cache is not quantised"),
    }
}

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedBatch<'m, M, B> {
    /// Capture `model`'s batch-1 chunks and steps ([`TracedGenerator::new`]), and its step at
    /// each length and its chunk of each key `shapes` names ([`chunk_together`]'s) for a batch of
    /// `batch` sequences over a batched cache on `device`, under the model's contract.
    pub fn new(
        model: &'m M,
        shapes: &Shapes,
        batch: usize,
        device: &TtDevice,
    ) -> Result<Self, GenerateError> {
        let _build = burn_tt::startup::span(burn_tt::startup::Stage::Build);
        if batch == 0 || batch > 32 {
            return Err(GenerateError::Refused(format!(
                "a batch of {batch}: one to 32 sequences, the rows of one tile row"
            )));
        }
        if model.host_rows() > 0 {
            return Err(GenerateError::Refused(format!(
                "{} takes host rows with its tokens (ADR 0007), which a batch's traces do not \
                 upload yet",
                std::any::type_name::<M>()
            )));
        }
        let single = TracedGenerator::new(model, shapes, device)?;
        let build = || Self::capture(model, single.shapes(), batch, device);
        let (traces, vocab) = match model.numerics() {
            Some(numerics) => burn_tt::with_numerics(numerics, build),
            None => build(),
        }?;
        Ok(Self {
            single,
            traces,
            batch,
            vocab,
        })
    }

    /// The chunk keys `(c, len)` a batch of `batch` takes together.
    fn chunk_keys(shapes: &Shapes, batch: usize) -> Vec<(usize, usize)> {
        shapes
            .chunk_keys()
            .into_iter()
            .filter(|&(c, len)| chunk_together(batch, c, len))
            .collect()
    }

    fn capture(
        model: &M,
        shapes: &Shapes,
        batch: usize,
        device: &TtDevice,
    ) -> Result<(SharedStateTraces<Key>, usize), GenerateError> {
        let mut cache = model.new_batched_cache(shapes.max_len, batch, device)?;
        if let Some(t) = cache
            .state()
            .iter()
            .find(|t| !matches!(t.dtype(), DType::F32 | DType::BF16))
        {
            return Err(GenerateError::Refused(format!(
                "a cache in {:?}: batched decode keeps an F32 or BF16 cache",
                t.dtype()
            )));
        }
        // An eager step of each length and chunk of each key first, as `TracedGenerator` does,
        // so what the model keeps between calls is in place before the captures. Without it the
        // first capture is slower (the batch-1 step 9.0 against 7.8 ms, W3 2026-11-21); one step
        // over a batched cache of the shortest length, or the state made of computed tensors, does
        // not recover it. An eager step writes its cache by value, so the batch's cache is held
        // twice while it runs (a batch of 16 at 4,096 positions is refused for room).
        let zeros = vec![0; batch];
        let mut vocab = 0;
        for &len in &shapes.steps {
            let (l, state) = model.step(column(&zeros, device), index(0, device), len, &cache);
            cache.set_state(state);
            vocab = l.dims()[1];
            let _ = l.into_data();
        }
        let chunks = Self::chunk_keys(shapes, batch);
        for &(c, len) in &chunks {
            let (l, state) = model.chunk(
                rows(batch, c, device),
                index(0, device),
                index(0, device),
                len,
                &cache,
            );
            cache.set_state(state);
            let _ = l.into_data();
        }
        let mut traces = SharedStateTraces::new(cache.state().into_iter().map(float).collect())?;
        traces.set_plan_scope({
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (
                std::any::type_name::<M>(),
                model as *const M as usize,
                batch,
            )
                .hash(&mut h);
            h.finish()
        });
        traces.set_plan_name(format!("{}, batch {batch}", std::any::type_name::<M>()));
        for &len in &shapes.steps {
            let tokens = column::<B>(&zeros, device);
            let position = index::<B>(0, device);
            let (tp, pp) = (input(&tokens), input(&position));
            traces.capture(Key::Step(len), &[&tp, &pp], || {
                let (y, state) = model.step(tokens.clone(), position.clone(), len, &cache);
                let next = greedy(y.clone());
                (
                    vec![float(y), B::int_native(next.into_primitive())],
                    state.into_iter().map(float).collect(),
                )
            })?;
        }
        // Each chunk writes every sequence's rows into its own block of the batch's cache: the
        // state the steps read, with no batch-1 cache between.
        with_chunk_reuse(device, || {
            for &(c, len) in &chunks {
                let tokens = rows::<B>(batch, c, device);
                let start = index::<B>(0, device);
                let last = index::<B>(0, device);
                let (tp, sp, lp) = (input(&tokens), input(&start), input(&last));
                traces.capture(Key::Chunk { c, len }, &[&tp, &sp, &lp], || {
                    let (y, state) =
                        model.chunk(tokens.clone(), start.clone(), last.clone(), len, &cache);
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })?;
            }
            Ok(())
        })?;
        Ok((traces, vocab))
    }

    /// The sequences a step decodes.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// The batch-1 generator that prefills each sequence: also each sequence's reference, its
    /// steps the batch-1 steps a batched step's rows equal.
    pub fn single(&self) -> &TracedGenerator<'m, M, B> {
        &self.single
    }

    pub fn shapes(&self) -> &Shapes {
        self.single.shapes()
    }

    /// Whether a batch's prompts of `len` tokens are prefilled together, a chunk of each a
    /// replay: every chunk of their schedule within [`chunk_together`]'s budget. Else
    /// [`Self::prefill`] prefills them one at a time.
    pub fn prefills_together(&self, len: usize) -> bool {
        let shapes = self.single.shapes();
        len > 0
            && schedule(len, &shapes.chunks).into_iter().all(|chunk| {
                self.traces
                    .get(Key::Chunk {
                        c: chunk.c,
                        len: shapes.chunk_len(chunk),
                    })
                    .is_some()
            })
    }

    fn check_prompts(&self, prompts: &[&[i32]]) -> Result<usize, GenerateError> {
        if prompts.len() != self.batch {
            return Err(GenerateError::Refused(format!(
                "{} prompts for a batch of {}",
                prompts.len(),
                self.batch
            )));
        }
        let len = prompts[0].len();
        if let Some(p) = prompts.iter().find(|p| p.len() != len) {
            return Err(GenerateError::Refused(format!(
                "prompts of {} and {len} tokens: a batch's sequences share one position",
                p.len()
            )));
        }
        check_request(prompts[0], 1, self.single.max_len())?;
        Ok(len)
    }

    /// Replay the batch's chunks of `prompts` (one length, [`Self::prefills_together`]) in
    /// order, reading back output `output` of the last.
    fn prefill_chunks(
        &self,
        prompts: &[&[i32]],
        output: usize,
    ) -> Result<OutputPayload, GenerateError> {
        let shapes = self.single.shapes();
        let chunks = schedule(prompts[0].len(), &shapes.chunks);
        let last = chunks.len() - 1;
        let mut out = None;
        for (i, chunk) in chunks.into_iter().enumerate() {
            let key = Key::Chunk {
                c: chunk.c,
                len: shapes.chunk_len(chunk),
            };
            let trace = self
                .traces
                .get(key)
                .ok_or_else(|| GenerateError::Refused(format!("no batched chunk for {key:?}")))?;
            let tokens = prompts
                .iter()
                .flat_map(|p| padded(p, chunk))
                .map(|t| t as u32)
                .collect();
            let wanted: &[usize] = if i == last { &[output] } else { &[] };
            out = trace
                .run_outputs(chunk_inputs(tokens, chunk), wanted)?
                .outputs
                .into_iter()
                .next();
        }
        out.ok_or_else(|| GenerateError::Refused("a batched prefill read nothing back".into()))
    }

    /// Prefill each of `prompts` (one a sequence, all one length: the batch's steps share a
    /// position) into its slot of the batch's cache, and return the logits after each: together,
    /// a chunk of every prompt a replay, where [`Self::prefills_together`]; else one at a time.
    pub fn prefill(&self, prompts: &[&[i32]]) -> Result<Vec<Vec<f32>>, GenerateError> {
        let len = self.check_prompts(prompts)?;
        if !self.prefills_together(len) {
            return self.prefill_each(prompts);
        }
        match self.prefill_chunks(prompts, 0)? {
            OutputPayload::F32(v) if v.len() == self.batch * self.vocab => {
                Ok(v.chunks(self.vocab).map(<[f32]>::to_vec).collect())
            }
            other => Err(GenerateError::Refused(format!(
                "a batched chunk's logits came back as {:?}",
                format!("{other:?}").chars().take(80).collect::<String>()
            ))),
        }
    }

    /// [`Self::prefill`] with each sequence's next token chosen greedily on the card where the
    /// prompts are prefilled together: only the `n` ids are read back.
    pub fn prefill_tokens(&self, prompts: &[&[i32]]) -> Result<Vec<i32>, GenerateError> {
        let len = self.check_prompts(prompts)?;
        if !self.prefills_together(len) {
            return Ok(self
                .prefill_each(prompts)?
                .iter()
                .map(|l| argmax(l) as i32)
                .collect());
        }
        match self.prefill_chunks(prompts, 1)? {
            OutputPayload::Bits(v) if v.len() == self.batch => {
                Ok(v.into_iter().map(|t| t as i32).collect())
            }
            other => Err(GenerateError::Refused(format!(
                "a batched chunk's tokens came back as {other:?}"
            ))),
        }
    }

    /// [`Self::prefill`] one sequence at a time, whatever the chunks: each prompt through the
    /// batch-1 generator's chunks, its cache then copied into its block of the batch's cache. What
    /// a chunk too large to take together falls back to, and the before of an A/B.
    #[doc(hidden)]
    pub fn prefill_each(&self, prompts: &[&[i32]]) -> Result<Vec<Vec<f32>>, GenerateError> {
        self.check_prompts(prompts)?;
        let mut out = Vec::with_capacity(self.batch);
        for (slot, prompt) in prompts.iter().enumerate() {
            out.push(self.single.prefill(prompt)?);
            // The batch-1 generator's cache (the prompt it prefilled last) is sequence `slot`'s
            // block: copied on the card into that block of the batch's cache, every other block
            // kept. Before, a row scatter into a copy of the whole batch's cache paid 48 copies of
            // it and 48 scatters a sequence (W3, profile `1795290202`) and held the cache twice.
            self.traces
                .write_state_block(slot, self.single.prefill_state())?;
        }
        Ok(out)
    }

    /// Sequences `a` and `b`'s caches swapped: each then decodes on the other's context, a
    /// generation wrong by construction (the negative control of the slots).
    #[doc(hidden)]
    pub fn swap_slots(&self, a: usize, b: usize) -> Result<(), GenerateError> {
        let values = self
            .traces
            .state()
            .iter()
            .map(|t| {
                let all = eager(t);
                let [_, c1, c2, c3] = all.dims();
                let at = |s: usize| [s..s + 1, 0..c1, 0..c2, 0..c3];
                let (x, y) = (all.clone().slice(at(a)), all.clone().slice(at(b)));
                native(all.slice_assign(at(a), y).slice_assign(at(b), x))
            })
            .collect::<Vec<_>>();
        self.traces.write_state(&values)?;
        Ok(())
    }

    fn step_trace(&self, position: usize) -> Result<&burn_tt::TracedInference, GenerateError> {
        let shapes = self.single.shapes();
        if position >= shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: shapes.max_len,
            });
        }
        self.trace_of(shapes.step_len(position))
    }

    fn trace_of(&self, len: usize) -> Result<&burn_tt::TracedInference, GenerateError> {
        self.traces
            .get(Key::Step(len))
            .ok_or_else(|| GenerateError::Refused(format!("no batched step attending to {len}")))
    }

    /// [`Self::decode`] by the step attending to `len` positions, whatever the position: for a
    /// position at or past `len` no sequence sees its own token, a wrong result by construction
    /// (the negative control of the step lengths).
    #[doc(hidden)]
    pub fn decode_within(
        &self,
        tokens: &[i32],
        position: usize,
        len: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        self.logits(self.trace_of(len)?, tokens, position)
    }

    fn logits(
        &self,
        trace: &burn_tt::TracedInference,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let out = trace.run_outputs(self.inputs(tokens, position)?, &[0])?;
        match out.outputs.into_iter().next() {
            Some(OutputPayload::F32(v)) if v.len() == self.batch * self.vocab => {
                Ok(v.chunks(self.vocab).map(<[f32]>::to_vec).collect())
            }
            other => Err(GenerateError::Refused(format!(
                "a batched step's logits came back as {:?}",
                other.map(|o| format!("{o:?}").chars().take(80).collect::<String>())
            ))),
        }
    }

    fn inputs(&self, tokens: &[i32], position: usize) -> Result<Vec<InputPayload>, GenerateError> {
        if tokens.len() != self.batch {
            return Err(GenerateError::Refused(format!(
                "{} tokens for a batch of {}",
                tokens.len(),
                self.batch
            )));
        }
        Ok(vec![
            InputPayload::Bits(tokens.iter().map(|&t| t as u32).collect()),
            InputPayload::Bits(vec![position as u32]),
        ])
    }

    /// A token of each sequence at `position` (every earlier position of each already fed):
    /// each sequence's logits after it.
    pub fn decode(&self, tokens: &[i32], position: usize) -> Result<Vec<Vec<f32>>, GenerateError> {
        self.logits(self.step_trace(position)?, tokens, position)
    }

    /// [`Self::decode`] with each sequence's next token chosen greedily on the card: only the
    /// `n` ids are read back.
    pub fn decode_tokens(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<i32>, GenerateError> {
        let trace = self.step_trace(position)?;
        let out = trace.run_outputs(self.inputs(tokens, position)?, &[1])?;
        match out.outputs.into_iter().next() {
            Some(OutputPayload::Bits(v)) if v.len() == self.batch => {
                Ok(v.into_iter().map(|t| t as i32).collect())
            }
            other => Err(GenerateError::Refused(format!(
                "a batched step's tokens came back as {other:?}"
            ))),
        }
    }

    /// Greedy decoding of every sequence: `steps` tokens after each of `prompts` (one length),
    /// each sequence's [`Generation`] (the times are the batch's: a step's wall time, its logits
    /// read back).
    pub fn generate(
        &self,
        prompts: &[&[i32]],
        steps: usize,
    ) -> Result<Vec<Generation>, GenerateError> {
        for p in prompts {
            check_request(p, steps, self.single.max_len())?;
        }
        let mut out: Vec<Generation> = (0..prompts.len()).map(|_| Generation::new(steps)).collect();
        let t0 = Instant::now();
        let first = self.prefill(prompts)?;
        let elapsed = t0.elapsed();
        for (g, logits) in out.iter_mut().zip(first) {
            g.times.push(elapsed);
            g.logits.push(logits);
        }
        let start = prompts[0].len();
        for step in 0..steps {
            let next: Vec<i32> = out
                .iter()
                .map(|g| argmax(g.logits.last().expect("a prediction a step")) as i32)
                .collect();
            for (g, &t) in out.iter_mut().zip(&next) {
                g.tokens.push(t);
            }
            if step + 1 == steps {
                break;
            }
            let t0 = Instant::now();
            let logits = self.decode(&next, start + step)?;
            let elapsed = t0.elapsed();
            for (g, l) in out.iter_mut().zip(logits) {
                g.times.push(elapsed);
                g.logits.push(l);
            }
        }
        Ok(out)
    }
}
