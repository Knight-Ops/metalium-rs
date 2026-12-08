//! Generating text with any decoder whose steps have fixed shapes, eagerly or as traces.
//!
//! A decoder that implements [`FixedShapeDecoder`] gives two steps over a cache it owns, both
//! functional (the cache's state in, the new state out):
//! - a **chunk**: `c` prompt tokens from a start position, the logits of one of its rows;
//! - a **step**: one token at a position.
//!
//! The positions are tensors, so the shapes depend only on `c` and on the cache's length. The trait
//! assumes nothing about the architecture (rotary or learned positions, grouped-query or multi-head
//! attention, which norm) beyond a state of rank-4 tensors.
//!
//! [`TracedGenerator`] captures, once, as traces over one shared cache on the card
//! (`burn_tt::SharedStateTraces`), what [`Shapes`] names: a chunk of each size for each attended
//! length, and a step for each attended length. It then serves any prompt:
//! 1. a prompt is fed as chunks: the smallest size that covers it, or chunks of the largest
//!    then the smallest size that covers the rest, the last chunk padded; each chunk attends to
//!    the fewest positions that include its rows;
//! 2. each later token is a replay of the step attending to the fewest positions that include
//!    it, so a step costs the context so far, not the cache's length.
//!
//! Token ids go in and logits come out: the embedding lookup runs inside the trace, the cache
//! never leaves the card, and the host builds no op after the captures. [`generate_fixed`] runs
//! the same schedule eagerly, the reference a traced generation equals bit for bit.

use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{
    InputPayload, OutputPayload, SharedStateTraces, Tt, TtBackend, TtDevice, TtError, TtTensor,
};

/// The logits a run of next-token predictions produced.
#[derive(Debug)]
pub struct Generation {
    /// Wall time of each forward pass, the prompt's first, including reading its logits back.
    pub times: Vec<Duration>,
    /// The tokens chosen (greedy), or fed (teacher-forced), after the prompt.
    pub tokens: Vec<i32>,
    /// `logits[i]` is the prediction for the position after `prompt + tokens[..i]`, `[vocab]`.
    pub logits: Vec<Vec<f32>>,
}

impl Generation {
    pub(crate) fn new(steps: usize) -> Self {
        Self {
            times: Vec::new(),
            tokens: Vec::with_capacity(steps),
            logits: Vec::with_capacity(steps),
        }
    }

    /// Run one forward pass, read its logits back and record the wall time of both.
    pub(crate) fn step<B: Backend>(&mut self, forward: impl FnOnce() -> Tensor<B, 2>) {
        let _ = self.step_with(|| Ok::<_, std::convert::Infallible>(read(forward())));
    }

    /// [`Self::step`] for a pass that reads its own logits.
    fn step_with<E>(&mut self, forward: impl FnOnce() -> Result<Vec<f32>, E>) -> Result<(), E> {
        let t0 = Instant::now();
        self.logits.push(forward()?);
        self.times.push(t0.elapsed());
        if std::env::var_os("TT_MODELS_TRACE").is_some() {
            eprintln!("forward {}: {:.2?}", self.times.len() - 1, t0.elapsed());
        }
        Ok(())
    }

    /// Greedy decoding: `steps` tokens, each chosen from the last logits, `forward(token)` run
    /// for each but the last (the last chosen token is not fed back).
    fn decode<E>(
        &mut self,
        steps: usize,
        mut forward: impl FnMut(i32, usize) -> Result<Vec<f32>, E>,
    ) -> Result<(), E> {
        for step in 0..steps {
            let next = argmax(self.logits.last().expect("one prediction per step")) as i32;
            self.tokens.push(next);
            if step + 1 < steps {
                self.step_with(|| forward(next, step))?;
            }
        }
        Ok(())
    }
}

/// The first largest logit, as `torch.argmax` chooses (and so the reference implementation's
/// greedy decoding): any NaN above every number (the first NaN), `-0` and `+0` equal. The card's
/// greedy choice is the same (`burn-tt`'s argmax, `tt_kernels::sfpu::select`).
pub(crate) fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate().skip(1) {
        let b = v[best];
        if if x.is_nan() {
            !b.is_nan()
        } else {
            !b.is_nan() && x > b
        } {
            best = i;
        }
    }
    best
}

/// How a step's next token is chosen, on the card ([`TracedGenerator::generate_tokens`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampler {
    /// The first largest logit ([`argmax`]'s choice).
    Greedy,
    /// A draw from `softmax(logits / temperature)` over what top-k and then top-p keep, in that
    /// order (as `transformers`' warpers apply them):
    /// - `top_k`: the `k` largest logits, exactly `k` (a logit tied with the `k`-th largest past
    ///   them is left out, where `transformers` keeps it), at most `SORT_MAX / 2` (512); without
    ///   it, the 512 largest (all of a vocabulary that small; past it, a token outside them has a
    ///   probability no normal temperature leaves above ~`1 / vocab`);
    /// - `top_p`: of those, by probability, the fewest whose total reaches `p`;
    /// - the draw: the first kept token, largest first, whose running total of the kept
    ///   probabilities passes a uniform `u` in `[0, 1)`, one a step from a generator seeded with
    ///   `seed` on the host.
    Sample {
        temperature: f32,
        top_k: Option<usize>,
        top_p: Option<f32>,
        seed: u64,
    },
}

impl Sampler {
    fn draws(&self) -> bool {
        matches!(self, Sampler::Sample { .. })
    }
}

/// `[1, 1]`: the token `sampler` chooses from `logits` (`[1, vocab]`), as Burn ops, so it runs on
/// whichever backend `logits` lives on: on the card inside a trace, on burn-flex as its oracle.
/// `u` (`[1, 1]`, in `[0, 1)`) is the draw, needed only by [`Sampler::Sample`].
pub fn choose<B: Backend>(
    logits: Tensor<B, 2>,
    sampler: &Sampler,
    u: Option<Tensor<B, 2>>,
) -> Tensor<B, 2, Int> {
    let Sampler::Sample {
        temperature,
        top_k,
        top_p,
        ..
    } = *sampler
    else {
        return logits.argmax(1);
    };
    let vocab = logits.dims()[1];
    let x = if temperature == 1.0 {
        logits
    } else {
        logits.div_scalar(temperature)
    };
    let k = top_k
        .unwrap_or(SORT_MAX / 2)
        .clamp(1, vocab.min(SORT_MAX / 2));
    let (sorted, order) = largest(x, k);
    let mut probs = burn::tensor::activation::softmax(sorted, 1);
    if let Some(p) = top_p {
        // Keep an entry while the mass before it is under `p`: the fewest whose total reaches it,
        // the first always.
        let before = probs.clone().cumsum(1) - probs.clone();
        let drop = before.greater_equal_elem(p);
        probs = probs.mask_fill(drop, 0.0);
        probs = probs.clone() / probs.sum_dim(1);
    }
    let u = u.expect("a draw for a sampled token");
    let below = probs.cumsum(1).lower(u.expand([1, k]));
    let at = below.int().sum_dim(1).clamp_max(k as i32 - 1);
    order.gather(1, at)
}

/// `[1, 1]`: the first largest of `logits` (`[1, vocab]`), `argmax(1)`'s choice, any NaN above
/// every number as `argmax` ranks it. On the card it is one op for any vocabulary
/// (`Session::argmax_row`): partials over the grid, folded in levels past 65,536 columns, then
/// one choice.
pub fn greedy<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 2, Int> {
    logits.argmax(1)
}

/// The widest rows [`largest`] sorts, and so the most candidates a [`Sampler::Sample`] keeps: the
/// longest axis the device sorts with indices (burn-tt's sort).
pub const SORT_MAX: usize = 1024;

/// The `k` largest of `x` (`[1, n]`, `k <= SORT_MAX / 2`), largest first, and their indices: rows
/// of at most [`SORT_MAX`] each sorted, each row's `k` largest kept (the row's `k` largest are
/// among them, and at most half of each row, so each round at least halves what is left), and
/// those sorted again until one sort holds them all.
fn largest<B: Backend>(x: Tensor<B, 2>, k: usize) -> (Tensor<B, 2>, Tensor<B, 2, Int>) {
    let n = x.dims()[1];
    let device = x.device();
    if n <= SORT_MAX {
        let (v, i) = x.sort_descending_with_indices(1);
        return (v.slice([0..1, 0..k]), i.slice([0..1, 0..k]));
    }
    let rows = n.div_ceil(SORT_MAX);
    let x = if rows * SORT_MAX > n {
        let pad = Tensor::<B, 2>::full([1, rows * SORT_MAX - n], f32::NEG_INFINITY, &device);
        Tensor::cat(vec![x, pad], 1)
    } else {
        x
    };
    let (v, i) = x.reshape([rows, SORT_MAX]).sort_descending_with_indices(1);
    let (v, i) = (v.slice([0..rows, 0..k]), i.slice([0..rows, 0..k]));
    // Each row's first index in `x`: fixed by the shape.
    let first = Tensor::<B, 2, Int>::from_data(
        TensorData::new(
            (0..rows).map(|r| (r * SORT_MAX) as i32).collect::<Vec<_>>(),
            [rows, 1],
        ),
        &device,
    );
    let (v, i) = (v.reshape([1, rows * k]), (i + first).reshape([1, rows * k]));
    let (v, at) = largest(v, k);
    (v, i.gather(1, at))
}

/// The host's uniform draws in `[0, 1)` for [`Sampler::Sample`] (SplitMix64, 24 bits a draw).
#[derive(Clone, Debug)]
pub struct Draws(u64);

impl Draws {
    pub fn new(seed: u64) -> Self {
        Draws(seed)
    }

    pub fn draw(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The tokens a run of next-token choices on the card produced ([`TracedGenerator::generate_tokens`]).
#[derive(Debug)]
pub struct Tokens {
    /// Wall time of each forward pass, the prompt's first, including reading its token back.
    pub times: Vec<Duration>,
    pub tokens: Vec<i32>,
}

pub(crate) fn read<B: Backend>(logits: Tensor<B, 2>) -> Vec<f32> {
    try_read(logits).unwrap_or_else(|e| panic!("{e}"))
}

/// [`read`], a device's failure (a gather that never came, say) returned by name.
pub(crate) fn try_read<B: Backend>(logits: Tensor<B, 2>) -> Result<Vec<f32>, GenerateError> {
    // BF16 logits widen exactly; F32 ones are unchanged.
    let data = logits
        .try_into_data()
        .map_err(|e| GenerateError::Refused(format!("reading the logits back: {e:?}")))?;
    data.convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| GenerateError::Refused(format!("the logits came back as {e:?}")))
}

/// A decoder's cache: state tensors that a step reads and returns anew.
pub trait FixedShapeCache<B: Backend> {
    /// Positions the cache holds.
    fn max_len(&self) -> usize;
    /// The tensors a step reads and whose new values it returns, in a fixed order.
    fn state(&self) -> Vec<Tensor<B, 4>>;
    /// Take a step's new state (an eager step's write-back).
    fn set_state(&mut self, state: Vec<Tensor<B, 4>>);
}

/// A language model run eagerly, a prompt then a token a step, with a cache it grows: what a gate
/// compares between two backends whatever the architecture (`tt-tests`'s `ladder_support`).
pub trait EagerDecoder<B: Backend> {
    /// Greedy decoding: `steps` tokens after `prompt`, each chosen from the previous step's logits.
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: crate::llama::Precision,
        device: &B::Device,
    ) -> Generation;

    /// The predictions after `prompt` and after each prefix of `continuation`, feeding the
    /// continuation's own tokens, so two backends are compared on the same inputs at every step.
    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: crate::llama::Precision,
        device: &B::Device,
    ) -> Generation;
}

/// The steps of [`EagerDecoder`] over one forward function: the prompt, then each next token,
/// chosen greedily (`continuation: None`) or fed.
pub(crate) fn eager<B: Backend>(
    prompt: &[i32],
    steps: usize,
    continuation: Option<&[i32]>,
    device: &B::Device,
    mut forward: impl FnMut(Tensor<B, 2, Int>) -> Tensor<B, 2>,
) -> Generation {
    eager_tokens(prompt, steps, continuation, |tokens| {
        forward(Tensor::<B, 2, Int>::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            device,
        ))
    })
}

/// [`eager`] for a forward function that takes the tokens as the host holds them (a model that
/// also needs them there, such as Qwen4's n-gram hash).
pub(crate) fn eager_tokens<B: Backend>(
    prompt: &[i32],
    steps: usize,
    continuation: Option<&[i32]>,
    mut forward: impl FnMut(&[i32]) -> Tensor<B, 2>,
) -> Generation {
    let mut out = Generation::new(steps);
    out.step(|| forward(prompt));
    match continuation {
        None => {
            assert!(steps >= 1);
            for step in 0..steps {
                let next = argmax(out.logits.last().expect("one prediction per step")) as i32;
                out.tokens.push(next);
                if step + 1 < steps {
                    out.step(|| forward(&[next]));
                }
            }
        }
        Some(fed) => {
            out.tokens = fed.to_vec();
            for &token in fed {
                out.step(|| forward(&[token]));
            }
        }
    }
    out
}

/// A decoder whose steps have shapes that depend only on how many tokens they take: see the
/// module documentation.
pub trait FixedShapeDecoder<B: Backend> {
    type Cache: FixedShapeCache<B>;

    /// The numeric contract the model was made for (ADR 0006), if it was made for one: a
    /// [`TracedGenerator`] captures its steps under it (`burn_tt::with_numerics`), and each trace
    /// records it. `None`: whatever the device's attachment is under.
    fn numerics(&self) -> Option<burn_tt::Numerics> {
        None
    }

    /// An empty cache of `max_len` positions, in the model's dtype.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> Self::Cache;

    /// An empty cache of `max_len` positions for each of `batch` sequences, whose [`Self::step`]
    /// takes a token of each (`[batch, 1]`) at one shared position and gives each one's logits
    /// (`[batch, vocab]`), each row its own step's alone bit for bit (`crate::batched`,
    /// `docs/plans/batched-decode.md`). A decoder that steps one sequence at a time refuses a
    /// batch by name.
    fn new_batched_cache(
        &self,
        max_len: usize,
        batch: usize,
        device: &B::Device,
    ) -> Result<Self::Cache, GenerateError> {
        if batch == 1 {
            return Ok(self.new_cache(max_len, device));
        }
        Err(GenerateError::Refused(format!(
            "{} decodes one sequence at a time, not a batch of {batch}",
            std::any::type_name::<Self>()
        )))
    }

    /// `tokens` (`[1, c]` ids) from position `start` (`[1]`) on, attending only to the cache's
    /// first `len` positions (`start + c <= len`): the logits `[1, vocab]` of chunk row `last`
    /// (`[1]`), and the cache's new state with the chunk's positions written. Rows of a padded
    /// chunk past the prompt may write positions past it (a later step overwrites them before
    /// anything reads them), but none at or past `max_len`: [`Shapes`] keeps a schedule's chunks
    /// inside the cache. As for [`Self::step`], the cost should follow `len`
    /// (`FixedCache::chunk_write_within`), and for rows below `len` the logits must not depend
    /// on it. Over a batched cache ([`Self::new_batched_cache`]), a chunk of each sequence's
    /// prompt (`[batch, c]`), every one from `start` with its last token at row `last`, and each
    /// sequence's logits (`[batch, vocab]`), each row its own chunk's alone bit for bit
    /// (`crate::batched`).
    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// One token (`[1, 1]`) at `position` (`[1]`, below `len`), attending only to the cache's
    /// first `len` positions: its logits `[1, vocab]` and the new state. Over a batched cache
    /// ([`Self::new_batched_cache`]), a token of each sequence (`[batch, 1]`), each sequence's
    /// logits (`[batch, vocab]`). A step's cost should
    /// follow `len`, not the cache's length (`FixedCache::step_write_within`); for a position
    /// below `len`, the logits must not depend on `len`.
    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// The width of the rows the host computes for each token besides its id, if the decoder
    /// takes any (ADR 0007: Qwen4's n-gram rows). Its steps and chunks then take them
    /// ([`Self::step_with`], [`Self::chunk_with`]), and a traced one has them as one more input,
    /// `[1, c, width]` F32, which each replay uploads.
    fn host_rows(&self) -> usize {
        0
    }

    /// The host's rows of `tokens`, which follow `history` in their sequence: `tokens.len()` rows
    /// of [`Self::host_rows`] values, row-major.
    fn host_input(&self, history: &[i32], tokens: &[i32]) -> Vec<f32> {
        let _ = (history, tokens);
        unreachable!("{} takes no host rows", std::any::type_name::<Self>())
    }

    /// [`Self::chunk`] with the host's rows of its tokens (`[1, c, width]`, padding rows
    /// anything), for a decoder that takes them ([`Self::host_rows`]).
    fn chunk_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(
            rows.is_none(),
            "{} takes no host rows",
            std::any::type_name::<Self>()
        );
        self.chunk(tokens, start, last, len, cache)
    }

    /// [`Self::step`] with the host's row of its token (`[1, 1, width]`).
    fn step_with(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(
            rows.is_none(),
            "{} takes no host rows",
            std::any::type_name::<Self>()
        );
        self.step(token, position, len, cache)
    }
}

/// The host's rows of `tokens` after `history` for `model`, `c` rows (those past the tokens
/// zero), or nothing for a decoder that takes none.
fn host_rows<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    history: &[i32],
    tokens: &[i32],
    c: usize,
) -> Option<Vec<f32>> {
    let width = model.host_rows();
    (width > 0).then(|| {
        let mut rows = model.host_input(history, tokens);
        assert_eq!(rows.len(), tokens.len() * width, "a row of {width} a token");
        rows.resize(c * width, 0.0);
        rows
    })
}

/// [`host_rows`] as a tensor `[1, c, width]` on `device`.
fn host_tensor<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    history: &[i32],
    tokens: &[i32],
    c: usize,
    device: &B::Device,
) -> Option<Tensor<B, 3>> {
    host_rows(model, history, tokens, c)
        .map(|rows| Tensor::from_data(TensorData::new(rows, [1, c, model.host_rows()]), device))
}

/// Why a generation was refused or failed.
#[derive(Debug)]
pub enum GenerateError {
    /// The request does not fit the cache.
    Capacity { needed: usize, max_len: usize },
    /// A request this driver does not take, named.
    Refused(String),
    /// The device failed (a capture that did not fit the program cache, say: an attachment's
    /// error is sticky, so reattach before retrying).
    Device(TtError),
}

impl std::fmt::Display for GenerateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenerateError::Capacity { needed, max_len } => write!(
                f,
                "the generation needs {needed} cache positions, the cache holds {max_len}"
            ),
            GenerateError::Refused(why) => write!(f, "refused: {why}"),
            GenerateError::Device(e) => write!(f, "device: {e}"),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<TtError> for GenerateError {
    fn from(e: TtError) -> Self {
        GenerateError::Device(e)
    }
}

/// One chunk of a prompt: `n` real tokens from `start`, fed as a chunk of `c >= n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub n: usize,
    pub c: usize,
}

/// How a prompt of `len` tokens is fed with chunks of the sizes `buckets` (ascending): the
/// smallest that covers it; past the largest, chunks of the largest, then the smallest that
/// covers the rest.
pub fn schedule(len: usize, buckets: &[usize]) -> Vec<Chunk> {
    let largest = *buckets.last().expect("a bucket");
    let mut out = Vec::new();
    let mut start = 0;
    while start < len {
        let rest = len - start;
        let c = if rest >= largest {
            largest
        } else {
            *buckets
                .iter()
                .find(|&&b| b >= rest)
                .expect("the largest covers it")
        };
        let n = rest.min(c);
        out.push(Chunk { start, n, c });
        start += n;
    }
    out
}

/// The largest chunk [`Shapes::for_cache`] feeds a prompt in, where the cache and its scores
/// allow ([`score_cap`]), from [`LONG_CACHE`] positions. Measured on the 1.7B (2026-11-19, card
/// 0, the performance contract): buckets to 1,024 against `64,128,256` at 2,048 positions took
/// 9.0 / 11.5 / 14.1% off 512 / 1,024 / 2,000-token prompts and left 128 and 256 within noise
/// (ABBA); 2,048 rows were not measured.
pub const LARGEST_DEFAULT_CHUNK: usize = 1024;

/// The shortest cache whose default chunks go past 256 rows. Below it a longer chunk's trace cost
/// a 256-token prompt more than 0.5% (the 1.7B, ABBA by process: +0.9% with a 512 bucket at 512
/// positions, +1.1% at 1,024, from the programs the extra trace makes the others restore) for
/// 11-13% off 496-1,000-token prompts; a caller with long prompts passes its chunks.
pub const LONG_CACHE: usize = 2048;

/// The largest chunk a cache of `max_len` positions should take for its attention scores: a
/// chunk's attention holds its scores, `[rows, max_len]`, several times over (the composition's
/// softmax), so the largest chunk shrinks as the cache grows to keep that GDDR the same: 512 rows
/// at 8,192 positions, 128 at 32,768, never under 64. `step224` builds the 1.7B at 32,768
/// positions so.
pub fn score_cap(max_len: usize) -> usize {
    (512 * 8192 / max_len.max(1)).max(64)
}

/// The shapes a generation's steps come in: the cache's length, the chunk sizes a prompt is fed
/// in ([`schedule`]), the lengths a decode step attends to (a step at `position` attends to the
/// smallest length above it), and the lengths a chunk attends to (a chunk attends to the smallest
/// length that includes its rows: [`Shapes::chunk_len`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shapes {
    pub max_len: usize,
    pub chunks: Vec<usize>,
    pub steps: Vec<usize>,
    pub prefixes: Vec<usize>,
}

impl Shapes {
    /// Chunks of `chunks` over a cache of `max_len` positions, decode steps and chunks attending
    /// to 64, 128, 256, ... positions below `max_len`, then all of them.
    pub fn new(max_len: usize, chunks: &[usize]) -> Self {
        let steps: Vec<usize> = std::iter::successors(Some(64usize), |l| l.checked_mul(2))
            .take_while(|&l| l < max_len)
            .chain([max_len])
            .collect();
        Self {
            max_len,
            chunks: chunks.to_vec(),
            prefixes: steps.clone(),
            steps,
        }
    }

    /// [`Self::new`] with the default chunks for a cache of `max_len` positions: powers of two
    /// from 64 up to the largest that divides the cache (as [`schedule`] needs) and is no more
    /// than 256 rows (from [`LONG_CACHE`] positions, [`LARGEST_DEFAULT_CHUNK`]), [`score_cap`] and
    /// half the cache. A cache under 128 positions is one chunk; one that 64 does not divide is
    /// refused by name when a generator is built.
    ///
    /// Half the cache, measured on the 1.7B (2026-11-19, card 0, ABBA by process): a chunk the
    /// cache's length beside the others cost 128- and 1,000-token prompts 1.7% and 2.0% at 1,024
    /// positions, where half the cache did not. The defaults are for decoders whose chunk is a few
    /// products whatever its rows; a decoder with a recurrence stepped a row at a time (Qwen3.5's
    /// DeltaNets) traces ops in proportion to a chunk's rows, and chooses its own.
    pub fn for_cache(max_len: usize) -> Self {
        let largest = if max_len < LONG_CACHE {
            256
        } else {
            LARGEST_DEFAULT_CHUNK
        };
        let cap = largest.min(score_cap(max_len)).min((max_len / 2).max(64));
        let sizes: Vec<usize> = std::iter::successors(Some(64usize), |c| c.checked_mul(2))
            .take_while(|&c| c <= cap)
            .collect();
        let chunks = match sizes.iter().rev().find(|&&c| max_len % c == 0) {
            Some(&largest) => sizes.into_iter().take_while(|&c| c <= largest).collect(),
            None if max_len < 64 => vec![max_len],
            None => vec![64],
        };
        Self::new(max_len, &chunks)
    }

    /// The same, with decode steps attending to `steps` positions (the cache's length is added).
    pub fn with_steps(mut self, steps: &[usize]) -> Self {
        self.steps = steps.to_vec();
        self.steps.push(self.max_len);
        self
    }

    /// The same, with chunks attending to `prefixes` positions (the cache's length is added):
    /// `&[]` has every chunk attend to the whole cache. Each length below the cache's adds a
    /// trace for each chunk size it can hold.
    pub fn with_prefixes(mut self, prefixes: &[usize]) -> Self {
        self.prefixes = prefixes.to_vec();
        self.prefixes.push(self.max_len);
        self
    }

    /// Sorted and checked: every chunk and step length a shape the cache can take.
    fn checked(&self) -> Result<Shapes, GenerateError> {
        let sorted = |v: &[usize]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (chunks, steps, prefixes) = (
            sorted(&self.chunks),
            sorted(&self.steps),
            sorted(&self.prefixes),
        );
        let max_len = self.max_len;
        if chunks.is_empty() {
            return Err(GenerateError::Refused("no chunk sizes".into()));
        }
        let fits = |v: &[usize]| v[0] > 0 && *v.last().unwrap() <= max_len;
        if !fits(&chunks) {
            return Err(GenerateError::Refused(format!(
                "chunk sizes {chunks:?} for a cache of {max_len} positions"
            )));
        }
        // A chunk writes its rows only (`FixedCache::chunk_write`), so none may fall past the
        // cache: [`schedule`] starts every chunk but the last on a multiple of the largest, and
        // the last at most the largest long, so a cache a multiple of the largest holds them all.
        let largest = *chunks.last().unwrap();
        if max_len % largest != 0 {
            return Err(GenerateError::Refused(format!(
                "a cache of {max_len} positions for chunks of up to {largest}: it must be a \
                 multiple of the largest chunk"
            )));
        }
        if steps.last() != Some(&max_len) || !fits(&steps) {
            return Err(GenerateError::Refused(format!(
                "decode steps attending to {steps:?} positions of {max_len}: the last must be the \
                 cache's length"
            )));
        }
        if prefixes.last() != Some(&max_len) || !fits(&prefixes) {
            return Err(GenerateError::Refused(format!(
                "chunks attending to {prefixes:?} positions of {max_len}: the last must be the \
                 cache's length"
            )));
        }
        Ok(Shapes {
            max_len,
            chunks,
            steps,
            prefixes,
        })
    }

    /// The length `chunk` attends to: the smallest of [`Self::prefixes`] that includes every row
    /// it writes, `start + c` (a padded chunk's padding rows too, so each row sees itself).
    pub fn chunk_len(&self, chunk: Chunk) -> usize {
        self.prefixes
            .iter()
            .copied()
            .filter(|&l| l >= chunk.start + chunk.c)
            .min()
            .unwrap_or(self.max_len)
    }

    /// The `(c, len)` pairs a [`TracedGenerator`] captures: each chunk size with each length that
    /// holds it.
    pub(crate) fn chunk_keys(&self) -> Vec<(usize, usize)> {
        self.chunks
            .iter()
            .flat_map(|&c| {
                self.prefixes
                    .iter()
                    .filter(move |&&len| len >= c)
                    .map(move |&len| (c, len))
            })
            .collect()
    }

    /// The length a decode step at `position` attends to: the smallest above it.
    pub fn step_len(&self, position: usize) -> usize {
        *self
            .steps
            .iter()
            .find(|&&l| l > position)
            .unwrap_or(&self.max_len)
    }
}

/// Positions a generation of `steps` tokens after `prompt` writes: the prompt's, and one for each
/// fed-back token.
pub(crate) fn check_request(
    prompt: &[i32],
    steps: usize,
    max_len: usize,
) -> Result<(), GenerateError> {
    if prompt.is_empty() || steps == 0 {
        return Err(GenerateError::Refused(format!(
            "a prompt of {} tokens and {steps} steps",
            prompt.len()
        )));
    }
    let needed = prompt.len() + steps - 1;
    if needed > max_len {
        return Err(GenerateError::Capacity { needed, max_len });
    }
    Ok(())
}

fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

pub(crate) fn index<B: Backend>(i: usize, device: &B::Device) -> Tensor<B, 1, Int> {
    Tensor::from_data(TensorData::new(vec![i as i32], [1]), device)
}

/// A chunk's tokens, padded with id 0.
pub(crate) fn padded(prompt: &[i32], chunk: Chunk) -> Vec<i32> {
    let mut t = prompt[chunk.start..chunk.start + chunk.n].to_vec();
    t.resize(chunk.c, 0);
    t
}

/// Greedy decoding with `model`'s fixed-shape steps, eagerly: the prompt fed as
/// [`schedule`] says, then a step a token, in `shapes`. What a [`TracedGenerator`] with the same
/// shapes computes, op for op.
pub fn generate_fixed<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<Generation, GenerateError> {
    let shapes = shapes.checked()?;
    check_request(prompt, steps, shapes.max_len)?;
    let mut cache = model.new_cache(shapes.max_len, device);
    let mut out = Generation::new(steps);
    let mut history = prompt.to_vec();
    out.step_with(|| {
        let mut logits = None;
        for chunk in schedule(prompt.len(), &shapes.chunks) {
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            let rows = host_tensor(model, &prompt[..chunk.start], fed, chunk.c, device);
            let (l, state) = model.chunk_with(
                ids(&padded(prompt, chunk), device),
                index(chunk.start, device),
                index(chunk.n - 1, device),
                rows,
                shapes.chunk_len(chunk),
                &cache,
            );
            cache.set_state(state);
            logits = Some(l);
        }
        try_read(logits.expect("a chunk"))
    })?;
    out.decode(steps, |token, step| {
        let position = prompt.len() + step;
        let rows = host_tensor(model, &history, &[token], 1, device);
        history.push(token);
        let (l, state) = model.step_with(
            ids(&[token], device),
            index(position, device),
            rows,
            shapes.step_len(position),
            &cache,
        );
        cache.set_state(state);
        try_read(l)
    })?;
    Ok(out)
}

/// Which trace of a [`TracedGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Key {
    /// The one-token step attending to this many positions.
    Step(usize),
    /// A chunk of `c` tokens attending to `len` positions.
    Chunk { c: usize, len: usize },
}

/// A backend whose steps a [`TracedGenerator`] captures: `TtBackend`, and `burn_tt::Tt` (burn-fusion
/// over it), whose tensors resolve to the device's own. Resolving inside a capture runs what the
/// fusion stream holds, so the trace records it.
pub trait TracedBackend: Backend<Device = TtDevice> + burn_tt::storage::StorageBackend {
    /// The device tensor of a float primitive.
    fn float_native(t: Self::FloatTensorPrimitive) -> TtTensor;
    /// The device tensor of an int primitive.
    fn int_native(t: Self::IntTensorPrimitive) -> TtTensor;
}

impl TracedBackend for TtBackend {
    fn float_native(t: TtTensor) -> TtTensor {
        t
    }
    fn int_native(t: TtTensor) -> TtTensor {
        t
    }
}

impl TracedBackend for Tt {
    fn float_native(t: Self::FloatTensorPrimitive) -> TtTensor {
        burn_tt::resolve_float_tensor(&t)
    }
    fn int_native(t: Self::IntTensorPrimitive) -> TtTensor {
        burn_tt::resolve_int_tensor(&t)
    }
}

pub(crate) fn float<B: TracedBackend, const D: usize>(t: Tensor<B, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => B::float_native(t),
        TensorPrimitive::QFloat(_) => unreachable!("a quantised tensor is not a step's output"),
    }
}

/// A float trace input made on `B`, resident, as the device tensor the trace reads.
pub(crate) fn float_input<B: TracedBackend, const D: usize>(t: &Tensor<B, D>) -> TtTensor {
    let t = float(t.clone());
    t.ensure_resident();
    t
}

/// A trace input made on `B`, resident, as the device tensor the trace reads.
pub(crate) fn input<B: TracedBackend, const D: usize>(t: &Tensor<B, D, Int>) -> TtTensor {
    let t = B::int_native(t.clone().into_primitive());
    t.ensure_resident();
    t
}

/// `capture` run with a chunk's traces reusing their own intermediates' GDDR
/// (`burn_tt::set_capture_reuse`, `docs/plans/long-context.md` 1.G; `TT_CHUNK_REUSE=0` turns it
/// off): a long chunk's scores are held a layer at a time, not every layer's, and their L1
/// residency plans are made over the reused slots (G2), as the steps' are. An engine without it
/// (a mesh) captures as before, unless `TT_CHUNK_REUSE=1` asked for it.
pub(crate) fn with_chunk_reuse<T>(
    device: &TtDevice,
    capture: impl FnOnce() -> Result<T, GenerateError>,
) -> Result<T, GenerateError> {
    let reuse = std::env::var("TT_CHUNK_REUSE").ok();
    let was = match reuse.as_deref() {
        Some("0") => None,
        asked => match burn_tt::set_capture_reuse(*device, true) {
            Ok(was) => Some(was),
            Err(TtError::Unsupported { .. }) if asked != Some("1") => None,
            Err(e) => return Err(e.into()),
        },
    };
    let captured = capture();
    if let Some(was) = was {
        burn_tt::set_capture_reuse(*device, was)?;
    }
    captured
}

/// A chunk's three inputs: its tokens, its first position and its last row.
pub(crate) fn chunk_inputs(tokens: Vec<u32>, chunk: Chunk) -> Vec<InputPayload> {
    vec![
        InputPayload::Bits(tokens),
        InputPayload::Bits(vec![chunk.start as u32]),
        InputPayload::Bits(vec![chunk.n as u32 - 1]),
    ]
}

fn token(out: Vec<OutputPayload>) -> Result<i32, GenerateError> {
    match out.into_iter().next() {
        Some(OutputPayload::Bits(v)) if !v.is_empty() => Ok(v[0] as i32),
        other => Err(GenerateError::Refused(format!(
            "a trace's token came back as {other:?}"
        ))),
    }
}

fn logits(out: Vec<OutputPayload>) -> Result<Vec<f32>, GenerateError> {
    match out.into_iter().next() {
        Some(OutputPayload::F32(v)) => Ok(v),
        other => Err(GenerateError::Refused(format!(
            "a trace's logits came back as {other:?}"
        ))),
    }
}

/// A decoder's step and its prefill chunks, captured once as traces over one cache on the card,
/// then replayed for any prompt and any number of tokens: see the module documentation.
///
/// Building one captures a trace per chunk size and one per step length; they share the program
/// cache (`burn_tt::SharedStateTraces`), so the sizes a model can keep together are bounded by it
/// (`footprint`). A capture runs its step once and writes the cache, which a generation never
/// relies on: every position it reads was written by its own prompt or steps first.
///
/// `B` is the backend the model runs on while it is captured: `burn_tt::Tt` (the default, whose
/// fusion stream each capture runs to its end before the capture closes, and whose fusers make the
/// step `TtBackend`'s bit for bit or faster), or `TtBackend`.
pub struct TracedGenerator<'m, M: FixedShapeDecoder<B>, B: TracedBackend = Tt> {
    model: &'m M,
    shapes: Shapes,
    /// The caches the traces read and write: one, or two for
    /// [`TracedGenerator::with_private_prefill`].
    caches: Vec<M::Cache>,
    sets: Vec<SharedStateTraces<Key>>,
    /// Which of `sets` holds the chunks.
    prefill: usize,
    /// How each trace's second output, its next token, is chosen.
    sampler: Sampler,
    /// The numeric contract every trace was captured under ([`Self::numerics`]).
    numerics: burn_tt::Numerics,
    /// The sequence's tokens fed so far, for a decoder that takes host rows
    /// ([`FixedShapeDecoder::host_rows`]): what each one's rows are computed after.
    history: std::sync::Mutex<Vec<i32>>,
}

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedGenerator<'m, M, B> {
    /// Capture `model`'s step at each length and a chunk of each size `shapes` names, over one
    /// cache on `device`. The cache's state is F32 or BF16 (the performance contract's cache, in
    /// two-byte slots); a block-float one would be unpacked by each replay's write-back.
    pub fn new(model: &'m M, shapes: &Shapes, device: &TtDevice) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, false, Sampler::Greedy)
    }

    /// [`Self::new`] choosing each next token on the card by `sampler`
    /// ([`Self::generate_tokens`]); [`Self::new`] chooses greedily.
    pub fn with_sampler(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, false, sampler)
    }

    /// [`Self::new`] with the chunks capturing over a second cache that the step never reads: a
    /// generation that is wrong by construction, the negative control of the shared cache.
    #[doc(hidden)]
    pub fn with_private_prefill(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
    ) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, true, Sampler::Greedy)
    }

    /// The numeric contract the traces were captured under (ADR 0006): the model's
    /// ([`FixedShapeDecoder::numerics`]), else the device attachment's.
    pub fn numerics(&self) -> burn_tt::Numerics {
        self.numerics
    }

    /// [`Self::build_under`] under the model's contract, if it was made for one.
    fn build(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        let build = || Self::build_under(model, shapes, device, private, sampler);
        match model.numerics() {
            Some(numerics) => burn_tt::with_numerics(numerics, build),
            None => build(),
        }
    }

    fn build_under(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        use burn_tt::startup::{span, Stage};
        let _build = span(Stage::Build);
        let numerics = burn_tt::numerics(*device)?;
        let shapes = shapes.checked()?;
        let max_len = shapes.max_len;
        let mut caches = vec![model.new_cache(max_len, device)];
        if private {
            caches.push(model.new_cache(max_len, device));
        }
        for cache in &mut caches {
            if let Some(t) = cache
                .state()
                .iter()
                .find(|t| !matches!(t.dtype(), DType::F32 | DType::BF16))
            {
                return Err(GenerateError::Refused(format!(
                    "a cache in {:?}: traced generation keeps an F32 or BF16 cache",
                    t.dtype()
                )));
            }
            // An eager step of each length and chunk of each size first, so what the model keeps
            // between calls (a weight transposed once for its product, a zero row) is in place
            // before the captures, which then read it rather than make it. Each one is needed even
            // where nothing is kept beside a source (trace-build.md (c), Qwen4's four layers,
            // 2026-12-08): with none, the first capture refused a model table's first upload
            // (run `1796692371`); with the first only, each chunk's plan pass made that chunk's
            // state, Chunk(8)'s planned capture was refused for it, and every trace's words moved
            // with the allocations (run `1796692421`).
            for &len in &shapes.steps {
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Step(len)), || {
                    let rows = host_tensor(model, &[], &[0], 1, device);
                    let (l, state) =
                        model.step_with(ids(&[0], device), index(0, device), rows, len, cache);
                    cache.set_state(state);
                    let _ = read(l);
                });
            }
            for (c, len) in shapes.chunk_keys() {
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Chunk { c, len }), || {
                    let rows = host_tensor(model, &[], &[0], c, device);
                    let (l, state) = model.chunk_with(
                        ids(&vec![0; c], device),
                        index(0, device),
                        index(0, device),
                        rows,
                        len,
                        cache,
                    );
                    cache.set_state(state);
                    let _ = read(l);
                });
            }
        }
        let mut sets = Vec::with_capacity(caches.len());
        // Plans kept for this model's steps are this model's: another model's steps have the same
        // keys and shapes (`SharedStateTraces::set_plan_scope`).
        let scope = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (
                std::any::type_name::<M>(),
                model as *const M as usize,
                private,
            )
                .hash(&mut h);
            h.finish()
        };
        for cache in &caches {
            let mut set = SharedStateTraces::new(cache.state().into_iter().map(float).collect())?;
            set.set_plan_scope(scope);
            sets.push(set);
        }

        // Each trace's outputs: its logits, then its greedy next token chosen on the card. A
        // sampler draws on the card from the logits where the trace left them
        // ([`Self::decode_token`]): its sort's programs, all held by a capture, would not fit the
        // program cache beside a model's traces.
        let cache = &caches[0];
        for &len in &shapes.steps {
            let token = ids::<B>(&[0], device);
            let position = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], 1, device);
            let (tp, pp) = (input(&token), input(&position));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &pp];
            inputs.extend(rp.as_ref());
            // The step may be captured twice (a residency plan, then the plan applied: `burn_tt::
            // set_residency`), each run over the same inputs.
            noted(format!("capture {:?}", Key::Step(len)), || {
                sets[0].capture(Key::Step(len), &inputs, || {
                    let (y, state) =
                        model.step_with(token.clone(), position.clone(), rows.clone(), len, cache);
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            })?;
        }

        let prefill = caches.len() - 1;
        let cache = &caches[prefill];
        with_chunk_reuse(device, || {
            Self::capture_chunks(model, &shapes, &mut sets[prefill], cache, device)
        })?;
        Ok(Self {
            model,
            shapes,
            caches,
            sets,
            prefill,
            sampler,
            numerics,
            history: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Capture a chunk trace for each size and length `shapes` names, over `cache`.
    fn capture_chunks(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<(), GenerateError> {
        for (c, len) in shapes.chunk_keys() {
            let tokens = ids::<B>(&vec![0; c], device);
            let start = index::<B>(0, device);
            let last = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], c, device);
            let (tp, sp, lp) = (input(&tokens), input(&start), input(&last));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &lp];
            inputs.extend(rp.as_ref());
            noted(format!("capture {:?}", Key::Chunk { c, len }), || {
                set.capture(Key::Chunk { c, len }, &inputs, || {
                    let (y, state) = model.chunk_with(
                        tokens.clone(),
                        start.clone(),
                        last.clone(),
                        rows.clone(),
                        len,
                        cache,
                    );
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            })?;
        }
        Ok(())
    }

    pub fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    /// The chunk sizes and step lengths captured, ascending.
    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    pub fn model(&self) -> &M {
        self.model
    }

    /// The cache the traces share (the step's, for [`Self::with_private_prefill`]).
    pub fn cache(&self) -> &M::Cache {
        &self.caches[0]
    }

    /// The state the chunks write, on the card: after [`Self::prefill`], the prompt's cache
    /// (what `crate::batched::TracedBatch` copies into a sequence's slot).
    pub fn prefill_state(&self) -> &[TtTensor] {
        self.sets[self.prefill].state()
    }

    /// What the traces cost each unit: the program-cache bytes they hold together (the bound on
    /// which chunk sizes fit beside each other), and their streams' GDDR bytes.
    pub fn footprint(&self) -> Result<Vec<burn_tt::SetFootprint<String>>, GenerateError> {
        self.sets
            .iter()
            .map(|s| {
                let f = s.footprint()?;
                Ok(burn_tt::SetFootprint {
                    traces: f
                        .traces
                        .into_iter()
                        .map(|(k, u)| (format!("{k:?}"), u))
                        .collect(),
                })
            })
            .collect()
    }

    /// Each trace's ops as captured (`burn_tt::TracedInference::ops`), named as `footprint` names
    /// the traces (`Step(64)`, `Chunk { c: 32, len: 64 }`): with their GDDR bytes when the capture counted them
    /// (the profile mode, or `burn_tt::set_count_trace_bytes`).
    pub fn trace_ops(&self) -> Result<Vec<(String, Vec<burn_tt::OpRecord>)>, GenerateError> {
        let mut out = Vec::new();
        for set in &self.sets {
            for key in set.keys() {
                if let Some(t) = set.get(key) {
                    out.push((format!("{key:?}"), t.ops()?));
                }
            }
        }
        Ok(out)
    }

    /// Feed `prompt` from position 0 (as [`schedule`] says) and return the logits after its last
    /// token. Whatever the cache held is overwritten as it is reached.
    pub fn prefill(&self, prompt: &[i32]) -> Result<Vec<f32>, GenerateError> {
        check_request(prompt, 1, self.shapes.max_len)?;
        let mut out = None;
        for chunk in schedule(prompt.len(), &self.shapes.chunks) {
            let trace = self.chunk_trace(chunk);
            out = Some(trace.run_outputs(self.chunk_payloads(prompt, chunk), &[0])?);
        }
        *self.history.lock().unwrap() = prompt.to_vec();
        logits(out.expect("a chunk").outputs)
    }

    /// A chunk's inputs: its tokens, first position and last row, and the host's rows of its
    /// tokens where the model takes them.
    fn chunk_payloads(&self, prompt: &[i32], chunk: Chunk) -> Vec<InputPayload> {
        let tokens = padded(prompt, chunk)
            .into_iter()
            .map(|t| t as u32)
            .collect();
        let mut inputs = chunk_inputs(tokens, chunk);
        let fed = &prompt[chunk.start..chunk.start + chunk.n];
        inputs.extend(
            host_rows(self.model, &prompt[..chunk.start], fed, chunk.c).map(InputPayload::F32),
        );
        inputs
    }

    /// A step's inputs: its token and position, and the host's row of the token where the model
    /// takes them, computed after the sequence's tokens before `position`, which it then joins.
    fn step_payloads(
        &self,
        token: i32,
        position: usize,
    ) -> Result<Vec<InputPayload>, GenerateError> {
        let mut inputs = vec![
            InputPayload::Bits(vec![token as u32]),
            InputPayload::Bits(vec![position as u32]),
        ];
        if self.model.host_rows() > 0 {
            let mut history = self.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a step at position {position} after {} tokens: the host's rows need every \
                     earlier token",
                    history.len()
                )));
            }
            history.truncate(position);
            inputs.extend(host_rows(self.model, &history, &[token], 1).map(InputPayload::F32));
            history.push(token);
        }
        Ok(inputs)
    }

    /// The trace of `chunk`'s size attending to the length [`Shapes::chunk_len`] chooses for it.
    fn chunk_trace(&self, chunk: Chunk) -> &burn_tt::TracedInference {
        let len = self.shapes.chunk_len(chunk);
        self.sets[self.prefill]
            .get(Key::Chunk { c: chunk.c, len })
            .expect("a trace for every chunk size and length")
    }

    /// Replay `trace` with `inputs` and choose its next token on the card: greedy, its own
    /// token output; a sampler, [`choose`] run on the card over its logits where it left them,
    /// with the draw `u`. Only the token is read back.
    fn pick(
        &self,
        trace: &burn_tt::TracedInference,
        inputs: Vec<InputPayload>,
        u: f32,
    ) -> Result<i32, GenerateError> {
        if !self.sampler.draws() {
            return token(trace.run_outputs(inputs, &[1])?.outputs);
        }
        trace.run_outputs(inputs, &[])?;
        let logits =
            Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(trace.output_tensor(0)?));
        let device = logits.device();
        let u = Tensor::<TtBackend, 2>::from_data(TensorData::new(vec![u], [1, 1]), &device);
        let next = choose(logits, &self.sampler, Some(u));
        Ok(next
            .into_data()
            .to_vec::<i32>()
            .map_err(|e| GenerateError::Refused(format!("a sampled token came back as {e:?}")))?[0])
    }

    /// Feed `prompt` from position 0 and return the token the sampler chooses after its last,
    /// on the card (`u` its draw): only the token is read back.
    pub fn prefill_token(&self, prompt: &[i32], u: f32) -> Result<i32, GenerateError> {
        check_request(prompt, 1, self.shapes.max_len)?;
        let chunks = schedule(prompt.len(), &self.shapes.chunks);
        let last = chunks.len() - 1;
        *self.history.lock().unwrap() = prompt.to_vec();
        for (i, chunk) in chunks.into_iter().enumerate() {
            let trace = self.chunk_trace(chunk);
            let inputs = self.chunk_payloads(prompt, chunk);
            if i == last {
                return self.pick(trace, inputs, u);
            }
            trace.run_outputs(inputs, &[])?;
        }
        unreachable!("a prompt has a chunk")
    }

    /// One token at `position`: the next token the sampler chooses, on the card (`u` its draw),
    /// from the step attending to the fewest positions that include it. Only the token is read
    /// back.
    pub fn decode_token(
        &self,
        token_in: i32,
        position: usize,
        u: f32,
    ) -> Result<i32, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        let len = self.shapes.step_len(position);
        let trace = self.sets[0]
            .get(Key::Step(len))
            .ok_or_else(|| GenerateError::Refused(format!("no step attending to {len}")))?;
        let fixed = self.step_payloads(token_in, position)?;
        self.pick(trace, fixed, u)
    }

    /// `steps` tokens after `prompt`, each chosen on the card by the generator's sampler, only
    /// the tokens read back: the greedy ones are [`Self::generate`]'s.
    pub fn generate_tokens(&self, prompt: &[i32], steps: usize) -> Result<Tokens, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut draws = match self.sampler {
            Sampler::Sample { seed, .. } => Draws::new(seed),
            Sampler::Greedy => Draws::new(0),
        };
        let mut out = Tokens {
            times: Vec::with_capacity(steps),
            tokens: Vec::with_capacity(steps),
        };
        let t0 = Instant::now();
        let mut next = self.prefill_token(prompt, draws.draw())?;
        out.times.push(t0.elapsed());
        out.tokens.push(next);
        for step in 1..steps {
            let t0 = Instant::now();
            next = self.decode_token(next, prompt.len() + step - 1, draws.draw())?;
            out.times.push(t0.elapsed());
            out.tokens.push(next);
        }
        Ok(out)
    }

    /// One token at `position` (every earlier position already fed): the logits after it, from
    /// the step attending to the fewest positions that include it ([`Shapes::step_len`]).
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        self.decode_within(token, position, self.shapes.step_len(position))
    }

    /// [`Self::decode`] by the step attending to `len` positions, whatever the position: for a
    /// position at or past `len` the token does not see itself, a wrong result by construction
    /// (the negative control of the step lengths).
    #[doc(hidden)]
    pub fn decode_within(
        &self,
        token: i32,
        position: usize,
        len: usize,
    ) -> Result<Vec<f32>, GenerateError> {
        let trace = self.sets[0]
            .get(Key::Step(len))
            .ok_or_else(|| GenerateError::Refused(format!("no step attending to {len}")))?;
        let fixed = self.step_payloads(token, position)?;
        logits(trace.run_outputs(fixed, &[0])?.outputs)
    }

    /// Greedy decoding: `steps` tokens after `prompt`, as [`generate_fixed`] with the same chunk
    /// sizes computes them (and as the model's growing-cache generation, for a model whose fixed
    /// steps equal it).
    pub fn generate(&self, prompt: &[i32], steps: usize) -> Result<Generation, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Generation::new(steps);
        out.step_with(|| self.prefill(prompt))?;
        out.decode(steps, |token, step| self.decode(token, prompt.len() + step))?;
        Ok(out)
    }
}

/// `f` timed as a build event named `label` (`burn_tt::startup::note`), with the tensors it made
/// and kept beside their sources (`burn_tt::kept_made`): what a warm-up is for, and what a capture
/// should no longer make.
fn noted<R>(label: String, f: impl FnOnce() -> R) -> R {
    let (transposes, derived) = burn_tt::kept_made();
    let at = std::time::Instant::now();
    let r = f();
    let (t, d) = burn_tt::kept_made();
    burn_tt::startup::note(
        label,
        at.elapsed(),
        format!(
            "kept {} transposes, {} derived",
            t - transposes,
            d - derived
        ),
    );
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_is_fed_by_the_smallest_chunk_that_covers_it() {
        let c = |start, n, c| Chunk { start, n, c };
        assert_eq!(schedule(1, &[4, 8]), [c(0, 1, 4)]);
        assert_eq!(schedule(4, &[4, 8]), [c(0, 4, 4)]);
        assert_eq!(schedule(5, &[4, 8]), [c(0, 5, 8)]);
        assert_eq!(schedule(8, &[4, 8]), [c(0, 8, 8)]);
        assert_eq!(schedule(9, &[4, 8]), [c(0, 8, 8), c(8, 1, 4)]);
        assert_eq!(schedule(13, &[4, 8]), [c(0, 8, 8), c(8, 5, 8)]);
        assert_eq!(schedule(16, &[4, 8]), [c(0, 8, 8), c(8, 8, 8)]);
        assert_eq!(schedule(300, &[64, 256]), [c(0, 256, 256), c(256, 44, 64)]);
    }

    /// Every cache a generator is built for gets default chunks it accepts, under the scores'
    /// cap; one 64 does not divide is refused by name.
    #[test]
    fn the_default_chunks_fit_every_cache() {
        let mut caches: Vec<usize> = std::iter::successors(Some(64usize), |l| Some(l * 2))
            .take_while(|&l| l <= 32_768)
            .collect();
        caches.extend([16, 48, 192, 320, 1_000 * 64, 4_032]);
        for max_len in caches {
            let shapes = Shapes::for_cache(max_len).checked().unwrap();
            let largest = *shapes.chunks.last().unwrap();
            assert!(
                largest
                    <= score_cap(max_len)
                        .min(if max_len < LONG_CACHE {
                            256
                        } else {
                            LARGEST_DEFAULT_CHUNK
                        })
                        .min(max_len / 2)
                        .max(max_len.min(64))
            );
            assert_eq!(max_len % largest, 0, "{max_len}");
            assert!(
                shapes.chunks[0] == 64 || shapes.chunks == [max_len],
                "{max_len}"
            );
        }
        let pow2 = |hi: usize| -> Vec<usize> {
            std::iter::successors(Some(64usize), |c| Some(c * 2))
                .take_while(|&c| c <= hi)
                .collect()
        };
        // The measured defaults (2026-11-19): 256 rows under 2,048 positions, then half the
        // cache, 1,024 rows, the scores' cap.
        assert_eq!(Shapes::for_cache(512).chunks, pow2(256));
        assert_eq!(Shapes::for_cache(1024).chunks, pow2(256));
        assert_eq!(Shapes::for_cache(2048).chunks, pow2(1024));
        assert_eq!(Shapes::for_cache(4096).chunks, pow2(1024));
        assert_eq!(Shapes::for_cache(8192).chunks, pow2(512));
        assert_eq!(Shapes::for_cache(16_384).chunks, pow2(256));
        assert_eq!(Shapes::for_cache(128).chunks, [64]);
        assert_eq!(Shapes::for_cache(64).chunks, [64]);
        assert_eq!(Shapes::for_cache(320).chunks, [64]);
        assert_eq!(Shapes::for_cache(32_768).chunks, [64, 128]);
        assert_eq!(Shapes::for_cache(16).chunks, [16]);
        assert!(matches!(
            Shapes::for_cache(100).checked(),
            Err(GenerateError::Refused(_))
        ));
        assert_eq!([8192, 32_768, 1 << 20].map(score_cap), [512, 128, 64]);
    }

    #[test]
    fn requests_that_do_not_fit_are_refused_by_name() {
        assert!(matches!(
            check_request(&[1, 2, 3], 6, 7),
            Err(GenerateError::Capacity {
                needed: 8,
                max_len: 7
            })
        ));
        assert!(check_request(&[1, 2, 3], 5, 7).is_ok());
        assert!(matches!(
            check_request(&[], 1, 7),
            Err(GenerateError::Refused(_))
        ));
        assert!(matches!(
            Shapes::new(8, &[]).checked(),
            Err(GenerateError::Refused(_))
        ));
        assert!(matches!(
            Shapes::new(8, &[4, 16]).checked(),
            Err(GenerateError::Refused(_))
        ));
        assert_eq!(Shapes::new(8, &[8, 4, 8]).checked().unwrap().chunks, [4, 8]);
        let shapes = Shapes::new(512, &[64]);
        assert_eq!(shapes.steps, [64, 128, 256, 512]);
        assert_eq!(
            [0, 63, 64, 300, 511].map(|p| shapes.step_len(p)),
            [64, 64, 128, 512, 512]
        );
        assert_eq!(Shapes::new(16, &[4]).steps, [16]);
        assert_eq!(shapes.prefixes, shapes.steps);
        // A chunk attends to the smallest length that holds its rows, padding rows included.
        let chunk = |start, n, c| Chunk { start, n, c };
        assert_eq!(
            [
                chunk(0, 1, 64),
                chunk(0, 64, 64),
                chunk(64, 64, 64),
                chunk(128, 10, 64),
                chunk(192, 64, 64),
                chunk(448, 64, 64),
            ]
            .map(|c| shapes.chunk_len(c)),
            [64, 64, 128, 256, 256, 512]
        );
        assert_eq!(
            shapes.chunk_keys(),
            [(64, 64), (64, 128), (64, 256), (64, 512)]
        );
        let whole = Shapes::new(512, &[64, 256]).with_prefixes(&[]);
        assert_eq!(whole.chunk_len(chunk(0, 1, 64)), 512);
        assert_eq!(whole.chunk_keys(), [(64, 512), (256, 512)]);
        assert_eq!(
            Shapes::new(512, &[64, 256])
                .with_prefixes(&[128])
                .chunk_keys(),
            [(64, 128), (64, 512), (256, 512)]
        );
        assert!(matches!(
            Shapes {
                prefixes: vec![128],
                ..Shapes::new(512, &[64])
            }
            .checked(),
            Err(GenerateError::Refused(_))
        ));
        assert_eq!(Shapes::new(64, &[4]).with_steps(&[32]).steps, [32, 64]);
        assert!(matches!(
            Shapes {
                steps: vec![32],
                ..Shapes::new(64, &[4])
            }
            .checked(),
            Err(GenerateError::Refused(_))
        ));
    }
}
