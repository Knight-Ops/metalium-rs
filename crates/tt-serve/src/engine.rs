//! The generation loop: one request at a time on the thread that owns the card, each token sent
//! as it is chosen.
//!
//! A request's prompt is prefilled from position 0 (no cache is kept between requests), then each
//! chosen token is fed back until an end id, `max_tokens`, or the cache's last position. The
//! receiver going away (a client that disconnected, a stop string found) ends it at the next
//! token.

use std::sync::mpsc;

use tokio::sync::mpsc::UnboundedSender;
use tt_models::generate::TracedGenerator;
use tt_models::generate::{Draws, FixedShapeDecoder, GenerateError, Sampler, TracedBackend};
use tt_models::pipeline::{StagedDecoder, TracedPipeline};

/// What the engine drives: a traced generator, or a test's stand-in.
pub trait Decoder {
    /// Positions the cache holds: a prompt and its reply together fit in them.
    fn max_len(&self) -> usize;
    /// Prefill `prompt` from position 0 and choose the token after it (a sampler's noise read
    /// from `draws`).
    fn first(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError>;
    /// Feed `token` at `position` and choose the token after it.
    fn next(
        &self,
        token: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError>;
    /// `steps` greedy tokens after `prompt` by the generator's own loop
    /// (`TracedGenerator::generate_tokens`, which the model gates hold to HuggingFace): the
    /// oracle a gate checks the engine's replies against. `None` for a decoder that has none.
    /// Sampled picks replay their captured choices, or run them eagerly
    /// (`TracedGenerator::set_sampler_capture`): a gate's comparison of the two. Nothing for a
    /// decoder that captures nothing.
    fn set_sampler_capture(&self, on: bool) {
        let _ = on;
    }
    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        let _ = (prompt, steps);
        None
    }
}

impl<M: FixedShapeDecoder<B>, B: TracedBackend> Decoder for TracedGenerator<'_, M, B> {
    fn set_sampler_capture(&self, on: bool) {
        TracedGenerator::set_sampler_capture(self, on);
    }

    fn max_len(&self) -> usize {
        TracedGenerator::max_len(self)
    }

    fn first(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        self.prefill_token_with(prompt, sampler, draws)
    }

    fn next(
        &self,
        token: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        self.decode_token_with(token, position, sampler, draws)
    }

    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        // The server's generators are built by `TracedGenerator::new`: their own sampler is greedy.
        Some(self.generate_tokens(prompt, steps).map(|t| t.tokens))
    }
}

/// A model's layers in two stages, one on each of two cards (Qwen4).
impl<B: TracedBackend, M: StagedDecoder<B> + Sync> Decoder for TracedPipeline<'_, M, B> {
    fn set_sampler_capture(&self, on: bool) {
        TracedPipeline::set_sampler_capture(self, on);
    }

    fn max_len(&self) -> usize {
        TracedPipeline::max_len(self)
    }

    fn first(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        self.prefill_token_with(prompt, sampler, draws)
    }

    fn next(
        &self,
        token: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        self.decode_token_with(token, position, sampler, draws)
    }

    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        Some(self.generate_tokens(prompt, steps).map(|t| t.tokens))
    }
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end id: OpenAI's `stop`.
    Stop,
    /// `max_tokens`, or the cache's last position: OpenAI's `length`.
    Length,
}

/// What the engine sends about a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// The next token of the reply (an end id is not sent).
    Token(u32),
    /// The reply's end.
    End(Finish),
    /// The card refused or failed the request; nothing follows.
    Failed(String),
}

/// One request.
pub struct Job {
    pub prompt: Vec<u32>,
    /// The most tokens the reply takes; fewer where the cache ends first.
    pub max_tokens: usize,
    pub sampler: Sampler,
    /// Ids that end the reply.
    pub stops: Vec<u32>,
    pub events: UnboundedSender<Event>,
}

/// The tokens a reply after a prompt of `prompt` tokens can take in a cache of `max_len`
/// positions: the prompt's positions, and one for each token fed back (the last is not).
pub fn room(prompt: usize, max_len: usize) -> usize {
    (max_len + 1).saturating_sub(prompt)
}

/// How many tokens `job`'s reply may take in a cache of `max_len` positions, or why it is refused.
pub(crate) fn budget(job: &Job, max_len: usize) -> Result<usize, String> {
    let n = job.prompt.len();
    if n == 0 {
        return Err("an empty prompt".into());
    }
    match job.max_tokens.min(room(n, max_len)) {
        0 if job.max_tokens == 0 => Err("max_tokens is 0".into()),
        0 => Err(format!(
            "a prompt of {n} tokens: the model's context holds {max_len} positions"
        )),
        budget => Ok(budget),
    }
}

/// Run `job` on `decoder`.
pub fn run_job<D: Decoder + ?Sized>(decoder: &D, job: Job) {
    let send = |e: Event| job.events.send(e).is_ok();
    let n = job.prompt.len();
    let budget = match budget(&job, decoder.max_len()) {
        Ok(b) => b,
        Err(why) => {
            send(Event::Failed(why));
            return;
        }
    };
    let mut draws = match job.sampler {
        Sampler::Sample { seed, .. } => Draws::new(seed),
        Sampler::Greedy => Draws::new(0),
    };
    let prompt: Vec<i32> = job.prompt.iter().map(|&t| t as i32).collect();
    let mut next = match decoder.first(&prompt, &job.sampler, &mut draws) {
        Ok(t) => t,
        Err(e) => {
            send(Event::Failed(e.to_string()));
            return;
        }
    };
    let mut made = 0;
    loop {
        let id = next as u32;
        if job.stops.contains(&id) {
            send(Event::End(Finish::Stop));
            return;
        }
        if !send(Event::Token(id)) {
            return;
        }
        made += 1;
        if made == budget {
            send(Event::End(Finish::Length));
            return;
        }
        if job.events.is_closed() {
            return;
        }
        next = match decoder.next(next, n + made - 1, &job.sampler, &mut draws) {
            Ok(t) => t,
            Err(e) => {
                send(Event::Failed(e.to_string()));
                return;
            }
        };
    }
}

/// Serve `jobs` in order until every sender is gone.
pub fn run<D: Decoder + ?Sized>(decoder: &D, jobs: mpsc::Receiver<Job>) {
    for job in jobs {
        run_job(decoder, job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// A decoder whose next token is `script[position]`, recording each call's position.
    struct Script {
        max_len: usize,
        script: Vec<i32>,
        calls: RefCell<Vec<usize>>,
    }

    impl Decoder for Script {
        fn max_len(&self) -> usize {
            self.max_len
        }
        fn first(&self, prompt: &[i32], _: &Sampler, _: &mut Draws) -> Result<i32, GenerateError> {
            self.calls.borrow_mut().push(prompt.len() - 1);
            Ok(self.script[prompt.len() - 1])
        }
        fn next(
            &self,
            _: i32,
            position: usize,
            _: &Sampler,
            _: &mut Draws,
        ) -> Result<i32, GenerateError> {
            assert!(position < self.max_len, "fed past the cache");
            self.calls.borrow_mut().push(position);
            Ok(self.script[position])
        }
    }

    fn job(prompt: usize, max_tokens: usize) -> (Job, tokio::sync::mpsc::UnboundedReceiver<Event>) {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        (
            Job {
                prompt: vec![7; prompt],
                max_tokens,
                sampler: Sampler::Greedy,
                stops: vec![99],
                events: tx,
            },
            rx,
        )
    }

    fn events(mut rx: tokio::sync::mpsc::UnboundedReceiver<Event>) -> Vec<Event> {
        let mut v = Vec::new();
        while let Ok(e) = rx.try_recv() {
            v.push(e);
        }
        v
    }

    fn script(max_len: usize, script: Vec<i32>) -> Script {
        Script {
            max_len,
            script,
            calls: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn a_reply_ends_at_an_end_id_which_is_not_sent() {
        let d = script(16, vec![0, 10, 11, 99, 12, 0, 0, 0]);
        let (j, rx) = job(2, 100);
        run_job(&d, j);
        assert_eq!(
            events(rx),
            [Event::Token(10), Event::Token(11), Event::End(Finish::Stop)]
        );
        assert_eq!(*d.calls.borrow(), [1, 2, 3]);
    }

    #[test]
    fn max_tokens_ends_a_reply_without_feeding_its_last_token() {
        let d = script(16, (0..16).map(|i| 20 + i).collect());
        let (j, rx) = job(3, 2);
        run_job(&d, j);
        assert_eq!(
            events(rx),
            [
                Event::Token(22),
                Event::Token(23),
                Event::End(Finish::Length)
            ]
        );
        assert_eq!(*d.calls.borrow(), [2, 3]);
    }

    #[test]
    fn the_cache_s_end_ends_a_reply() {
        // 4 positions, a prompt of 3: tokens at positions 3 (fed) and 4 (not fed), so 2.
        assert_eq!(room(3, 4), 2);
        let d = script(4, (0..8).map(|i| 20 + i).collect());
        let (j, rx) = job(3, 100);
        run_job(&d, j);
        assert_eq!(
            events(rx),
            [
                Event::Token(22),
                Event::Token(23),
                Event::End(Finish::Length)
            ]
        );
    }

    #[test]
    fn prompts_that_do_not_fit_are_refused_by_name() {
        let d = script(4, vec![0; 8]);
        let (j, rx) = job(5, 10);
        run_job(&d, j);
        match &events(rx)[..] {
            [Event::Failed(e)] => assert!(e.contains("5 tokens"), "{e}"),
            other => panic!("{other:?}"),
        }
        assert!(d.calls.borrow().is_empty());
    }

    #[test]
    fn a_receiver_that_leaves_ends_the_reply() {
        let d = script(64, vec![5; 64]);
        let (j, rx) = job(1, 50);
        drop(rx);
        run_job(&d, j);
        assert!(d.calls.borrow().len() <= 1);
    }
}
