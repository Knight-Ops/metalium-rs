//! [`Qwen4`] over a [`Qwen4Cache`]: the pass a chunk, a step and a pass of guesses share.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};

use super::cache::{Passed, Qwen4Cache};
use super::Qwen4;
use crate::generate::FixedShapeCache;
use crate::pipeline::Enter;
use crate::qwen35::At;
use crate::short_conv::After;
use burn_tt::profile::section;

impl<B: Backend> Qwen4<B> {
    /// The width of the host's n-gram rows, 0 where the layer that reads them is not here.
    pub(super) fn host_rows_width(&self) -> usize {
        match self.span.contains(&self.config.ple_layer) {
            true => self.config.ple_dim,
            false => 0,
        }
    }

    /// One fixed-shape pass over `cache` of the layers here: `enter`, the tokens (`[1, t]`) or the
    /// streams the layers before left (`[t, streams]`), at `at` with the tokens' host rows `rows`
    /// (`[1, t, ple_dim]`), attending to the cache's first `len` positions. The logits `[1, vocab]`
    /// of the step's token or the chunk's row `last` (a held pass's, `[t, vocab]`, of every token), or
    /// before the last layers the streams `[t, streams]`, and the new state. Each row's arithmetic is
    /// [`Self::streams`]'.
    ///
    /// `next`: the token after each row (`[1, t]`), a chunk's for the guesser, whose keys it writes.
    pub(super) fn fixed(
        &self,
        enter: Enter<B>,
        rows: Option<Tensor<B, 3>>,
        at: At<B>,
        next: Option<Tensor<B, 2, Int>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> Passed<B> {
        let mut pass = self.layers_pass(enter, rows, at.clone(), len, cache, false);
        let (Some(mtp), Some(g)) = (self.guesser(), &cache.guessing) else {
            return pass;
        };
        let _s = section::<B>(&g.seen.device(), "guesser");
        let streams = pass.streams.clone().expect("the last layers' streams");
        let row = match &at {
            At::Held { .. } => streams.clone(),
            At::Step(_) => streams.clone().repeat_dim(0, self.held_rows),
            At::Chunk { last, .. } => {
                let row = streams.clone().select(0, last.clone());
                row.repeat_dim(0, self.held_rows)
            }
        };
        pass.state.extend(match (at, next) {
            (At::Chunk { start, .. }, Some(next)) => {
                let x = Enter::Streams(mtp.fused(streams, next));
                let at = At::Held { start };
                (mtp.layer().layers_pass(x, None, at, len, &g.cache, true)).state
            }
            _ => g.cache.state(),
        });
        pass.state.push(row.reshape(g.seen.dims()));
        pass
    }

    /// The guesser's tokens after `chosen[last]`, the model's greedy choice for each by the guesser's
    /// layer, each `[1, 1]`; and the new state. `chosen` (`[1, held_rows]`) are the tokens after each
    /// row of the last pass, the first at position `start` (`[1]`); past `last` (`[1]`) they are
    /// anything: what those rows write is written again before anything reads it.
    pub(super) fn guesses_after(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        let mtp = self.guesser().expect("a guesser");
        let mut g = *cache.guessing.clone().expect("a cache with a guesser's");
        let mut x = mtp.fused(
            g.seen
                .clone()
                .reshape([self.held_rows, self.config.streams()]),
            chosen,
        );
        let mut at = start.clone();
        let mut guesses = Vec::new();
        for i in 1..self.held_rows {
            let held = At::Held { start: at };
            let pass =
                (mtp.layer()).layers_pass(Enter::Streams(x), None, held, len, &g.cache, false);
            g.cache.set_state(pass.state);
            let (mut out, mut own) = (pass.out, pass.streams.expect("the layer's streams"));
            if i == 1 {
                (out, own) = (out.select(0, last.clone()), own.select(0, last.clone()));
            }
            let guess = crate::generate::greedy(out);
            guesses.push(guess.clone());
            at = start.clone() + last.clone() + i as i64;
            x = match i + 1 < self.held_rows {
                true => mtp.fused(own, guess),
                false => break,
            };
        }
        let mut state = cache.own_state();
        state.extend(g.cache.state());
        state.push(g.seen);
        (guesses, state)
    }

    /// `cache`'s state past the first `kept` (`[1]`, 0 to all) tokens of its last held pass
    /// ([`Self::held_pass`]), one tensor for each of the cache's, in its order: the recurrent states
    /// take those tokens' updates and no others'. The keys and values need nothing: what the
    /// refused tokens wrote lies past the sequence's end, masked until it is written again. After it
    /// nothing is pending (`kept` 0 until the next held pass).
    pub fn settle_held(&self, kept: Tensor<B, 1, Int>, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        let m = &self.config.mixer;
        let mut state = cache.state();
        assert!(!cache.held.is_empty(), "a cache with room for held updates");
        let last = kept.sub_scalar(1);
        let refused = cache.hybrid.padding_after(m, &last, self.held_rows);
        let running = cache.running();
        let nets = self.layers.iter().filter_map(|l| l.linear_attn.as_ref());
        let flat = |t: &Tensor<B, 4>| {
            let [_, _, rows, w] = t.dims();
            t.clone().reshape([1, rows, w])
        };
        for ((net, held), at) in nets.zip(&cache.held).zip(running.chunks(2)) {
            let (mut conv, mut s) = (flat(&state[at[0]]), state[at[1]].clone());
            net.settle(
                m,
                flat(held),
                &refused,
                &mut conv,
                &mut s,
                self.delta_blocks,
            );
            state[at[0]] = conv.unsqueeze_dim::<4>(1);
            state[at[1]] = s;
        }
        if let Some(ple) = &cache.ple {
            let held = cache.held.last().expect("the n-gram layer's inputs");
            let mut conv = flat(ple);
            let past = conv.dims()[1];
            let rows = crate::short_conv::carry(cache.hybrid.positions(), &last, past);
            After::Ending(rows).advance(&mut conv, flat(held));
            state[*running.last().expect("the n-gram state")] = conv.unsqueeze_dim::<4>(1);
        }
        state
    }

    /// A pass of [`Self::set_held_rows`]' tokens (as [`Enter`]) from `start` (`[1]`) that may yet be
    /// refused, over a cache with nothing pending ([`Self::settle_held`]): the logits after each,
    /// `[t, vocab]` (before the last layers their streams `[t, streams]`), and the new state, whose
    /// recurrent states are the old ones and whose held updates are these tokens'.
    pub fn held_pass(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> Passed<B> {
        self.fixed(enter, rows, At::Held { start }, None, len, cache)
    }
}
