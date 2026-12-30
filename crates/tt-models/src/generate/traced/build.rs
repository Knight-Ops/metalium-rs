//! Building a [`TracedGenerator`]: its traces captured, or put back from a snapshot.

use burn::tensor::{DType, Tensor};
use burn_tt::{SharedStateTraces, TtDevice};

use super::super::decoder::{FixedShapeCache, FixedShapeDecoder};
use super::super::host_rows::host_tensor;
use super::super::kept::{cache_over, CatchUp, Kept};
use super::super::sampled_choices::SampledChoices;
use super::super::sampler::Sampler;
#[cfg(doc)]
use super::super::shapes::schedule;
use super::super::shapes::{Shapes, PROBE_REFUSE_CHUNKS_FROM};
use super::super::trace_io::{
    chosen_on_card, clear_unprotected_programs, float_input, ids, index, input, landed,
    native_state, snapshot_point, with_chunk_reuse, TracedBackend,
};
use super::super::{names, noted, try_read, warming, GenerateError};
use super::{Key, TracedGenerator};

/// The warm-up pass of `key`, `run`, whose logits are read back; `what` it was, in an error.
fn warm_pass<B: TracedBackend>(
    key: Key,
    what: &str,
    run: impl FnOnce() -> Tensor<B, 2>,
) -> Result<(), GenerateError> {
    let _warm = warming()?;
    noted(format!("warm-up {key:?}"), || match try_read(run()) {
        Ok(_) => Ok(()),
        Err(e) => Err(GenerateError::Refused(format!("{what}: {e}"))),
    })
}

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedGenerator<'m, M, B> {
    /// [`Self::build_under`] under the model's contract, if it was made for one.
    pub(super) fn build(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        let build = || {
            let (built, point) = Self::build_under(model, shapes, device, private, sampler)?;
            // Once what the build made in passing is gone from the card.
            if let Some(point) = point {
                landed::<B>(&[*device], "the traces' build")?;
                built.keep(point);
            }
            Ok(built)
        };
        match model.numerics() {
            Some(numerics) => burn_tt::with_numerics(numerics, build),
            None => build(),
        }
    }

    /// The traces a build of `shapes` makes, over one cache.
    fn keys(model: &M, shapes: &Shapes) -> Vec<Key> {
        let steps = shapes.steps.iter();
        let held = model.held_rows() > 0;
        let rounds = steps.clone().filter(|_| held).map(|&l| Key::Round(l));
        let past = model.catch_up_past(shapes.max_len);
        (steps.map(|&l| Key::Step(l)))
            .chain(rounds)
            .chain(held.then_some(Key::Settle))
            .chain(model.has_fresh_state().then_some(Key::Fresh))
            .chain(
                shapes
                    .chunk_keys()
                    .into_iter()
                    .map(|(c, len)| Key::Chunk { c, len }),
            )
            .chain(past.is_some().then_some(Key::CatchUp))
            .collect()
    }

    /// Keep what was just built for the next process ([`Self::put_back`]).
    fn keep(&self, point: burn_tt::snapshot::Point) {
        let set = &self.sets[0];
        let mut tensors = set.state().to_vec();
        tensors.extend(self.kept.borrow().tensors().cloned());
        let traces = set.traces().map(|(key, t)| (names::trace(key), t.into()));
        point.save(&tensors, &traces.collect::<Vec<_>>());
    }

    /// The build [`Self::keep`] kept where `point` is, if there is one of `shapes`: all its chunk sizes, or
    /// those the card took of them ([`Self::capture_chunks`]).
    fn put_back(
        model: &'m M,
        point: &burn_tt::snapshot::Point,
        shapes: &Shapes,
        device: &TtDevice,
        sampler: &Sampler,
        numerics: burn_tt::Numerics,
    ) -> Result<Option<Self>, GenerateError> {
        let fewer = |n: usize| Shapes {
            chunks: shapes.chunks[..n].to_vec(),
            ..shapes.clone()
        };
        let of: Vec<(Shapes, Vec<Key>)> = (1..=shapes.chunks.len())
            .rev()
            .map(fewer)
            .map(|s| (s.clone(), Self::keys(model, &s)))
            .collect();
        let named = |keys: &Vec<Key>| keys.iter().map(names::trace).collect();
        let sets: Vec<Vec<String>> = of.iter().map(|(_, keys)| named(keys)).collect();
        let Some(mut kept) = point.restore(&sets) else {
            return Ok(None);
        };
        let which = (sets.iter()).position(|s| {
            s.len() == kept.traces.len() && s.iter().all(|n| kept.traces.contains_key(n))
        });
        let (shapes, keys) = &of[which.expect("restored as one of them")];
        let mut tensors = kept.tensors.into_iter();
        let Some((cache, state, own)) =
            cache_over::<B, _>(model.new_cache(shapes.max_len, device), &mut tensors)
        else {
            return Ok(None);
        };
        if tensors.next().is_some() {
            return Ok(None);
        }
        let traces = keys.iter().map(|&key| {
            let trace = kept.traces.remove(&names::trace(key));
            (key, trace.expect("restored by these names"))
        });
        let set = SharedStateTraces::new(state)?.with_traces(traces.collect::<Vec<_>>())?;
        let past = model.catch_up_past(shapes.max_len);
        Ok(Some(Self {
            model,
            shapes: shapes.clone(),
            caches: vec![cache],
            sets: vec![set],
            prefill: 0,
            sampler: *sampler,
            numerics,
            choices: SampledChoices::new(),
            history: Default::default(),
            catch_up: vec![std::cell::RefCell::new(CatchUp::new(past))],
            chose: Default::default(),
            kept: std::cell::RefCell::new(own),
            earlier: Default::default(),
        }))
    }

    fn build_under(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<(Self, Option<burn_tt::snapshot::Point>), GenerateError> {
        let _build = burn_tt::startup::span(burn_tt::startup::Stage::Build);
        let numerics = burn_tt::numerics(*device)?;
        let mut shapes = shapes.rounded(|l| model.length_block(l)).checked()?;
        let max_len = shapes.max_len;
        let point = match private {
            true => None,
            false => snapshot_point::<B>(
                model.snapshot_identity(),
                &names::card_build(&shapes),
                &[*device],
            )?,
        };
        if let Some(point) = &point {
            let back = Self::put_back(model, point, &shapes, device, &sampler, numerics)?;
            if let Some(back) = back {
                return Ok((back, None));
            }
        }
        let mut caches = vec![model.new_cache(max_len, device)];
        if private {
            caches.push(model.new_cache(max_len, device));
        }
        for cache in &mut caches {
            Self::warm_up(model, &shapes, cache, device)?;
        }
        let mut sets = Vec::with_capacity(caches.len());
        for cache in &caches {
            let mut set = SharedStateTraces::new(native_state(cache.state()))?;
            set.set_plan_scope(names::plan_scope(model, private));
            // Whether a prompt has a cache of its own is part of the name: the two builds' first
            // traces find the arena and the units' program caches as differently.
            set.set_plan_name(names::plans::<M>(format_args!("private {private}")));
            sets.push(set);
        }

        let kept = Kept::new::<B, _>(&caches[caches.len() - 1], device);

        Self::capture_steps(model, &shapes, &mut sets[0], &caches[0], device)?;
        if model.held_rows() > 0 {
            Self::capture_rounds(model, &shapes, &mut sets[0], &caches[0], device)?;
        }
        let prefill = caches.len() - 1;
        shapes.chunks = with_chunk_reuse(device, || {
            Self::capture_chunks(model, &shapes, &mut sets[prefill], &caches[prefill], device)
        })?;
        // The catch-up of each cache, last: its one input, a position (0), names the device.
        let past = model.catch_up_past(max_len);
        if past.is_some() {
            for (set, cache) in sets.iter_mut().zip(&caches) {
                let start = index::<B>(0, device);
                let sp = input(&start);
                noted(format!("capture {:?}", Key::CatchUp), || {
                    set.capture(Key::CatchUp, &[&sp], || {
                        (Vec::new(), native_state(model.caught_up(cache)))
                    })
                })?;
            }
        }
        let catch_up = sets
            .iter()
            .map(|_| std::cell::RefCell::new(CatchUp::new(past)))
            .collect();
        let built = Self {
            model,
            shapes,
            caches,
            sets,
            prefill,
            sampler,
            numerics,
            choices: SampledChoices::new(),
            history: Default::default(),
            catch_up,
            chose: Default::default(),
            kept: std::cell::RefCell::new(kept),
            earlier: Default::default(),
        };
        Ok((built, point))
    }

    /// An eager pass of each kind over `cache`, a step of each length and a chunk of each size, so that
    /// what the model keeps between calls (a weight transposed once for its product, a zero row) is in
    /// place before the captures, which then read it rather than make it.
    ///
    /// Each one is needed even where nothing is kept beside a source (Qwen4's four layers): with none,
    /// the first capture refused a model table's first upload (run `1796692371`); with the first only,
    /// each chunk's plan pass made that chunk's state, Chunk(8)'s planned capture was refused for it, and
    /// every trace's words moved with the allocations (run `1796692421`). A shape the card refuses is
    /// returned by name, so a caller can choose a shorter cache.
    fn warm_up(
        model: &M,
        shapes: &Shapes,
        cache: &mut M::Cache,
        device: &TtDevice,
    ) -> Result<(), GenerateError> {
        let kept = |t: &Tensor<B, 4>| matches!(t.dtype(), DType::F32 | DType::BF16);
        if let Some(t) = cache.state().iter().find(|t| !kept(t)) {
            return Err(GenerateError::Refused(format!(
                "a cache in {:?}: traced generation keeps an F32 or BF16 cache",
                t.dtype()
            )));
        }
        for &len in &shapes.steps {
            let what = format!("the step attending to {len} positions");
            warm_pass(Key::Step(len), &what, || {
                let rows = host_tensor(model, &[], &[0], 1, device);
                let (l, state) =
                    model.step_with(ids(&[0], device), index(0, device), rows, len, cache);
                cache.set_state(state);
                l
            })?;
        }
        let t = model.held_rows();
        for &len in shapes.steps.iter().filter(|_| t > 0) {
            let what = format!("the pass of {t} tokens attending to {len} positions");
            warm_pass(Key::Round(len), &what, || {
                let rows = host_tensor(model, &[], &vec![0; t], t, device);
                let (tokens, at) = (ids(&vec![0; t], device), index(1, device));
                let none = index(0, device);
                let (l, state) = model.round_with(tokens, at, none, rows, len, cache);
                cache.set_state(state);
                cache.set_state(model.settled(index(1, device), cache));
                l
            })?;
        }
        if model.has_fresh_state() {
            let _warm = warming()?;
            cache.set_state(model.fresh_state(cache));
        }
        for (c, len) in shapes.chunk_keys() {
            let what = format!("the chunk of {c} tokens attending to {len} positions");
            warm_pass(Key::Chunk { c, len }, &what, || {
                let rows = host_tensor(model, &[], &[0], c, device);
                let tokens = ids(&vec![0; c], device);
                let (start, last) = (index(0, device), index(0, device));
                let chunk = match model.has_fresh_state() {
                    true => M::chunk_continued_with,
                    false => M::chunk_with,
                };
                let (l, state) = chunk(model, tokens, start, last, rows, len, cache);
                cache.set_state(state);
                l
            })?;
        }
        if model.catch_up_past(shapes.max_len).is_some() {
            let _warm = warming()?;
            cache.set_state(model.caught_up(cache));
        }
        Ok(())
    }

    /// Capture a step of each length the steps attend to.
    fn capture_steps(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<(), GenerateError> {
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
                set.capture(Key::Step(len), &inputs, || {
                    let (token, position) = (token.clone(), position.clone());
                    let (y, state) = model.step_with(token, position, rows.clone(), len, cache);
                    (chosen_on_card(y), native_state(state))
                })
            })?;
        }
        Ok(())
    }

    /// Capture a round ([`Self::round`]) at each length the steps attend to, and [`Key::Settle`].
    fn capture_rounds(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<(), GenerateError> {
        let t = model.held_rows();
        let kept = index::<B>(0, device);
        let kp = input(&kept);
        for &len in &shapes.steps {
            let tokens = ids::<B>(&vec![0; t], device);
            let start = index::<B>(1, device);
            let rows = host_tensor(model, &[], &vec![0; t], t, device);
            let (tp, sp) = (input(&tokens), input(&start));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &kp];
            inputs.extend(rp.as_ref());
            noted(format!("capture {:?}", Key::Round(len)), || {
                set.capture(Key::Round(len), &inputs, || {
                    let (tokens, start) = (tokens.clone(), start.clone());
                    let (y, state) =
                        model.round_with(tokens, start, kept.clone(), rows.clone(), len, cache);
                    (chosen_on_card(y), native_state(state))
                })
            })?;
        }
        noted(format!("capture {:?}", Key::Settle), || {
            set.capture(Key::Settle, &[&kp], || {
                let state = model.settled(kept.clone(), cache);
                (Vec::new(), native_state(state))
            })
        })?;
        Ok(())
    }

    /// Capture a chunk trace for each size and length `shapes` names, over `cache`: the sizes
    /// captured, ascending. A size whose capture the device refuses (a chunk's exchanges past a
    /// sender's descriptors, its programs past the cache) is dropped with every larger one, named
    /// on stderr, its traces released: prompts take the largest that fit ([`schedule`]). The
    /// smallest refused is the build's error.
    fn capture_chunks(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<Vec<usize>, GenerateError> {
        if model.has_fresh_state() {
            // The pass reads the cache alone; its one input, the prompt's start (0), names the
            // device (a trace takes at least one). Its first run, the capture's, starts the next
            // prompt as `prefill` would.
            let start = index::<B>(0, device);
            let sp = input(&start);
            noted(format!("capture {:?}", Key::Fresh), || {
                set.capture(Key::Fresh, &[&sp], || {
                    (Vec::new(), native_state(model.fresh_state(cache)))
                })
            })?;
        }
        let mut kept = shapes.chunks.clone();
        for (c, len) in shapes.chunk_keys() {
            if !kept.contains(&c) {
                break;
            }
            let tokens = ids::<B>(&vec![0; c], device);
            let start = index::<B>(0, device);
            let last = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], c, device);
            let (tp, sp, lp) = (input(&tokens), input(&start), input(&last));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &lp];
            inputs.extend(rp.as_ref());
            let probe = PROBE_REFUSE_CHUNKS_FROM.load(std::sync::atomic::Ordering::Relaxed);
            if c < probe {
                clear_unprotected_programs(device)?;
            }
            let got = noted(format!("capture {:?}", Key::Chunk { c, len }), || {
                if c >= probe {
                    return Err(burn_tt::TtError::Device(format!(
                        "chunks of {c} rows (probe_refuse_chunks_from)"
                    )));
                }
                set.capture(Key::Chunk { c, len }, &inputs, || {
                    let chunk = match model.has_fresh_state() {
                        true => M::chunk_continued_with,
                        false => M::chunk_with,
                    };
                    let (y, state) = chunk(
                        model,
                        tokens.clone(),
                        start.clone(),
                        last.clone(),
                        rows.clone(),
                        len,
                        cache,
                    );
                    (chosen_on_card(y), native_state(state))
                })
            });
            if let Err(e) = got {
                let smaller: Vec<usize> = kept.iter().copied().filter(|&k| k < c).collect();
                // The cache must stay a multiple of the largest chunk (`Shapes::checked`).
                match smaller.last() {
                    Some(&largest) if shapes.max_len % largest == 0 => {
                        eprintln!(
                            "tt-models: chunks of {c} rows refused ({e}); prompts take chunks of \
                             up to {largest}"
                        );
                        for key in set.keys() {
                            if matches!(key, Key::Chunk { c: k, .. } if k >= c) {
                                set.remove(key);
                            }
                        }
                        kept = smaller;
                    }
                    _ => return Err(e.into()),
                }
            }
        }
        Ok(kept)
    }
}
