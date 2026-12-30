//! A [`Stage`] made: its traces captured, or put back from a snapshot.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_tt::snapshot::Point;
use burn_tt::{TtDevice, TtTensor};

use super::super::decoder::{Chosen, Enter, Fed, Guessed, Left, ShardedDecoder};
#[cfg(doc)]
use super::super::TracedPipeline;
use super::{rows_of, Lane, Stage};
use crate::generate::{
    cache_over, clear_unprotected_programs, float, float_input, greedy, ids, index, input, landed,
    names, native_state, noted, snapshot_point, try_read, warming, CatchUp, FixedShapeCache,
    GenerateError, Kept, Key, Shapes, TracedBackend,
};
use crate::parallel::{with_reuse_on, StateTraces};

/// The states of a pass's caches, by shard.
type States<B> = Vec<Vec<Tensor<B, 4>>>;

/// What a stage's build is given, and what its traces are captured over.
struct Build<'m, 'a, M, B: TracedBackend> {
    model: &'m M,
    /// The stage's place in the pipeline.
    s: usize,
    shapes: &'a Shapes,
    /// By shard.
    devices: &'a [TtDevice],
    /// The tokens a round takes; 0: the stage runs none, for the last one guesses none for it.
    held: usize,
    /// The streams a pass enters a stage after the first with, by its rows ([`rows_of`]) and by shard:
    /// empty until they are made ([`Self::make_entered`]).
    entered: BTreeMap<Option<usize>, Vec<Tensor<B, 2>>>,
    /// The same as the traces read them.
    taken: BTreeMap<Option<usize>, Vec<TtTensor>>,
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> Stage<'m, M, B> {
    /// Stage `s` on `devices`, a shard each: its traces those of the last build like it, if they are
    /// kept ([`burn_tt::snapshot`]), else captured, and kept for the next process once what the build
    /// made in passing is gone from the card.
    pub(in crate::pipeline) fn new(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        slots: usize,
        devices: &[TtDevice],
    ) -> Result<Self, GenerateError> {
        let (stage, point) = {
            let _build = burn_tt::startup::span(burn_tt::startup::Stage::Build);
            let build = Build {
                model,
                s,
                shapes,
                devices,
                // Rounds only where the last stage guesses for them.
                held: if guesses > 0 { guesses + 1 } else { 0 },
                entered: BTreeMap::new(),
                taken: BTreeMap::new(),
            };
            // Where a build that is the last one's begins, that one's traces are put back in its place.
            let name = names::stage_build(s, slots, shapes, guesses);
            let point = snapshot_point::<B>(model.snapshot_identity(), &name, devices)?;
            if let Some(point) = &point {
                if let Some(stage) = build.put_back(point, slots)? {
                    return Ok(stage);
                }
            }
            (build.captured(slots)?, point)
        };
        if let Some(point) = point {
            landed::<B>(devices, &format!("stage {s}, its build"))?;
            stage.keep(point);
        }
        Ok(stage)
    }

    /// Keep the stage just built for the next process ([`Build::put_back`]).
    fn keep(&self, point: Point) {
        let mut tensors = Vec::new();
        for lane in &self.lanes {
            for (state, kept) in lane.set.state().into_iter().zip(&*lane.kept.borrow()) {
                tensors.extend_from_slice(state);
                tensors.extend(kept.tensors().cloned());
            }
        }
        tensors.extend(self.taken.values().flatten().cloned());
        let lanes = self.lanes.iter().enumerate();
        let traces = lanes.flat_map(|(i, lane)| {
            let traces = lane.set.traces().into_iter();
            traces.map(move |(key, trace)| (names::trace_in(i, key), trace))
        });
        point.save(&tensors, &traces.collect::<Vec<_>>());
    }
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> Build<'m, '_, M, B> {
    /// The steps' passes and the rounds'.
    fn steps(&self) -> impl Iterator<Item = Key> + '_ {
        let steps = self.shapes.steps.iter().map(|&len| Key::Step(len));
        let rounds = self.shapes.steps.iter().filter(|_| self.held > 0);
        steps.chain(rounds.map(|&len| Key::Round(len)))
    }

    fn chunks(&self) -> impl Iterator<Item = Key> {
        let keys = self.shapes.chunk_keys().into_iter();
        keys.map(|(c, len)| Key::Chunk { c, len })
    }

    /// Every pass that enters the stage with a token's rows or a stream's.
    fn passes(&self) -> impl Iterator<Item = Key> + '_ {
        self.steps().chain(self.chunks())
    }

    /// Whether the stage guesses, and so its chunks take the token after each row.
    fn guesses(&self) -> bool {
        self.is_last() && self.held > 0
    }

    fn is_last(&self) -> bool {
        self.model.ends()[1]
    }

    /// The lengths the guesses attend to.
    fn guess_lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.shapes.steps.iter().copied().filter(|_| self.guesses())
    }

    fn catches_up(&self) -> Option<usize> {
        self.model.catch_up_past(self.shapes.max_len)
    }

    /// A slot's traces.
    fn keys(&self) -> Vec<Key> {
        self.passes()
            .chain(self.guess_lens().map(Key::Guess))
            .chain((self.held > 0).then_some(Key::Settle))
            .chain(self.catches_up().map(|_| Key::CatchUp))
            .collect()
    }

    /// The rows of the streams the stage's passes enter with ([`Stage::taken`]).
    fn entered_rows(&self) -> BTreeSet<Option<usize>> {
        let after_the_first = self.passes().filter(|_| self.s > 0);
        after_the_first.map(|key| rows_of(key, self.held)).collect()
    }

    fn new_caches(&self) -> Vec<M::Cache> {
        let each = self.devices.iter().enumerate();
        each.map(|(r, d)| self.model.new_cache(r, self.shapes.max_len, d))
            .collect()
    }

    /// The stage of `slots` captured: as `TracedGenerator`'s build, every shape run eagerly first, so
    /// what the model keeps between calls is made before the captures.
    fn captured(mut self, slots: usize) -> Result<Stage<'m, M, B>, GenerateError> {
        let mut caches = self.new_caches();
        self.make_entered();
        self.warm_up(&mut caches)?;
        // Every slot's cache is made before any capture, as the first's.
        let others: Vec<_> = (1..slots).map(|_| self.new_caches()).collect();
        let every = std::iter::once(caches).chain(others);
        let mut lanes: Vec<_> = every.map(|c| self.lane(c)).collect::<Result<_, _>>()?;
        self.capture(&mut lanes)?;
        Ok(Stage {
            model: self.model,
            devices: self.devices.to_vec(),
            lanes,
            taken: self.taken,
            held: self.held,
        })
    }

    fn make_entered(&mut self) {
        // In the order of the passes, which is not that of their rows.
        for key in self.passes().filter(|_| self.s > 0).collect::<Vec<_>>() {
            let rows = rows_of(key, self.held);
            self.entered.entry(rows).or_insert_with(|| {
                let of = [rows.unwrap_or(1), self.model.width()];
                let zeros = |d| Tensor::zeros(of, (d, DType::F32));
                self.devices.iter().map(zeros).collect()
            });
        }
        let each = self.entered.iter();
        let each = each.map(|(&rows, x)| (rows, x.iter().map(float_input).collect()));
        self.taken = each.collect();
    }

    /// What each shard is fed of a pass of `key`.
    fn feed(&self, key: Key) -> Vec<Fed<B>> {
        let entered = self.entered.get(&rows_of(key, self.held));
        let rows = rows_of(key, self.held).unwrap_or(1);
        let follows = self.guesses() && matches!(key, Key::Chunk { .. });
        let on = |(r, d): (usize, &TtDevice)| Fed {
            enter: match entered {
                Some(x) => Enter::Streams(x[r].clone()),
                None => Enter::Tokens(ids(&vec![0; rows], d)),
            },
            start: index(0, d),
            last: index(0, d),
            next: follows.then(|| ids(&vec![0; rows], d)),
            rows: self.model.host_input(&[], &[0], rows).map(|v| {
                let of = [1, rows, self.model.host_rows()];
                Tensor::from_data(TensorData::new(v, of), d)
            }),
        };
        self.devices.iter().enumerate().map(on).collect()
    }

    fn pass(&self, key: Key, fed: Vec<Fed<B>>, caches: &[M::Cache]) -> Vec<Left<B>> {
        match key {
            Key::Chunk { len, .. } => self.model.chunk_on(fed, len, caches),
            Key::Round(len) => self.model.round_on(fed, len, caches),
            Key::Step(len) => self.model.step_on(fed, len, caches),
            Key::Fresh
            | Key::CatchUp
            | Key::Guess(_)
            | Key::Settle
            | Key::Check { .. }
            | Key::DraftRound { .. } => unreachable!("not a pass of a pipeline"),
        }
    }

    /// A position 0 on every card.
    fn zeros(&self) -> Vec<Tensor<B, 1, Int>> {
        self.devices.iter().map(|d| index(0, d)).collect()
    }

    /// The tokens after each row, and the first row's position and the last row.
    fn after(&self) -> Vec<Chosen<B>> {
        let on = |d| (ids(&vec![0; self.held], d), [index(0, d), index(0, d)]);
        self.devices.iter().map(on).collect()
    }

    /// Every pass once over `caches`, untraced.
    fn warm_up(&self, caches: &mut [M::Cache]) -> Result<(), GenerateError> {
        let s = self.s;
        let set_states = |caches: &mut [M::Cache], states: States<B>| {
            assert_eq!(states.len(), caches.len(), "a state a shard");
            let each = caches.iter_mut().zip(states);
            each.for_each(|(cache, state)| cache.set_state(state));
        };
        for key in self.passes() {
            let _warm = warming()?;
            noted(format!("stage {s}, warm-up {key:?}"), || {
                let left = self.pass(key, self.feed(key), caches).into_iter();
                let (out, states): (Vec<_>, _) = left.unzip();
                set_states(caches, states);
                for y in out {
                    try_read(y)
                        .map_err(|e| GenerateError::Refused(format!("stage {s}, {key:?}: {e}")))?;
                }
                Ok::<_, GenerateError>(())
            })?;
        }
        if self.catches_up().is_some() {
            let _warm = warming()?;
            let states = self.model.caught_up_on(caches);
            set_states(caches, states);
        }
        for len in self.guess_lens() {
            let _warm = warming()?;
            let left = self.model.guess_on(self.after(), len, caches).into_iter();
            let (out, states): (Vec<_>, _) = left.unzip();
            set_states(caches, states);
            for guess in out.into_iter().flatten() {
                guess.try_into_data().map_err(|e| {
                    GenerateError::Refused(format!("stage {s}, the guesses for {len}: {e}"))
                })?;
            }
        }
        if self.held > 0 {
            let _warm = warming()?;
            let states = self.model.settled_on(self.zeros(), caches);
            set_states(caches, states);
        }
        Ok(())
    }

    /// A slot over `caches`, its traces not captured yet.
    fn lane(&self, caches: Vec<M::Cache>) -> Result<Lane<M::Cache>, GenerateError> {
        let state = caches.iter().map(|c| native_state(c.state())).collect();
        let mut set = StateTraces::new(self.devices, state)?;
        set.set_plan_scope(names::plan_scope(self.model, self.s));
        set.set_plan_name(names::plans::<M>(format_args!("stage {}", self.s)));
        let kept = caches.iter().zip(self.devices);
        let kept = kept.map(|(cache, d)| Kept::new::<B, _>(cache, d));
        Ok(Lane {
            kept: RefCell::new(kept.collect()),
            catch_up: RefCell::new(CatchUp::new(self.catches_up())),
            caches,
            set,
        })
    }

    /// Every trace of every slot.
    ///
    /// The steps first: a plan pass keeps the L1 region of the planned capture before it
    /// (`Session::begin_trace_plan_pass`), and a small trace's lies at `DATA`'s top, where the
    /// step's products would be narrowed to stay below it.
    ///
    /// Every slot's trace of a key before the next key's: a slot's then finds the programs where the slot
    /// before left them, though that capture cleared the caches to pack its own
    /// (`TtError::ProgramsScattered`). A slot after a slot, they lay elsewhere, and two slots decoded in
    /// turn put 10-13 MB of them back a round on the second card, against 0.06 MB for one.
    fn capture(&self, lanes: &mut [Lane<M::Cache>]) -> Result<(), GenerateError> {
        for key in self.steps() {
            lanes
                .iter_mut()
                .try_for_each(|lane| self.capture_pass(lane, key))?;
        }
        for len in self.guess_lens() {
            lanes
                .iter_mut()
                .try_for_each(|lane| self.capture_guesses(lane, len))?;
        }
        for lane in lanes.iter_mut().filter(|_| self.held > 0) {
            self.capture_state(lane, Key::Settle, |kept, caches| {
                self.model.settled_on(kept, caches)
            })?;
        }
        with_reuse_on(self.devices, &mut || {
            lanes.iter_mut().try_for_each(|lane| {
                self.chunks()
                    .try_for_each(|key| self.capture_pass(lane, key))
            })
        })?;
        for lane in lanes.iter_mut().filter(|_| self.catches_up().is_some()) {
            self.capture_state(lane, Key::CatchUp, |_, caches| {
                self.model.caught_up_on(caches)
            })?;
        }
        Ok(())
    }

    fn capture_pass(&self, lane: &mut Lane<M::Cache>, key: Key) -> Result<(), GenerateError> {
        let Lane { caches, set, .. } = lane;
        let fed = self.feed(key);
        let held = |(r, fed): (usize, &Fed<B>)| {
            let mut held = vec![
                match (&fed.enter, self.taken.get(&rows_of(key, self.held))) {
                    (Enter::Tokens(t), _) => input(t),
                    (Enter::Streams(_), Some(x)) => x[r].clone(),
                    (Enter::Streams(_), None) => unreachable!("the streams a stage enters with"),
                },
            ];
            held.push(input(&fed.start));
            if matches!(key, Key::Chunk { .. } | Key::Round(_)) {
                held.push(input(&fed.last));
            }
            held.extend(fed.next.as_ref().map(input));
            held.extend(fed.rows.as_ref().map(float_input));
            held
        };
        let inputs: Vec<Vec<TtTensor>> = fed.iter().enumerate().map(held).collect();
        if matches!(key, Key::Chunk { .. }) {
            self.devices
                .iter()
                .try_for_each(clear_unprotected_programs)?;
        }
        noted(format!("stage {}, capture {key:?}", self.s), || {
            set.capture(key, &inputs, || {
                let on = |(y, state): Left<B>| {
                    let mut out = vec![float(y.clone())];
                    if self.is_last() {
                        out.push(B::int_native(greedy(y).into_primitive()));
                    }
                    (out, native_state(state))
                };
                let left = self.pass(key, fed.clone(), caches).into_iter();
                left.map(on).unzip()
            })
        })?;
        Ok(())
    }

    fn capture_guesses(&self, lane: &mut Lane<M::Cache>, len: usize) -> Result<(), GenerateError> {
        let chosen = self.after();
        let of = chosen.iter();
        let inputs = of.map(|(t, [start, last])| vec![input(t), input(start), input(last)]);
        let inputs: Vec<_> = inputs.collect();
        let key = Key::Guess(len);
        noted(format!("stage {}, capture {key:?}", self.s), || {
            lane.set.capture(key, &inputs, || {
                let on = |(out, state): Guessed<B>| {
                    let out = out.into_iter().map(|t| B::int_native(t.into_primitive()));
                    (out.collect(), native_state(state))
                };
                let left = self.model.guess_on(chosen.clone(), len, &lane.caches);
                left.into_iter().map(on).unzip()
            })
        })?;
        Ok(())
    }

    /// Capture `key`, whose one input is a count or, naming the cards alone, a position 0, and which leaves
    /// a state and nothing else.
    fn capture_state(
        &self,
        lane: &mut Lane<M::Cache>,
        key: Key,
        states: impl Fn(Vec<Tensor<B, 1, Int>>, &[M::Cache]) -> States<B>,
    ) -> Result<(), GenerateError> {
        let given = self.zeros();
        let inputs: Vec<_> = given.iter().map(|k| vec![input(k)]).collect();
        noted(format!("stage {}, capture {key:?}", self.s), || {
            lane.set.capture(key, &inputs, || {
                let states = states(given.clone(), &lane.caches).into_iter();
                let nothing = self.devices.iter().map(|_| Vec::new()).collect();
                (nothing, states.map(native_state).collect())
            })
        })?;
        Ok(())
    }

    /// The stage of `slots` that [`Stage::keep`] kept where `point` is, its caches over the state its traces
    /// read. `None` where there is none, or what was kept is not this stage's: nothing of it is left on the
    /// card then.
    fn put_back(
        &self,
        point: &Point,
        slots: usize,
    ) -> Result<Option<Stage<'m, M, B>>, GenerateError> {
        let keys = self.keys();
        let named = |i: usize| keys.iter().map(move |key| names::trace_in(i, key));
        let named: Vec<String> = (0..slots).flat_map(named).collect();
        let Some(mut kept) = point.restore(&[named]) else {
            return Ok(None);
        };
        let mut tensors = std::mem::take(&mut kept.tensors).into_iter();
        let mut lanes = Vec::with_capacity(slots);
        for i in 0..slots {
            let (mut caches, mut states, mut own) = (Vec::new(), Vec::new(), Vec::new());
            for (r, device) in self.devices.iter().enumerate() {
                // For what a cache is besides its state; the state it made is dropped.
                let cache = self.model.new_cache(r, self.shapes.max_len, device);
                let Some((cache, state, kept)) = cache_over::<B, _>(cache, &mut tensors) else {
                    return Ok(None);
                };
                caches.push(cache);
                states.push(state);
                own.push(kept);
            }
            let named = keys.iter().map(|&key| (key, names::trace_in(i, key)));
            let set = StateTraces::new(self.devices, states)?.with_traces(named, &mut kept)?;
            if set.traces().len() != keys.len() {
                return Ok(None);
            }
            lanes.push(Lane {
                kept: RefCell::new(own),
                catch_up: RefCell::new(CatchUp::new(self.catches_up())),
                caches,
                set,
            });
        }
        let mut taken = BTreeMap::new();
        for rows in self.entered_rows() {
            let each: Vec<TtTensor> = tensors.by_ref().take(self.devices.len()).collect();
            if each.len() != self.devices.len() {
                return Ok(None);
            }
            taken.insert(rows, each);
        }
        if tensors.next().is_some() {
            return Ok(None);
        }
        Ok(Some(Stage {
            model: self.model,
            devices: self.devices.to_vec(),
            lanes,
            taken,
            held: self.held,
        }))
    }
}
