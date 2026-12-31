//! Choosing a product's blocks by timing the candidates on the card.

use tt_device::Transport;

use super::probes::unrepaired;
use super::{Session, UNREPAIRED_SEGMENTS};
use crate::matmul::{Fidelity, SrcRoute};
use crate::tensor::{self, Arithmetic, Operand, Product, TensorError};

/// [`Session::probe_block_scores`]: a candidate's block, reuse and measured time, us, to the
/// score compared. A one-tile-row candidate that is no block has the block `[0, 0, 0]`.
pub type BlockScores = fn([usize; 3], tensor::Reuse, f64) -> f64;

/// Candidates [`tensor::BlockStream::Measured`] times for a product's question, at most: the
/// first ([`tensor::block_stream_candidates`]) and the climbs' ([`tensor::block_stream_neighbours`]).
pub const MEASURE_MOST: usize = 64;
/// Climbs a measured choice makes, from this many of the listed candidates timed fastest. One
/// climb from the fastest alone kept whichever peak the first round's order led to: H1's LoFi
/// product (`[2048,2048]@[2048,16384]`, BF16 x BFP8, 120 units) chose `[8, 4, 9]` (~1,470 us)
/// in three processes, climbing from `[7, 4, 9]`, and `[6, 4, 12]` (1,673 us) in one, whose
/// neighbours do not lead there (2026-11-14, card 0, `1794620711` against `1794620526`).
pub const MEASURE_STARTS: usize = 3;
/// Candidates within this share of the fastest are timed again ([`MEASURE_ROUNDS`]) before one
/// is kept: near ties are inside a replay's noise (H1's HiFi2 product chose `[9, 3, 9]`,
/// `[8, 3, 9]` and `[8, 2, 9]` in four processes, 1,971-2,025 us).
pub const MEASURE_TIE: f64 = 0.03;
/// Near ties ([`MEASURE_TIE`]) timed again, at most, the fastest first.
pub const MEASURE_FINALISTS: usize = 3;
/// Times each near tie takes in all, in interleaved rounds; the median of its scores decides.
pub const MEASURE_ROUNDS: usize = 3;
/// About how long a measured candidate's trace runs, us: copies of a small product enough for it.
pub const MEASURE_SPAN_US: f64 = 2000.0;
/// Copies of a product a measured candidate's trace holds, at most.
pub const MEASURE_COPIES_MOST: usize = 16;
/// What a climb's step must gain, a share of the time, to be taken.
pub const MEASURE_GAIN: f64 = 0.01;
/// Replays that warm a measured candidate's trace before it is timed ([`Session::time_product`]).
pub const MEASURE_WARMUPS: usize = 2;
/// Replays of a measured candidate's trace whose fastest is its time: what else the host does only
/// adds to one.
pub const MEASURE_RUNS: usize = 5;

/// How a measurement's line says a shortlist answered it ([`crate::shortlist`]).
const SHORT_BY: &str = "from an earlier build's fastest, ";

/// A product's time from traces of `copies` and `2 copies` of it, us: their difference a copy
/// ([`Session::time_product`]). `None` where the difference does not resolve one: the longer
/// trace no slower, or by less than a thousandth of the shorter, which no product of a trace
/// can be (noise, not a time). And whether to believe it: what it leaves the shorter trace beside its
/// products is no more than [`REPLAY_MOST_US`] and a tenth of it.
pub(super) fn product_time(once: f64, twice: f64, copies: usize) -> Option<(f64, bool)> {
    let d = twice - once;
    let believed = once - d <= REPLAY_MOST_US + 0.1 * once;
    (d.is_finite() && d > once * 1e-3).then(|| (d / copies.max(1) as f64, believed))
}

/// [`product_time`] of the first pair of traces that resolves and is believed, of three: `pair` takes
/// the times of a trace of `copies` products and of one of twice as many, or says why one did not
/// capture, which ends it. Where no pair resolves the candidate is [`Untimed::Skipped`].
///
/// A difference that does not resolve (noise made the longer trace no slower) is timed
/// again; still unresolved, the candidate is skipped and named, never taken as
/// infinitely fast (it once won a 1.7B `qkv` at 256 rows, 0.0 us, 2026-11-26). So is one
/// whose products take far less than the shorter trace did: a host held up
/// during that trace alone timed Muse Glimmer's `down` at 3.6, 277 and 440 us for 1,150, and a
/// chunk ran 5-17% slower for the blocks it chose (2026-12-23). Three such, and the longest
/// stands, the least far off.
pub(super) fn resolved_time(
    copies: usize,
    mut pair: impl FnMut() -> Result<(f64, f64), Untimed>,
) -> Result<f64, Untimed> {
    let mut last = (0.0, 0.0);
    let mut doubted: Option<f64> = None;
    for _ in 0..3 {
        let (once, twice) = pair()?;
        match product_time(once, twice, copies) {
            Some((us, true)) => return Ok(us),
            Some((us, false)) => doubted = Some(doubted.map_or(us, |d| d.max(us))),
            None => last = (once, twice),
        }
    }
    doubted.ok_or_else(|| {
        Untimed::Skipped(format!(
            "its time did not resolve: {copies} copies {:.1} us, {} copies {:.1} us",
            last.0,
            2 * copies,
            last.1
        ))
    })
}

/// Why a candidate has no time.
pub(super) enum Untimed {
    /// It did not capture (its programs or buffers do not fit, say), or its time did not resolve: a
    /// measurement skips it.
    Skipped(String),
    /// The card or the session failed: the measurement stops.
    Failed(TensorError),
}

impl From<TensorError> for Untimed {
    fn from(e: TensorError) -> Self {
        Untimed::Failed(e)
    }
}

/// What a replay costs whatever it holds, at most, us: starting every unit's stream, its programs put
/// back and the sync (0.05-0.4 ms before the first unit starts, card 0, `1798032505`, `1798046670`).
const REPLAY_MOST_US: f64 = 500.0;

/// The copies of a product a candidate's trace holds, one alone taking `us`: enough that it runs
/// ~[`MEASURE_SPAN_US`], a small product's differences being otherwise inside a replay's noise.
fn copies_for(us: f64) -> usize {
    ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
}

impl<T: Transport> Session<T> {
    /// Whether a product the block cache has no answer for is measured
    /// ([`tensor::BlockStream::Measured`], on by default). Off, nothing is timed: the question is
    /// kept as unanswered ([`tensor::unanswered_questions`]) and the product runs what a failed
    /// measurement leaves it (`Auto`'s block; a one-tile-row product unshared), for the process
    /// and nowhere else. For a transport whose times mean nothing (a card that executes nothing:
    /// `tt-dummy`), so that a build there takes the choices a pinned block file gives and no
    /// others.
    pub fn set_measurement(&mut self, on: bool) {
        self.settings.measurement = on;
    }

    /// A gate's scores in place of the times [`tensor::BlockStream::Measured`] measures: each
    /// candidate still runs (a capture is still paused for it), and `scores` maps its block,
    /// reuse and measured time to what is compared, least first. With `Some`, candidates are
    /// measured on ttsim too, whose times say nothing: there each of a candidate's traces is
    /// replayed once. `None`: the times.
    #[cfg(any(test, feature = "test-probes"))]
    pub fn probe_block_scores(&mut self, scores: Option<BlockScores>) {
        self.settings.block_scores = scores;
    }

    /// Whether a candidate is run only to see that it runs: a gate's scores decide, and the
    /// simulator's times, which they are given, say nothing.
    fn times_are_unused(&mut self) -> bool {
        self.settings.block_scores.is_some() && self.is_simulated()
    }

    /// The question `op(A) @ op(B)` asks of the block planner here ([`tensor::BlockQuestion`]): its
    /// route from the operands' formats, its units this session's spread for it. `None` where it
    /// cannot run as 2-D blocks. A sweep's (`silicon_probe_block_sweep`).
    pub fn block_question_of<'a>(
        &mut self,
        a: impl Into<Operand<'a>>,
        b: impl Into<Operand<'a>>,
        fidelity: Fidelity,
    ) -> Result<Option<tensor::BlockQuestion>, TensorError> {
        let (a, b) = (a.into(), b.into());
        let Some(route) = SrcRoute::edges(a.tensor.format(), b.tensor.format()) else {
            return Ok(None);
        };
        let product = Product::new(a, b, self.arithmetic(route, fidelity));
        let [mt, kt, nt] = product.mkn().map(|d| d.div_ceil(32));
        let units = self.spread_for_product(mt * nt * kt);
        self.block_question(product, units)
    }

    fn block_question(
        &self,
        product: Product<'_>,
        units: usize,
    ) -> Result<Option<tensor::BlockQuestion>, TensorError> {
        let Arithmetic { route, fidelity } = product.how;
        tensor::product_question(
            product.mkn(),
            product.transposed(),
            route,
            fidelity,
            units,
            self.settings.pipeline,
        )
    }

    /// What `op(A) @ op(B)` run as `block` with `reuse` costs inside a trace, us: traces of
    /// `copies` and of twice as many products back to back, each replayed
    /// ([`MEASURE_WARMUPS`] replays to warm, the fastest of [`MEASURE_RUNS`], each synced), the
    /// difference a product. What a replay costs whatever it holds (starting every unit's stream,
    /// most of a small product's time alone) cancels: a product timed alone favours blocks that
    /// leave units out, which a model's trace does not pay for (ViT-Tiny's products timed alone
    /// chose blocks 2-5x "faster" that ran the model 11% slower, F4b.2). In the arena the product
    /// would plan in now; outside a capture; the session's own block mode and reuse are kept.
    pub fn time_product(
        &mut self,
        product: Product<'_>,
        budget: u64,
        block: tensor::BlockStream,
        reuse: tensor::Reuse,
        copies: usize,
    ) -> Result<f64, TensorError> {
        self.time_candidate(product, budget, block, reuse, copies)
            .map_err(|e| match e {
                Untimed::Skipped(cause) => {
                    TensorError::Shape(format!("a measured candidate did not capture: {cause}"))
                }
                Untimed::Failed(e) => e,
            })
    }

    /// [`Session::time_product`], with a candidate that does not capture told apart from a failure
    /// of the card or the session ([`Untimed`]).
    fn time_candidate(
        &mut self,
        product: Product<'_>,
        budget: u64,
        block: tensor::BlockStream,
        reuse: tensor::Reuse,
        copies: usize,
    ) -> Result<f64, Untimed> {
        let kept = (self.settings.block_stream, self.settings.reuse);
        self.settings.block_stream = block;
        let copies = copies.max(1);
        let unused = self.times_are_unused();
        let set = self.set_operand_reuse(reuse).map_err(Untimed::from);
        let r = set.and_then(|()| {
            let mut pair = || {
                let once = self.replay_time(product, budget, copies)?;
                Ok((once, self.replay_time(product, budget, 2 * copies)?))
            };
            match unused {
                true => pair().map(|(once, _)| once),
                false => resolved_time(copies, pair),
            }
        });
        self.settings.block_stream = kept.0;
        self.set_operand_reuse(kept.1)?;
        r
    }

    /// The fastest replay of a trace of `copies` products `op(A) @ op(B)` back to back, us
    /// ([`Session::time_product`]).
    fn replay_time(
        &mut self,
        product: Product<'_>,
        budget: u64,
        copies: usize,
    ) -> Result<f64, Untimed> {
        self.begin_trace()?;
        // A candidate whose programs do not fit does not capture, and is skipped: in segments,
        // its time would hold their copies, and its replay could copy over a paused capture's.
        let segments = self.settings.program_segments;
        self.settings.program_segments = segments && unrepaired(UNREPAIRED_SEGMENTS);
        let mut outs = Vec::with_capacity(copies);
        let mut made = Ok(());
        for _ in 0..copies {
            match self.matmul_dram(product.a, product.b, product.how, budget) {
                Ok(out) => outs.push(out),
                Err(e) => {
                    made = Err(e);
                    break;
                }
            }
        }
        let ended = self.end_trace();
        self.settings.program_segments = segments;
        let captured = match made {
            Ok(()) => ended,
            Err(e) => {
                if let Ok(id) = ended {
                    let _ = self.release_trace(id);
                }
                Err(e)
            }
        };
        let id = match captured {
            Ok(id) => id,
            Err(e) => {
                for out in outs {
                    let _ = self.free(out);
                }
                return Err(Untimed::Skipped(e.to_string()));
            }
        };
        let (warmups, runs) = if self.times_are_unused() {
            (0, 1)
        } else {
            (MEASURE_WARMUPS, MEASURE_RUNS)
        };
        let mut times = Vec::with_capacity(runs);
        let ran = (0..warmups + runs).try_for_each(|i| {
            let start = std::time::Instant::now();
            self.replay(id)?;
            self.sync()?;
            if i >= warmups {
                times.push(start.elapsed().as_secs_f64() * 1e6);
            }
            Ok::<(), TensorError>(())
        });
        for out in outs {
            let _ = self.free(out);
        }
        let released = self.release_trace(id);
        ran.and(released)?;
        Ok(times.into_iter().fold(f64::INFINITY, f64::min))
    }

    /// Under [`tensor::BlockStream::Measured`] and [`tensor::Reuse::Auto`], time a one-tile-row
    /// product of several rows ([`tensor::ThinQuestion`], W3's batched decode) unshared, with
    /// `A` pulled from each of [`tensor::THIN_PULL_HOLDERS`] holders a group, and with `K`
    /// streamed in each of [`tensor::thin_blocks`] that fits (review D1), alone or with `A` pulled
    /// from each of [`tensor::THIN_BLOCK_HOLDERS`] holders a group, the first time it is planned, in
    /// [`MEASURE_ROUNDS`] interleaved rounds, and keep the least median for the process
    /// ([`tensor::thin_measured_choice`]). Each is timed alone: what a step's units read ahead of a
    /// block is paid in the ops before it, and counting it as free chose no faster step
    /// (failed-approaches, 2026-12-23). In a capture only, as [`Session::measure_product`]; not on
    /// ttsim. A measurement that fails keeps it unshared.
    pub(super) fn measure_thin(&mut self, product: Product<'_>, budget: u64, units: usize) {
        let Some(q) = tensor::ThinQuestion::of(product, units) else {
            return;
        };
        if self.settings.reuse != tensor::Reuse::Auto
            || tensor::thin_measured_choice(&q).is_known()
            || !self.settings.batching
            || (self.settings.block_scores.is_none() && self.is_simulated())
            || self.capture.as_ref().is_some_and(|c| c.planned)
        {
            return;
        }
        if !self.settings.measurement {
            tensor::note_unanswered(tensor::Question::Thin(q));
            tensor::note_thin_measured(q, None, Vec::new());
            return;
        }
        // Another card's thread may be timing the same product: its answer is this one's too.
        let _asking = tensor::ask(tensor::Question::Thin(q));
        if tensor::thin_measured_choice(&q).is_known() {
            return;
        }
        let _span = crate::startup::span(crate::startup::Stage::Measure);
        let candidates = thin_candidates(&q);
        let was = tensor::thin_shortlisted(&q, &candidates);
        let timed = self.paused_to_measure("a thin product's reuse", |s| {
            let recoveries = s.counters.recoveries;
            let kept = s.settings.reuse;
            let set = s.set_operand_reuse(tensor::Reuse::Off);
            let single = set
                .map_err(Untimed::from)
                .and_then(|()| s.replay_time(product, budget, 1));
            s.set_operand_reuse(kept)?;
            let copies = match single {
                Ok(us) => copies_for(us),
                Err(Untimed::Skipped(cause)) => {
                    return Err(TensorError::Shape(format!("unshared: {cause}")));
                }
                Err(Untimed::Failed(e)) => return Err(e),
            };
            let time = |s: &mut Self, candidates: &[Option<tensor::ThinChoice>]| {
                s.thin_medians(&q, product, budget, (copies, recoveries), candidates)
            };
            // An earlier build's fastest alone, where they take the times they took.
            if let Some(was) = &was {
                let listed: Vec<_> = was.iter().map(|w| w.0).collect();
                let now = time(s, &listed)?;
                if crate::shortlist::holds(was, &now) {
                    return Ok((now, listed.len(), true));
                }
            }
            Ok((time(s, &candidates)?, candidates.len(), false))
        });
        let counted = timed.as_ref().map_or((0, candidates.len() as u32), |t| {
            (t.0.len() as u32, (t.1 - t.0.len()) as u32)
        });
        let short = timed.as_ref().is_ok_and(|t| t.2);
        self.count_measured(timed.is_ok(), short, counted);
        match timed {
            Ok((timed, ..)) => {
                // A gate's scores are no card's times.
                if !short && (self.settings.block_scores.is_none() || self.is_simulated()) {
                    tensor::note_thin_shortlist(&q, &candidates, &timed);
                }
                let choice = thin_fastest(&q, &timed, short);
                tensor::note_thin_measured(q, choice, timed);
            }
            Err(e) => {
                // Not silent: the product then runs unshared for the rest of the process.
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: one-tile-row {:?} on {units} units not measured \
                     ({e}); it runs unshared",
                    q.tiles
                );
                tensor::note_thin_measured(q, None, Vec::new());
            }
        }
    }

    /// Each candidate's median of [`MEASURE_ROUNDS`] interleaved rounds, traces of `copies` products
    /// each; one that does not capture is left out. A tile reset since the session counted
    /// `recoveries` ends the measurement.
    fn thin_medians(
        &mut self,
        q: &tensor::ThinQuestion,
        product: Product<'_>,
        budget: u64,
        (copies, recoveries): (usize, u64),
        candidates: &[Option<tensor::ThinChoice>],
    ) -> Result<tensor::ThinTrials, TensorError> {
        let scores = self.settings.block_scores;
        let mut times: Vec<(Option<tensor::ThinChoice>, Vec<f64>)> =
            candidates.iter().map(|&c| (c, Vec::new())).collect();
        for _ in 0..MEASURE_ROUNDS {
            for (c, us) in &mut times {
                let (block, reuse) = thin_mode(*c);
                let t = match self.time_candidate(product, budget, block, reuse, copies) {
                    Ok(t) => Ok(t),
                    Err(Untimed::Skipped(cause)) => Err(cause),
                    Err(Untimed::Failed(e)) => return Err(e),
                };
                if self.counters.recoveries != recoveries {
                    return Err(TensorError::Shape(format!(
                        "{c:?}: a tile was reset ({t:?})"
                    )));
                }
                match t {
                    Ok(t) => us.push(scores.map_or(t, |f| {
                        let block = match block {
                            tensor::BlockStream::Fixed(block) => block,
                            _ => [0; 3],
                        };
                        f(block, reuse, t)
                    })),
                    Err(cause) => eprintln!(
                        "TT_MATMUL_BLOCK=measured: one-tile-row {:?} on {} units: {c:?} did not \
                         capture, skipped: {cause}",
                        q.tiles, q.units
                    ),
                }
            }
        }
        Ok(times
            .iter()
            .filter(|(_, us)| !us.is_empty())
            .map(|(c, us)| (*c, median(us)))
            .collect())
    }

    /// Under [`tensor::BlockStream::Measured`], time the candidates of `op(A) @ op(B)`'s question
    /// on `units` units the first time it is planned ([`tensor::block_stream_candidates`], `A`
    /// pulled from [`crate::tile_op::reuse::AUTO_HOLDERS`] under [`tensor::Reuse::Auto`]), climb from
    /// each of the [`MEASURE_STARTS`] fastest one step at a time while a step gains
    /// [`MEASURE_GAIN`] ([`tensor::block_stream_neighbours`]), at most [`MEASURE_MOST`] timed,
    /// time the near ties again ([`MEASURE_TIE`], [`MEASURE_FINALISTS`], [`MEASURE_ROUNDS`]), and
    /// keep the one of least median for the process ([`tensor::measured_choice`]). Only in a capture, which is paused for it
    /// ([`Session::paused`]), and not in one applying a plan: its plan pass measured what it
    /// plans. An eager product runs `Auto`'s block ([`tensor::BlockStream::Measured`]). Not on ttsim, whose times say nothing (but see
    /// [`Session::probe_block_scores`]). A measurement that fails keeps `Auto`'s block.
    pub(super) fn measure_product(&mut self, product: Product<'_>, budget: u64, units: usize) {
        let Ok(Some(q)) = self.block_question(product, units) else {
            return;
        };
        if tensor::measured_choice(&q).is_known()
            || !self.settings.batching
            || (self.settings.block_scores.is_none() && self.is_simulated())
            || self.capture.as_ref().is_some_and(|c| c.planned)
        {
            return;
        }
        // Another card's thread may be timing the same product: its answer is this one's too.
        let _asking = tensor::ask(tensor::Question::Block(q));
        if tensor::measured_choice(&q).is_known() {
            return;
        }
        let _span = crate::startup::span(crate::startup::Stage::Measure);
        let pull = match self.settings.reuse {
            tensor::Reuse::Off => None,
            tensor::Reuse::Auto => Some(tensor::Reuse::Pull {
                holders: crate::tile_op::reuse::AUTO_HOLDERS,
                b_holders: None,
            }),
            r => Some(r),
        };
        let candidates = tensor::block_stream_candidates(&q, pull);
        let Some(&first) = candidates.first() else {
            tensor::note_measured(q, None, None);
            return;
        };
        if !self.settings.measurement {
            tensor::note_unanswered(tensor::Question::Block(q));
            tensor::note_measured(q, Some(first), None);
            return;
        }
        let was = tensor::shortlisted(&q, &candidates);
        let most = MEASURE_MOST + was.as_ref().map_or(0, Vec::len);
        let mut search = BlockSearch {
            q,
            product,
            budget,
            pull,
            copies: 1,
            most,
            timed: Vec::new(),
            refused: Vec::new(),
        };
        let mut counted = (0, 0);
        let mut short = false;
        let what = format!("the {:?} product's blocks", q.tiles);
        let timed = self.paused_to_measure(&what, |s| {
            search.set_copies(s, first)?;
            // An earlier build's fastest alone, where they take the times they took.
            if let Some(was) = &was {
                for c in std::iter::once(first).chain(was.iter().map(|w| w.0)) {
                    search.time(s, c)?;
                }
                short = crate::shortlist::holds(was, &search.scores());
            }
            if !short {
                for &c in &candidates {
                    search.time(s, c)?;
                }
            }
            if search.timed.is_empty() {
                let (c, cause) = &search.refused[0];
                return Err(TensorError::Shape(format!(
                    "no candidate captured ({:?} did not: {cause})",
                    c.block
                )));
            }
            // From each of the fastest listed; from the fastest alone of a short list, which is what
            // an earlier search's climbs led to.
            let climbs = if short { 1 } else { MEASURE_STARTS };
            for from in search.ranked().into_iter().take(climbs) {
                search.climb(s, from)?;
            }
            let (chosen, us) = search.decide(s)?;
            counted = (search.timed.len() as u32, search.refused.len() as u32);
            search.say(chosen, short);
            // `Auto`'s own time, if it captured (it is the first listed).
            let auto = search
                .timed
                .iter()
                .find(|t| t.choice == first)
                .map_or(f64::NAN, |t| t.us);
            if !short && (s.settings.block_scores.is_none() || s.is_simulated()) {
                tensor::note_shortlist(&q, &candidates, &search.scores());
            }
            tensor::note_trials(
                q,
                (
                    search.timed.iter().map(|t| (t.choice, t.us)).collect(),
                    search.refused.iter().map(|r| r.0).collect(),
                ),
            );
            Ok((chosen, [auto, us]))
        });
        self.count_measured(timed.is_ok(), short, counted);
        tensor::note_measurement(q, first, timed);
    }
}

/// The median of `v`, which holds at least one time.
fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What a one-tile-row product is timed as: unshared, `A` pulled, and `K` streamed in one-tile-row
/// blocks, alone and with `A` pulled, where one fits (review D1): a block that does not would time
/// the unshared product again.
fn thin_candidates(q: &tensor::ThinQuestion) -> Vec<Option<tensor::ThinChoice>> {
    use tensor::ThinChoice;
    let units = q.units;
    let fits = |block: [usize; 3]| {
        tensor::block_stream_choice(
            tensor::BlockStream::Fixed(block),
            q.tiles,
            units,
            f64::INFINITY,
            q.route,
            q.fidelity,
        )
        .is_some()
    };
    let blocks: Vec<[usize; 3]> = tensor::thin_blocks([q.tiles[1], q.tiles[2]], units)
        .into_iter()
        .filter(|&b| fits(b))
        .collect();
    let holders = |of: &'static [usize]| of.iter().copied().filter(move |&h| h < units);
    let pulled = holders(&tensor::THIN_BLOCK_HOLDERS)
        .flat_map(|h| blocks.iter().map(move |&b| ThinChoice::PulledBlock(b, h)));
    std::iter::once(None)
        .chain(holders(&tensor::THIN_PULL_HOLDERS).map(|h| Some(ThinChoice::Pull(h))))
        .chain(blocks.iter().map(|&b| Some(ThinChoice::Block(b))))
        .chain(pulled.map(Some))
        .collect()
}

/// The session's modes that run a one-tile-row product as `c`.
fn thin_mode(c: Option<tensor::ThinChoice>) -> (tensor::BlockStream, tensor::Reuse) {
    use tensor::{BlockStream, Reuse, ThinChoice};
    let pull = |holders| Reuse::Pull {
        holders,
        b_holders: None,
    };
    match c {
        None => (BlockStream::Off, Reuse::Off),
        Some(ThinChoice::Pull(holders)) => (BlockStream::Off, pull(holders)),
        Some(ThinChoice::Block(block)) => (BlockStream::Fixed(block), Reuse::Off),
        Some(ThinChoice::PulledBlock(block, holders)) => (BlockStream::Fixed(block), pull(holders)),
    }
}

/// The fastest of `timed`, said with the next four.
fn thin_fastest(
    q: &tensor::ThinQuestion,
    timed: &tensor::ThinTrials,
    short: bool,
) -> Option<tensor::ThinChoice> {
    let mut ranked = timed.clone();
    ranked.sort_by(|x, y| x.1.total_cmp(&y.1));
    let best: Vec<String> = ranked
        .iter()
        .take(5)
        .map(|(c, us)| match c {
            None => format!("unshared {us:.2}"),
            Some(c) => format!("{c:?} {us:.2}"),
        })
        .collect();
    let by = if short { SHORT_BY } else { "" };
    eprintln!(
        "TT_MATMUL_BLOCK=measured: {} rows of one tile row, {:?} on {} units, {}us: {}",
        q.m,
        q.tiles,
        q.units,
        by,
        best.join("; ")
    );
    ranked.first().and_then(|t| t.0)
}

/// A candidate [`BlockSearch`] timed.
#[derive(Clone, Copy)]
struct TimedBlock {
    choice: tensor::BlockChoice,
    /// What is compared, least first: `us`, or a gate's score of it ([`BlockScores`]).
    score: f64,
    us: f64,
}

/// The search for a product's block ([`Session::measure_product`]): what it asks, and what it has
/// timed so far.
struct BlockSearch<'a> {
    q: tensor::BlockQuestion,
    product: Product<'a>,
    budget: u64,
    /// How a candidate may share its reads ([`tensor::block_stream_candidates`]).
    pull: Option<tensor::Reuse>,
    /// The products a candidate's trace holds ([`copies_for`]).
    copies: usize,
    /// The candidates timed or refused, at most.
    most: usize,
    timed: Vec<TimedBlock>,
    /// The candidates that did not capture, and why: skipped, not the measurement's end. Which
    /// candidates a climb reaches depends on the times, so stopping at the first that does not fit
    /// would leave a product on `Auto`'s block in some processes and not in others.
    refused: Vec<(tensor::BlockChoice, String)>,
}

impl BlockSearch<'_> {
    /// `timed`, `c`'s, with a failure of the card named: its recovery resets tiles, which makes
    /// every trace captured so far stale, so what failed must not be lost. A run that failed inside
    /// the capture comes back as one that did not capture, but the session has counted a recovery
    /// since `recoveries`: a failure too, not a skip.
    fn settled<T: Transport>(
        &self,
        s: &Session<T>,
        c: tensor::BlockChoice,
        recoveries: u64,
        timed: Result<f64, Untimed>,
    ) -> Result<f64, Untimed> {
        let e = match timed {
            Err(Untimed::Skipped(cause)) if s.counters.recoveries != recoveries => {
                TensorError::Shape(format!("a tile was reset: {cause}"))
            }
            Err(Untimed::Failed(e)) => e,
            timed => return timed,
        };
        eprintln!(
            "TT_MATMUL_BLOCK=measured: {:?} on {} units: candidate {:?} {:?} failed on the card, \
             the measurement ends: {e}",
            self.q.tiles, self.q.units, c.block, c.reuse
        );
        Err(Untimed::Failed(e))
    }

    /// Take [`BlockSearch::copies`] from the time of one product run as `first`. Where that does not
    /// capture it stays 1: `first` is timed again with the others, where a refusal is recorded.
    fn set_copies<T: Transport>(
        &mut self,
        s: &mut Session<T>,
        first: tensor::BlockChoice,
    ) -> Result<(), TensorError> {
        let kept = (s.settings.block_stream, s.settings.reuse);
        let recoveries = s.counters.recoveries;
        s.settings.block_stream = tensor::BlockStream::Fixed(first.block);
        let set = s.set_operand_reuse(first.reuse);
        let single = set
            .map_err(Untimed::from)
            .and_then(|()| s.replay_time(self.product, self.budget, 1));
        s.settings.block_stream = kept.0;
        s.set_operand_reuse(kept.1)?;
        match self.settled(s, first, recoveries, single) {
            Ok(us) => self.copies = copies_for(us),
            Err(Untimed::Skipped(_)) => {}
            Err(Untimed::Failed(e)) => return Err(e),
        }
        Ok(())
    }

    /// `c`, timed once.
    fn once<T: Transport>(
        &self,
        s: &mut Session<T>,
        c: tensor::BlockChoice,
    ) -> Result<TimedBlock, Untimed> {
        let fixed = tensor::BlockStream::Fixed(c.block);
        let recoveries = s.counters.recoveries;
        let us = s.time_candidate(self.product, self.budget, fixed, c.reuse, self.copies);
        let us = self.settled(s, c, recoveries, us)?;
        let score = (s.settings.block_scores).map_or(us, |f| f(c.block, c.reuse, us));
        Ok(TimedBlock {
            choice: c,
            score,
            us,
        })
    }

    /// Time `c`, unless it was, or the search has timed its most.
    fn time<T: Transport>(
        &mut self,
        s: &mut Session<T>,
        c: tensor::BlockChoice,
    ) -> Result<(), TensorError> {
        if self.timed.len() + self.refused.len() >= self.most
            || self.timed.iter().any(|t| t.choice == c)
            || self.refused.iter().any(|(t, _)| *t == c)
        {
            return Ok(());
        }
        match self.once(s, c) {
            Ok(t) => self.timed.push(t),
            Err(Untimed::Skipped(cause)) => self.refused.push((c, cause)),
            Err(Untimed::Failed(e)) => return Err(e),
        }
        Ok(())
    }

    fn scores(&self) -> Vec<(tensor::BlockChoice, f64)> {
        self.timed.iter().map(|t| (t.choice, t.score)).collect()
    }

    /// What was timed, the fastest first; equal scores in the order timed.
    fn ranked(&self) -> Vec<TimedBlock> {
        let mut r = self.timed.clone();
        r.sort_by(|x, y| x.score.total_cmp(&y.score));
        r
    }

    /// Climb from `at`, one step at a time while a step gains [`MEASURE_GAIN`].
    fn climb<T: Transport>(
        &mut self,
        s: &mut Session<T>,
        mut at: TimedBlock,
    ) -> Result<(), TensorError> {
        loop {
            let near = tensor::block_stream_neighbours(&self.q, at.choice, self.pull);
            for &n in &near {
                self.time(s, n)?;
            }
            // This climb's own step: the fastest of its neighbours timed (another climb's peak is
            // reached only by stepping there).
            let next = (self.timed.iter())
                .filter(|t| near.contains(&t.choice))
                .min_by(|x, y| x.score.total_cmp(&y.score));
            match next {
                Some(&next) if next.score < at.score * (1.0 - MEASURE_GAIN) => at = next,
                _ => return Ok(()),
            }
        }
    }

    /// The choice, and its time, us: of the near ties ([`MEASURE_TIE`]), timed again in interleaved
    /// rounds, the one of least median score.
    fn decide<T: Transport>(
        &self,
        s: &mut Session<T>,
    ) -> Result<(tensor::BlockChoice, f64), TensorError> {
        let ranked = self.ranked();
        let within = ranked[0].score * (1.0 + MEASURE_TIE);
        let mut finalists: Vec<(tensor::BlockChoice, Vec<f64>, Vec<f64>)> = ranked
            .iter()
            .take(MEASURE_FINALISTS)
            .filter(|t| t.score <= within)
            .map(|t| (t.choice, vec![t.score], vec![t.us]))
            .collect();
        if finalists.len() > 1 {
            for _ in 1..MEASURE_ROUNDS {
                for (c, scored, us) in &mut finalists {
                    // It captured once; not again would be the session's fault.
                    let again = self.once(s, *c).map_err(|e| match e {
                        Untimed::Skipped(cause) => TensorError::Shape(format!(
                            "{:?} captured, then did not: {cause}",
                            c.block
                        )),
                        Untimed::Failed(e) => e,
                    })?;
                    scored.push(again.score);
                    us.push(again.us);
                }
            }
        }
        let chosen = finalists
            .iter()
            .min_by(|x, y| median(&x.1).total_cmp(&median(&y.1)))
            .expect("the fastest is within its own tie");
        Ok((chosen.0, median(&chosen.2)))
    }

    /// Say what was refused, what was chosen, and the fastest five, so that two processes' choices
    /// can be told a tie from a fault.
    fn say(&self, chosen: tensor::BlockChoice, short: bool) {
        let q = &self.q;
        for (i, (c, cause)) in self.refused.iter().enumerate() {
            eprintln!(
                "TT_MATMUL_BLOCK=measured: {:?} on {} units: candidate {} of {} that did not \
                 capture, skipped: {:?} {:?}: {cause}",
                q.tiles,
                q.units,
                i + 1,
                self.refused.len(),
                c.block,
                c.reuse
            );
        }
        let by = if short { SHORT_BY } else { "" };
        let best: Vec<String> = (self.ranked().iter().take(5))
            .map(|t| format!("{:?} {:?} {:.2}", t.choice.block, t.choice.reuse, t.us))
            .collect();
        eprintln!(
            "TT_MATMUL_BLOCK=measured: {:?} on {} units: {} candidates timed, {} skipped; \
             {}{:?} {:?} chosen; the fastest, us: {}",
            q.tiles,
            q.units,
            self.timed.len(),
            self.refused.len(),
            by,
            chosen.block,
            chosen.reuse,
            best.join("; ")
        );
    }
}
