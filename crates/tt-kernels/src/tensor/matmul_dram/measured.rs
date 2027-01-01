//! The blocks this process has measured: the questions, their answers, and who is asking.

use std::collections::{HashMap, HashSet};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};

use super::choices_file::{
    block_line, decode_choice, decode_thin, encode_choice, encode_thin, thin_line, ChoicesFile,
};
use super::reads::Reuse;
use super::thin::{ThinChoice, ThinQuestion, ThinTrials};
use crate::matmul::{Fidelity, SrcRoute};

#[cfg(doc)]
use super::{choices_file::use_block_cache, measured_fits, BlockStream};

/// Who chose a product's block ([`ProductPlan`](super::block_model::ProductPlan)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BlockSource {
    /// The planner's model, as the mode asks ([`BlockStream::Auto`]).
    Planner,
    /// The planner's model under [`BlockStream::Measured`]: nothing was timed for this product (a
    /// capture that applies a plan, measurement off or failed, a batched product), or what was
    /// does not fit here.
    Unmeasured,
    /// Timed on the card by this process.
    Measured,
    /// Timed by an earlier process, read from the choices' file ([`use_block_cache`]).
    File,
    /// Asked for by the caller or `TT_MATMUL_BLOCK`.
    Forced,
}

impl std::fmt::Display for BlockSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(match self {
            BlockSource::Planner => "planner",
            BlockSource::Unmeasured => "planner, not measured",
            BlockSource::Measured => "measured",
            BlockSource::File => "file",
            BlockSource::Forced => "forced",
        })
    }
}

/// What a blocked product's block depends on ([`block_stream_plan`](super::block_stream_plan)): its tiles, which
/// operands are read transposed, units, route (its operands' formats) and fidelity, and the other paths'
/// modelled time.
/// [`BlockStream::Measured`] times each question once a process. Not the arena: a residency
/// plan pass plans in the whole arena and its planned capture below its region, which is placed
/// above what every op of the pass needed, so a block chosen in the pass is the capture's too;
/// one that does not fit where it is asked runs `Auto`'s ([`measured_fits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockQuestion {
    pub tiles: [usize; 3],
    /// `A` and `B` read transposed: a gradient's product of the same tiles is another question.
    pub transposed: [bool; 2],
    pub units: usize,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    pub(super) other_bits: u64,
}

impl BlockQuestion {
    /// The other paths' modelled time, us ([`blocked_paths_model`](super::blocked_paths_model)).
    pub fn other_us(&self) -> f64 {
        f64::from_bits(self.other_bits)
    }
}

/// What [`BlockStream::Measured`] runs a question's product as: the block, and how its units
/// share their reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockChoice {
    pub block: [usize; 3],
    pub reuse: Reuse,
}

/// What is known of a question's choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measured<C> {
    /// Not measured yet.
    NotYet,
    /// Measured, and the product is best run without one: unblocked, or its reads unshared.
    Without,
    Choice(C),
}

impl<C> Measured<C> {
    fn known(choice: Option<C>) -> Self {
        choice.map_or(Measured::Without, Measured::Choice)
    }

    pub fn is_known(&self) -> bool {
        !matches!(self, Measured::NotYet)
    }

    /// The choice, if one is known.
    pub fn choice(self) -> Option<C> {
        match self {
            Measured::Choice(c) => Some(c),
            Measured::NotYet | Measured::Without => None,
        }
    }
}

/// A question's choice, and the times it was chosen by: `Auto`'s block (unpulled) and the
/// choice's, us. No times where it was not timed (a measurement that failed keeps `Auto`'s).
pub(in crate::tensor) type BlockAnswer = (Option<BlockChoice>, Option<[f64; 2]>);

/// What this process knows of its products' blocks, and what it is finding out: one for the process,
/// as two cards ask the same questions.
#[derive(Default)]
pub(in crate::tensor) struct BlockChoices {
    blocks: HashMap<BlockQuestion, BlockAnswer>,
    /// What each block was chosen from.
    trials: HashMap<BlockQuestion, Trials>,
    /// Each one-tile-row product's choice (`None`: unshared), and every candidate's time.
    thin: HashMap<ThinQuestion, (Option<ThinChoice>, ThinTrials)>,
    /// What earlier processes measured, and where this one keeps what it does.
    pub(super) file: Option<ChoicesFile>,
    /// The questions answered from the file.
    pub(in crate::tensor) from_file: HashSet<Question>,
    /// The questions being measured now, each by one thread ([`ask`]).
    asked: Vec<Question>,
    /// The questions left unanswered, measurement being off ([`unanswered_questions`]).
    unanswered: Vec<Question>,
}

static CHOICES: LazyLock<Mutex<BlockChoices>> = LazyLock::new(Mutex::default);

/// Told when a question is no longer asked.
static ANSWERED: Condvar = Condvar::new();

/// The process's choices. A thread that panicked while it held them left none half written.
pub(in crate::tensor) fn choices() -> MutexGuard<'static, BlockChoices> {
    CHOICES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl BlockChoices {
    /// A choice that an earlier process measured ([`use_block_cache`]) is kept for this one. One that
    /// does not fit where it is asked runs `Auto`'s, as a measured one does ([`measured_fits`]).
    fn block(&mut self, q: &BlockQuestion) -> Measured<BlockChoice> {
        if let Some((choice, _)) = self.blocks.get(q) {
            return Measured::known(*choice);
        }
        let filed = (self.file.as_ref()).and_then(|f| f.blocks.get(&format!("{q:?}")));
        let Some(&answer) = filed else {
            return Measured::NotYet;
        };
        self.from_file.insert(Question::Block(*q));
        self.blocks.insert(*q, answer);
        Measured::known(answer.0)
    }

    /// [`BlockChoices::block`], of a one-tile-row product. From the file, nothing timed.
    fn thin(&mut self, q: &ThinQuestion) -> Measured<ThinChoice> {
        if let Some((choice, _)) = self.thin.get(q) {
            return Measured::known(*choice);
        }
        let filed = (self.file.as_ref()).and_then(|f| f.thin.get(&format!("{q:?}")));
        let Some(&choice) = filed else {
            return Measured::NotYet;
        };
        self.from_file.insert(Question::Thin(*q));
        self.thin.insert(*q, (choice, Vec::new()));
        Measured::known(choice)
    }

    /// Who chose the answer to `q`. One kept without times is the planner's: nothing was timed.
    fn source(&self, q: Question) -> BlockSource {
        let timed = match &q {
            Question::Block(b) => self.blocks.get(b).is_some_and(|a| a.1.is_some()),
            Question::Thin(t) => self.thin.get(t).is_some_and(|a| !a.1.is_empty()),
        };
        // The file keeps a one-tile-row product's choice where it was timed, but not the times.
        let kept = timed || matches!(q, Question::Thin(_));
        match self.from_file.contains(&q) {
            true if kept => BlockSource::File,
            _ if timed => BlockSource::Measured,
            _ => BlockSource::Unmeasured,
        }
    }

    /// Keep an answer for later processes too: `keep` puts it in the file's own, once it is written. A
    /// file that could not be written is dropped, and the process goes on as without one.
    fn persist(&mut self, line: String, keep: impl FnOnce(&mut ChoicesFile)) {
        let Some(file) = &mut self.file else {
            return;
        };
        match file.append(&line) {
            Ok(()) => keep(file),
            Err(e) => {
                eprintln!(
                    "tt-kernels: measured choices not kept in {} ({e}); this process goes on without",
                    file.path.display()
                );
                self.file = None;
            }
        }
    }
}

/// Who chose what [`measured_choice`] answers for `q`.
pub(in crate::tensor) fn block_source(q: &BlockQuestion) -> BlockSource {
    choices().source(Question::Block(*q))
}

/// [`block_source`] of a one-tile-row product's question.
pub(super) fn thin_source(q: &ThinQuestion) -> BlockSource {
    choices().source(Question::Thin(*q))
}

/// What was measured for `q` in this process: [`Measured::Without`] where nothing blocks it (the other
/// paths run).
pub fn measured_choice(q: &BlockQuestion) -> Measured<BlockChoice> {
    choices().block(q)
}

/// Keep `choice` as `q`'s for the rest of the process, with `times`, `[Auto's, the choice's]`
/// in us, if it was timed.
pub(crate) fn note_measured(
    q: BlockQuestion,
    choice: Option<BlockChoice>,
    times: Option<[f64; 2]>,
) {
    let mut choices = choices();
    // Kept for later processes where it was decided: timed, or nothing to block. A measurement
    // that failed (a choice, no times) is this process's.
    if choice.is_none() || times.is_some() {
        let question = format!("{q:?}");
        choices.persist(block_line(&question, (choice, times)), |file| {
            file.blocks.insert(question, (choice, times));
        });
    }
    choices.blocks.insert(q, (choice, times));
}

/// Keep what a measurement of `q` came to: its choice and times, or, where it failed, `first`
/// (`Auto`'s block) without times.
pub(crate) fn note_measurement<E: std::fmt::Display>(
    q: BlockQuestion,
    first: BlockChoice,
    timed: std::result::Result<(BlockChoice, [f64; 2]), E>,
) {
    let (choice, times) = match timed {
        Ok((c, t)) => (c, Some(t)),
        Err(e) => {
            // Not silent: the product then runs `Auto`'s block for the rest of the process.
            eprintln!(
                "TT_MATMUL_BLOCK=measured: {:?} on {} units not measured ({e}); it runs Auto's \
                 block {:?}",
                q.tiles, q.units, first.block
            );
            (first, None)
        }
    };
    note_measured(q, Some(choice), times);
}

/// A question a measurement would have answered ([`BlockQuestion`] or [`ThinQuestion`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Question {
    Block(BlockQuestion),
    Thin(ThinQuestion),
}

/// A question this thread alone measures until it is dropped ([`ask`]).
pub(crate) struct Asking(Question);

/// Wait until no other thread is measuring `q`, then measure it alone: two cards built at once ask
/// the same questions, and one answer is both's. The caller looks for that answer first. A thread
/// that asked `q` again before dropping this would wait for itself: a measurement runs its product
/// with the block and the reuse it times, which asks nothing about it.
pub(crate) fn ask(q: Question) -> Asking {
    let mut choices = choices();
    while choices.asked.contains(&q) {
        choices = ANSWERED
            .wait(choices)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    choices.asked.push(q);
    Asking(q)
}

impl Drop for Asking {
    fn drop(&mut self) {
        choices().asked.retain(|q| *q != self.0);
        ANSWERED.notify_all();
    }
}

/// Keep `q` as a question this process left unanswered (`Session::set_measurement` off).
pub(crate) fn note_unanswered(q: Question) {
    let unanswered = &mut choices().unanswered;
    if !unanswered.contains(&q) {
        unanswered.push(q);
    }
}

/// Every question the block cache had no answer for while measurement was off
/// (`Session::set_measurement`), in the order met: each ran what a failed measurement runs.
pub fn unanswered_questions() -> Vec<Question> {
    choices().unanswered.clone()
}

/// Every candidate a measurement timed, with its time in us (the first time where it was timed
/// again), and the candidates that did not capture: what a choice was made from.
pub type Trials = (Vec<(BlockChoice, f64)>, Vec<BlockChoice>);

/// Keep what `q`'s measurement timed ([`measured_trials`]).
pub(crate) fn note_trials(q: BlockQuestion, t: Trials) {
    choices().trials.insert(q, t);
}

/// What `q`'s measurement timed in this process, if it was measured: which candidates a choice
/// saw is a matter of the times (a climb follows them), so a block chosen in one context and
/// not another is told apart here (reached and slower, or never reached).
pub fn measured_trials(q: &BlockQuestion) -> Option<Trials> {
    choices().trials.get(q).cloned()
}

/// Every question measured in this process, its choice, and `[Auto's, the choice's]` times, us.
pub fn measured() -> Vec<(BlockQuestion, Option<BlockChoice>, Option<[f64; 2]>)> {
    (choices().blocks.iter())
        .map(|(q, (c, t))| (*q, *c, *t))
        .collect()
}

/// Forget every measurement: a gate's, to measure again.
pub fn forget_measured() {
    let mut choices = choices();
    choices.blocks.clear();
    choices.trials.clear();
    choices.thin.clear();
    choices.from_file.clear();
    // What earlier processes measured is forgotten too (the file stays): the gate measures again.
    if let Some(file) = &mut choices.file {
        file.blocks.clear();
        file.thin.clear();
    }
    drop(choices);
    crate::shortlist::forget();
}

/// What was measured for `q` in this process: [`Measured::Without`] where its reads are unshared.
pub fn thin_measured_choice(q: &ThinQuestion) -> Measured<ThinChoice> {
    choices().thin(q)
}

/// What `q`'s measurement timed, each candidate's holders and us, if it was measured.
pub fn thin_measured_trials(q: &ThinQuestion) -> Option<ThinTrials> {
    choices().thin.get(q).map(|(_, timed)| timed.clone())
}

/// Every [`ThinQuestion`] measured in this process: its choice and what was timed.
pub fn thin_measured() -> Vec<(ThinQuestion, Option<ThinChoice>, ThinTrials)> {
    (choices().thin.iter())
        .map(|(q, (c, t))| (*q, *c, t.clone()))
        .collect()
}

/// Keep `choice` as `q`'s for the rest of the process, with what was timed.
pub(crate) fn note_thin_measured(q: ThinQuestion, choice: Option<ThinChoice>, timed: ThinTrials) {
    let mut choices = choices();
    // Only a measurement that timed something is kept for later processes: one that failed
    // (nothing timed) is this process's.
    if !timed.is_empty() {
        let question = format!("{q:?}");
        choices.persist(thin_line(&question, choice), |file| {
            file.thin.insert(question, choice);
        });
    }
    choices.thin.insert(q, (choice, timed));
}

/// The candidates an earlier build's search of `q` among `candidates` kept, with their times, us
/// ([`crate::shortlist`]).
pub(crate) fn shortlisted(
    q: &BlockQuestion,
    candidates: &[BlockChoice],
) -> Option<Vec<(BlockChoice, f64)>> {
    crate::shortlist::kept(&format!("B {q:?}"), among_blocks(candidates))?
        .iter()
        .map(|(c, us)| Some((decode_choice(c).ok()??, *us)))
        .collect()
}

/// Keep the fastest of `timed`, a full search of `q` among `candidates` ([`shortlisted`]).
pub(crate) fn note_shortlist(
    q: &BlockQuestion,
    candidates: &[BlockChoice],
    timed: &[(BlockChoice, f64)],
) {
    let best = crate::shortlist::best(timed, |c| std::mem::discriminant(&c.reuse));
    crate::shortlist::keep(
        format!("B {q:?}"),
        among_blocks(candidates),
        best.iter()
            .map(|&(c, us)| (encode_choice(Some(c)), us))
            .collect(),
    );
}

fn among_blocks(candidates: &[BlockChoice]) -> u64 {
    crate::shortlist::among(candidates.iter().map(|&c| encode_choice(Some(c))))
}

/// [`shortlisted`], of a one-tile-row product.
pub(crate) fn thin_shortlisted(
    q: &ThinQuestion,
    candidates: &[Option<ThinChoice>],
) -> Option<ThinTrials> {
    crate::shortlist::kept(&format!("T {q:?}"), among_thin(candidates))?
        .iter()
        .map(|(c, us)| Some((decode_thin(c).ok()?, *us)))
        .collect()
}

/// [`note_shortlist`], of a one-tile-row product.
pub(crate) fn note_thin_shortlist(
    q: &ThinQuestion,
    candidates: &[Option<ThinChoice>],
    timed: &ThinTrials,
) {
    let best = crate::shortlist::best(timed, |c| c.map(|c| std::mem::discriminant(&c)));
    crate::shortlist::keep(
        format!("T {q:?}"),
        among_thin(candidates),
        best.iter().map(|&(c, us)| (encode_thin(c), us)).collect(),
    );
}

fn among_thin(candidates: &[Option<ThinChoice>]) -> u64 {
    crate::shortlist::among(candidates.iter().map(|&c| encode_thin(c)))
}
