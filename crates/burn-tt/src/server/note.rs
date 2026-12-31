//! A training step noted instead of run: its ops name their results and tell what they would do.
//!
//! A replay does what its capture did, whatever the step would do now. So that it is never a step
//! gone wrong in silence, a traced training step ([`crate::TracedTrainingStep`]) runs its closure
//! again before each replay with a note open on the thread ([`note`]): every job the thread sends
//! the device goes to a [`NoteEngine`] here instead, which computes nothing and writes down each op
//! with all it was given ([`Noted`]). A step noted twice is written down alike or it is not the same
//! step.
//!
//! What an op is given is named by where it comes from, not by its buffer, which is another each
//! step: the state's tensor, the step's input, the result of an earlier op, or a buffer from outside
//! the step ([`Token`]). The numbers of the ops that can read theirs from GDDR
//! (`Session::eltwise_with_number`) are kept beside the rest: they alone may differ from step to
//! step.
//!
//! The other half is the capture itself, which runs on the device and is held to the note taken just
//! before it ([`follow`]): op for op the same, each op whose number changes reading it.

mod engine;

use std::cell::RefCell;
use std::fmt::Write;
use std::rc::Rc;

use tt_kernels::tensor::Eltwise;

use crate::error::TtError;
use crate::server::ids::{name, Ids};
use crate::server::{BufferId, BufferName, Engine};
use crate::TtDevice;
pub(crate) use engine::Answers;
use engine::NoteEngine;

/// Where a noted op's operand comes from: what a note has in the place of the engine's buffer number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Token {
    /// The step's input of this index.
    Input(usize),
    /// The state's tensor of this index, as the step found it.
    State(usize),
    /// What the step made, counted from its first op.
    Result(usize),
    /// A buffer the step did not make and was not given.
    Outside(BufferName),
}

impl Token {
    const PLACE: u32 = 61;

    fn packed(self) -> BufferId {
        let (tag, n) = match self {
            Token::Input(i) => (1, i as u64),
            Token::State(i) => (2, i as u64),
            Token::Result(i) => (3, i as u64),
            Token::Outside(id) => (4, id.number()),
        };
        BufferId::of_number(tag << Self::PLACE | n)
    }

    fn unpacked(id: BufferId) -> Option<Self> {
        let word = id.number();
        let n = word & ((1 << Self::PLACE) - 1);
        match word >> Self::PLACE {
            1 => Some(Token::Input(n as usize)),
            2 => Some(Token::State(n as usize)),
            3 => Some(Token::Result(n as usize)),
            4 => Some(Token::Outside(BufferName::of_number(n))),
            _ => None,
        }
    }
}

impl std::fmt::Display for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Token::Input(i) => write!(f, "input {i}"),
            Token::State(i) => write!(f, "state {i}"),
            Token::Result(i) => write!(f, "result {i}"),
            Token::Outside(id) => write!(f, "outside buffer {id}"),
        }
    }
}

/// `text` with the tokens in it spelled out.
fn spelled(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(|c: char| c.is_ascii_digit()) {
        let end = rest[at..]
            .find(|c: char| !c.is_ascii_digit())
            .map_or(rest.len(), |n| at + n);
        out.push_str(&rest[..at]);
        let number = rest[at..end].parse().ok();
        match number.map(BufferId::of_number).and_then(Token::unpacked) {
            Some(token) => {
                let _ = write!(out, "{token}");
            }
            None => out.push_str(&rest[at..end]),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// The number of an op that can read it from GDDR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotedNumber {
    /// The op, counted from the step's first.
    pub(crate) op: usize,
    /// The number's bits: a NaN is itself, and `-0.0` is not `0.0`.
    pub(crate) bits: u32,
}

/// Where an op's text lies in [`Noted::text`]: its kind and its results' shapes up to `head`, then what the
/// engine was asked for.
#[derive(Clone, Copy, Debug)]
struct Span {
    start: usize,
    head: usize,
    end: usize,
}

/// What a step did, written down: every op in order, with its operands by [`Token`], its shapes and its
/// parameters. The numbers that may change from step to step are in [`Noted::numbers`] and nowhere else.
/// Values from the host are part of the step: a mask is the same in each, and a batch belongs in an input.
#[derive(Clone, Debug, Default)]
pub(crate) struct Noted {
    text: String,
    ops: Vec<Span>,
    pub(crate) numbers: Vec<NotedNumber>,
    /// What the step puts on the card from the host, in order: a replay has the capture's.
    host: Vec<u8>,
    /// Where each tensor the step left comes from, as its caller listed them ([`Open::left`]).
    pub(crate) left: Vec<Token>,
}

impl Noted {
    fn op(&self, i: usize) -> Option<&str> {
        self.ops.get(i).map(|s| &self.text[s.start..s.end])
    }

    fn head(&self, i: usize) -> Option<&str> {
        self.ops.get(i).map(|s| &self.text[s.start..s.head])
    }

    /// Op `i` by its kind and its results' shapes.
    pub(crate) fn name(&self, i: usize) -> String {
        format!("op {i} ({})", self.head(i).unwrap_or("none"))
    }

    /// How many ops.
    pub(crate) fn len(&self) -> usize {
        self.ops.len()
    }

    /// How `now` is another step than this one, whatever their numbers; `None` if it is the same.
    pub(crate) fn differs(&self, now: &Noted) -> Option<String> {
        let ops_alike = self.text == now.text && self.ops.len() == now.ops.len();
        if !ops_alike {
            let i = (0..).find(|&i| self.op(i) != now.op(i) || self.op(i).is_none())?;
            let shown = |n: &Noted| match n.op(i) {
                Some(text) => shortened(spelled(text)),
                None => "nothing".into(),
            };
            return Some(format!("op {i} was {}, and is {}", shown(self), shown(now)));
        }
        if self.host != now.host {
            return Some(
                "it makes a tensor of other values on the host, where a replay has the capture's: make it one of \
                 the step's inputs"
                    .into(),
            );
        }
        if self.left.len() != now.left.len() {
            return Some(format!(
                "the step left {} tensors, and leaves {}",
                self.left.len(),
                now.left.len()
            ));
        }
        let moved = self.left.iter().zip(&now.left).position(|(a, b)| a != b)?;
        Some(format!(
            "tensor {moved} of what the step leaves was {}, and is {}",
            self.left[moved], now.left[moved]
        ))
    }
}

/// `text`, cut where an op's list of tiles would fill the message.
fn shortened(mut text: String) -> String {
    const MOST: usize = 400;
    if let Some((at, _)) = text.char_indices().nth(MOST) {
        text.truncate(at);
        text.push_str("...");
    }
    text
}

/// A note being taken.
struct Note {
    device: TtDevice,
    ids: Ids,
    engine: NoteEngine,
    noted: Noted,
    /// Why the step cannot be noted, its first reason.
    refused: Option<String>,
}

/// A capture held to its note.
struct Follow {
    device: TtDevice,
    noted: Rc<Noted>,
    /// For each of the note's numbers, which of `numbers` the op reads; `None` has it built in.
    slots: Vec<Option<usize>>,
    /// The buffer of the numbers the ops read (`Engine::numbers`).
    numbers: Option<BufferName>,
    reads: bool,
    ops: usize,
    seen: usize,
    /// The bytes of [`Noted::host`] that the capture has made too.
    host: usize,
    differs: Option<String>,
}

enum Watch {
    Note(Box<Note>),
    Follow(Box<Follow>),
}

thread_local! {
    static WATCH: RefCell<Option<Watch>> = const { RefCell::new(None) };
}

/// Whether this thread is noting a step.
pub(crate) fn noting() -> bool {
    WATCH.with_borrow(|w| matches!(w, Some(Watch::Note(_))))
}

/// Run `f` with the note open on this thread, if one is, set aside: its jobs go to the device. For what a step
/// makes on the device once and for all, of a tensor from outside it.
pub(crate) fn aside<R>(f: impl FnOnce() -> R) -> R {
    struct Back(Option<Watch>);
    impl Drop for Back {
        fn drop(&mut self) {
            WATCH.set(self.0.take());
        }
    }
    let _back = Back(WATCH.take());
    f()
}

/// Refuse the step being noted, `why` in its words. The step goes on, on results that are names alone, and is
/// refused where its note ends.
fn refuse(why: String) {
    WATCH.with_borrow_mut(|w| {
        if let Some(Watch::Note(n)) = w {
            n.refused.get_or_insert(why);
        }
    });
}

/// In a note, refuse a read of `rows * cols` data on the host and give zeros in their place; `None` outside of one.
pub(super) fn read_on_host<T: Default + Clone>(rows: usize, cols: usize) -> Option<Vec<T>> {
    noting().then(|| {
        refuse(format!(
            "it reads a [{rows}, {cols}] result on the host, which a replay does not"
        ));
        vec![T::default(); rows * cols]
    })
}

/// The step puts `bytes` on `device` from the host: they are noted, or in a capture held to the note. Whether nothing
/// is moved, in a note.
pub(super) fn from_host(device: TtDevice, bytes: &[u8]) -> bool {
    WATCH.with_borrow_mut(|w| match w {
        Some(Watch::Note(n)) => {
            n.noted.host.extend_from_slice(bytes);
            true
        }
        Some(Watch::Follow(f)) if f.device == device => {
            let end = f.host + bytes.len();
            if f.noted.host.get(f.host..end) != Some(bytes) {
                f.differs
                    .get_or_insert_with(|| "a tensor made on the host has other values".into());
            }
            f.host = end;
            false
        }
        _ => false,
    })
}

/// The name in a note of a buffer that the step did not make and was not given.
pub(super) fn outside(id: BufferName) -> BufferId {
    Token::Outside(id).packed()
}

/// Whether `op` on one operand has a form that reads its number from GDDR.
fn reads_number(op: &Eltwise) -> bool {
    op.scalar2 == 0.0 && op.kind.with_number_read().is_some()
}

/// The step being taken with a watch on it: a note or a followed capture. Closed when dropped.
pub(crate) struct Open(());

impl Open {
    fn new(watch: Watch) -> Result<Self, TtError> {
        WATCH.with_borrow_mut(|w| match w {
            Some(_) => Err(TtError::Device(
                "a training step inside another's note or capture".into(),
            )),
            None => {
                *w = Some(watch);
                Ok(Open(()))
            }
        })
    }

    /// Where the device tensors `ids` come from, kept as what the step leaves ([`Noted::left`]).
    pub(crate) fn left(&self, ids: impl IntoIterator<Item = BufferName>) {
        WATCH.with_borrow_mut(|w| {
            if let Some(Watch::Note(n)) = w {
                let of = |id| n.ids.get(id).ok().and_then(Token::unpacked);
                let ids = ids.into_iter();
                n.noted
                    .left
                    .extend(ids.map(|id| of(id).unwrap_or(Token::Outside(id))));
            }
        });
    }

    /// End the note: what the step did, or why it cannot be noted.
    pub(crate) fn noted(self) -> Result<Noted, TtError> {
        let Some(Watch::Note(n)) = WATCH.take() else {
            unreachable!("only `note` opens one, and only this ends it");
        };
        match n.refused {
            Some(why) => Err(TtError::Device(format!(
                "a training step that cannot be traced: {why}"
            ))),
            None => Ok(n.noted),
        }
    }

    /// End the followed capture: an error if it was another step than its note.
    pub(crate) fn followed(self) -> Result<(), TtError> {
        let Some(Watch::Follow(f)) = WATCH.take() else {
            unreachable!("only `follow` opens one, and only this ends it");
        };
        let short = (f.ops != f.noted.len())
            .then(|| format!("{} ops of the {} noted", f.ops, f.noted.len()));
        match f.differs.or(short) {
            Some(how) => Err(TtError::Device(format!(
                "a training step's capture did not do what the step was just noted to: {how}"
            ))),
            None => Ok(()),
        }
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        WATCH.set(None);
    }
}

/// Note what this thread asks of `device` from here to [`Open::noted`]: nothing is computed. `known` are the
/// buffers of the step's inputs and state, `answers` the device's to what the step asks about it.
pub(crate) fn note(
    device: TtDevice,
    known: impl IntoIterator<Item = (BufferName, Token)>,
    answers: Answers,
) -> Result<Open, TtError> {
    let mut ids = Ids::noting();
    for (id, token) in known {
        ids.bind(id, token.packed());
    }
    Open::new(Watch::Note(Box::new(Note {
        device,
        ids,
        engine: NoteEngine::new(answers),
        noted: Noted::default(),
        refused: None,
    })))
}

/// Hold what this thread sends `device` from here to [`Open::followed`] to `noted`, and have each op whose number
/// has a slot read it from `numbers`.
pub(crate) fn follow(
    device: TtDevice,
    noted: Rc<Noted>,
    slots: Vec<Option<usize>>,
    numbers: Option<BufferName>,
) -> Result<Open, TtError> {
    Open::new(Watch::Follow(Box::new(Follow {
        device,
        noted,
        slots,
        reads: numbers.is_some(),
        numbers,
        ops: 0,
        seen: 0,
        host: 0,
        differs: None,
    })))
}

/// The slot that the op about to be sent reads its number from, if it does: `(numbers, index)`. `alone` if `op` has
/// one operand.
pub(super) fn slot(op: &Eltwise, alone: bool) -> Option<(BufferName, usize)> {
    WATCH.with_borrow_mut(|w| {
        let Some(Watch::Follow(f)) = w else {
            return None;
        };
        if !(alone && f.reads && reads_number(op)) {
            return None;
        }
        let (at, i) = (f.ops, f.seen);
        f.seen += 1;
        let noted = f.noted.numbers.get(i);
        let now = NotedNumber {
            op: at,
            bits: op.scalar.to_bits(),
        };
        if noted != Some(&now) {
            let how = format!("number {i} is {now:?} where {noted:?} was noted");
            f.differs.get_or_insert(how);
            return None;
        }
        Some((f.numbers?, f.slots[i]?))
    })
}

/// A followed capture's next op: `kind` making buffers of `dims`.
pub(super) fn sent(device: TtDevice, kind: &str, dims: &[[usize; 2]]) {
    WATCH.with_borrow_mut(|w| {
        let Some(Watch::Follow(f)) = w else { return };
        if f.device != device {
            return;
        }
        let now = format!("{kind} {dims:?}");
        if f.noted.head(f.ops) != Some(&now) {
            let how = format!("{} is {now}", f.noted.name(f.ops));
            f.differs.get_or_insert(how);
        }
        f.ops += 1;
    });
}

/// Run `job` on the note open on this thread: with its engine, and with its buffers named by [`Token`].
///
/// The note is out of its cell meanwhile, so what `job` drops finds none.
fn with_note<R>(job: impl FnOnce(&mut Note) -> R) -> R {
    let Some(Watch::Note(mut n)) = WATCH.take() else {
        unreachable!("callers ask `noting` first");
    };
    let r = job(&mut n);
    WATCH.set(Some(Watch::Note(n)));
    r
}

/// Any other job of a noted step, on the note's engine: what the backend asks a device about itself. An op without
/// a note of its own is refused by the engine.
pub(super) fn asked<R>(job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R) -> R {
    with_note(|n| job(&mut n.engine, &mut n.ids))
}

/// Note an op in the place of sending it: its results named and nothing computed.
pub(super) fn submitted(
    kind: &'static str,
    device: TtDevice,
    dims: &[[usize; 2]],
    what: impl FnOnce() -> String,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<(), TtError>,
) -> Vec<BufferName> {
    with_note(|n| {
        let start = n.noted.text.len();
        let _ = write!(n.noted.text, "{kind} {dims:?}");
        let head = n.noted.text.len();
        let at = n.noted.ops.len();
        let done = match n.device == device {
            true => {
                n.engine.begin(std::mem::take(&mut n.noted.text), dims);
                op(&mut n.engine, &n.ids)
            }
            false => Err(TtError::Device(format!("an op on {device}"))),
        };
        if n.device == device {
            let (text, number) = n.engine.end();
            n.noted.text = text;
            let number = number.map(|bits| NotedNumber { op: at, bits });
            n.noted.numbers.extend(number);
        }
        if let Err(e) = done {
            let why = format!("{} in it: {e}", what());
            n.refused.get_or_insert(why);
        }
        let end = n.noted.text.len();
        n.noted.ops.push(Span { start, head, end });
        let first = n.engine.made(dims.len());
        let named = dims.iter().enumerate().map(|(i, &d)| {
            let id = name(d);
            n.ids.bind(id, Token::Result(first + i).packed());
            id
        });
        named.collect()
    })
}

/// Whether the buffer `id`, freed by this thread, is one that its open note made: nothing of the device's.
pub(super) fn made_here(id: BufferName) -> bool {
    WATCH.with_borrow_mut(|w| {
        let Some(Watch::Note(n)) = w else {
            return false;
        };
        let token = n.ids.get(id).ok().and_then(Token::unpacked);
        matches!(token, Some(Token::Result(_)))
    })
}

#[cfg(test)]
mod tests;
