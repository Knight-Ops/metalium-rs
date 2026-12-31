//! Switches for gates that compare the forms a layer's experts can take, and the meter that shows
//! which ran.
//!
//! Process-wide, since a gate turns them between two passes of one model. No shipped path sets one:
//! a model runs with every default.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use burn_tt::Zeros;

use super::GROUPED_ROWS;

static GROUPED_FROM: AtomicUsize = AtomicUsize::new(GROUPED_ROWS);
static UNUSED: AtomicUsize = AtomicUsize::new(SKIPPED);
static DENSE_COMBINE: AtomicBool = AtomicBool::new(true);
static DENSE_COMBINES: AtomicUsize = AtomicUsize::new(0);
static JOINED: AtomicBool = AtomicBool::new(true);

/// `UNUSED` for [`UnusedPages::Skipped`]; any other value but [`READ`] is a
/// [`UnusedPages::SkippedFrom`]'s block.
const SKIPPED: usize = 0;
/// `UNUSED` for [`UnusedPages::Read`].
const READ: usize = usize::MAX;

/// What [`super::grouped_experts`]' pages that hold no picks read
/// (`docs/guide/mixture-of-experts.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnusedPages {
    /// Nothing: the default.
    Skipped,
    /// The layout's zero block. With no zero block such a page names no block, so it is skipped
    /// all the same.
    Read,
    /// Nothing, and neither do the pages of every expert block from this one on. A negative control:
    /// **results are wrong**.
    SkippedFrom(usize),
}

/// Set the fewest rows [`super::routed_experts`] groups by expert ([`GROUPED_ROWS`]; `usize::MAX`:
/// never).
pub fn set_grouped_rows(rows: usize) {
    GROUPED_FROM.store(rows, Relaxed);
}

/// Set what the pages that hold no picks read.
///
/// # Panics
///
/// On [`UnusedPages::SkippedFrom`] block 0, which would leave no page to read.
pub fn set_unused_pages(pages: UnusedPages) {
    let block = match pages {
        UnusedPages::Skipped => SKIPPED,
        UnusedPages::Read => READ,
        UnusedPages::SkippedFrom(block) => {
            assert!(block != SKIPPED && block != READ, "no expert block {block}");
            block
        }
    };
    UNUSED.store(block, Relaxed);
}

/// Set whether one card's [`super::grouped_experts`] combines from a `down` written as dense rows
/// (the default) or from its tiles by face rows: the same bits.
pub fn set_dense_combine(on: bool) {
    DENSE_COMBINE.store(on, Relaxed);
}

/// Set whether [`super::routed_experts`] runs a visit's routed `gate` and `up` as one joined op
/// (the default) or as two products: the same bits.
pub fn set_joined(on: bool) {
    JOINED.store(on, Relaxed);
}

/// How many layers this process has combined from a `down` written as dense rows.
pub fn dense_combines() -> usize {
    DENSE_COMBINES.load(Relaxed)
}

pub(super) fn grouped_rows() -> usize {
    GROUPED_FROM.load(Relaxed)
}

/// The block from which a page reads nothing, where `pages` gives `unused` and the experts lie with
/// `zeros`.
pub(super) fn skipped_from(unused: Option<usize>, zeros: Zeros) -> Option<usize> {
    match UNUSED.load(Relaxed) {
        SKIPPED => unused,
        READ if zeros != Zeros::None => None,
        READ => unused,
        block => Some(block),
    }
}

pub(super) fn dense_combine() -> bool {
    DENSE_COMBINE.load(Relaxed)
}

pub(super) fn joined() -> bool {
    JOINED.load(Relaxed)
}

pub(super) fn count_dense_combine() {
    DENSE_COMBINES.fetch_add(1, Relaxed);
}
