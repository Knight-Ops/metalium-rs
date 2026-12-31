//! Where a model's startup goes: loading its weights and building its traces, stage by stage,
//! for any model.
//!
//! A [`span`] times one [`Stage`] on the calling thread until it is dropped. Spans nest; each
//! records its *exclusive* time (its own, less its children's) and its inclusive time, so a
//! thread's exclusive times sum to its outermost spans' wall time. Totals are kept by thread
//! name, because the load and the build run on more than one thread at once: the caller decodes
//! and queues while a device's server thread (`burn-tt <card>`) tilizes, uploads and packs, and a
//! caller blocked on the server shows as [`Stage::Wait`]. Within one thread the table is exact;
//! across threads it is not a sum.
//!
//! The spans are coarse (a tensor, a capture, a product's block question), so they are always on:
//! two clock reads and an uncontended lock each, against the megabytes or milliseconds they
//! time. [`report`] reads the totals; the profile mode (`burn_tt::profile`) prints them in its
//! summary, and the model gates print them after a load and a build.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A part of a model's startup.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// The whole of a model's load, up to its weights stored on the card (outermost).
    Load,
    /// Checkpoint bytes made host values: safetensors decoded, FP8/NVFP4/MXFP8 dequantised,
    /// transposed.
    Decode,
    /// Whole-tensor copies on the host between the checkpoint's values and the upload: layouts,
    /// `TensorData`s, clones.
    HostCopy,
    /// A tensor uploaded to GDDR, less its [`Stage::Tilize`]: the DMA and its waits.
    Upload,
    /// Host values put into tiles in the DMA staging ring.
    Tilize,
    /// A stored tensor put into its format on the card (BFP or BF16 packing), its jobs queued.
    Pack,
    /// Matrices dealt among cards or expert slots (`place_experts`).
    Deal,
    /// A caller blocked on a device's server thread (a synchronous job: a download, a sync).
    Wait,
    /// The whole of a trace build (outermost).
    Build,
    /// The eager runs before capture.
    WarmUp,
    /// One trace's capture, caller side: the step run once under capture, planned and stored.
    Capture,
    /// A product's block candidates timed on the card (the measured block choice).
    Measure,
    /// The residency planner.
    Plan,
    /// A captured trace's analysis: its L2 graph and barrier pruning.
    Analyse,
    /// A captured trace written to GDDR, its programs with it.
    Store,
    /// [`Stage::Analyse`]'s L2 graph (`graph::Graph::from_records`), a plan pass's.
    Graph,
    /// [`Stage::Analyse`]'s barrier analysis (`barriers::analyse`), in the four stages below.
    Barriers,
    /// Each (op, unit)'s accesses, records expanded, declared tensors checked against them.
    Footprints,
    /// The written ranges split into the segments the dependency pass tracks.
    Segments,
    /// Each (op, unit)'s dependencies on other units' ops.
    Dependencies,
    /// Each barrier classed: kept or not.
    Classes,
    /// Which of an op's writes its next op leaves alone.
    Unread,
    /// [`Stage::Analyse`]'s barrier pruning: the streams rewritten and the ops merged.
    Prune,
    /// [`Stage::Plan`]'s residency graph of the capture (`residency::Graph::from_capture`).
    ResidencyGraph,
    /// [`Stage::Plan`]'s plan (`Plan::make_rows`), [`Stage::Period`] in it.
    Rows,
    /// The capture's repeating period (`residency::period`).
    Period,
    /// [`Stage::Store`]'s wait for the capture's own run to drain (`Session::sync`).
    Drain,
    /// [`Stage::Store`]'s host side: stamps, chunk layout, section addresses, byte buffers.
    Encode,
    /// A unit's stream and sections written to GDDR.
    StreamWrite,
    /// A unit's program store written to GDDR.
    ProgramWrite,
    /// A residency plan read from an earlier process's file ([`crate::plan_store`]).
    PlanRead,
    /// A residency plan written for later processes.
    PlanWrite,
    /// The trace digest (`TT_PROBE_TRACE_DIGEST=1`).
    Digest,
}

/// One stage's totals on one thread.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Total {
    /// Spans closed.
    pub count: u64,
    /// Time in the stage itself, its nested spans' time taken out.
    pub exclusive: Duration,
    /// Time from each span's start to its end.
    pub inclusive: Duration,
    /// Bytes the stage's spans said they handled ([`Span::bytes`]).
    pub bytes: u64,
}

/// One stored trace (`Session::end_trace`): what it is made of and what its end cost.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TraceRecord {
    /// The thread that ended it (a card's server or mesh thread).
    pub thread: String,
    pub trace: u64,
    /// `plain`, `plan pass` or `planned`.
    pub pass: &'static str,
    /// Ops captured (before pruning merged any).
    pub ops: usize,
    /// Units with a stream.
    pub units: usize,
    /// Entries stored, stream and sections, padding included: summed and on the fullest unit.
    pub entries: u64,
    pub entries_max: u64,
    pub padding: u64,
    /// Entries in the units' own streams.
    pub top_level: u64,
    /// GDDR bytes of the streams and sections: summed and on the fullest unit.
    pub gddr_bytes: u64,
    pub gddr_max: u64,
    /// GDDR bytes of the program stores.
    pub program_store_bytes: u64,
    /// Distinct programs on the unit holding the most.
    pub programs_max: u32,
    /// Its [`Stage::Analyse`] and [`Stage::Store`] time.
    pub analyse: Duration,
    pub store: Duration,
    /// Its words, section addresses taken out, and its programs' (`TT_PROBE_TRACE_DIGEST=1`).
    pub digest: Option<u64>,
    /// Units whose stream is cut into pieces on more than one channel (T-S), the most channels
    /// one unit's stream uses, and the most pieces one unit's program store is in.
    pub pieced_units: usize,
    pub channels_max: usize,
    pub store_pieces_max: usize,
    /// The most program segments a unit's capture began (0: its programs fit the cache), and the
    /// program bytes the units' streams copy back every replay: summed and on the fullest unit.
    pub segments_max: u32,
    pub copy_bytes: u64,
    pub copy_bytes_max: u64,
    /// GDDR bytes left free on the card's channels once it was stored: the room a larger chunk's
    /// streams could take (the plan's "largest chunk at this context").
    pub gddr_free: u64,
    pub measured: Measured,
}

/// What a capture paused to measure did: the products timed and those left on `Auto`'s block
/// because their measurement failed, the candidates timed and those that did not capture.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Measured {
    pub products: u32,
    pub unmeasured: u32,
    pub candidates: u32,
    pub skipped: u32,
    /// Of `products`, those an earlier build's shortlist answered (`crate::shortlist`).
    pub short: u32,
}

/// A named event of a build: a warm-up run, a capture, with what it made.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Note {
    pub thread: String,
    pub label: String,
    pub time: Duration,
    pub detail: String,
}

/// Every stage's totals, by thread name then stage, then the traces stored and the notes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub stages: BTreeMap<String, BTreeMap<Stage, Total>>,
    pub traces: Vec<TraceRecord>,
    pub notes: Vec<Note>,
    /// The measured-choice file the products chose by, if one is in use: what the times above were
    /// made with (`crate::tensor::block_cache`).
    pub block_cache: Option<crate::tensor::BlockCache>,
}

impl Report {
    /// One thread's stage, if it ran there.
    pub fn get(&self, thread: &str, stage: Stage) -> Option<Total> {
        self.stages.get(thread).and_then(|t| t.get(&stage)).copied()
    }

    /// A stage's totals over every thread.
    pub fn stage(&self, stage: Stage) -> Total {
        let mut sum = Total::default();
        for t in self.stages.values() {
            if let Some(s) = t.get(&stage) {
                sum.count += s.count;
                sum.exclusive += s.exclusive;
                sum.inclusive += s.inclusive;
                sum.bytes += s.bytes;
            }
        }
        sum
    }

    pub fn is_empty(&self) -> bool {
        self.stages.is_empty() && self.traces.is_empty() && self.notes.is_empty()
    }
}

impl fmt::Display for Report {
    /// Markdown: a table a thread, its stages in order.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "## Startup by stage\n\nExclusive time sums to the outermost spans' wall time within a \
             thread; threads run at once, so the tables do not add up across threads."
        )?;
        match &self.block_cache {
            Some(c) => writeln!(
                f,
                "\nBlock choices: `{}`{} ({} read from earlier processes, {} measured and kept by \
                 this one; {}).",
                c.fingerprint,
                if c.pinned {
                    ", pinned by `TT_BLOCK_CHOICES` (it may be another build's)"
                } else {
                    ""
                },
                c.read,
                c.kept,
                c.path.display()
            )?,
            None => writeln!(
                f,
                "\nBlock choices: no file (caches off, or the simulator)."
            )?,
        }
        for (thread, stages) in &self.stages {
            writeln!(
                f,
                "\n### {thread}\n\n| stage | spans | exclusive s | inclusive s | GB | GB/s exclusive |\n|---|--:|--:|--:|--:|--:|"
            )?;
            for (stage, t) in stages {
                let gb = t.bytes as f64 / 1e9;
                let secs = t.exclusive.as_secs_f64();
                let rate = if t.bytes > 0 && secs > 0.0 {
                    format!("{:.2}", gb / secs)
                } else {
                    "-".into()
                };
                writeln!(
                    f,
                    "| {stage:?} | {} | {:.3} | {:.3} | {gb:.3} | {rate} |",
                    t.count,
                    secs,
                    t.inclusive.as_secs_f64()
                )?;
            }
        }
        if !self.traces.is_empty() {
            writeln!(
                f,
                "\n### Traces stored\n\n| thread | trace | pass | ops | units | entries | max a unit | \
                 padding | top level | GDDR MB | max a unit MB | programs MB | programs max | \
                 analyse s | store s | digest | pieced units | channels max | store pieces max | segments max | \
                 copied back MB a replay | max a unit KB | products measured (by a shortlist) / unmeasured | candidates timed / skipped |\n\
                 |---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|"
            )?;
            for t in &self.traces {
                writeln!(
                    f,
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {} | {:.3} | {:.3} | {} | {} | {} | {} | {} | {:.3} | {:.1} | {} ({}) / {} | {} / {} |",
                    t.thread,
                    t.trace,
                    t.pass,
                    t.ops,
                    t.units,
                    t.entries,
                    t.entries_max,
                    t.padding,
                    t.top_level,
                    t.gddr_bytes as f64 / 1e6,
                    t.gddr_max as f64 / 1e6,
                    t.program_store_bytes as f64 / 1e6,
                    t.programs_max,
                    t.analyse.as_secs_f64(),
                    t.store.as_secs_f64(),
                    t.digest.map_or_else(|| "-".into(), |d| format!("{d:016x}")),
                    t.pieced_units,
                    t.channels_max,
                    t.store_pieces_max,
                    t.segments_max,
                    t.copy_bytes as f64 / 1e6,
                    t.copy_bytes_max as f64 / 1e3,
                    t.measured.products,
                    t.measured.short,
                    t.measured.unmeasured,
                    t.measured.candidates,
                    t.measured.skipped,
                )?;
            }
        }
        if !self.notes.is_empty() {
            writeln!(
                f,
                "\n### Build events\n\n| thread | event | s | detail |\n|---|---|--:|---|"
            )?;
            for n in &self.notes {
                writeln!(
                    f,
                    "| {} | {} | {:.3} | {} |",
                    n.thread,
                    n.label,
                    n.time.as_secs_f64(),
                    n.detail
                )?;
            }
        }
        Ok(())
    }
}

static TRACES: Mutex<Vec<TraceRecord>> = Mutex::new(Vec::new());
static NOTES: Mutex<Vec<Note>> = Mutex::new(Vec::new());

/// Keep `r` for the report, its thread this one.
pub fn trace_record(mut r: TraceRecord) {
    r.thread = thread_name();
    TRACES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(r);
}

/// Keep a named event for the report, on this thread.
pub fn note(label: impl Into<String>, time: Duration, detail: impl Into<String>) {
    NOTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(Note {
            thread: thread_name(),
            label: label.into(),
            time,
            detail: detail.into(),
        });
}

/// Whether stored traces are digested ([`TraceRecord::digest`]): `TT_PROBE_TRACE_DIGEST=1`, a
/// development probe (it reads every stored word once more).
pub fn digesting() -> bool {
    crate::config::process().trace_digest
}

/// FNV-1a a 32-bit word at a time: a trace's digest, the same in every process.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Digest(pub u64);

impl Default for Digest {
    fn default() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }
}

impl Digest {
    pub fn word(&mut self, w: u32) {
        self.0 ^= u64::from(w);
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }

    /// `words` folded in, their count first.
    pub fn words(&mut self, words: &[u32]) {
        self.word(words.len() as u32);
        for &w in words {
            self.word(w);
        }
    }
}

static TOTALS: Mutex<BTreeMap<String, BTreeMap<Stage, Total>>> = Mutex::new(BTreeMap::new());

struct Open {
    stage: Stage,
    start: Instant,
    children: Duration,
    bytes: u64,
}

thread_local! {
    static OPEN: RefCell<Vec<Open>> = const { RefCell::new(Vec::new()) };
}

/// A stage timed until it is dropped. Not `Send`: it closes on the thread that opened it.
#[must_use = "a span times its stage until it is dropped"]
pub struct Span {
    depth: usize,
    _not_send: std::marker::PhantomData<*const ()>,
}

/// Time `stage` on this thread until the returned span is dropped.
pub fn span(stage: Stage) -> Span {
    let depth = OPEN.with(|o| {
        let mut o = o.borrow_mut();
        o.push(Open {
            stage,
            start: Instant::now(),
            children: Duration::ZERO,
            bytes: 0,
        });
        o.len()
    });
    Span {
        depth,
        _not_send: std::marker::PhantomData,
    }
}

/// Run `f` as `stage`.
pub fn timed<R>(stage: Stage, f: impl FnOnce() -> R) -> R {
    let _s = span(stage);
    f()
}

impl Span {
    /// Count `n` bytes as handled by this span's stage.
    pub fn bytes(&self, n: u64) {
        OPEN.with(|o| {
            if let Some(open) = o.borrow_mut().get_mut(self.depth - 1) {
                open.bytes += n;
            }
        });
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        OPEN.with(|o| {
            let mut o = o.borrow_mut();
            // Spans close in order; one dropped out of order closes those opened after it, and
            // they record nothing more when they are dropped.
            while o.len() >= self.depth {
                let open = o.pop().expect("an open span");
                let inclusive = open.start.elapsed();
                if let Some(parent) = o.last_mut() {
                    parent.children += inclusive;
                }
                let exclusive = inclusive.saturating_sub(open.children);
                record(open.stage, exclusive, inclusive, open.bytes);
            }
        });
    }
}

fn thread_name() -> String {
    std::thread::current()
        .name()
        .map_or_else(|| "(unnamed thread)".to_string(), str::to_string)
}

fn record(stage: Stage, exclusive: Duration, inclusive: Duration, bytes: u64) {
    let thread = thread_name();
    let mut totals = TOTALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let t = totals.entry(thread).or_default().entry(stage).or_default();
    t.count += 1;
    t.exclusive += exclusive;
    t.inclusive += inclusive;
    t.bytes += bytes;
}

/// Every stage's totals so far.
pub fn report() -> Report {
    Report {
        stages: TOTALS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
        traces: TRACES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
        notes: NOTES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
        block_cache: crate::tensor::block_cache(),
    }
}

/// Forget the totals, traces and notes so far (spans still open record when they close).
pub fn reset() {
    TOTALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    TRACES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    NOTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn busy(d: Duration) {
        let t = Instant::now();
        while t.elapsed() < d {
            std::hint::spin_loop();
        }
    }

    #[test]
    fn nested_spans_record_exclusive_time_that_sums_to_the_outer_span() {
        let name = "startup-test-nested";
        std::thread::Builder::new()
            .name(name.into())
            .spawn(|| {
                let outer = span(Stage::Load);
                busy(Duration::from_millis(4));
                {
                    let inner = span(Stage::Decode);
                    inner.bytes(1000);
                    busy(Duration::from_millis(6));
                }
                drop(outer);
            })
            .unwrap()
            .join()
            .unwrap();
        let r = report();
        let load = r.get(name, Stage::Load).unwrap();
        let decode = r.get(name, Stage::Decode).unwrap();
        assert_eq!((load.count, decode.count, decode.bytes), (1, 1, 1000));
        assert!(decode.exclusive >= Duration::from_millis(6));
        assert!(load.exclusive >= Duration::from_millis(4));
        // The outer span's own time leaves out the inner span's: exact, whatever the host's load
        // (a wall-clock bound such as `< 6 ms` failed on a busy host when the thread was descheduled).
        assert_eq!(load.exclusive + decode.inclusive, load.inclusive);
        assert!(decode.inclusive >= Duration::from_millis(6), "{decode:?}");
        assert!(
            load.exclusive <= load.inclusive - Duration::from_millis(6),
            "{load:?}"
        );
        assert!(r.to_string().contains("| Decode | 1 |"));
    }

    #[test]
    fn a_span_dropped_out_of_order_closes_the_spans_opened_after_it() {
        let name = "startup-test-order";
        std::thread::Builder::new()
            .name(name.into())
            .spawn(|| {
                let outer = span(Stage::Build);
                let inner = span(Stage::Capture);
                drop(outer);
                drop(inner);
                assert!(OPEN.with(|o| o.borrow().is_empty()));
            })
            .unwrap()
            .join()
            .unwrap();
        let r = report();
        assert_eq!(r.get(name, Stage::Build).unwrap().count, 1);
        assert_eq!(r.get(name, Stage::Capture).unwrap().count, 1);
    }
}
