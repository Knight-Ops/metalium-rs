//! The profile mode: one switch for where the time goes, on the card and on the host, for
//! anything run through burn-tt.
//!
//! ```text
//! TT_PROFILE=target/profile/run cargo run --release ...      # or: cargo xtask bench --profile ...
//! ```
//!
//! On attach the card's session enters `tt_kernels::profile_mode`; on detach this writes
//! `<dir>/chip<N>/`:
//!
//! * `summary.md`:
//!   - every Burn op's device time (eager ops each timed alone), split into barrier, kernels,
//!     control, a replay's fetches of its own stream (`fetch`), B's waits for its writer core
//!     (`writer`), its waits for a prefetch's last reads (`prefetch`) and data;
//!   - every trace's ops the same way, by name (`SharedStateTraces` keys, `TracedInference::set_name`),
//!     with how many replays covered them;
//!   - each trace's replays (input write, replay, output read);
//!   - each trace's memory traffic at the card's full rate, by who wrote each byte, why it is read
//!     again and what becomes of what is written; the mover's own work by kind of move; and, where
//!     a model names its layers ([`layer`]), time and traffic scaled to the whole model;
//!   - each trace's GDDR reads card-wide, from every unit's marks of what it issued: how long the
//!     card read at what share of its rate, and by label the rate in eighths of the ops' spans;
//!   - the host's side: server-thread time and calls per Burn op, the session's host stages,
//!     dataflow counts and lists per tile.
//! * `ops.tsv`: every attributed op, one per line (a trace op's `card_read_bytes` and `card_read_gbps`:
//!   every unit's GDDR reads issued in its span).
//! * `skew.tsv`: every trace op's units, one per line: each unit's work and its wait at the op's
//!   barrier, from its own stamps (medians over replays, with the work's 10th and 90th
//!   percentiles). `cargo xtask pipeline-report` reads it with `pipeline.tsv`.
//! * `channels.tsv`: every trace op's GDDR reads by channel and NoC #0 endpoint, in its span
//!   and read ahead (`summary.md` has each product label's busiest channel and endpoint).
//! * `tails.tsv`: every trace op's reads in eighths of its span, its own units' against units
//!   reading ahead, its own units still at work, and the card's capacity left unused once some
//!   of them wait at its barrier (`summary.md` has the sum: an upper bound on reading ahead from
//!   freed units).
//! * `waits.tsv`: what every trace op's data mover did, on the unit that worked longest and on the
//!   mean unit, from sums it kept itself (`tt_kernels::profile_mode::waits`; `summary.md` has a table
//!   that adds up to the ops' whole time). `TT_PROFILE_TOTALS=0` turns it off.
//! * `trace.json`: the same as a Perfetto/Chrome trace, spans named by Burn op, with the card's
//!   GDDR read rate as a counter beside each trace's ops.
//! * `entries.tsv` (`TT_PROFILE_DETAIL=full` only): every trace op's entries on unit 0 by kind,
//!   their time and the gaps before them (`tt_kernels::profile_mode::attribute_entries`).
//! * `pipeline.tsv` (`TT_PROFILE_DETAIL=pipeline` only): every trace op's streamed batches on each
//!   unit, from the first replay that stamped it: when B waited for a slot, issued the gather and
//!   saw it land, and when T0 and T2 waited, got and finished each batch
//!   (`tt_kernels::profile_mode::unit_pipes`; `summary.md` has a table by label), the transfer a
//!   multicast sender's B hands its NC inside each batch, and B's credit waits.
//! * `nc.tsv` (`TT_PROFILE_DETAIL=pipeline` only): every trace op's units, one per line: whether it
//!   sent strips on (a multicast sender), B's sent batches and credits, and where its NC's time went,
//!   from NC's entry log (`tt_kernels::profile_mode::NcStats`; `summary.md` has a table by label).
//! * `counters.tsv` (`TT_PROFILE_COUNTERS=<set>` only): every trace op's units from the first replay
//!   that logged it: NC's pairs, its cycles between samples, each counter's count, and how far its
//!   samples lay from B's stamps.
//! * `release.tsv` (`TT_PROFILE_DETAIL=release` only): every trace op's barrier release taken
//!   apart on the last unit to arrive and on unit 0, each on its own clock: the last unit's moves
//!   landing, its arrival's round trip, its sight of the release and its lag, unit 0's sight of
//!   the count, acknowledgement wait and multicast, and the multicast's flight estimated
//!   (`tt_kernels::profile_mode::ReleaseSample`; `summary.md` has the sums). Barriers
//!   are split as in the shipped image (`tt_isa::dm::SPLIT_BARRIERS`).
//!
//! `TT_PROFILE_DETAIL=full` stamps every data entry too (fewer ops per replay window);
//! `TT_PROFILE_DETAIL=pipeline` adds each streamed batch's steps on every unit. A
//! `TT_PROFILE` ending in `.json` keeps the raw timestamp trace of every entry instead
//! (`tt_kernels::profile`). Programs can turn the mode on and read it without the environment:
//! [`profile_mode`], [`profile_report`].
//!
//! **Sections** (`TT_SECTIONS=1`, opt-in on top of a profile or a plan): model code names its
//! parts with [`section`] (`"attn.qkv"`, nested scopes joined by `.`), and every op queued inside
//! one carries the name into a capture's records (`tt_kernels::trace::OpRecord::section`).
//! `summary.md` then charges each trace's time, entries and GDDR bytes to the sections and lists
//! the costliest call sites; a plan's `op_rows` carry it too. Under `Fusion` a section's ends
//! drain the fusion stream (its queued ops run before the name changes), so no fusion crosses a
//! section: a run with sections can fuse less than one without. Off (the default), a section is
//! one cached flag read and nothing else.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub use tt_kernels::profile_mode::{
    Detail, OpBytes, OpTime, ProfileOptions, ProfileReport, CARD_READ_GBPS,
};

use crate::error::TtError;
use crate::{server, TtDevice};

/// What the profile mode recorded on one card: see the module documentation.
#[derive(Clone, Debug)]
pub struct Profile {
    /// The card's side, from the data movers' timestamps.
    pub device: ProfileReport,
    /// Traces' names, by the session's trace number.
    pub names: BTreeMap<u64, String>,
    /// Each replay's host inputs ([`host_inputs_took`]), input write, replay and output read, by
    /// the session's trace number.
    pub replays: BTreeMap<u64, Vec<[Duration; 4]>>,
    /// The session's own counters, as text: host stages, dataflow, lists per tile.
    pub host: String,
}

/// The host's time making the next replay's inputs, in nanoseconds; `u64::MAX` when none was noted.
static HOST_INPUTS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Note how long the host took to make the next replay's inputs before handing them over: the
/// work a caller does that the replay waits for, such as Qwen4's n-gram lookups (ADR 0007). The
/// next replay the profile mode records takes it as its `host inputs` column; unprofiled, it is
/// one atomic store a replay.
pub fn host_inputs_took(d: Duration) {
    let ns = u64::try_from(d.as_nanos()).unwrap_or(u64::MAX - 1);
    HOST_INPUTS_NS.store(ns, std::sync::atomic::Ordering::Relaxed);
}

/// The time [`host_inputs_took`] noted since the last replay recorded, zero if none; it is cleared.
pub(crate) fn take_host_inputs() -> Duration {
    match HOST_INPUTS_NS.swap(u64::MAX, std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => Duration::ZERO,
        ns => Duration::from_nanos(ns),
    }
}

fn median_ms(mut v: Vec<Duration>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort();
    v[v.len() / 2].as_secs_f64() * 1e3
}

impl Profile {
    /// A trace's name, or its number.
    pub fn name(&self, id: u64) -> String {
        self.names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("#{id}"))
    }

    /// Everything as markdown: the card's side, then the replays, then the host's.
    pub fn summary(&self) -> String {
        let name = |id: u64| self.name(id);
        let mut out = self.device.summary(&name);
        if !self.replays.is_empty() {
            let _ = writeln!(
                out,
                "## Replays\n\nMedians, host-timed, beside the replay's wall time on the card (unit 0's replay list) and the host's time reading the stamps back, which a profiled replay pays and an unprofiled one does not.\n\n| trace | replays | host inputs ms | input write ms | replay ms | output read ms | on the card ms | stamps read back ms |\n|---|--:|--:|--:|--:|--:|--:|--:|"
            );
            for (&id, runs) in &self.replays {
                let col = |k: usize| median_ms(runs.iter().map(|r| r[k]).collect());
                let card = self
                    .device
                    .replay_wall_us(id)
                    .map_or("-".to_string(), |us| format!("{:.3}", us / 1e3));
                let drain = self.device.traces.get(&id).map_or("-".to_string(), |t| {
                    let mut v: Vec<f64> = t.replay_records.iter().map(|r| r.drain_us).collect();
                    v.sort_by(f64::total_cmp);
                    v.get(v.len() / 2)
                        .map_or("-".to_string(), |us| format!("{:.3}", us / 1e3))
                });
                let _ = writeln!(
                    out,
                    "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {card} | {drain} |",
                    self.name(id),
                    runs.len(),
                    col(0),
                    col(1),
                    col(2),
                    col(3)
                );
            }
            out.push('\n');
        }
        let server = crate::report::server_report();
        if !server.is_empty() {
            let busy: Duration = server.iter().map(|s| s.time).sum();
            let _ = writeln!(
                out,
                "## Host: the server thread by Burn op\n\n{:.1} ms busy in all (it builds and queues \
                 device work; a replay is one job, \"(outside an op)\").\n\n| op | jobs | ms | us a job |\n|---|--:|--:|--:|",
                busy.as_secs_f64() * 1e3
            );
            for s in &server {
                let ms = s.time.as_secs_f64() * 1e3;
                let _ = writeln!(
                    out,
                    "| {} | {} | {:.2} | {:.1} |",
                    s.op,
                    s.jobs,
                    ms,
                    ms * 1e3 / s.jobs.max(1) as f64
                );
            }
            out.push('\n');
        }
        let _ = writeln!(
            out,
            "## Host: Burn ops (calls, jobs, transfers)\n\n```text\n{}```\n\n## Host: the session\n\n```text\n{}```",
            crate::report::report(),
            self.host
        );
        // The process's startup so far (`tt_kernels::startup`): loads and trace builds.
        let startup = crate::startup::report();
        if !startup.is_empty() {
            let _ = write!(out, "\n\n{startup}");
        }
        out
    }

    /// Write `summary.md`, `ops.tsv`, `skew.tsv`, `channels.tsv`, `tails.tsv`, `replays.tsv` and `trace.json` into
    /// `dir`, creating it, and `entries.tsv`, `pipeline.tsv`, `nc.tsv` and `release.tsv` when their detail recorded
    /// them. A trace it covers too little of is named on stderr, as in the summary.
    pub fn write(&self, dir: &Path) -> std::io::Result<()> {
        let name = |id: u64| self.name(id);
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("summary.md"), self.summary())?;
        for thin in self.device.thin_coverage() {
            eprintln!("burn-tt: profile of {}: {thin}", self.name(thin.trace));
        }
        std::fs::write(dir.join("ops.tsv"), self.device.tsv(&name))?;
        std::fs::write(dir.join("skew.tsv"), self.device.skew_tsv(&name))?;
        std::fs::write(dir.join("channels.tsv"), self.device.channels_tsv(&name))?;
        std::fs::write(dir.join("tails.tsv"), self.device.tails_tsv(&name))?;
        std::fs::write(dir.join("replays.tsv"), self.device.replays_tsv(&name))?;
        if self
            .device
            .traces
            .values()
            .any(|t| t.entries.iter().any(|e| !e.is_empty()))
        {
            std::fs::write(dir.join("entries.tsv"), self.device.entries_tsv(&name))?;
        }
        if self
            .device
            .traces
            .values()
            .any(|t| t.pipes.iter().any(|p| !p.is_empty()))
        {
            std::fs::write(dir.join("pipeline.tsv"), self.device.pipeline_tsv(&name))?;
            std::fs::write(dir.join("nc.tsv"), self.device.nc_tsv(&name))?;
        }
        if self
            .device
            .traces
            .values()
            .any(|t| t.counters.iter().any(|c| c.pairs > 0))
        {
            std::fs::write(dir.join("counters.tsv"), self.device.counters_tsv(&name))?;
        }
        if self
            .device
            .traces
            .values()
            .any(|t| t.releases.iter().any(|r| !r.is_empty()))
        {
            std::fs::write(dir.join("release.tsv"), self.device.release_tsv(&name))?;
        }
        if self.device.has_waits() {
            std::fs::write(dir.join("waits.tsv"), self.device.waits_tsv(&name))?;
        }
        if self.device.traces.values().any(|t| !t.raw.units.is_empty()) {
            std::fs::write(dir.join("stamps.tsv"), self.device.raw_tsv(&name))?;
        }
        std::fs::write(dir.join("trace.json"), self.device.chrome_trace(&name))
    }
}

/// The directory the profile mode writes into (`TT_PROFILE=<dir>`), a folder a card: `chip<N>`, `N`
/// the card's number, which also replaces `{chip}` in the directory's name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProfileDir(pub(crate) String);

impl ProfileDir {
    fn of(&self, card: u16) -> PathBuf {
        PathBuf::from(self.0.replace("{chip}", &card.to_string())).join(format!("chip{card}"))
    }

    /// Write what `card`'s profile mode recorded, as it is turned off, and say where on stderr: a
    /// card that detaches has nobody to return an error to.
    pub(crate) fn write(&self, card: u16, recorded: Result<Option<Profile>, TtError>) {
        let dir = self.of(card);
        let written = match recorded {
            Ok(None) => return,
            Ok(Some(profile)) => profile.write(&dir).map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        };
        match written {
            Ok(()) => eprintln!("burn-tt: profile written to {}", dir.display()),
            Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
        }
    }
}

/// Every host stage after the one it is part of, with how deep it lies.
fn stage_tree() -> Vec<(tt_kernels::session::HostStage, usize)> {
    use tt_kernels::session::HostStage;
    fn below(of: Option<HostStage>, depth: usize, out: &mut Vec<(HostStage, usize)>) {
        for stage in HostStage::ALL.into_iter().filter(|s| s.parent() == of) {
            out.push((stage, depth));
            below(Some(stage), depth + 1, out);
        }
    }
    let mut out = Vec::new();
    below(None, 0, &mut out);
    out
}

/// The session's counters as text: where the server thread's time went queueing ops, the
/// dataflow counts, and how many lists each tile took.
pub(crate) fn session_text<T: tt_device::Transport>(s: &tt_kernels::session::Session<T>) -> String {
    let mut out = String::new();
    let h = s.host_times();
    // A stage's parts are in its own time: only the stages that are part of no other add up.
    let total: Duration = h
        .stages
        .iter()
        .filter(|(s, _)| s.parent().is_none())
        .map(|(_, t)| t.time)
        .sum();
    let _ = writeln!(
        out,
        "host stages: {:.1} ms, {} ops queued (an indented stage is part of the one above it)",
        total.as_secs_f64() * 1e3,
        h.ops
    );
    for (stage, depth) in stage_tree() {
        let t = h.of(stage);
        if t.count == 0 {
            continue;
        }
        let _ = writeln!(
            out,
            "  {:<20} {:>9.1} ms  x{:<8} {:>9.1} us each  reads {:<8} writes {}",
            format!("{}{stage:?}", "  ".repeat(depth)),
            t.time.as_secs_f64() * 1e3,
            t.count,
            t.time.as_secs_f64() * 1e6 / t.count as f64,
            t.traffic.read_calls,
            t.traffic.write_calls
        );
    }
    let d = s.dataflow_stats();
    let _ = writeln!(
        out,
        "dataflow: {} regions, {} batches, {} pack waits, {} release waits, {} transfer packets",
        d.regions, d.batches, d.pack_waits, d.release_waits, d.transfer_packets
    );
    let lists = s.lists_per_tile();
    let _ = writeln!(
        out,
        "lists: {} on {} of {} tiles; most on one tile {}",
        lists.iter().sum::<u64>(),
        lists.iter().filter(|&&l| l > 0).count(),
        lists.len(),
        lists.iter().max().copied().unwrap_or(0)
    );
    out
}

/// The profile mode's settings from the environment: `TT_PROFILE_DETAIL=full` for every entry,
/// `pipeline` for each streamed batch's steps, `release` for each barrier's release taken apart, `TT_PROFILE_PUSH=0` for no math-role push totals
/// (`ProfileOptions::push`), `TT_PROFILE_TOTALS=0` for no sums of what the data mover did
/// (`ProfileOptions::totals`), `TT_PROFILE_ENTRIES=1` to have it time every list entry by kind
/// (`ProfileOptions::entries`; ~94 cycles an entry, so ops bound by entries run slower),
/// `TT_PROFILE_COUNTERS=<set>` for the tile counters RISCV NC reads at
/// each op (`CounterTable::named`: `compute`, `pack`, `unpack` or `noc`), at the default detail
/// (B's stamps as without them, NC's entry log added) or the pipeline one, `TT_PROFILE_FROM=<op>`
/// for the op each trace's windows start at (an index in `ops.tsv`, or a label or section:
/// `ProfileOptions::from`).
///
/// An error on a counter set that does not exist, or one asked for beside `full` or `release`.
pub fn options_from_env() -> Result<ProfileOptions, TtError> {
    crate::config::profile_options(crate::config::env)
}

/// Turn `device`'s profile mode on (`Some`) or off (`None`, returning what it recorded), without
/// the environment. Silicon only: the simulator does not model the timestamps.
pub fn profile_mode(
    device: TtDevice,
    options: Option<ProfileOptions>,
) -> Result<Option<Profile>, TtError> {
    server::run(device, move |e, _| e.profile_mode(options))
}

/// The host's time reading profile stamps back, every session of the process, since it began
/// (`tt_kernels::profile_mode::readback_took`): zero without the profile mode. A profiled run's
/// walls include it; take it before and after what is timed.
pub fn readback_took() -> Duration {
    tt_kernels::profile_mode::readback_took()
}

/// What `device`'s profile mode has recorded so far, if it is on.
pub fn profile_report(device: TtDevice) -> Result<Option<Profile>, TtError> {
    server::run(device, |e, _| e.profile_report())
}

/// [`profile_mode`] on every card `device` computes on, each card's profile in card order: a
/// tensor-parallel device's two (`TT_TOPOLOGY=tp:<a>,<b>`), one card's otherwise. With
/// `TT_PROFILE` set, a tensor-parallel device writes each card's into `<dir>/chip<N>/`.
pub fn profile_mode_cards(
    device: TtDevice,
    options: Option<ProfileOptions>,
) -> Result<Vec<Profile>, TtError> {
    server::run(device, move |e, _| e.profile_mode_cards(options))
}

/// [`profile_report`] of every card `device` computes on, in card order.
pub fn profile_reports(device: TtDevice) -> Result<Vec<Profile>, TtError> {
    server::run(device, |e, _| e.profile_reports())
}

/// Whether [`section`] names anything: `TT_SECTIONS` set (and not `0`), read once.
pub fn sections_on() -> bool {
    match SECTIONS_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => crate::config::BurnTtConfig::get().sections,
    }
}

/// [`probe_sections`]'s override: 0 the environment's, 1 off, 2 on.
static SECTIONS_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Turn sections off or on whatever `TT_SECTIONS` says (`None`: the environment's again), for a
/// gate's negative control. Change it only with no section open. Dev-facing.
#[doc(hidden)]
pub fn probe_sections(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    SECTIONS_PROBE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The section the ops queued now belong to: set where their jobs are queued (the fusion stream's
/// thread under `Fusion`, the caller's otherwise), in order with them.
static CURRENT: std::sync::Mutex<&'static str> = std::sync::Mutex::new("");

thread_local! {
    /// The caller's open sections, outermost first.
    static OPEN: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The section a job queued now is charged to (`""` with sections off or none open).
pub(crate) fn current_section() -> &'static str {
    if !sections_on() {
        return "";
    }
    *CURRENT.lock().unwrap_or_else(|e| e.into_inner())
}

/// `name`, kept for the process's life: what labels a job, an op's record or a stamp window is
/// `'static`, so that carrying one costs an op nothing. Each name is kept once, and a model has a
/// few.
pub(crate) fn intern(name: String) -> &'static str {
    static NAMES: std::sync::Mutex<BTreeMap<String, &'static str>> =
        std::sync::Mutex::new(BTreeMap::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&n) = names.get(&name) {
        return n;
    }
    let n: &'static str = Box::leak(name.clone().into_boxed_str());
    names.insert(name, n);
    n
}

/// Make `name` the section of the ops `B` queues from here on, in order with them: under
/// `Fusion<TtBackend>`, drain the device's fusion stream and set it on the stream's thread; on
/// `TtBackend`, set it here; on any other backend, nothing (no burn-tt records to name).
fn publish<B: burn_backend::Backend>(device: &B::Device, name: &'static str) {
    use std::any::{Any, TypeId};
    let set = move || *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = name;
    let Some(device) = (device as &dyn Any).downcast_ref::<TtDevice>() else {
        return;
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<burn_fusion::Fusion<crate::TtBackend>>() {
        burn_fusion::get_client::<crate::TtBackend>(device).sync(set);
        return;
    }
    if TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
        let _ = device;
        set();
    }
}

/// An open [`section`]: closing it (dropping it) gives the ops queued after it the enclosing
/// section's name again.
#[must_use = "a section names the ops queued while it is open: keep it until they are"]
pub struct Section {
    close: Option<Box<dyn FnOnce()>>,
}

impl Drop for Section {
    fn drop(&mut self) {
        if let Some(close) = self.close.take() {
            close();
        }
    }
}

/// Name the model code's part that queues the ops from here on until the returned [`Section`] is
/// dropped: `"embed"`, `"norm"`, `"attn.qkv"`, `"router"`, `"experts.gate_up"`, `"head"`, ...
/// Nested sections join their names with `.`. With `TT_SECTIONS` unset this does nothing; set, it
/// drains a fusion stream at both ends (see the module documentation).
pub fn section<B: burn_backend::Backend>(device: &B::Device, name: &'static str) -> Section
where
    B::Device: 'static,
{
    if !sections_on() {
        return Section { close: None };
    }
    let opened = OPEN.with(|o| {
        let mut o = o.borrow_mut();
        o.push(name);
        intern(o.join("."))
    });
    publish::<B>(device, opened);
    let device = device.clone();
    Section {
        close: Some(Box::new(move || {
            let outer = OPEN.with(|o| {
                let mut o = o.borrow_mut();
                o.pop();
                if o.is_empty() {
                    ""
                } else {
                    intern(o.join("."))
                }
            });
            publish::<B>(&device, outer);
        })),
    }
}

/// The [`section`] of one layer: of `kind` (`"attention"`, `"linear"`, ...), of which this run has
/// `here` and the whole model `of`. Open it around all the layer's ops, outside its other
/// sections: the report and the plan then tell the ops that run once a layer from those that run
/// once a replay, and scale a run of a few layers to the whole model
/// (`tt_kernels::profile_mode::layers`). With `TT_SECTIONS` unset this does nothing.
pub fn layer<B: burn_backend::Backend>(
    device: &B::Device,
    kind: &str,
    here: usize,
    of: usize,
) -> Section
where
    B::Device: 'static,
{
    if !sections_on() {
        return Section { close: None };
    }
    let name = intern(tt_kernels::profile_mode::layers::name(kind, here, of));
    section::<B>(device, name)
}

/// [`section`] around `f`: `f`'s ops are charged to `name`.
pub fn in_section<B: burn_backend::Backend, R>(
    device: &B::Device,
    name: &'static str,
    f: impl FnOnce() -> R,
) -> R
where
    B::Device: 'static,
{
    let _section = section::<B>(device, name);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_card_s_profile_has_its_own_folder() {
        let of = |dir: &str, card| ProfileDir(dir.into()).of(card);
        assert_eq!(of("run", 0), Path::new("run/chip0"));
        assert_eq!(of("run", 3), Path::new("run/chip3"));
        assert_eq!(of("run-{chip}", 1), Path::new("run-1/chip1"));
    }
}
