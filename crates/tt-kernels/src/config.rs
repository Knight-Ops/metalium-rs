//! Every `TT_*` variable this crate reads (`docs/guide/configuration.md` says what each is for).
//!
//! There are three times to read one:
//!
//! - **As a session opens** ([`KernelConfig`]): what a session can be told by a method too. Two
//!   sessions of one process may differ.
//! - **Once a process** ([`process`]): what is process-wide, and the probes.
//! - **Each time it is asked** (the functions here): the caches' places, which a test moves, and a
//!   mover's caps.
//!
//! A value nobody understands is refused by [`Session::open`](crate::session::Session::open) where
//! the variable has a grammar, and is the default for a switch or a number. One that is not
//! UTF-8 is as if unset, but for a path.

use std::ffi::OsString;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::OnceLock;

use tt_isa::dm;

use crate::matmul::PairOrder;
use crate::residency::{Rows, HOLDERS};
use crate::session::{
    PrefetchAnchor, SessionError, PREFETCH_UNITS, THIN_STREAM_UNITS, THIN_STREAM_UNITS_BF16,
};
use crate::sfpu::approx::MathMode;
use crate::tensor::{BlockStream, Reuse};

/// Where variables are read from: the environment, or a test's own.
#[derive(Copy, Clone)]
struct Env<'a>(&'a dyn Fn(&str) -> Option<OsString>);

const ENVIRONMENT: Env<'static> = Env(&|name| std::env::var_os(name));

impl Env<'_> {
    fn text(self, name: &str) -> Option<String> {
        (self.0)(name)?.into_string().ok()
    }

    /// A switch that is on unless `0`.
    fn on(self, name: &str) -> bool {
        self.text(name).is_none_or(|v| v != "0")
    }

    /// A switch that is off unless `1`.
    fn asked(self, name: &str) -> bool {
        self.text(name).is_some_and(|v| v == "1")
    }

    fn number<N: FromStr>(self, name: &str) -> Option<N> {
        self.text(name)?.parse().ok()
    }

    /// A positive count, else `default`.
    fn count(self, name: &str, default: usize) -> usize {
        self.number(name).filter(|&n| n > 0).unwrap_or(default)
    }

    /// A value with a grammar of its own, `default` when unset.
    fn parsed<V: FromStr<Err = String>>(
        self,
        name: &'static str,
        default: V,
    ) -> Result<V, SessionError> {
        match self.text(name) {
            None => Ok(default),
            Some(value) => value
                .parse()
                .map_err(|why| SessionError::Setting { name, value, why }),
        }
    }
}

/// What a session opens with: read once an open, before the card is touched.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KernelConfig {
    /// `TT_BATCH`: ops queue, and the host waits when it needs a result.
    pub batching: bool,
    /// `TT_TTINSN`: math roles run fused code.
    pub ttinsn: bool,
    /// `TT_DERIVED_FIDELITY`: only the fidelity phases the operands' formats need.
    pub derived_fidelity: bool,
    /// `TT_MATH`: `precise` or `approx`.
    pub math: MathMode,

    /// `TT_MATMUL_BLOCK`: `off`, `auto`, `measured` or `mb,kq,nb`.
    pub block_stream: BlockStream,
    /// `TT_OPERAND_REUSE`: `off`, `auto`, `pull[:<holders>[,<b_holders>]]` or `mcast[:a|b|ab]`.
    pub reuse: Reuse,
    /// `TT_WEIGHT_COLUMNS`: stored weights are laid by column.
    pub column_weights: bool,
    /// `TT_EVEN_DEAL`: a one-row product deals its columns evenly.
    pub even_deal: bool,
    /// `TT_WEIGHT_STREAM`.
    pub weight_stream: bool,
    /// `TT_THIN_STREAM_UNITS`: the units a one-row product runs on.
    pub thin_stream_units: usize,
    /// `TT_THIN_STREAM_UNITS_BF16`: the same for a weight stored BF16.
    pub thin_stream_units_bf16: usize,

    /// `TT_STREAM_PREFETCH`: a streamed product's weights are read ahead.
    pub stream_prefetch: bool,
    /// `TT_BUSY_PREFETCH`: a product's own units read their first job's `B` ahead too.
    pub busy_prefetch: bool,
    /// `TT_READ_AHEAD_EARLY`.
    pub read_ahead_early: bool,
    /// `TT_PREFETCH_UNITS`: the most units a whole-`K` product's read ahead takes.
    pub prefetch_units: usize,
    /// `TT_STREAM_PREFETCH_UNITS`: the most a streamed one's takes.
    pub stream_prefetch_units: usize,
    /// `TT_PREFETCH_ANCHOR`: `last` or `own-oldest`; anything else is [`PrefetchAnchor::Own`].
    pub prefetch_anchor: PrefetchAnchor,

    /// `TT_RESIDENCY`: captures are planned to keep intermediates in L1.
    pub residency: bool,
    /// `TT_RESIDENCY_REGION`: a region of this many bytes in both passes, for measurement: one past
    /// `crate::residency::cap` narrows the ops of both alike.
    pub residency_region: Option<u64>,
    /// `TT_RESIDENCY_ROWS`: `gddr`, `mcast` or `held:<h>`; anything else is `held:2`.
    pub residency_rows: Rows,
    /// `TT_RESIDENCY_DROP`: a tensor every reader takes from L1 is not written to GDDR.
    pub residency_drop: bool,
    /// `TT_L1_REGION`: bytes every capture keeps at the top of a unit's arena.
    pub l1_region: u64,
    /// `TT_TRACE_ARENA`: a region may go above `DATA`.
    pub trace_arena: bool,
    /// `TT_CAPTURE_REUSE`: captures reuse the GDDR of their own intermediates.
    pub capture_reuse: bool,
    /// `TT_BARRIER_RELEASE`: unit 0 multicasts a barrier's release; off, every unit polls it.
    pub barrier_release: bool,
    /// `TT_BARRIER_PRUNE`: a capture drops the barriers nothing depends on.
    pub barrier_prune: bool,
    /// `TT_MOVER_RESTORE`: the movers put a trace's evicted programs back.
    pub mover_restore: bool,
}

impl KernelConfig {
    /// Refused: a retired variable, and a value outside its variable's grammar.
    pub(crate) fn from_env() -> Result<Self, SessionError> {
        Self::read(ENVIRONMENT)
    }

    fn read(env: Env<'_>) -> Result<Self, SessionError> {
        refuse_retired_settings(|name| env.text(name))?;
        // The process's, read by whatever builds a product, which has no error to give.
        pair_order(env)?;
        Ok(KernelConfig {
            batching: env.on("TT_BATCH"),
            ttinsn: env.on("TT_TTINSN"),
            derived_fidelity: env.asked("TT_DERIVED_FIDELITY"),
            math: env.parsed("TT_MATH", MathMode::Precise)?,
            block_stream: env.parsed("TT_MATMUL_BLOCK", BlockStream::Measured)?,
            reuse: env.parsed("TT_OPERAND_REUSE", Reuse::Auto)?,
            column_weights: env.on("TT_WEIGHT_COLUMNS"),
            even_deal: env.on("TT_EVEN_DEAL"),
            weight_stream: env.on("TT_WEIGHT_STREAM"),
            thin_stream_units: env.count("TT_THIN_STREAM_UNITS", THIN_STREAM_UNITS),
            thin_stream_units_bf16: env.count("TT_THIN_STREAM_UNITS_BF16", THIN_STREAM_UNITS_BF16),
            stream_prefetch: env.on("TT_STREAM_PREFETCH"),
            busy_prefetch: env.on("TT_BUSY_PREFETCH"),
            read_ahead_early: env.on("TT_READ_AHEAD_EARLY"),
            prefetch_units: env.count("TT_PREFETCH_UNITS", PREFETCH_UNITS),
            stream_prefetch_units: env.count("TT_STREAM_PREFETCH_UNITS", PREFETCH_UNITS),
            prefetch_anchor: match env.text("TT_PREFETCH_ANCHOR").as_deref() {
                Some("last") => PrefetchAnchor::Last,
                Some("own-oldest") => PrefetchAnchor::OwnOldest,
                _ => PrefetchAnchor::Own,
            },
            residency: env.on("TT_RESIDENCY"),
            residency_region: env.number("TT_RESIDENCY_REGION"),
            residency_rows: residency_rows(env.text("TT_RESIDENCY_ROWS").as_deref()),
            residency_drop: env.on("TT_RESIDENCY_DROP"),
            l1_region: env.number("TT_L1_REGION").unwrap_or(0),
            trace_arena: env.on("TT_TRACE_ARENA"),
            capture_reuse: env.asked("TT_CAPTURE_REUSE"),
            barrier_release: env.on("TT_BARRIER_RELEASE"),
            barrier_prune: env.on("TT_BARRIER_PRUNE"),
            mover_restore: env.on("TT_MOVER_RESTORE"),
        })
    }
}

fn residency_rows(value: Option<&str>) -> Rows {
    match value {
        Some("gddr") => Rows::Gddr,
        Some("mcast") => Rows::Multicast,
        other => other
            .and_then(|v| v.strip_prefix("held:")?.parse().ok())
            .filter(|&h| h > 0)
            .map_or(Rows::Held(HOLDERS), Rows::Held),
    }
}

/// `TT_PAIR_ORDER`: `faces`, `phases` or `auto`, and the probes `srca`, `srcb` and `tiles`.
fn pair_order(env: Env<'_>) -> Result<PairOrder, SessionError> {
    env.parsed("TT_PAIR_ORDER", PairOrder::Auto)
}

/// Settings of session paths that were removed: refused at [`Session::open`] with what
/// replaces them rather than ignored, so a script that still sets one learns why it no longer
/// does anything. `get` reads a variable, as `std::env::var` does.
///
/// [`Session::open`]: crate::session::Session::open
pub fn refuse_retired_settings(get: impl Fn(&str) -> Option<String>) -> Result<(), SessionError> {
    if let Some(value) = get("TT_WEIGHT_LAYOUT") {
        return Err(SessionError::Retired(format!(
            "TT_WEIGHT_LAYOUT={value}: X9's two-copy weight layout was retired on 2026-11-06 (it \
             held every streamed weight twice, GDDR that grows with the model); stored weights are \
             laid by column by default (TT_WEIGHT_COLUMNS), one copy; unset it"
        )));
    }
    if let Some(value) = get("TT_SUB_TRACES") {
        return Err(SessionError::Retired(format!(
            "TT_SUB_TRACES={value}: layer sub-traces were retired on 2026-11-06 (opt-in and \
             0.15 ms a 1.7B step slower; their firmware went for the B mover's room, \
             docs/learnings/failed-approaches.md); a trace is stored whole; unset it"
        )));
    }
    Ok(())
}

/// What the host does about a list that reads or writes L1 outside the data arena
/// (`tt_isa::l1::DATA`): the mover's own regions, the images and the mailboxes are not a list's to
/// name. A list that was checked cannot aim a read at the mover's key, ring or image
/// (`crate::dm::check`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Containment {
    /// Nothing.
    Off,
    /// Print each violation to stderr and carry on: a survey of which lists name other regions.
    Report,
    /// Refuse it.
    Enforce,
}

/// What holds for the whole process: read at the first use of any of it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ProcessConfig {
    /// `TT_PAIR_ORDER`, which a session refuses to open with where it names no order.
    pub pair_order: PairOrder,
    /// `TT_DST_SUBBLOCKS`: blocked products hold their outputs in `Dst` subblocks.
    pub dst_subblocks: bool,
    /// `TT_COL_ONCE`: a column broadcast runs by tile rows.
    pub col_once: bool,
    /// `TT_CONTAIN`: `report` or `off`; anything else enforces.
    pub containment: Containment,
    /// `TT_STALL_DUMP`: a list that does not finish has its tile's state printed.
    pub stall_dump: bool,
    /// `TT_CHECK_REPLAY_RECORDS`: a replay's records are checked against its capture.
    pub check_replay_records: bool,
    /// `TT_PROBE_TRACE_DIGEST` (`crate::startup::digesting`).
    pub trace_digest: bool,
    /// `TT_PROBE_L2_GRAPH` (`crate::graph::checking`).
    pub check_l2_graphs: bool,
    /// `TT_PROBE_PUT_BACK`: `0` plans residency without putting tensors back.
    pub put_back: bool,
    /// `TT_PROBE_REPLAY_WALK` (`crate::session::probes::replay_walk`).
    pub replay_walk: bool,
    /// `TT_PROBE_RESIDENCY_STATS`, by being set: a plan prints how long its steps took.
    pub residency_stats: bool,
    /// `TT_PROBE_RESIDENCY_GRAPHS`: where every planned graph is written.
    pub residency_graphs: Option<PathBuf>,
    /// `TT_PROBE_BARRIERS`: where every capture's barrier analysis is written.
    pub barriers: Option<PathBuf>,
}

impl ProcessConfig {
    fn read(env: Env<'_>) -> Self {
        ProcessConfig {
            pair_order: pair_order(env).unwrap_or_else(|e| {
                eprintln!("{e}; products are built in the default order");
                PairOrder::Auto
            }),
            dst_subblocks: env.on("TT_DST_SUBBLOCKS"),
            col_once: env.on("TT_COL_ONCE"),
            containment: match env.text("TT_CONTAIN").as_deref() {
                Some("report") => Containment::Report,
                Some("off") => Containment::Off,
                _ => Containment::Enforce,
            },
            stall_dump: env.asked("TT_STALL_DUMP"),
            check_replay_records: env.asked("TT_CHECK_REPLAY_RECORDS"),
            trace_digest: env.asked("TT_PROBE_TRACE_DIGEST"),
            check_l2_graphs: env.asked("TT_PROBE_L2_GRAPH"),
            put_back: env.on("TT_PROBE_PUT_BACK"),
            replay_walk: env.asked("TT_PROBE_REPLAY_WALK"),
            residency_stats: (env.0)("TT_PROBE_RESIDENCY_STATS").is_some(),
            residency_graphs: (env.0)("TT_PROBE_RESIDENCY_GRAPHS").map(Into::into),
            barriers: (env.0)("TT_PROBE_BARRIERS").map(Into::into),
        }
    }
}

/// The process's settings, read the first time.
pub(crate) fn process() -> &'static ProcessConfig {
    static PROCESS: OnceLock<ProcessConfig> = OnceLock::new();
    PROCESS.get_or_init(|| ProcessConfig::read(ENVIRONMENT))
}

/// How many reads a B mover keeps in flight, by what they are for; 0 is the tile's cap.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct MoverCaps {
    /// `TT_IN_FLIGHT_CAP`: its lists' reads.
    pub in_flight: u32,
    /// `TT_PREFETCH_CAP`: its reads ahead. Unset, the mover starts with
    /// [`dm::PREFETCH_CAP_DEFAULT`], and a session whose weights lie by column lowers it
    /// (`session::WEIGHT_LAYOUT_PREFETCH_CAP`).
    pub prefetch: Option<u32>,
    /// `TT_STREAM_CAP`: a weight stream's.
    pub stream: u32,
    /// `TT_STREAM_CAP_BF16`: a BF16 weight stream's.
    pub stream_bf16: u32,
}

impl MoverCaps {
    fn read(env: Env<'_>) -> Self {
        MoverCaps {
            in_flight: env
                .number("TT_IN_FLIGHT_CAP")
                .unwrap_or(dm::TILE_IN_FLIGHT_CAP),
            prefetch: env.number("TT_PREFETCH_CAP"),
            stream: env
                .number("TT_STREAM_CAP")
                .unwrap_or(dm::STREAM_CAP_DEFAULT),
            stream_bf16: env
                .number("TT_STREAM_CAP_BF16")
                .unwrap_or(dm::STREAM_CAP_BF16_DEFAULT),
        }
    }
}

/// The caps now: a mover is given them as it starts.
pub(crate) fn mover_caps() -> MoverCaps {
    MoverCaps::read(ENVIRONMENT)
}

/// `TT_CACHE`: whether the caches on disk are read and written; `0`, `off` or `false` turns them off.
pub(crate) fn caches_on() -> bool {
    let value = ENVIRONMENT.text("TT_CACHE");
    !matches!(value.as_deref(), Some("0" | "off" | "false"))
}

/// `TT_CACHE_DIR`, unless empty: where the caches are, in place of the user's cache folder.
pub(crate) fn cache_dir() -> Option<PathBuf> {
    folder("TT_CACHE_DIR")
}

/// The user's cache folder: `XDG_CACHE_HOME`, else `~/.cache`.
pub(crate) fn user_cache_dir() -> Option<PathBuf> {
    folder("XDG_CACHE_HOME").or_else(|| Some(folder("HOME")?.join(".cache")))
}

fn folder(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(name).filter(|d| !d.is_empty())?;
    Some(PathBuf::from(dir))
}

/// `TT_TRACE_SNAPSHOTS`: whether traces are kept on disk, where it says; `1`, `on` or `true` is yes.
pub(crate) fn trace_snapshots() -> Option<bool> {
    let value = ENVIRONMENT.text("TT_TRACE_SNAPSHOTS")?;
    Some(matches!(value.as_str(), "1" | "on" | "true"))
}

/// `TT_TRACE_SNAPSHOTS_GB`: how much disk they may take, in GB.
pub(crate) fn trace_snapshots_gb() -> Option<f64> {
    let gb: f64 = ENVIRONMENT
        .text("TT_TRACE_SNAPSHOTS_GB")?
        .trim()
        .parse()
        .ok()?;
    (gb >= 0.0).then_some(gb)
}

/// `TT_BLOCK_CHOICES`: the file of measured block choices to use in place of the cache's.
pub(crate) fn block_choices() -> Option<OsString> {
    std::env::var_os("TT_BLOCK_CHOICES")
}

/// `TT_DUMMY`, by being set: the cards are dummies, which hold no values.
pub(crate) fn dummy() -> Option<OsString> {
    std::env::var_os("TT_DUMMY")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `read` with these variables and no others.
    fn with<R>(vars: &[(&str, &str)], read: impl FnOnce(Env<'_>) -> R) -> R {
        read(Env(&|name| {
            let (_, value) = vars.iter().find(|(n, _)| *n == name)?;
            Some(OsString::from(value))
        }))
    }

    fn opened(vars: &[(&str, &str)]) -> KernelConfig {
        with(vars, KernelConfig::read).unwrap()
    }

    #[test]
    fn nothing_set_is_the_measured_default() {
        let c = opened(&[]);
        let expected = KernelConfig {
            batching: true,
            ttinsn: true,
            derived_fidelity: false,
            math: MathMode::Precise,
            block_stream: BlockStream::Measured,
            reuse: Reuse::Auto,
            column_weights: true,
            even_deal: true,
            weight_stream: true,
            thin_stream_units: 64,
            thin_stream_units_bf16: 96,
            stream_prefetch: true,
            busy_prefetch: true,
            read_ahead_early: true,
            prefetch_units: 40,
            stream_prefetch_units: 40,
            prefetch_anchor: PrefetchAnchor::Own,
            residency: true,
            residency_region: None,
            residency_rows: Rows::Held(2),
            residency_drop: true,
            l1_region: 0,
            trace_arena: true,
            capture_reuse: false,
            barrier_release: true,
            barrier_prune: true,
            mover_restore: true,
        };
        assert_eq!(c, expected);
        let expected = ProcessConfig {
            pair_order: PairOrder::Auto,
            dst_subblocks: true,
            col_once: true,
            containment: Containment::Enforce,
            stall_dump: false,
            check_replay_records: false,
            trace_digest: false,
            check_l2_graphs: false,
            put_back: true,
            replay_walk: false,
            residency_stats: false,
            residency_graphs: None,
            barriers: None,
        };
        assert_eq!(with(&[], ProcessConfig::read), expected);
        let expected = MoverCaps {
            in_flight: 8,
            prefetch: None,
            stream: 2,
            stream_bf16: 3,
        };
        assert_eq!(with(&[], MoverCaps::read), expected);
    }

    /// A switch that is on is off only by `0`; one that is off is on only by `1`.
    #[test]
    fn a_switch_has_one_spelling_that_moves_it() {
        for (value, on, asked) in [
            ("0", false, false),
            ("1", true, true),
            ("off", true, false),
            ("true", true, false),
            ("", true, false),
        ] {
            let c = opened(&[
                ("TT_BATCH", value),
                ("TT_RESIDENCY", value),
                ("TT_MOVER_RESTORE", value),
                ("TT_CAPTURE_REUSE", value),
                ("TT_DERIVED_FIDELITY", value),
            ]);
            assert_eq!(
                [c.batching, c.residency, c.mover_restore],
                [on; 3],
                "{value:?}"
            );
            assert_eq!(
                [c.capture_reuse, c.derived_fidelity],
                [asked; 2],
                "{value:?}"
            );
            let p = with(
                &[
                    ("TT_DST_SUBBLOCKS", value),
                    ("TT_PROBE_PUT_BACK", value),
                    ("TT_STALL_DUMP", value),
                    ("TT_PROBE_L2_GRAPH", value),
                ],
                ProcessConfig::read,
            );
            assert_eq!([p.dst_subblocks, p.put_back], [on; 2], "{value:?}");
            assert_eq!([p.stall_dump, p.check_l2_graphs], [asked; 2], "{value:?}");
        }
    }

    #[test]
    fn a_number_that_is_none_is_the_default() {
        for (value, units, bytes) in [("48", 48, 48), ("0", 40, 0), ("-1", 40, 0), ("x", 40, 0)] {
            let c = opened(&[("TT_PREFETCH_UNITS", value), ("TT_L1_REGION", value)]);
            assert_eq!((c.prefetch_units, c.l1_region), (units, bytes), "{value}");
        }
        let region = |v| opened(&[("TT_RESIDENCY_REGION", v)]).residency_region;
        assert_eq!(
            [region("0"), region("4096"), region("4K")],
            [Some(0), Some(4096), None]
        );
        let prefetch = |v| with(&[("TT_PREFETCH_CAP", v)], MoverCaps::read).prefetch;
        assert_eq!(
            [prefetch("0"), prefetch("3"), prefetch("x")],
            [Some(0), Some(3), None]
        );
    }

    #[test]
    fn a_choice_by_name() {
        let anchor = |v| opened(&[("TT_PREFETCH_ANCHOR", v)]).prefetch_anchor;
        assert_eq!(anchor("last"), PrefetchAnchor::Last);
        assert_eq!(anchor("own-oldest"), PrefetchAnchor::OwnOldest);
        assert_eq!(anchor("oldest"), PrefetchAnchor::Own);
        let rows = |v| opened(&[("TT_RESIDENCY_ROWS", v)]).residency_rows;
        assert_eq!(rows("gddr"), Rows::Gddr);
        assert_eq!(rows("mcast"), Rows::Multicast);
        assert_eq!(rows("held:5"), Rows::Held(5));
        for other in ["held:0", "held:", "held", "rows"] {
            assert_eq!(rows(other), Rows::Held(HOLDERS), "{other}");
        }
        let contain = |v| with(&[("TT_CONTAIN", v)], ProcessConfig::read).containment;
        assert_eq!(contain("off"), Containment::Off);
        assert_eq!(contain("report"), Containment::Report);
        assert_eq!(contain("0"), Containment::Enforce);
        for (name, order) in [
            ("faces", PairOrder::Faces),
            ("phases", PairOrder::PhasesOuter),
            ("auto", PairOrder::Auto),
            ("srca", PairOrder::SrcAWhole),
            ("srcb", PairOrder::SrcBWhole),
            ("tiles", PairOrder::Tiles),
        ] {
            assert_eq!(with(&[("TT_PAIR_ORDER", name)], pair_order).unwrap(), order);
        }
        let block = |v| opened(&[("TT_MATMUL_BLOCK", v)]).block_stream;
        assert_eq!(block("off"), BlockStream::Off);
        assert_eq!(block("1,32,2"), BlockStream::Fixed([1, 32, 2]));
        assert_eq!(opened(&[("TT_OPERAND_REUSE", "0")]).reuse, Reuse::Off);
        let math = |v| opened(&[("TT_MATH", v)]).math;
        assert_eq!(math("approx"), MathMode::Approx);
        assert_eq!([math(""), math("precise")], [MathMode::Precise; 2]);
    }

    /// A value outside its variable's grammar refuses the session by name, and never panics.
    #[test]
    fn a_bad_value_is_refused_by_name() {
        for (name, value) in [
            ("TT_MATMUL_BLOCK", "4,0,4"),
            ("TT_MATMUL_BLOCK", "sometimes"),
            ("TT_OPERAND_REUSE", "pull:0"),
            ("TT_PAIR_ORDER", "face"),
            ("TT_MATH", "fast"),
            ("TT_SUB_TRACES", "1"),
            ("TT_WEIGHT_LAYOUT", "column"),
        ] {
            let e = with(&[(name, value)], KernelConfig::read).unwrap_err();
            let text = e.to_string();
            assert!(text.starts_with(&format!("{name}={value}: ")), "{text}");
        }
        let p = with(&[("TT_PAIR_ORDER", "face")], ProcessConfig::read);
        assert_eq!(p.pair_order, PairOrder::Auto);
    }
}
