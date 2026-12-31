//! What the environment says: the variables a device is opened, served and reported with, in one
//! place (`docs/guide/configuration.md` describes them all).
//!
//! [`BurnTtConfig`] is the process's: read once, when first asked. [`SessionConfig`],
//! [`ProfileTo`] and [`TtConfig::from_env`](crate::TtConfig::from_env) are an attachment's: read
//! each time a device is attached. A value nothing understands is refused by name. Each is made
//! from a reader of variables, so what a value means is tested without the process's environment.

use std::sync::LazyLock;

use tt_kernels::profile_mode::{CounterTable, Detail, ProfileOptions, WindowFrom};
use tt_kernels::session::{Session, Spread, Tilize};

use crate::error::TtError;
use crate::ops::SoftmaxRows;
use crate::profile::ProfileDir;

/// The variable `name`, if it is set to text.
pub(crate) fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn invalid(name: &str, value: &str, expected: &str) -> TtError {
    TtError::Device(format!("{name}={value}: expected {expected}"))
}

/// The process's settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BurnTtConfig {
    /// `TT_REPORT=1`: keep the process-wide tables from the start and print them at exit
    /// (`crate::report`).
    pub(crate) report: bool,
    /// `TT_STRICT=1`: a fallback to the host panics ([`crate::set_strict`]).
    pub(crate) strict: bool,
    /// `TT_SECTIONS`, set and not `0`: model code's sections name its ops
    /// ([`crate::profile::section`]).
    pub(crate) sections: bool,
    /// `TT_SCRATCH_SHARING=0` clears it: a device's traces share their scratch where they reuse it
    /// (`Session::set_scratch_sharing`).
    pub(crate) scratch_sharing: bool,
    /// `TT_TRACE_FALLBACK`, set: say where a tensor is downloaded for a host op.
    pub(crate) trace_fallback: bool,
    /// `TT_CHAIN_FUSION=0` clears it: element-wise graphs fuse (`crate::fusion::dag`).
    pub(crate) chain_fusion: bool,
    /// `TT_CHAIN_REACH=0` clears it: element-wise graphs reach past one shape.
    pub(crate) chain_reach: bool,
    /// `TT_ROW_PRODUCTS=0` clears it: a router's logits are one op (`crate::ops::row_products`).
    pub(crate) row_products: bool,
    /// `TT_RMS_NORM_SCALED=0` clears it: an RMSNorm and its scale are one op
    /// (`crate::ops::rms_norm`).
    pub(crate) rms_norm_scaled: bool,
    /// `TT_SOFTMAX_ROWS`: which rows take attention's softmax as one op, until
    /// `crate::ops::set_softmax_rows`.
    pub(crate) softmax_rows: SoftmaxRows,
}

impl BurnTtConfig {
    /// The process's, read once.
    pub(crate) fn get() -> &'static Self {
        static READ: LazyLock<BurnTtConfig> = LazyLock::new(|| BurnTtConfig::read(env));
        &READ
    }

    fn read(get: impl Fn(&str) -> Option<String>) -> Self {
        let one = |name| get(name).is_some_and(|v| v == "1");
        let unless_zero = |name| get(name).is_none_or(|v| v != "0");
        Self {
            report: one("TT_REPORT"),
            strict: one("TT_STRICT"),
            sections: get("TT_SECTIONS").is_some_and(|v| v != "0"),
            scratch_sharing: unless_zero("TT_SCRATCH_SHARING"),
            trace_fallback: get("TT_TRACE_FALLBACK").is_some(),
            chain_fusion: unless_zero("TT_CHAIN_FUSION"),
            chain_reach: unless_zero("TT_CHAIN_REACH"),
            row_products: unless_zero("TT_ROW_PRODUCTS"),
            rms_norm_scaled: unless_zero("TT_RMS_NORM_SCALED"),
            softmax_rows: match get("TT_SOFTMAX_ROWS").as_deref() {
                Some("1") => SoftmaxRows::On,
                Some("0") => SoftmaxRows::Off,
                _ => SoftmaxRows::Auto,
            },
        }
    }
}

/// The spread of an eager op on a multi-tile session unless `TT_SPREAD` says otherwise: with
/// every tile open, ResNet-18 takes 146 ms against 232 at `all`, ViT-Tiny 116 against 223, and a
/// training step of the `tt-mnist` transformer 9.4 against 12.4
/// (`docs/learnings/performance-log.md`, "Training on every tile").
pub(crate) const EAGER_SPREAD: Spread = Spread::Work { share: 64, min: 4 };

/// `TT_SPREAD`'s value (`Session::set_spread`): `all`, a positive tile count, or
/// `work:<share>[:<min>]` with positive numbers. `None` for anything else.
fn parse_spread(v: &str) -> Option<Spread> {
    let positive = |s: &str| s.parse().ok().filter(|&n: &usize| n > 0);
    match v.trim() {
        "all" => Some(Spread::All),
        s => match s.strip_prefix("work:") {
            Some(rest) => match rest.split_once(':') {
                Some((share, min)) => positive(share)
                    .zip(positive(min))
                    .map(|(share, min)| Spread::Work { share, min }),
                None => positive(rest).map(|share| Spread::Work { share, min: 1 }),
            },
            None => positive(s).map(Spread::Fixed),
        },
    }
}

/// How a card's session runs, the same for every engine on silicon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SessionConfig {
    /// `TT_PIPELINE=0` clears it: matmuls, element-wise ops and reductions run their blocks one
    /// after another rather than overlapping one's moves with the next one's compute
    /// (`Session::set_pipeline`). The bits are the same either way.
    pipeline: bool,
    /// `TT_SPREAD`: how many of the session's tiles each op runs on, eager or captured
    /// (`Session::set_spread`): `all`, a count, or `work:<share>[:<min>]` (`min` 1 if not given).
    /// Unset, an eager op runs on one tile for each 64 of its work, at least 4 ([`EAGER_SPREAD`]),
    /// and a captured op on every tile: a fresh op pays the host for each tile it runs on, a
    /// replayed one does not. The bits are the same.
    spread: Option<Spread>,
    /// `TT_HOST_DMA=0` clears it: tensors cross PCIe by the host's own stores and loads through a
    /// BAR, not the card's DMA through pinned host memory (`Session::set_host_dma`).
    host_dma: bool,
    /// `TT_TILIZE=card`: tensors take the tile layout on the card's movers rather than the host's
    /// cores (`Session::set_tilize`); `host`, the default, is faster on every size measured.
    tilize: Tilize,
    /// `TT_HOST_TIMES=1`: say where the server thread's time went, and what the kernels' caches hold, when
    /// the card detaches.
    pub(crate) host_times: bool,
}

impl SessionConfig {
    pub(crate) fn from_env() -> Result<Self, TtError> {
        Self::read(env)
    }

    fn read(get: impl Fn(&str) -> Option<String>) -> Result<Self, TtError> {
        let switch = |name| match get(name).as_deref() {
            None | Some("1") => Ok(true),
            Some("0") => Ok(false),
            Some(v) => Err(invalid(name, v, "0 or 1")),
        };
        refuse_retired_settings(&get)?;
        Ok(Self {
            pipeline: switch("TT_PIPELINE")?,
            spread: get("TT_SPREAD")
                .map(|v| {
                    parse_spread(&v).ok_or_else(|| {
                        invalid(
                            "TT_SPREAD",
                            &v,
                            "`all`, a tile count, or `work:<share>[:<min>]`",
                        )
                    })
                })
                .transpose()?,
            host_dma: switch("TT_HOST_DMA")?,
            tilize: match get("TT_TILIZE").as_deref() {
                None | Some("host") => Tilize::Host,
                Some("card") => Tilize::Card,
                Some(v) => return Err(invalid("TT_TILIZE", v, "host or card")),
            },
            host_times: get("TT_HOST_TIMES").is_some_and(|v| v == "1"),
        })
    }

    pub(crate) fn apply<T: tt_device::Transport>(&self, session: &mut Session<T>) {
        if !self.pipeline {
            session.set_pipeline(false);
        }
        session.set_spread(self.spread.unwrap_or(EAGER_SPREAD));
        session.set_capture_spread(self.spread.is_none().then_some(Spread::All));
        if !self.host_dma {
            session.set_host_dma(false);
        }
        if self.tilize == Tilize::Card {
            session.set_tilize(Tilize::Card);
        }
    }
}

/// How the tensor-parallel engine runs ([`crate::tp`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TpConfig {
    /// `TT_TP_EXCHANGES`: `none`, a meter, leaves the exchanges out
    /// ([`crate::tp::probe_no_exchanges`]); `all` runs them.
    pub(crate) no_exchanges: Option<bool>,
    /// `TT_TP_RESERVE_TILES`: tiles a card's gather reserve grows by at least.
    pub(crate) reserve_tiles: usize,
}

impl TpConfig {
    pub(crate) fn from_env() -> Result<Self, TtError> {
        Self::read(env)
    }

    fn read(get: impl Fn(&str) -> Option<String>) -> Result<Self, TtError> {
        for retired in [
            "TT_TP_LAYOUT",
            "TT_TP_GATHER",
            "TT_TP_PARTIALS",
            "TT_TP_DENSE",
            "TT_TP_SUM",
        ] {
            if let Some(v) = get(retired) {
                return Err(TtError::Device(format!(
                    "{retired}={v}: retired (the Megatron layout is tensor parallelism's only \
                     layout, its partials dense up to 16 rows; \
                     docs/learnings/failed-approaches.md)"
                )));
            }
        }
        Ok(Self {
            no_exchanges: match get("TT_TP_EXCHANGES").as_deref() {
                None => None,
                Some("none") => Some(true),
                Some("all") => Some(false),
                Some(v) => {
                    let expected = "`all` (the default) or `none` (a meter: every gather but the \
                                    pick's the exchange op alone, results wrong)";
                    return Err(invalid("TT_TP_EXCHANGES", v, expected));
                }
            },
            reserve_tiles: match get("TT_TP_RESERVE_TILES") {
                None => crate::tp::RESERVE_TILES,
                Some(v) => {
                    (v.parse()).map_err(|_| invalid("TT_TP_RESERVE_TILES", &v, "a tile count"))?
                }
            },
        })
    }
}

/// `TT_ROW_PARALLEL=halves` ([`crate::tp::set_row_parallel_halves`]): read each time a weight is placed.
pub(crate) fn row_parallel_halves() -> Result<bool, TtError> {
    halves(env("TT_ROW_PARALLEL").as_deref())
}

fn halves(value: Option<&str>) -> Result<bool, TtError> {
    match value {
        None | Some("chain") => Ok(false),
        Some("halves") => Ok(true),
        Some(other) => Err(TtError::unsupported(format!(
            "TT_ROW_PARALLEL={other}: `chain` (the default: one `K` chain a product) or `halves` \
             (the Megatron layout's two `K` halves, added in F32 and rounded once)"
        ))),
    }
}

/// Settings of the executors that were removed: refused with what replaces
/// them rather than ignored, so a script that still sets one learns why it no
/// longer does anything.
pub(crate) fn refuse_retired_settings(get: impl Fn(&str) -> Option<String>) -> Result<(), TtError> {
    if let Some(value) = get("TT_ELTWISE") {
        return Err(TtError::Device(format!(
            "TT_ELTWISE={value}: element-wise ops always run on the SFPU now; unset it"
        )));
    }
    if let Some(value) = get("TT_EXACT") {
        return Err(TtError::Device(format!("TT_EXACT={value}: retired with the Flex cutover; native numerical bounds apply; unset it")));
    }
    for variable in ["TT_EXECUTION", "TT_SCATTER"] {
        if let Some(value) = get(variable) {
            return Err(TtError::Device(format!(
                "{variable}={value}: retired; GDDR compute always uses B-reader/NC-writer ownership; unset it (TT_PIPELINE=0 disables overlap without changing ownership)"
            )));
        }
    }
    Ok(())
}

/// What `TT_PROFILE` asks to be recorded of an attachment, written when it detaches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProfileTo {
    /// `<file>.json`: one card's raw timestamps, as a Chrome trace (`tt_kernels::profile`).
    /// `{chip}` in the name becomes the card's number.
    Timestamps(String),
    /// `<dir>`: the profile mode ([`crate::profile`]).
    Mode(ProfileDir),
}

impl ProfileTo {
    pub(crate) fn from_env() -> Option<Self> {
        Self::read(env)
    }

    fn read(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let to = get("TT_PROFILE")?;
        Some(if to.ends_with(".json") {
            Self::Timestamps(to)
        } else {
            Self::Mode(ProfileDir(to))
        })
    }

    /// The profile mode's directory for cards that run as one; the raw timestamps are a single
    /// card's.
    pub(crate) fn mode_from_env() -> Result<Option<ProfileDir>, TtError> {
        match Self::from_env() {
            None => Ok(None),
            Some(Self::Mode(dir)) => Ok(Some(dir)),
            Some(Self::Timestamps(_)) => Err(TtError::unsupported(
                "TT_PROFILE=<file>.json (the raw timestamps) is a single card's: name a directory \
                 for cards that run together",
            )),
        }
    }
}

/// [`crate::profile::options_from_env`], from `get`.
pub(crate) fn profile_options(
    get: impl Fn(&str) -> Option<String>,
) -> Result<ProfileOptions, TtError> {
    let counters = get("TT_PROFILE_COUNTERS")
        .map(|set| set.parse().map(CounterTable::of_set))
        .transpose()
        .map_err(|e| TtError::Device(format!("TT_PROFILE_COUNTERS: {e}")))?;
    let detail = match get("TT_PROFILE_DETAIL").as_deref() {
        Some("full") => Detail::Full,
        Some("pipeline") => Detail::Pipeline,
        Some("release") => Detail::Release,
        _ => Detail::Ops,
    };
    if counters.is_some() && !matches!(detail, Detail::Ops | Detail::Pipeline) {
        return Err(TtError::Device(
            "TT_PROFILE_COUNTERS reads its counters at NC's logged pairs, in the default detail or \
             the pipeline one: unset TT_PROFILE_DETAIL or make it pipeline"
                .into(),
        ));
    }
    let is = |name, value: &str| get(name).is_some_and(|v| v == value);
    Ok(ProfileOptions {
        detail,
        push: !is("TT_PROFILE_PUSH", "0"),
        totals: !is("TT_PROFILE_TOTALS", "0"),
        entries: is("TT_PROFILE_ENTRIES", "1"),
        counters,
        from: get("TT_PROFILE_FROM").map(|v| match v.parse() {
            Ok(op) => WindowFrom::Op(op),
            Err(_) => WindowFrom::Named(tt_kernels::trace::op_name(&v)),
        }),
        ..ProfileOptions::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader of `set` alone.
    fn only<'a>(set: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'a {
        |name| {
            let found = set.iter().find(|(n, _)| *n == name);
            found.map(|(_, value)| value.to_string())
        }
    }

    #[test]
    fn an_empty_environment_gives_the_defaults() {
        assert_eq!(
            BurnTtConfig::read(|_| None),
            BurnTtConfig {
                report: false,
                strict: false,
                sections: false,
                scratch_sharing: true,
                trace_fallback: false,
                chain_fusion: true,
                chain_reach: true,
                row_products: true,
                rms_norm_scaled: true,
                softmax_rows: SoftmaxRows::Auto,
            }
        );
        assert_eq!(
            SessionConfig::read(|_| None).unwrap(),
            SessionConfig {
                pipeline: true,
                spread: None,
                host_dma: true,
                tilize: Tilize::Host,
                host_times: false
            }
        );
        assert_eq!(ProfileTo::read(|_| None), None);
        assert_eq!(
            format!("{:?}", profile_options(|_| None).unwrap()),
            format!("{:?}", ProfileOptions::default())
        );
    }

    #[test]
    fn each_setting_takes_its_values_and_refuses_others_by_name() {
        let all = BurnTtConfig::read(only(&[
            ("TT_REPORT", "1"),
            ("TT_STRICT", "1"),
            ("TT_SECTIONS", "yes"),
        ]));
        assert!(all.report && all.strict && all.sections);
        assert!(!BurnTtConfig::read(only(&[("TT_SECTIONS", "0")])).sections);
        let off = BurnTtConfig::read(only(&[
            ("TT_SCRATCH_SHARING", "0"),
            ("TT_CHAIN_FUSION", "0"),
            ("TT_CHAIN_REACH", "0"),
            ("TT_TRACE_FALLBACK", ""),
            ("TT_ROW_PRODUCTS", "0"),
            ("TT_RMS_NORM_SCALED", "0"),
        ]));
        assert!(!off.scratch_sharing && !off.chain_fusion && !off.chain_reach);
        assert!(off.trace_fallback && !off.row_products && !off.rms_norm_scaled);
        for (value, rows) in [
            ("0", SoftmaxRows::Off),
            ("1", SoftmaxRows::On),
            ("long", SoftmaxRows::Auto),
        ] {
            let set = [("TT_SOFTMAX_ROWS", value)];
            assert_eq!(BurnTtConfig::read(only(&set)).softmax_rows, rows);
        }

        let session = SessionConfig::read(only(&[
            ("TT_PIPELINE", "0"),
            ("TT_SPREAD", "work:8"),
            ("TT_HOST_DMA", "0"),
            ("TT_TILIZE", "card"),
            ("TT_HOST_TIMES", "1"),
        ]));
        assert_eq!(
            session.unwrap(),
            SessionConfig {
                pipeline: false,
                spread: Some(Spread::Work { share: 8, min: 1 }),
                host_dma: false,
                tilize: Tilize::Card,
                host_times: true
            }
        );
        for (name, expected) in [
            ("TT_PIPELINE", "expected 0 or 1"),
            ("TT_SPREAD", "expected `all`, a tile count"),
            ("TT_HOST_DMA", "expected 0 or 1"),
            ("TT_TILIZE", "expected host or card"),
        ] {
            let refused = SessionConfig::read(only(&[(name, "maybe")])).unwrap_err();
            let refused = refused.to_string();
            assert!(
                refused.starts_with(&format!("{name}=maybe: ")) && refused.contains(expected),
                "{refused}"
            );
        }
    }

    #[test]
    fn tensor_parallel_settings_take_their_values_and_refuse_others_by_name() {
        let plain = TpConfig {
            no_exchanges: None,
            reserve_tiles: crate::tp::RESERVE_TILES,
        };
        assert_eq!(TpConfig::read(|_| None).unwrap(), plain);
        let set = [("TT_TP_EXCHANGES", "none"), ("TT_TP_RESERVE_TILES", "64")];
        let set = TpConfig::read(only(&set)).unwrap();
        assert_eq!((set.no_exchanges, set.reserve_tiles), (Some(true), 64));
        for (name, why) in [
            ("TT_TP_EXCHANGES", "expected `all`"),
            ("TT_TP_RESERVE_TILES", "expected a tile count"),
            ("TT_TP_LAYOUT", "retired"),
        ] {
            let refused = TpConfig::read(only(&[(name, "x")]))
                .unwrap_err()
                .to_string();
            assert!(refused.starts_with(&format!("{name}=x: ")), "{refused}");
            assert!(refused.contains(why), "{refused}");
        }
        assert!(!halves(None).unwrap() && !halves(Some("chain")).unwrap());
        assert!(halves(Some("halves")).unwrap());
        assert!(halves(Some("x")).is_err());
    }

    #[test]
    fn a_profile_is_one_file_or_a_directory_and_its_options_are_checked() {
        let to = |v| ProfileTo::read(only(&[("TT_PROFILE", v)])).unwrap();
        assert_eq!(to("a/b.json"), ProfileTo::Timestamps("a/b.json".into()));
        assert_eq!(to("a/b"), ProfileTo::Mode(ProfileDir("a/b".into())));

        let from = |v| {
            profile_options(only(&[("TT_PROFILE_FROM", v)]))
                .unwrap()
                .from
        };
        assert!(matches!(from("12"), Some(WindowFrom::Op(12))));
        assert!(matches!(from("head"), Some(WindowFrom::Named("head"))));
        let refused = |set: &[(&str, &str)]| profile_options(only(set)).unwrap_err().to_string();
        assert!(refused(&[("TT_PROFILE_COUNTERS", "none")]).starts_with("TT_PROFILE_COUNTERS: "));
        assert!(refused(&[
            ("TT_PROFILE_COUNTERS", "noc"),
            ("TT_PROFILE_DETAIL", "full")
        ])
        .contains("unset TT_PROFILE_DETAIL"));
    }

    #[test]
    fn tt_spread_takes_all_a_count_or_a_share_with_a_floor() {
        assert_eq!(parse_spread("all"), Some(Spread::All));
        assert_eq!(parse_spread(" 4 "), Some(Spread::Fixed(4)));
        assert_eq!(
            parse_spread("work:64"),
            Some(Spread::Work { share: 64, min: 1 })
        );
        assert_eq!(
            parse_spread("work:64:2"),
            Some(Spread::Work { share: 64, min: 2 })
        );
        for bad in [
            "",
            "0",
            "-1",
            "two",
            "work:",
            "work:0",
            "work:64:0",
            "work:64:x",
            "work:a:2",
        ] {
            assert_eq!(parse_spread(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn retired_executor_settings_are_refused_with_what_replaces_them() {
        for (variable, value) in [
            ("TT_EXECUTION", "legacy"),
            ("TT_EXECUTION", "streaming"),
            ("TT_SCATTER", "b"),
            ("TT_SCATTER", "nc"),
        ] {
            let error = refuse_retired_settings(|name| (name == variable).then(|| value.into()))
                .unwrap_err()
                .to_string();
            assert!(
                error.starts_with(&format!("{variable}={value}: retired")),
                "{error}"
            );
            assert!(error.contains("TT_PIPELINE=0"), "{error}");
        }
        assert!(refuse_retired_settings(|_| None).is_ok());
        let error = refuse_retired_settings(|name| (name == "TT_EXACT").then(|| "1".into()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("TT_EXACT=1: retired"), "{error}");
        assert!(
            error.contains("native numerical bounds") && error.contains("unset"),
            "{error}"
        );
    }
}
