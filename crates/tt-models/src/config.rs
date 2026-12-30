//! What the environment says to this crate, in one place (`docs/guide/configuration.md` describes it all).
//!
//! [`ModelsConfig`] is the process's: read once, when first asked. [`ngram_table`] is read when a checkpoint
//! is opened, which refuses a value it does not know. Each is made from a reader of variables, so what a value
//! means is tested without the process's environment.

use std::sync::OnceLock;

use crate::load::LoadError;
use crate::qwen4::ple::TablePlacement;

/// The variable `name`, if it is set.
fn env(name: &str) -> Option<String> {
    Some(std::env::var_os(name)?.to_string_lossy().into_owned())
}

/// Whether a chunk's trace reuses its own intermediates' GDDR (`TT_CHUNK_REUSE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkReuse {
    /// Where the engine has it.
    Supported,
    /// An engine without it is an error (`1`).
    Required,
    /// Never (`0`).
    Off,
}

/// The process's settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ModelsConfig {
    /// Each forward pass's time, and why a sampled choice was not captured, on stderr
    /// (`TT_MODELS_TRACE`, any value).
    pub(crate) trace: bool,
    pub(crate) chunk_reuse: ChunkReuse,
    /// `TT_ROUTER_COMPARE=1`: an eager prompt chunk of Qwen4 compares its router's two products
    /// (`crate::qwen4::model`).
    pub(crate) router_compare: bool,
}

impl ModelsConfig {
    /// The settings as the environment had them when they were first asked for.
    pub(crate) fn get() -> &'static Self {
        static READ: OnceLock<ModelsConfig> = OnceLock::new();
        READ.get_or_init(|| Self::read(env))
    }

    fn read(get: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            trace: get("TT_MODELS_TRACE").is_some(),
            chunk_reuse: match get("TT_CHUNK_REUSE").as_deref() {
                Some("0") => ChunkReuse::Off,
                Some("1") => ChunkReuse::Required,
                _ => ChunkReuse::Supported,
            },
            router_compare: get("TT_ROUTER_COMPARE").is_some_and(|v| v == "1"),
        }
    }
}

/// Where Qwen4's n-gram table is read from, as `TT_NGRAM_TABLE` says: `storage`, `ram`, or unset for
/// [`TablePlacement::Auto`].
pub(crate) fn ngram_table() -> Result<TablePlacement, LoadError> {
    placement(env("TT_NGRAM_TABLE").as_deref())
}

fn placement(value: Option<&str>) -> Result<TablePlacement, LoadError> {
    match value {
        None | Some("") => Ok(TablePlacement::Auto),
        Some("storage") => Ok(TablePlacement::Storage),
        Some("ram") => Ok(TablePlacement::Ram),
        Some(other) => Err(LoadError::Store(format!(
            "TT_NGRAM_TABLE={other}: expected `storage` or `ram` (or unset to choose by the disk)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(set: &[(&str, &str)]) -> ModelsConfig {
        ModelsConfig::read(|name| {
            let of = set.iter().find(|(n, _)| *n == name);
            of.map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn nothing_set_is_the_defaults() {
        let of = read(&[]);
        assert_eq!(
            of,
            ModelsConfig {
                trace: false,
                chunk_reuse: ChunkReuse::Supported,
                router_compare: false
            }
        );
        assert!(read(&[("TT_MODELS_TRACE", "0")]).trace, "any value");
    }

    #[test]
    fn a_value_that_is_neither_on_nor_off_leaves_the_default() {
        let reuse = |v| read(&[("TT_CHUNK_REUSE", v)]).chunk_reuse;
        assert_eq!(
            ["0", "1"].map(reuse),
            [ChunkReuse::Off, ChunkReuse::Required]
        );
        assert_eq!(["", "yes"].map(reuse), [ChunkReuse::Supported; 2]);
        let compare = |v| read(&[("TT_ROUTER_COMPARE", v)]).router_compare;
        assert_eq!(
            ["1", "0", "", "yes"].map(compare),
            [true, false, false, false]
        );
    }

    #[test]
    fn a_place_for_the_n_gram_table_that_is_not_one_is_refused_by_name() {
        let of = |v| placement(v).map_err(|e| e.to_string());
        assert_eq!(
            [of(None), of(Some(""))],
            [Ok(TablePlacement::Auto), Ok(TablePlacement::Auto)]
        );
        assert_eq!(of(Some("storage")), Ok(TablePlacement::Storage));
        assert_eq!(of(Some("ram")), Ok(TablePlacement::Ram));
        let why = of(Some("disk")).unwrap_err();
        assert!(
            why.contains("TT_NGRAM_TABLE=disk: expected `storage` or `ram`"),
            "{why}"
        );
    }
}
