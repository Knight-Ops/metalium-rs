//! The environment's settings of this module, read once ([`config`]).

use std::sync::OnceLock;

/// Whether a chunk's trace reuses its own intermediates' GDDR (`TT_CHUNK_REUSE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkReuse {
    /// Where the engine has it.
    Supported,
    /// An engine without it is an error (`1`).
    Required,
    /// Never (`0`).
    Off,
}

impl ChunkReuse {
    fn of(value: Option<&str>) -> Self {
        match value {
            Some("0") => Self::Off,
            Some("1") => Self::Required,
            _ => Self::Supported,
        }
    }
}

#[derive(Debug)]
pub(super) struct Config {
    /// Each forward pass's time, and why a sampled choice was not captured, on stderr
    /// (`TT_MODELS_TRACE`, any value).
    pub(super) trace: bool,
    pub(super) chunk_reuse: ChunkReuse,
}

/// The settings as the environment had them when they were first asked for.
pub(super) fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| Config {
        trace: std::env::var_os("TT_MODELS_TRACE").is_some(),
        chunk_reuse: ChunkReuse::of(std::env::var("TT_CHUNK_REUSE").ok().as_deref()),
    })
}

#[cfg(test)]
mod tests {
    use super::ChunkReuse;

    #[test]
    fn a_value_that_is_neither_on_nor_off_leaves_the_default() {
        let of = |v| ChunkReuse::of(Some(v));
        assert_eq!([of("0"), of("1")], [ChunkReuse::Off, ChunkReuse::Required]);
        assert_eq!([of(""), of("yes")], [ChunkReuse::Supported; 2]);
        assert_eq!(ChunkReuse::of(None), ChunkReuse::Supported);
    }
}
