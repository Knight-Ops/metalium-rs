//! Why a model is not served: a configuration that cannot work ([`ConfigError`]), or a start that failed
//! ([`StartError`]).

use burn_tt::{TtDevice, TtError};
use thiserror::Error;
use tt_models::generate::GenerateError;
use tt_models::load::LoadError;

use super::EngineConfig;

/// A configuration that cannot work, refused before anything is loaded: which, and what would.
#[derive(Debug, Error)]
#[error("{0}")]
pub struct ConfigError(pub(super) String);

/// Why an engine did not start.
#[derive(Debug, Error)]
pub enum StartError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error("attaching {what}: {why}")]
    Attach { what: String, why: TtError },
    #[error("loading {what}: {why}")]
    Load { what: String, why: LoadError },
    #[error("placing the experts: {0}")]
    Experts(TtError),
    #[error(transparent)]
    Device(#[from] TtError),
    /// `less` is what would need less memory, where that ran out.
    #[error("{less}building the traces: {why}")]
    Traces { less: String, why: GenerateError },
    #[error("making room for earlier conversations: {0}")]
    Keep(GenerateError),
    #[error("starting the engine thread: {0}")]
    Thread(std::io::Error),
    #[error("the engine thread ended before it was ready")]
    Ended,
}

impl StartError {
    /// The cards `devices`, `as_what` they are to their model.
    pub(super) fn attaching(devices: &[TtDevice], as_what: &str) -> impl FnOnce(TtError) -> Self {
        let what = format!("{devices:?} as {as_what}");
        move |why| StartError::Attach { what, why }
    }

    /// The model of `config`, or `part` of it.
    pub(super) fn loading(config: &EngineConfig, part: &str) -> impl FnOnce(LoadError) -> Self {
        let what = format!("{}{part}", config.model.name());
        move |why| StartError::Load { what, why }
    }

    /// The traces of `config`, and what needs less memory where that ran out.
    pub(super) fn tracing(config: &EngineConfig) -> impl FnOnce(GenerateError) -> Self + '_ {
        |why| StartError::Traces {
            less: less(config, &why),
            why,
        }
    }
}

/// What of `config` needs less memory, a line, where a trace found no room.
fn less(config: &EngineConfig, why: &GenerateError) -> String {
    let (slots, len) = (config.slots, config.max_len);
    let full = match why {
        GenerateError::Device(e) => matches!(e.root(), TtError::NoTraceRoom { .. }),
        _ => false,
    };
    match (full, slots) {
        (false, _) => String::new(),
        (true, 1) => format!("a context of {len} positions does not fit the cards: give a shorter --context\n"),
        (true, _) => format!(
            "{slots} slots of {len} positions each do not fit the cards: give fewer --slots or a shorter --context\n"
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use burn_tt::LayoutSpec;
    use tt_models::quant::Format;

    use super::*;
    use crate::models::Model;
    use crate::slots::Policy;

    #[test]
    fn a_model_that_does_not_fit_says_what_would_need_less() {
        let config = |slots| EngineConfig {
            model: Model::Inkling2Mini,
            layout: LayoutSpec::single(0),
            max_len: 131_072,
            chunks: None,
            experts: Format::Bfp8,
            quantized: None,
            slots,
            policy: Policy::default(),
            keep: None,
            keep_host: None,
            guess: None,
        };
        // As a capture's failure comes: which trace, and why.
        let of_a_capture = |cause| {
            GenerateError::Device(TtError::Op {
                what: "the capture of Chunk".into(),
                device: TtDevice::new(0),
                cause: Arc::new(cause),
            })
        };
        let detail = "no 10362560 contiguous bytes left on channel 4: 1157952 free";
        let full = || {
            of_a_capture(TtError::NoTraceRoom {
                detail: detail.into(),
            })
        };
        let said = StartError::tracing(&config(2))(full()).to_string();
        assert!(said.starts_with("2 slots of 131072 positions each do not fit the cards"));
        assert!(
            said.contains("fewer --slots") && said.ends_with(detail),
            "{said}"
        );
        let said = StartError::tracing(&config(1))(full()).to_string();
        assert!(said.starts_with("a context of 131072 positions does not fit the cards"));
        assert!(!said.contains("--slots"), "{said}");
        // Another failure, whatever its text says.
        let other = of_a_capture(TtError::Device(detail.into()));
        let said = StartError::tracing(&config(1))(other).to_string();
        assert!(said.starts_with("building the traces: device: "), "{said}");
    }
}
