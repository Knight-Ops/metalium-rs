//! A model loaded onto its cards and traced: what the models' own modules share, and what a built engine
//! reports.

use std::time::Instant;

use burn_tt::{LayoutSpec, Topology, TtConfig, TtDevice};
use tt_models::generate::{FixedShapeDecoder, Shapes, TracedDecoder, TracedGenerator};
use tt_models::load::LoadError;

use super::{EngineConfig, SPARE};

/// What is done with a model once it is ready.
pub(super) type Serve<'s> = Box<dyn FnOnce(&dyn TracedDecoder, Ready) + 's>;

/// Attach a configuration's cards, load its model as its benches do and trace it, [`Serve`] it, and
/// detach the cards.
pub(super) type Load = fn(&EngineConfig, Serve<'_>) -> Result<(), String>;

/// What a built engine reports.
#[derive(Clone, Debug)]
pub struct Ready {
    pub max_len: usize,
    pub load_secs: f64,
    pub build_secs: f64,
    /// Positions there is room for of earlier conversations, beside the caches: on the cards, and in the
    /// host's memory.
    pub kept: usize,
    pub kept_host: usize,
    /// [`TracedDecoder::choose_again`] is served.
    pub chooses_again: bool,
    /// A sampled choice is captured at its first use after each decode length; else the host samples,
    /// from logits read back.
    pub captures_choices: bool,
}

/// On this thread: attach `config`'s cards, load its model as the server does, build its traces, and run
/// `f` on them (the server's engine loop, or a gate). The cards are detached when `f` returns.
pub fn with_decoder<R>(
    config: &EngineConfig,
    f: impl FnOnce(&dyn TracedDecoder, Ready) -> R,
) -> Result<R, String> {
    config.check()?;
    let mut served = None;
    let serve: Serve<'_> = Box::new(|g, ready| served = Some(f(g, ready)));
    (config.model.spec().load)(config, serve)?;
    Ok(served.expect("a model that loads is served"))
}

/// The cards of `layout`, stage by stage.
pub(super) fn devices(layout: &LayoutSpec) -> Vec<TtDevice> {
    let of_stage = |s| layout.stage_cards(s).into_iter().map(TtDevice::new);
    (0..layout.pp).flat_map(of_stage).collect()
}

/// The cards of `layout` as one Burn device: one, or two computing every layer together (`burn_tt::tp`).
pub(super) fn topology(layout: &LayoutSpec) -> Topology {
    match layout.cards[..] {
        [a, b] => Topology::TensorParallel { cards: [a, b] },
        ref cards => Topology::single(cards[0]),
    }
}

/// A model on the [one Burn device](topology) of `config`, loaded by `load` and traced in `shapes`.
pub(super) fn on_one_device<M: FixedShapeDecoder<burn_tt::Tt>>(
    config: &EngineConfig,
    shapes: &Shapes,
    serve: Serve<'_>,
    load: impl FnOnce(&TtDevice) -> Result<M, String>,
) -> Result<(), String> {
    let d = TtDevice::new(0);
    let topology = topology(&config.layout);
    let _attached = burn_tt::attach_with(d, TtConfig::default().topology(topology.clone()))
        .map_err(|e| format!("attaching {topology:?}: {e}"))?;
    let t0 = Instant::now();
    let model = load(&d)?;
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let g = TracedGenerator::<_, burn_tt::Tt>::new(&model, shapes, &d)
        .map_err(|e| unbuilt(config, &e.to_string()))?;
    // Two cards that compute as one keep only the last conversation.
    let one_card = config.layout.tp == 1;
    let built = Built {
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
        captures_choices: true,
        keeps_on: if one_card { &[d] } else { &[] },
        keeps_on_host: one_card,
    };
    serve_built(config, &g, built, serve)
}

/// A decoder whose traces are built.
pub(super) struct Built<'d> {
    pub(super) load_secs: f64,
    pub(super) build_secs: f64,
    /// [`Ready::captures_choices`].
    pub(super) captures_choices: bool,
    /// The cards that have room for earlier conversations beside its caches.
    pub(super) keeps_on: &'d [TtDevice],
    /// Whether they can be kept in the host's memory.
    pub(super) keeps_on_host: bool,
}

/// Make `g` room for earlier conversations, and serve it.
pub(super) fn serve_built(
    config: &EngineConfig,
    g: &dyn TracedDecoder,
    built: Built<'_>,
    serve: Serve<'_>,
) -> Result<(), String> {
    let kept = match built.keeps_on {
        [] => 0,
        cards => keep_on_cards(g, config, cards)?,
    };
    let kept_host = match built.keeps_on_host {
        true => keep_on_host(g, config),
        false => 0,
    };
    let ready = Ready {
        max_len: g.max_len(),
        load_secs: built.load_secs,
        build_secs: built.build_secs,
        kept,
        kept_host,
        chooses_again: true,
        captures_choices: built.captures_choices,
    };
    serve(g, ready);
    Ok(())
}

/// Have `g` keep earlier conversations in the bytes `config` says of each of `cards`: the positions there
/// is room for.
fn keep_on_cards(
    g: &dyn TracedDecoder,
    config: &EngineConfig,
    cards: &[TtDevice],
) -> Result<usize, String> {
    let failed = |e: String| format!("making room for earlier conversations: {e}");
    let bytes = match config.keep {
        Some(bytes) => bytes,
        None => {
            let mut free = u64::MAX;
            for &d in cards {
                // Tiles go round the eight channels, so the fullest one says what fits.
                let (fullest, _) =
                    burn_tt::gddr_free_bytes(d).map_err(|e| failed(e.to_string()))?;
                free = free.min(8 * fullest);
            }
            free.saturating_sub(SPARE)
        }
    };
    g.keep_sequences(bytes).map_err(|e| failed(e.to_string()))
}

/// [`keep_on_cards`] in the host's memory. A card without its DMA goes on without: said in the log.
fn keep_on_host(g: &dyn TracedDecoder, config: &EngineConfig) -> usize {
    let quarter = || burn_tt::available_memory().unwrap_or(0) / 4;
    let bytes = config.keep_host.unwrap_or_else(quarter);
    g.keep_on_host(bytes).unwrap_or_else(|e| {
        tracing::warn!("no earlier conversations are kept in the host's memory: {e}");
        0
    })
}

/// Why `config`'s model did not load.
pub(super) fn unloaded(config: &EngineConfig, e: LoadError) -> String {
    format!("loading {}: {e}", config.model.name())
}

/// Why the traces of `config` were not built, and what needs less memory where that ran out.
pub(super) fn unbuilt(config: &EngineConfig, why: &str) -> String {
    let (slots, len) = (config.slots, config.max_len);
    let less = match (why.contains("contiguous bytes left on channel"), slots) {
        (false, _) => String::new(),
        (true, 1) => format!("a context of {len} positions does not fit the cards: give a shorter --context\n"),
        (true, _) => format!(
            "{slots} slots of {len} positions each do not fit the cards: give fewer --slots or a shorter --context\n"
        ),
    };
    format!("{less}building the traces: {why}")
}

#[cfg(test)]
mod tests {
    use tt_models::quant::Format;

    use super::super::Model;
    use super::*;
    use crate::slots::Policy;

    #[test]
    fn a_model_that_does_not_fit_says_what_would_need_less() {
        let mut config = EngineConfig {
            model: Model::Inkling2Mini,
            layout: LayoutSpec::single(0),
            max_len: 512,
            chunks: None,
            experts: Format::Bfp8,
            quantized: None,
            slots: 1,
            policy: Policy::default(),
            keep: None,
            keep_host: None,
            guess: None,
        };
        (config.slots, config.max_len) = (2, 131_072);
        let full = "device: the capture of Chunk: no 10362560 contiguous bytes left on channel 4: 1157952 free";
        let said = unbuilt(&config, full);
        assert!(said.starts_with("2 slots of 131072 positions each do not fit the cards"));
        assert!(said.contains("fewer --slots") && said.ends_with(full));
        config.slots = 1;
        assert!(!unbuilt(&config, full).contains("--slots"));
        assert_eq!(unbuilt(&config, "refused"), "building the traces: refused");
    }
}
