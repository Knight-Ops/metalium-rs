//! The models served, how each is loaded and traced, and the thread that owns the card.

use std::path::PathBuf;

use burn_tt::LayoutSpec;
use tt_models::generate::Shapes;
use tt_models::quant::{Format, QuantManifest};

use crate::slots::Policy;
use crate::text::Family;

mod error;
mod load;
mod start;

mod glimmer;
mod inkling;
mod qwen35;
mod qwen4;
mod smollm2;

pub use error::{ConfigError, StartError};
pub use load::{with_decoder, Ready};
pub use start::{start, Engine};

/// A model this server can serve. What is said of it is its module's `SPEC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Smollm2_1_7bInstruct,
    Qwen3_5_4b,
    Inkling2Mini,
    Qwen4_35bA3b,
    MuseGlimmer1_5,
}

/// All that is said of a model, in its own module. The [`Model`] method of a field's name documents it.
struct ModelSpec {
    name: &'static str,
    family: Family,
    layouts: Layouts,
    default_max_len: usize,
    trained_len: usize,
    default_chunks: fn(&LayoutSpec, usize) -> Option<Vec<usize>>,
    blocks: &'static [usize],
    default_slots: usize,
    /// Whether it serves several requests at once.
    several_slots: bool,
    /// Whether it is served with what `tt-quant export` wrote.
    quantized: bool,
    /// Whether its experts in BFP8 leave one card no room for its traces.
    bfp8_experts_fill_a_card: bool,
    /// Attach its cards, load and trace it, and give it to [`load::Serve`].
    load: load::Load,
}

/// The layouts a model is served in.
struct Layouts {
    /// How many shards every layer can be in, and how many stages the layers.
    tp: &'static [usize],
    pp: &'static [usize],
    /// What its weights take as they are stored, over all the cards, where that rules a layout out.
    weights: u64,
    /// The first choice, on the first cards.
    default: &'static str,
}

impl Layouts {
    /// One card, or two that compute every layer together: two shards are what the tensor-parallel
    /// engine joins.
    const ONE_DEVICE: Layouts = Layouts {
        tp: &[1, 2],
        pp: &[1],
        weights: 0,
        default: "0",
    };
}

/// A card's GDDR, and what of it a model needs beside its weights at the least: its caches, its traces and
/// [`SPARE`].
const CARD: u64 = 8 * tt_isa::dram::CHANNEL_BYTES;
const WORKING: u64 = 4 << 30;

impl Model {
    pub const ALL: [Model; 5] = [
        Model::Smollm2_1_7bInstruct,
        Model::Qwen3_5_4b,
        Model::Inkling2Mini,
        Model::Qwen4_35bA3b,
        Model::MuseGlimmer1_5,
    ];

    fn spec(self) -> &'static ModelSpec {
        match self {
            Model::Smollm2_1_7bInstruct => &smollm2::SPEC,
            Model::Qwen3_5_4b => &qwen35::SPEC,
            Model::Inkling2Mini => &inkling::SPEC,
            Model::Qwen4_35bA3b => &qwen4::SPEC,
            Model::MuseGlimmer1_5 => &glimmer::SPEC,
        }
    }

    /// The name a request gives in `model`, and the checkpoint's directory under
    /// `vendor/weights/` (`cargo xtask fetch-weights --model <name>`).
    pub fn name(self) -> &'static str {
        self.spec().name
    }

    pub fn from_name(name: &str) -> Option<Model> {
        Model::ALL.into_iter().find(|m| m.name() == name)
    }

    /// How its replies mark reasoning.
    pub fn family(self) -> Family {
        self.spec().family
    }

    /// The layout when `--layout` is not given.
    pub fn default_layout(self) -> LayoutSpec {
        LayoutSpec::parse(self.spec().layouts.default)
            .expect("each model's own default parses: `models/tests.rs`")
    }

    /// Refuse a layout the model is not served in, before a card opens.
    fn check_layout(self, layout: &LayoutSpec) -> Result<(), ConfigError> {
        layout.check().map_err(|e| ConfigError(e.to_string()))?;
        let (name, of) = (self.name(), &self.spec().layouts);
        let try_this = format!("its default is --layout {}", of.default);
        if layout.replicas != 1 {
            return Err(ConfigError(format!(
                "{} replicas: a server runs one; start one for each on its own cards",
                layout.replicas
            )));
        }
        if !of.tp.contains(&layout.tp) || !of.pp.contains(&layout.pp) {
            return Err(ConfigError(format!(
                "{name} in {} stages of {} shards: it is served in {:?} stages of {:?} shards; {try_this}",
                layout.pp, layout.tp, of.pp, of.tp
            )));
        }
        let a_card = of.weights / layout.cards.len() as u64;
        if a_card + WORKING > CARD {
            let gb = |bytes: u64| bytes as f64 / 1e9;
            return Err(ConfigError(format!(
                "{name} on {} card(s): {:.1} GB of weights a card, and at the least {:.1} GB for its cache and \
                 its traces, do not fit a card's {:.1} GB; {try_this}",
                layout.cards.len(),
                gb(a_card),
                gb(WORKING),
                gb(CARD)
            )));
        }
        Ok(())
    }

    /// The cache's positions when `--max-len` is not given.
    pub fn default_max_len(self) -> usize {
        self.spec().default_max_len
    }

    /// The sizes of a pass whose tokens are guessed and checked together ([`EngineConfig::guess`]), the
    /// one to use first; none where the model has nothing to guess with.
    pub fn blocks(self) -> &'static [usize] {
        self.spec().blocks
    }

    /// The positions the model was trained for (its pinned `config.json`'s
    /// `max_position_embeddings`; Inkling's `model_max_length`): no cache is longer. What the
    /// cards hold is less, and found by building (crates/tt-serve/README.md).
    pub fn trained_len(self) -> usize {
        self.spec().trained_len
    }

    /// The prompt chunk sizes in `layout`, for a cache of `max_len`, when `--chunks` is not given:
    /// `None` for `Shapes::for_cache`'s.
    pub fn default_chunks(self, layout: &LayoutSpec, max_len: usize) -> Option<Vec<usize>> {
        (self.spec().default_chunks)(layout, max_len)
    }

    /// The requests served at once when `--slots` is not given.
    pub fn default_slots(self) -> usize {
        self.spec().default_slots
    }

    /// The checkpoint's directory: `vendor/weights/<name>/`.
    pub fn dir(self) -> PathBuf {
        let file = tt_models::load::weights_path(self.name());
        file.parent()
            .map_or_else(|| file.clone(), std::path::Path::to_path_buf)
    }
}

/// How the engine is built.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model: Model,
    pub layout: LayoutSpec,
    pub max_len: usize,
    /// Prompt chunk sizes; `Shapes::for_cache`'s for the cache's length where `None`.
    pub chunks: Option<Vec<usize>>,
    /// Inkling's experts' format.
    pub experts: Format,
    /// What `tt-quant export` wrote for Muse Glimmer: its matrices in fewer bits, each in the format its
    /// manifest names. `None` for BFP8 throughout.
    pub quantized: Option<PathBuf>,
    /// Requests decoded at once, each with a cache of `max_len` positions.
    pub slots: usize,
    /// How prompts and replies share the cards where there are several slots.
    pub policy: Policy,
    /// Bytes of each card's GDDR to keep earlier conversations in; `None` for what is free once the
    /// model is ready, less [`SPARE`]. Not where two cards compute as one.
    pub keep: Option<u64>,
    /// Bytes of the host's memory to keep them in as well, taken as they come; `None` for a quarter of what
    /// is available once the model is ready.
    pub keep_host: Option<u64>,
    /// The tokens of a request that a decode pass takes, its last one and guesses at those after it, which
    /// the model checks: one of [`Model::blocks`], or `None` for a token a pass. The replies are as much
    /// the model's, in fewer passes, for the memory of what guesses.
    pub guess: Option<usize>,
}

/// GDDR left on each card beside the conversations kept: for the sampled choices captured at their
/// first use, and what an eager op holds.
const SPARE: u64 = 2 << 30;

impl EngineConfig {
    /// The manifest of the weights in fewer bits it is served with, if any; an error where they are not
    /// this model's.
    pub fn quantized(&self) -> Result<Option<QuantManifest>, ConfigError> {
        let Some(dir) = &self.quantized else {
            return Ok(None);
        };
        let name = self.model.name();
        if !self.model.spec().quantized {
            let with = Model::ALL.map(Model::spec).into_iter();
            let with: Vec<_> = with.filter(|m| m.quantized).map(|m| m.name).collect();
            return Err(ConfigError(format!(
                "quantized weights: {} is served with them, not {name}",
                with.join(", ")
            )));
        }
        let manifest =
            QuantManifest::read(dir).map_err(|e| ConfigError(format!("quantized weights: {e}")))?;
        if manifest.base_model != name {
            return Err(ConfigError(format!(
                "quantized weights: {} has {}'s, not {name}'s",
                dir.display(),
                manifest.base_model
            )));
        }
        Ok(Some(manifest))
    }

    /// The chunks, each attending to the prefixes `Shapes` gives it.
    fn shapes(&self) -> Shapes {
        match &self.chunks {
            Some(c) => Shapes::new(self.max_len, c),
            None => Shapes::for_cache(self.max_len),
        }
    }

    /// `max_len` rounded to what the chunks can fill: up to a multiple of the largest, where they are
    /// given ([`Shapes::for_cache`] chooses its own to divide the cache), or down to one where up
    /// passes what the model was trained on.
    pub fn with_whole_chunks(mut self) -> Self {
        if let Some(&largest) = self.chunks.iter().flatten().max().filter(|&&c| c > 0) {
            let trained = self.model.trained_len();
            let up = self.max_len.next_multiple_of(largest);
            self.max_len = match self.max_len <= trained && up > trained && largest <= trained {
                true => trained / largest * largest,
                false => up,
            };
        }
        self
    }

    /// The configurations that cannot work, refused by name before anything is loaded.
    pub fn check(&self) -> Result<(), ConfigError> {
        let trained = self.model.trained_len();
        if self.max_len == 0 || self.max_len > trained {
            return Err(ConfigError(format!(
                "a context of {} tokens: {} takes 1 to {trained}",
                self.max_len,
                self.model.name()
            )));
        }
        let several = self.model.spec().several_slots;
        if self.slots == 0 || (self.slots > 1 && !several) {
            return Err(ConfigError(format!(
                "{} slots: {} serves {}",
                self.slots,
                self.model.name(),
                match several {
                    true => "one or more",
                    false => "one request at a time",
                }
            )));
        }
        self.model.check_layout(&self.layout)?;
        if let Some(rows) = self.guess {
            let (name, blocks) = (self.model.name(), self.model.blocks());
            if blocks.is_empty() {
                return Err(ConfigError(format!(
                    "guessed tokens: {name} is served without them"
                )));
            }
            if !blocks.contains(&rows) {
                return Err(ConfigError(format!(
                    "{name} in passes of {rows} tokens: of {blocks:?}"
                )));
            }
        }
        self.quantized()?;
        if self.model.spec().bfp8_experts_fill_a_card
            && self.layout.cards.len() == 1
            && self.experts == Format::Bfp8
        {
            return Err(ConfigError(format!(
                "{} with BFP8 experts does not fit one card beside its traces: \
                 serve it on two cards (--layout tp:0,1), or with --experts bfp4",
                self.model.name()
            )));
        }
        if !matches!(self.experts, Format::Bfp8 | Format::Bfp4) {
            return Err(ConfigError(format!(
                "experts in {:?}: bfp8 or bfp4",
                self.experts
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
