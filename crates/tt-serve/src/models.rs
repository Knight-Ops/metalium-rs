//! The models served, how each is loaded and traced, and the thread that owns the card.

use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use burn_tt::mesh_group::{self, GroupConfig};
use burn_tt::{LayoutSpec, Numerics, TileChoice, Topology, TtConfig, TtDevice, TtError, Zeros};
use tt_models::generate::{FixedShapeDecoder, GenerateError, Shapes, TracedGenerator};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::dflash::MUSE_GLIMMER_1_5_DFLASH;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::parallel::{partition_layers, RingLink};
use tt_models::pipeline::TracedPipeline;
use tt_models::quant::{Format, QuantManifest};
use tt_models::qwen35::{Qwen35, QWEN3_5_4B};
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::mtp::Mtp;
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};

use crate::engine::{self, Decoder, Job, Overlapped};
use crate::slots::{self, Pick, Policy, SlotDecoder};
use crate::stop::{Phase, Stop};
use crate::text::Family;

/// A model this server can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Smollm2_1_7bInstruct,
    Qwen3_5_4b,
    Inkling2Mini,
    Qwen4_35bA3b,
    MuseGlimmer1_5,
}

/// What runs a model over the cards of a layout.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Run {
    /// One Burn device: a card, or two computing every layer together (`burn_tt::tp`).
    Device(Topology),
    /// The layers in as many stages as there are cards ([`TracedPipeline`]).
    Stages(Vec<TtDevice>),
    /// Every layer in a shard a card, as the model writes it ([`ShardedGlimmer`]).
    Shards(Vec<TtDevice>),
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

    /// The name a request gives in `model`, and the checkpoint's directory under
    /// `vendor/weights/` (`cargo xtask fetch-weights --model <name>`).
    pub fn name(self) -> &'static str {
        match self {
            Model::Smollm2_1_7bInstruct => "smollm2-1.7b-instruct",
            Model::Qwen3_5_4b => "qwen3.5-4b",
            Model::Inkling2Mini => "inkling-2-mini",
            Model::Qwen4_35bA3b => QWEN4_35B_A3B_MODEL,
            Model::MuseGlimmer1_5 => "muse-glimmer-1.5",
        }
    }

    pub fn from_name(name: &str) -> Option<Model> {
        Model::ALL.into_iter().find(|m| m.name() == name)
    }

    /// How its replies mark reasoning.
    pub fn family(self) -> Family {
        match self {
            Model::Smollm2_1_7bInstruct => Family::Plain,
            Model::Qwen3_5_4b => Family::Think,
            Model::Inkling2Mini => Family::Channels,
            Model::Qwen4_35bA3b => Family::ThinkLiteral,
            Model::MuseGlimmer1_5 => Family::Recipients,
        }
    }

    fn layouts(self) -> Layouts {
        match self {
            // Two shards are the tensor-parallel engine's, which joins two cards.
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b | Model::Inkling2Mini => Layouts {
                tp: &[1, 2],
                pp: &[1],
                weights: 0,
                default: "0",
            },
            Model::Qwen4_35bA3b => Layouts {
                tp: &[1],
                pp: &[1, 2, 3, 4],
                weights: 37_000_000_000,
                default: "pipeline:0,1",
            },
            // Two key/value heads: two shards at the most.
            Model::MuseGlimmer1_5 => Layouts {
                tp: &[1, 2],
                pp: &[1],
                weights: 30_900_000_000,
                default: "tp:0,1",
            },
        }
    }

    /// The layout when `--layout` is not given.
    pub fn default_layout(self) -> LayoutSpec {
        LayoutSpec::parse(self.layouts().default).expect("a layout")
    }

    /// Refuse a layout the model is not served in, before a card opens.
    fn check_layout(self, layout: &LayoutSpec) -> Result<(), String> {
        layout.check().map_err(|e| e.to_string())?;
        let (name, of) = (self.name(), self.layouts());
        let try_this = format!("its default is --layout {}", of.default);
        if layout.replicas != 1 {
            return Err(format!(
                "{} replicas: a server runs one; start one for each on its own cards",
                layout.replicas
            ));
        }
        if !of.tp.contains(&layout.tp) || !of.pp.contains(&layout.pp) {
            return Err(format!(
                "{name} in {} stages of {} shards: it is served in {:?} stages of {:?} shards; {try_this}",
                layout.pp, layout.tp, of.pp, of.tp
            ));
        }
        let a_card = of.weights / layout.cards.len() as u64;
        if a_card + WORKING > CARD {
            let gb = |bytes: u64| bytes as f64 / 1e9;
            return Err(format!(
                "{name} on {} card(s): {:.1} GB of weights a card, and at the least {:.1} GB for its cache and \
                 its traces, do not fit a card's {:.1} GB; {try_this}",
                layout.cards.len(),
                gb(a_card),
                gb(WORKING),
                gb(CARD)
            ));
        }
        Ok(())
    }

    /// What runs it in `layout`, which it is served in.
    fn run(self, layout: &LayoutSpec) -> Run {
        let of_stage = |s| layout.stage_cards(s).into_iter().map(TtDevice::new);
        let devices = || (0..layout.pp).flat_map(of_stage).collect();
        match (self, &layout.cards[..]) {
            (Model::Qwen4_35bA3b, _) => Run::Stages(devices()),
            (Model::MuseGlimmer1_5, _) => Run::Shards(devices()),
            (_, &[a, b]) => Run::Device(Topology::TensorParallel { cards: [a, b] }),
            (_, cards) => Run::Device(Topology::single(cards[0])),
        }
    }

    /// The cache's positions when `--max-len` is not given.
    pub fn default_max_len(self) -> usize {
        match self {
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => 4096,
            // Measured on two cards with BFP8 experts
            // (`silicon_tp_inkling::probe_context_capacity_on_two_cards`):
            // 4,096 positions are refused by an eager warm-up's repack; 2,048 build, with
            // `default_chunks`.
            Model::Inkling2Mini => 2048,
            // The whole model's measured cache (docs/learnings/performance-scoreboard.md).
            Model::Qwen4_35bA3b => 9216,
            Model::MuseGlimmer1_5 => 262_144,
        }
    }

    /// The sizes of a pass whose tokens are guessed and checked together ([`EngineConfig::guess`]), the
    /// one to use first; none where the model has nothing to guess with.
    pub fn blocks(self) -> &'static [usize] {
        match self {
            Model::Qwen4_35bA3b => &[tt_models::qwen4::mtp::GUESSES + 1],
            Model::MuseGlimmer1_5 => &[8, 4, MUSE_GLIMMER_1_5_DFLASH.block],
            _ => &[],
        }
    }

    /// The positions the model was trained for (its pinned `config.json`'s
    /// `max_position_embeddings`; Inkling's `model_max_length`): no cache is longer. What the
    /// cards hold is less, and found by building (crates/tt-serve/README.md).
    pub fn trained_len(self) -> usize {
        match self {
            Model::Smollm2_1_7bInstruct => 8_192,
            Model::Qwen3_5_4b => 262_144,
            Model::Inkling2Mini | Model::Qwen4_35bA3b | Model::MuseGlimmer1_5 => 1_048_576,
        }
    }

    /// The prompt chunk sizes in `layout`, for a cache of `max_len`, when `--chunks` is not given:
    /// `None` for `Shapes::for_cache`'s.
    pub fn default_chunks(self, layout: &LayoutSpec, max_len: usize) -> Option<Vec<usize>> {
        let two_cards = layout.tp == 2;
        match self {
            // On two cards a row-parallel weight (`o`, `down`) is read by at most 32 rows of `A`
            // (`TT_ROW_PARALLEL=halves`, its one-card oracle, refuses more by name); the
            // tensor-parallel gates and benches use 32.
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b if two_cards => Some(vec![32]),
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => None,
            // Measured as `default_max_len`: chunks of 16, 32 and 64 make a trace whose cross-card
            // exchanges outgrow one loaded list; 8 builds (the gates' size).
            Model::Inkling2Mini => Some(vec![8]),
            // Measured to 24,576 positions: a chat's short prompt in a
            // chunk near its size, a long one in the largest.
            Model::Qwen4_35bA3b if max_len <= QWEN4_SMALL_CHUNKS_LEN => Some(vec![64, 256, 1024]),
            // At 131,072 the traces of 1,024 fit alone, and beside those of 64 or 256 do not.
            // Between the two lengths nothing was measured, so what fits the longer is used.
            Model::Qwen4_35bA3b => Some(vec![1024]),
            // 960 rows fill a card's 120 units evenly in a chunk's attention
            // (`tt_models::glimmer`); a chat's short prompt goes in the small one.
            Model::MuseGlimmer1_5 => Some(vec![128, 960]),
        }
    }

    /// The requests served at once when `--slots` is not given.
    pub fn default_slots(self) -> usize {
        match self {
            Model::MuseGlimmer1_5 => 4,
            _ => 1,
        }
    }

    /// The checkpoint's directory: `vendor/weights/<name>/`.
    pub fn dir(self) -> PathBuf {
        let file = tt_models::load::weights_path(self.name());
        file.parent().map_or(file.clone(), |d| d.to_path_buf())
    }
}

/// The longest cache at which Qwen4's small prompt chunks were measured to fit beside its largest
/// (crates/tt-serve/README.md).
const QWEN4_SMALL_CHUNKS_LEN: usize = 24_576;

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

/// Have `keep` keep earlier conversations in the bytes `config` says of each of `devices`: the
/// positions there is room for.
fn keep_sequences(
    keep: impl FnOnce(u64) -> Result<usize, GenerateError>,
    config: &EngineConfig,
    devices: &[TtDevice],
) -> Result<usize, String> {
    let failed = |e: String| format!("making room for earlier conversations: {e}");
    let bytes = match config.keep {
        Some(bytes) => bytes,
        None => {
            let mut free = u64::MAX;
            for &d in devices {
                // Tiles go round the eight channels, so the fullest one says what fits.
                let (fullest, _) =
                    burn_tt::gddr_free_bytes(d).map_err(|e| failed(e.to_string()))?;
                free = free.min(8 * fullest);
            }
            free.saturating_sub(SPARE)
        }
    };
    keep(bytes).map_err(|e| failed(e.to_string()))
}

/// [`keep_sequences`] in the host's memory. A card without its DMA goes on without: said on stderr.
fn keep_on_host(
    keep: impl FnOnce(u64) -> Result<usize, GenerateError>,
    config: &EngineConfig,
) -> usize {
    let quarter = || burn_tt::available_memory().unwrap_or(0) / 4;
    keep(config.keep_host.unwrap_or_else(quarter)).unwrap_or_else(|e| {
        eprintln!("tt-serve: no earlier conversations are kept in the host's memory: {e}");
        0
    })
}

impl EngineConfig {
    /// The manifest of the weights in fewer bits it is served with, if any; an error where they are not
    /// this model's.
    pub fn quantized(&self) -> Result<Option<QuantManifest>, String> {
        let Some(dir) = &self.quantized else {
            return Ok(None);
        };
        let name = self.model.name();
        if self.model != Model::MuseGlimmer1_5 {
            return Err(format!(
                "quantized weights: {} is served with them, not {name}",
                Model::MuseGlimmer1_5.name()
            ));
        }
        let manifest = QuantManifest::read(dir).map_err(|e| format!("quantized weights: {e}"))?;
        if manifest.base_model != name {
            return Err(format!(
                "quantized weights: {} has {}'s, not {name}'s",
                dir.display(),
                manifest.base_model
            ));
        }
        Ok(Some(manifest))
    }

    fn shapes(&self) -> Shapes {
        let shapes = match &self.chunks {
            Some(c) => Shapes::new(self.max_len, c),
            None => Shapes::for_cache(self.max_len),
        };
        match self.model {
            // As the 1.7B's benches trace it.
            Model::Smollm2_1_7bInstruct => shapes,
            // As the Qwen3.5 and Inkling benches and gates trace them: every chunk attending to
            // the whole cache.
            Model::Qwen3_5_4b | Model::Inkling2Mini => shapes.with_prefixes(&[]),
            // As its pipeline's bench traces it: every step attending to the whole cache too.
            Model::Qwen4_35bA3b => shapes.with_prefixes(&[]).with_steps(&[]),
            Model::MuseGlimmer1_5 => unreachable!("a `Plan` of its own"),
        }
    }

    /// Whether [`with_slots`] serves it, and not [`with_decoder`].
    fn by_slots(&self) -> bool {
        self.slots > 1 || self.model == Model::MuseGlimmer1_5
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
    pub fn check(&self) -> Result<(), String> {
        let trained = self.model.trained_len();
        if self.max_len == 0 || self.max_len > trained {
            return Err(format!(
                "a context of {} tokens: {} takes 1 to {trained}",
                self.max_len,
                self.model.name()
            ));
        }
        let several = matches!(self.model, Model::MuseGlimmer1_5 | Model::Qwen4_35bA3b);
        if self.slots == 0 || (self.slots > 1 && !several) {
            return Err(format!(
                "{} slots: {} serves {}",
                self.slots,
                self.model.name(),
                match several {
                    true => "one or more",
                    false => "one request at a time",
                }
            ));
        }
        self.model.check_layout(&self.layout)?;
        if let Some(rows) = self.guess {
            let (name, blocks) = (self.model.name(), self.model.blocks());
            if blocks.is_empty() {
                return Err(format!("guessed tokens: {name} is served without them"));
            }
            if !blocks.contains(&rows) {
                return Err(format!("{name} in passes of {rows} tokens: of {blocks:?}"));
            }
        }
        self.quantized()?;
        if self.model == Model::Inkling2Mini
            && self.layout.cards.len() == 1
            && self.experts == Format::Bfp8
        {
            return Err(
                "inkling-2-mini with BFP8 experts does not fit one card beside its traces: \
                 serve it on two cards (--layout tp:0,1), or with --experts bfp4"
                    .into(),
            );
        }
        if !matches!(self.experts, Format::Bfp8 | Format::Bfp4) {
            return Err(format!("experts in {:?}: bfp8 or bfp4", self.experts));
        }
        Ok(())
    }
}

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
    /// [`SlotDecoder::choose_again`] is served.
    pub chooses_again: bool,
}

/// A running engine: its queue (requests go in, each is run to its end in turn), what it
/// reported when it was ready, and its thread, which ends once every sender of `jobs` is gone.
pub struct Engine {
    pub jobs: mpsc::Sender<Job>,
    pub ready: Ready,
    /// Ends when every sender of `jobs` is gone, or with the error that ended it.
    pub thread: std::thread::JoinHandle<Result<(), String>>,
}

/// Whether `e` means that no later call on `devices` can succeed, and why: a failed op's error stays
/// with its attachment and a card that can run nothing more says so, where a refused request's or
/// capture's error leaves nothing.
fn lost(devices: &[TtDevice], e: &GenerateError) -> Option<String> {
    use burn::tensor::backend::Backend;
    let GenerateError::Device(e) = e else {
        return None;
    };
    // A server thread that is gone has no error left to give.
    if matches!(
        e.root(),
        TtError::ServerPanicked { .. } | TtError::NotAttached { .. }
    ) {
        return Some(e.to_string());
    }
    let synced = devices.iter().map(burn_tt::TtBackend::sync);
    synced.filter_map(Result::err).next().map(|e| e.to_string())
}

/// Why the traces of `config` were not built, and what needs less memory where that ran out.
fn unbuilt(config: &EngineConfig, why: &str) -> String {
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

/// Build `model`'s traced generator and run `f` on it.
fn traced<M: FixedShapeDecoder<burn_tt::Tt>, R>(
    model: &M,
    config: &EngineConfig,
    device: &TtDevice,
    load_secs: f64,
    f: impl FnOnce(&dyn Decoder, Ready) -> R,
) -> Result<R, String> {
    let t0 = Instant::now();
    let g = TracedGenerator::<_, burn_tt::Tt>::new(model, &config.shapes(), device)
        .map_err(|e| unbuilt(config, &e.to_string()))?;
    let build_secs = t0.elapsed().as_secs_f64();
    let (kept, kept_host) = match config.layout.tp {
        2.. => (0, 0),
        _ => (
            keep_sequences(|bytes| g.keep_sequences(bytes), config, &[*device])?,
            keep_on_host(|bytes| g.keep_on_host(bytes), config),
        ),
    };
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs,
        kept,
        kept_host,
        chooses_again: true,
    };
    Ok(f(&g, ready))
}

/// Qwen4-35B-A3B as a layer pipeline, as many of its layers on each of `devices`, loaded as its bench loads it
/// (`silicon_bench_models::qwen4_pipeline_generation_on_cards`), and `f` on its traced pipeline.
fn qwen4_pipeline<R>(
    config: &EngineConfig,
    devices: &[TtDevice],
    f: impl FnOnce(&TracedPipeline<'_, Qwen4<burn_tt::Tt>, burn_tt::Tt>, Ready) -> R,
) -> Result<R, String> {
    let _attached = mesh_group::attach_kmd(devices, TileChoice::All, GroupConfig::default())
        .map_err(|e| format!("attaching {devices:?} as a pipeline: {e}"))?;
    let t0 = Instant::now();
    let layers = vec![1.0; QWEN4_35B_A3B.mixer.layers];
    let spans = partition_layers(&layers, [0.0; 2], devices.len());
    let load = |s: usize, d: TtDevice| {
        let span = spans[s].clone();
        burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
        Qwen4::<burn_tt::Tt>::stage_for_inference(
            &QWEN4_35B_A3B,
            span.clone(),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            Numerics::Performance,
            Zeros::Last,
            &d,
        )
        .map(|(stage, _)| stage)
        .map_err(|e| format!("loading {}'s layers {span:?}: {e}", config.model.name()))
    };
    let mut stages = tt_models::pipeline::load_stages(devices, load)?;
    let last = devices.last().expect("a stage");
    if config.guess.is_some() {
        let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
        Mtp::guess_for(&mut stages, &QWEN4_35B_A3B, weights, files, last)
            .map_err(|e| format!("loading {}'s guessing layer: {e}", config.model.name()))?;
    }
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let (stages, shapes) = (stages.iter().collect::<Vec<_>>(), config.shapes());
    let g = TracedPipeline::<_, burn_tt::Tt>::with_slots(&stages, &shapes, devices, config.slots)
        .map_err(|e| unbuilt(config, &e.to_string()))?;
    let build_secs = t0.elapsed().as_secs_f64();
    let kept = keep_sequences(|bytes| g.keep_sequences(bytes), config, devices)?;
    let kept_host = keep_on_host(|bytes| g.keep_on_host(bytes), config);
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs,
        kept,
        kept_host,
        chooses_again: true,
    };
    Ok(f(&g, ready))
}

/// On this thread: attach `config`'s cards, load its model as the server does, build its traced
/// generator, and run `f` on it (the server's engine loop, or a gate). The cards are detached
/// when `f` returns.
pub fn with_decoder<R>(
    config: &EngineConfig,
    f: impl FnOnce(&dyn Decoder, Ready) -> R,
) -> Result<R, String> {
    config.check()?;
    if config.by_slots() {
        return Err(format!(
            "{} in {} slots is served by `with_slots`",
            config.model.name(),
            config.slots
        ));
    }
    let topology = match config.model.run(&config.layout) {
        Run::Device(topology) => topology,
        Run::Stages(on) => return qwen4_pipeline(config, &on, |g, ready| f(g, ready)),
        Run::Shards(_) => unreachable!("served by slots"),
    };
    let d = TtDevice::new(0);
    let _attached = burn_tt::attach_with(d, TtConfig::default().topology(topology.clone()))
        .map_err(|e| format!("attaching {topology:?}: {e}"))?;
    let t0 = Instant::now();
    let loaded = |e: tt_models::load::LoadError| format!("loading {}: {e}", config.model.name());
    match config.model {
        Model::Smollm2_1_7bInstruct => {
            let (m, _) = Llama::<burn_tt::Tt>::smollm2_1_7b_instruct(
                SMOLLM2_1_7B_INSTRUCT.layers,
                Precision::F32,
                &d,
            )
            .map_err(loaded)?;
            let m = m.for_inference(Numerics::Performance, Default::default());
            traced(&m, config, &d, t0.elapsed().as_secs_f64(), f)
        }
        Model::Qwen3_5_4b => {
            let (m, _) = Qwen35::<burn_tt::Tt>::qwen3_5_4b(QWEN3_5_4B.layers, Precision::F32, &d)
                .map_err(loaded)?;
            let m = m.for_inference(Numerics::Performance, Default::default());
            traced(&m, config, &d, t0.elapsed().as_secs_f64(), f)
        }
        Model::Inkling2Mini => {
            // Its experts in two halves, the layout two cards deal by expert and one card runs as
            // their oracle (`silicon_tp_inkling`).
            let cfg = InklingConfig {
                expert_halves: true,
                ..INKLING_2_MINI
            };
            let (m, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
                &cfg,
                Numerics::Performance,
                config.experts,
                &d,
            )
            .map_err(loaded)?;
            let m = m
                .place_experts()
                .map_err(|e| format!("placing the experts: {e}"))?;
            burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
            traced(&m, config, &d, t0.elapsed().as_secs_f64(), f)
        }
        Model::Qwen4_35bA3b => unreachable!("EngineConfig::check: a pipeline"),
        Model::MuseGlimmer1_5 => unreachable!("refused above: `with_slots` serves it"),
    }
}

/// Muse Glimmer's traces as the scheduler drives them: one staging cache, and a cache a slot.
struct Glimmer<'m>(Traced<'m, burn_tt::Tt>);

impl Glimmer<'_> {
    /// The tokens of a slot a round checks, where the model drafts.
    fn block(&self) -> Option<usize> {
        self.0.plan().rounds.first().copied()
    }
}

impl SlotDecoder for Glimmer<'_> {
    fn slots(&self) -> usize {
        self.0.plan().slots
    }

    fn max_len(&self) -> usize {
        // A round's last draft has a row too.
        self.0.plan().max_len - self.block().map_or(0, |r| r - 1)
    }

    fn chunk_rows(&self) -> usize {
        self.0.plan().chunks.iter().copied().max().unwrap_or(1)
    }

    fn resumes(&self, held: usize, common: usize) -> usize {
        // One slot's own cache is the staging cache, and its replies are written round the rings.
        match self.slots() {
            1 => 0,
            _ => self.0.resumes_staged(held, common),
        }
    }

    fn chunk(
        &self,
        _staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        self.0
            .chunk(tokens, start, last.map(|p| (p.sampler, p.draws)))
    }

    fn commit(&self, _staging: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.0.commit(slot, len)
    }

    fn parks(&self) -> bool {
        self.slots() > 1
    }

    fn park(&self, _staging: usize, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.0.park(slot, at)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.0.recalls(prompt, common)
    }

    fn recall(
        &self,
        _staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        self.0.recall(prompt, common)
    }

    fn keeps_slots(&self) -> bool {
        self.slots() > 1
    }

    fn resumes_slot(&self, slot: usize, held: usize, common: usize) -> usize {
        self.0.resumes(slot, held, common)
    }

    fn reload(
        &self,
        slot: usize,
        held: usize,
        _staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        self.0.reload(slot, held, at)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let mut picks: Vec<_> = picks
            .iter_mut()
            .map(|p| p.as_mut().map(|p| (p.sampler, &mut *p.draws)))
            .collect();
        if let Some(rows) = self.block() {
            return self.0.round(rows, tokens, positions, &mut picks);
        }
        let next = self.0.step(tokens, positions, &mut picks)?;
        Ok(next.into_iter().map(|t| vec![t]).collect())
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.0
            .choose_again(slot, position, allowed, pick.sampler, pick.draws)
    }
}

/// [`with_decoder`] for a model that serves several requests at once: `f` on its slots.
pub fn with_slots<R>(
    config: &EngineConfig,
    f: impl FnOnce(&dyn SlotDecoder, Ready) -> R,
) -> Result<R, String> {
    config.check()?;
    let devices = match config.model.run(&config.layout) {
        Run::Stages(on) if config.by_slots() => {
            return qwen4_pipeline(config, &on, |g, ready| f(&Overlapped(g), ready));
        }
        Run::Shards(on) => on,
        _ => {
            return Err(format!(
                "{} is served by `with_decoder`",
                config.model.name()
            ))
        }
    };
    let _attached = mesh_group::attach_kmd(
        &devices,
        TileChoice::All,
        GroupConfig {
            fidelity: tt_models::glimmer::traced::FIDELITY,
            ..GroupConfig::default()
        },
    )
    .map_err(|e| format!("attaching {devices:?} as shards: {e}"))?;
    for &d in &devices {
        burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
    }
    let t0 = Instant::now();
    let weights = match &config.quantized {
        Some(dir) => Checkpoint::muse_glimmer_1_5_quantized(dir, MUSE_GLIMMER_1_5.layers),
        None => Checkpoint::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers),
    };
    let weights = weights.map_err(|e| format!("loading {}: {e}", config.model.name()))?;
    let model = ShardedGlimmer::<burn_tt::Tt>::new(
        &MUSE_GLIMMER_1_5,
        MUSE_GLIMMER_1_5.layers,
        &weights,
        &card_storage(),
        &devices,
        std::sync::Arc::new(RingLink),
    );
    let model = match config.guess {
        None => model,
        Some(_) => {
            let weights = Checkpoint::muse_glimmer_1_5_draft().map_err(|e| {
                format!(
                    "loading what guesses {}'s tokens (or serve it with --guess off): {e}",
                    config.model.name()
                )
            })?;
            model.with_draft(&MUSE_GLIMMER_1_5_DFLASH, &weights, &card_storage())
        }
    };
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let chunks = config.chunks.as_deref().unwrap_or(&[960]);
    let plan = Plan {
        rounds: config.guess.into_iter().collect(),
        ..Plan::for_context(config.max_len, config.slots, chunks)
    };
    let g = Traced::new(&model, &plan).map_err(|e| unbuilt(config, &e.to_string()))?;
    let g = Glimmer(g);
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
        // Its cards' memory goes to its slots.
        kept: 0,
        kept_host: keep_on_host(|bytes| g.0.keep_on_host(bytes), config),
        chooses_again: true,
    };
    Ok(f(&g, ready))
}

/// Start the engine on its own thread, and wait until its traces are built. A `stop` before that ends
/// the build after the step under way (a trace, a tensor's load), its cards closed, with an error.
pub fn start(config: EngineConfig, stop: &Stop) -> Result<Engine, String> {
    config.check()?;
    let (jobs, rx) = mpsc::channel();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<Ready, String>>();
    let thread = std::thread::Builder::new()
        .name("tt-serve engine".into())
        .spawn(move || {
            // Two cards computing as one attach as device 0, every other card as its own; one that is
            // not attached has no error.
            let cards = config.layout.cards.iter().copied().chain([0]);
            let devices: Vec<TtDevice> = cards.map(TtDevice::new).collect();
            let is_lost = |e: &GenerateError| lost(&devices, e);
            // The receiver waits for `ready`; if it is gone, so is the server.
            let served = match config.by_slots() {
                true => with_slots(&config, |g, ready| {
                    let _ = ready_tx.send(Ok(ready));
                    slots::run(g, rx, config.policy, &is_lost)
                }),
                false => with_decoder(&config, |g, ready| {
                    let _ = ready_tx.send(Ok(ready));
                    engine::run(g, rx, &is_lost)
                }),
            };
            served.unwrap_or_else(|e| {
                let _ = ready_tx.send(Err(e.clone()));
                Err(e)
            })
        })
        .map_err(|e| format!("starting the engine thread: {e}"))?;
    let mut stopped = false;
    let ready = loop {
        if !stopped && stop.phase() >= Phase::Stopping {
            stopped = true;
            eprintln!(
                "tt-serve: the load ends after the step under way, then the cards are closed"
            );
            burn_tt::stop_builds(true);
        }
        match ready_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(r) => break r,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                break Err("the engine thread ended before it was ready".to_string())
            }
        }
    };
    // A model that was ready all the same may still capture as it runs.
    burn_tt::stop_builds(false);
    let ready = ready?;
    Ok(Engine {
        jobs,
        ready,
        thread,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes tensors in; its matmuls fail, or panic; or no op fails, and its cards are `stopped`.
    struct Failing {
        panics: bool,
        stopped: bool,
        next: burn_tt::BufferId,
    }

    impl burn_tt::Engine for Failing {
        fn usable(&mut self) -> Result<(), TtError> {
            match self.stopped {
                true => Err(TtError::Device("the senders stopped".into())),
                false => Ok(()),
            }
        }
        fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
            Err(TtError::Device("nothing staged here".into()))
        }
        fn supports_dram(&self) -> bool {
            true
        }
        fn upload(&mut self, _: &[f32], _: usize, _: usize) -> Result<burn_tt::BufferId, TtError> {
            self.next += 1;
            Ok(self.next)
        }
        fn free(&mut self, _: burn_tt::BufferId) {}
        fn matmul_dram(
            &mut self,
            _: burn_tt::BufferId,
            _: bool,
            _: burn_tt::BufferId,
            _: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            assert!(!self.panics, "the engine blew up");
            Err(TtError::Device("the tile hung".into()))
        }
    }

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

    #[test]
    fn a_device_is_lost_once_an_op_failed_on_it_and_not_by_an_error_that_left_nothing() {
        let refused = GenerateError::Refused("no such length".into());
        let device_error = || GenerateError::Device(TtError::Device("some call's".into()));
        for (n, panics) in [(0, false), (1, true)] {
            let [well, sick] = [300 + 2 * n, 301 + 2 * n].map(TtDevice::new);
            let _attached = [well, sick].map(|d| {
                burn_tt::attach(d, move |serve| {
                    serve.serve(&mut Failing {
                        panics,
                        stopped: false,
                        next: 0,
                    });
                    Ok(())
                })
                .unwrap()
            });
            let both = [well, sick];
            // As after a refused capture, whose failures are taken back: an error, and a device
            // that has none.
            assert_eq!(lost(&both, &device_error()), None);
            let a = burn::tensor::Tensor::<burn_tt::TtBackend, 2>::ones([2, 2], &sick);
            let product = a.clone().matmul(a);
            let why = lost(&both, &device_error()).expect("an op failed");
            let of = ["the tile hung", "the engine blew up"][usize::from(panics)];
            assert!(why.contains(of), "{why}");
            assert_eq!(lost(&both, &refused), None, "a refusal is the request's");
            assert_eq!(lost(&[well], &device_error()), None, "the other device");
            drop(product);
        }
        // A replay's failure is its caller's alone: the cards say that none can follow it.
        let stopped = TtDevice::new(310);
        let _attached = burn_tt::attach(stopped, |serve| {
            serve.serve(&mut Failing {
                panics: false,
                stopped: true,
                next: 0,
            });
            Ok(())
        })
        .unwrap();
        let why = lost(&[stopped], &device_error()).expect("its cards stopped");
        assert!(why.contains("the senders stopped"), "{why}");
        let gone = TtError::NotAttached {
            device: TtDevice::new(399),
        };
        assert!(lost(&[], &GenerateError::Device(gone)).is_some());
    }

    #[test]
    fn names_round_trip() {
        for m in Model::ALL {
            assert_eq!(Model::from_name(m.name()), Some(m));
        }
        assert_eq!(Model::from_name("gpt-4"), None);
    }

    #[test]
    fn inkling_s_bfp8_experts_on_one_card_are_refused_by_name() {
        let config = EngineConfig {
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
        assert!(config.check().unwrap_err().contains("two cards"));
        let two = EngineConfig {
            layout: LayoutSpec::parse("tp:0,1").unwrap(),
            ..config
        };
        assert!(two.check().is_ok());
    }

    #[test]
    fn quantized_weights_are_refused_where_they_are_not_the_model_s() {
        let dir = std::env::temp_dir().join(format!("tt-serve-quantized-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = |model: Model| EngineConfig {
            model,
            layout: model.default_layout(),
            max_len: model.default_max_len(),
            chunks: None,
            experts: Format::Bfp8,
            quantized: Some(dir.clone()),
            slots: model.default_slots(),
            policy: Policy::default(),
            keep: None,
            keep_host: None,
            guess: None,
        };
        let glimmer = config(Model::MuseGlimmer1_5);
        assert!(glimmer.check().unwrap_err().contains(QuantManifest::FILE));
        let mut manifest = QuantManifest {
            format_version: QuantManifest::VERSION,
            base_model: "smollm2-1.7b-instruct".into(),
            calibration: String::new(),
            formats: Default::default(),
            goal: None,
            kept: None,
        };
        manifest.write(&dir).unwrap();
        assert!(glimmer.check().unwrap_err().contains("smollm2"));
        manifest.base_model = Model::MuseGlimmer1_5.name().into();
        manifest.write(&dir).unwrap();
        assert_eq!(glimmer.quantized().unwrap(), Some(manifest));
        glimmer.check().unwrap();
        let other = config(Model::Qwen4_35bA3b).check().unwrap_err();
        assert!(other.contains("not qwen4-35b-a3b"), "{other}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_context_is_whole_chunks_and_within_the_model_s() {
        let config = |model: Model, max_len, chunks: Option<Vec<usize>>| {
            EngineConfig {
                model,
                layout: model.default_layout(),
                max_len,
                chunks,
                experts: Format::Bfp4,
                quantized: None,
                slots: model.default_slots(),
                policy: Policy::default(),
                keep: None,
                keep_host: None,
                guess: model.blocks().first().copied(),
            }
            .with_whole_chunks()
        };
        let qwen4 = |n| config(Model::Qwen4_35bA3b, n, Some(vec![64, 1024, 256]));
        assert_eq!(qwen4(9216).max_len, 9216);
        assert_eq!(qwen4(10_000).max_len, 10_240);
        assert!(qwen4(1 << 20).check().is_ok());
        assert!(qwen4((1 << 20) + 1)
            .check()
            .unwrap_err()
            .contains("1048576"));
        assert!(qwen4(0).check().is_err());
        // Up from the longest passes it: down.
        let glimmer = |n| config(Model::MuseGlimmer1_5, n, Some(vec![128, 960]));
        assert_eq!(glimmer(1 << 20).max_len, 1_048_320);
        assert!(glimmer(1 << 20).check().is_ok());
        assert_eq!(glimmer(262_144).max_len, 263_040);
        assert!(glimmer((1 << 20) + 1).check().is_err());
        let slots = |config: EngineConfig, slots| EngineConfig { slots, ..config };
        assert!(slots(qwen4(9216), 2).check().is_ok());
        assert!(slots(qwen4(9216), 0).check().is_err());
        let small = config(Model::Smollm2_1_7bInstruct, 5000, None);
        assert!(slots(small.clone(), 2).check().is_err());
        assert_eq!(small.max_len, 5000);
        assert!(small.check().is_ok());
        assert!(config(Model::Smollm2_1_7bInstruct, 16_384, None)
            .check()
            .is_err());
        for model in Model::ALL {
            assert!(model.default_max_len() <= model.trained_len());
        }
    }

    #[test]
    fn each_model_is_served_in_its_own_layouts_and_the_rest_are_refused_by_name() {
        let config = |model: Model, layout: &str| {
            let layout = LayoutSpec::parse(layout).unwrap();
            EngineConfig {
                model,
                chunks: model.default_chunks(&layout, model.default_max_len()),
                layout,
                max_len: model.default_max_len(),
                experts: Format::Bfp4,
                quantized: None,
                slots: model.default_slots(),
                policy: Policy::default(),
                keep: None,
                keep_host: None,
                guess: model.blocks().first().copied(),
            }
        };
        let said = |model, layout| config(model, layout).check().err();
        for model in Model::ALL {
            assert_eq!(said(model, model.layouts().default), None);
            let (staged, one) = (
                model == Model::Qwen4_35bA3b,
                !matches!(model, Model::Qwen4_35bA3b | Model::MuseGlimmer1_5),
            );
            for (layout, served) in [
                ("0", one),
                ("1", one),
                ("tp:0,1", !staged),
                ("tp:1,0", !staged),
                ("pipeline:0,1", staged),
                ("pp:1,0", staged),
                ("pipeline:0,1,2", staged),
                ("pipeline:0,1,2,3", staged),
                ("tp:0,1,2,3", false),
                ("cards=0,1,2,3;tp=2;pp=2", false),
            ] {
                let said = said(model, layout);
                assert_eq!(said.is_none(), served, "{model:?} {layout}: {said:?}");
                if let Some(said) = said {
                    assert!(said.contains(model.name()) && said.contains(model.layouts().default));
                }
            }
            let twice = said(model, "cards=0,1;replicas=2").unwrap();
            assert!(twice.contains("start one for each"), "{twice}");
        }
        for (model, a_card) in [
            (Model::Qwen4_35bA3b, "37.0"),
            (Model::MuseGlimmer1_5, "30.9"),
        ] {
            let said = said(model, "0").unwrap();
            assert!(said.contains(a_card) && said.contains("34.2 GB"), "{said}");
        }
    }

    #[test]
    fn a_layout_is_run_on_the_cards_it_names_in_their_order() {
        let run = |model: Model, layout: &str| model.run(&LayoutSpec::parse(layout).unwrap());
        let on = |cards: &[u16]| cards.iter().copied().map(TtDevice::new).collect();
        let (small, qwen4) = (Model::Smollm2_1_7bInstruct, Model::Qwen4_35bA3b);
        assert_eq!(run(small, "1"), Run::Device(Topology::single(1)));
        assert_eq!(
            run(small, "tp:1,0"),
            Run::Device(Topology::TensorParallel { cards: [1, 0] })
        );
        assert_eq!(run(qwen4, "pp:1,0"), Run::Stages(on(&[1, 0])));
        assert_eq!(run(qwen4, "pp:2,1,0"), Run::Stages(on(&[2, 1, 0])));
        assert_eq!(
            run(Model::MuseGlimmer1_5, "tp:1,0"),
            Run::Shards(on(&[1, 0]))
        );
        // Two cards: as the stages were cut before there could be more.
        let layers = QWEN4_35B_A3B.mixer.layers;
        let halves = partition_layers(&vec![1.0; layers], [0.0; 2], 2);
        assert_eq!(halves, [0..layers / 2, layers / 2..layers]);
    }
}
