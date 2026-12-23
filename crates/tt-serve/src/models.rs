//! The models served, how each is loaded and traced, and the thread that owns the card.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use burn_tt::mesh_pair::{self, PairConfig};
use burn_tt::{Numerics, TileChoice, Topology, TtConfig, TtDevice, Zeros};
use tt_models::generate::{FixedShapeDecoder, Shapes, TracedGenerator};
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::pipeline::TracedPipeline;
use tt_models::quant::Format;
use tt_models::qwen35::{Qwen35, QWEN3_5_4B};
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};

use crate::engine::{self, Decoder, Job};
use crate::text::Family;

/// A model this server can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Smollm2_1_7bInstruct,
    Qwen3_5_4b,
    Inkling2Mini,
    Qwen4_35bA3b,
}

/// The cards a model is served on, and how it lies on them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cards {
    /// One Burn device: a card, or two computing every layer together.
    Device(Topology),
    /// The first half of the layers on the first card, the rest on the second
    /// ([`TracedPipeline`]).
    Pipeline([u16; 2]),
}

impl Cards {
    /// `"0"`, `"tp:0,1"` ([`Topology::parse`]) or `"pipeline:0,1"`.
    pub fn parse(s: &str) -> Result<Cards, String> {
        let Some(rest) = s.trim().strip_prefix("pipeline:") else {
            return Topology::parse(s)
                .map(Cards::Device)
                .map_err(|e| e.to_string());
        };
        let cards: Result<Vec<u16>, _> = rest.split(',').map(|c| c.trim().parse()).collect();
        match cards.as_deref() {
            Ok([a, b]) if a != b => Ok(Cards::Pipeline([*a, *b])),
            _ => Err(format!(
                "{s:?}: a pipeline takes two cards, e.g. \"pipeline:0,1\""
            )),
        }
    }
}

impl From<Topology> for Cards {
    fn from(t: Topology) -> Cards {
        Cards::Device(t)
    }
}

impl Model {
    pub const ALL: [Model; 4] = [
        Model::Smollm2_1_7bInstruct,
        Model::Qwen3_5_4b,
        Model::Inkling2Mini,
        Model::Qwen4_35bA3b,
    ];

    /// The name a request gives in `model`, and the checkpoint's directory under
    /// `vendor/weights/` (`cargo xtask fetch-weights --model <name>`).
    pub fn name(self) -> &'static str {
        match self {
            Model::Smollm2_1_7bInstruct => "smollm2-1.7b-instruct",
            Model::Qwen3_5_4b => "qwen3.5-4b",
            Model::Inkling2Mini => "inkling-2-mini",
            Model::Qwen4_35bA3b => QWEN4_35B_A3B_MODEL,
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
        }
    }

    /// The cards when `--topology` is not given.
    pub fn default_cards(self) -> Cards {
        match self {
            Model::Qwen4_35bA3b => Cards::Pipeline([0, 1]),
            _ => Cards::Device(Topology::single(0)),
        }
    }

    /// The cache's positions when `--max-len` is not given.
    pub fn default_max_len(self) -> usize {
        match self {
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => 4096,
            // Measured on two cards with BFP8 experts
            // (`silicon_tp_inkling::probe_context_capacity_on_two_cards`, docs/plans/serving.md):
            // 4,096 positions are refused by an eager warm-up's repack; 2,048 build, with
            // `default_chunks`.
            Model::Inkling2Mini => 2048,
            // The whole model's measured cache (docs/learnings/performance-scoreboard.md).
            Model::Qwen4_35bA3b => 9216,
        }
    }

    /// The positions the model was trained for (its pinned `config.json`'s
    /// `max_position_embeddings`; Inkling's `model_max_length`): no cache is longer. What the
    /// cards hold is less, and found by building (docs/plans/serving.md).
    pub fn trained_len(self) -> usize {
        match self {
            Model::Smollm2_1_7bInstruct => 8_192,
            Model::Qwen3_5_4b => 262_144,
            Model::Inkling2Mini | Model::Qwen4_35bA3b => 1_048_576,
        }
    }

    /// The prompt chunk sizes on `cards`, for a cache of `max_len`, when `--chunks` is not given:
    /// `None` for `Shapes::for_cache`'s.
    pub fn default_chunks(self, cards: &Cards, max_len: usize) -> Option<Vec<usize>> {
        let two_cards = matches!(cards, Cards::Device(Topology::TensorParallel { .. }));
        match self {
            // On two cards a row-parallel weight (`o`, `down`) is read by at most 32 rows of `A`
            // (`TT_ROW_PARALLEL=halves`, its one-card oracle, refuses more by name); the
            // tensor-parallel gates and benches use 32.
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b if two_cards => Some(vec![32]),
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => None,
            // Measured as `default_max_len`: chunks of 16, 32 and 64 make a trace whose cross-card
            // exchanges outgrow one loaded list; 8 builds (the gates' size).
            Model::Inkling2Mini => Some(vec![8]),
            // Measured to 24,576 positions (docs/plans/serving.md): a chat's short prompt in a
            // chunk near its size, a long one in the largest.
            Model::Qwen4_35bA3b if max_len <= QWEN4_SMALL_CHUNKS_LEN => Some(vec![64, 256, 1024]),
            // At 131,072 the traces of 1,024 fit alone, and beside those of 64 or 256 do not.
            // Between the two lengths nothing was measured, so what fits the longer is used.
            Model::Qwen4_35bA3b => Some(vec![1024]),
        }
    }

    /// The checkpoint's directory: `vendor/weights/<name>/`.
    pub fn dir(self) -> PathBuf {
        let file = tt_models::load::weights_path(self.name());
        file.parent().map_or(file.clone(), |d| d.to_path_buf())
    }
}

/// The longest cache at which Qwen4's small prompt chunks were measured to fit beside its largest
/// (docs/plans/serving.md).
const QWEN4_SMALL_CHUNKS_LEN: usize = 24_576;

/// How the engine is built.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model: Model,
    pub cards: Cards,
    pub max_len: usize,
    /// Prompt chunk sizes; `Shapes::for_cache`'s for the cache's length where `None`.
    pub chunks: Option<Vec<usize>>,
    /// Inkling's experts' format.
    pub experts: Format,
}

impl EngineConfig {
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
        }
    }

    /// `max_len` rounded up to what the chunks can fill: a multiple of the largest, where they are
    /// given ([`Shapes::for_cache`] chooses its own to divide the cache).
    pub fn with_whole_chunks(mut self) -> Self {
        if let Some(&largest) = self.chunks.iter().flatten().max().filter(|&&c| c > 0) {
            self.max_len = self.max_len.next_multiple_of(largest);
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
        match (self.model, &self.cards) {
            (Model::Qwen4_35bA3b, Cards::Pipeline(_)) => {}
            (Model::Qwen4_35bA3b, Cards::Device(_)) => {
                return Err(format!(
                    "{} is served as a layer pipeline over two cards: --topology pipeline:0,1",
                    self.model.name()
                ))
            }
            (_, Cards::Pipeline(_)) => {
                return Err(format!(
                    "{} is not split into a pipeline's stages: serve it on one card (--topology \
                     0) or two computing as one (--topology tp:0,1)",
                    self.model.name()
                ))
            }
            _ => {}
        }
        if self.model == Model::Inkling2Mini
            && matches!(self.cards, Cards::Device(Topology::Single { .. }))
            && self.experts == Format::Bfp8
        {
            return Err(
                "inkling-2-mini with BFP8 experts does not fit one card beside its traces: \
                 serve it on two cards (--topology tp:0,1), or with --experts bfp4"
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
}

/// A running engine: its queue (requests go in, each is run to its end in turn), what it
/// reported when it was ready, and its thread, which ends once every sender of `jobs` is gone.
pub struct Engine {
    pub jobs: mpsc::Sender<Job>,
    pub ready: Ready,
    pub thread: std::thread::JoinHandle<()>,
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
        .map_err(|e| format!("building the traces: {e}"))?;
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
    };
    Ok(f(&g, ready))
}

/// Qwen4-35B-A3B as a layer pipeline, its layers in two halves on `cards`, loaded as its bench loads it
/// (`silicon_bench_models::qwen4_pipeline_generation_on_cards`), and `f` on its traced pipeline.
fn qwen4_pipeline<R>(
    config: &EngineConfig,
    cards: [u16; 2],
    f: impl FnOnce(&dyn Decoder, Ready) -> R,
) -> Result<R, String> {
    let devices = cards.map(TtDevice::new);
    let _attached = mesh_pair::attach_kmd(devices, TileChoice::All, PairConfig::default())
        .map_err(|e| format!("attaching cards {cards:?} as a pipeline: {e}"))?;
    let t0 = Instant::now();
    let layers = QWEN4_35B_A3B.mixer.layers;
    let load = |span: std::ops::Range<usize>, d: TtDevice| {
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
    let stages = [
        load(0..layers / 2, devices[0])?,
        load(layers / 2..layers, devices[1])?,
    ];
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let g =
        TracedPipeline::<_, burn_tt::Tt>::new([&stages[0], &stages[1]], &config.shapes(), devices)
            .map_err(|e| format!("building the traces: {e}"))?;
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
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
    let topology = match &config.cards {
        Cards::Device(t) => t.clone(),
        Cards::Pipeline(cards) => return qwen4_pipeline(config, *cards, f),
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
    }
}

/// Start the engine on its own thread, and wait until its traces are built.
pub fn start(config: EngineConfig) -> Result<Engine, String> {
    config.check()?;
    let (jobs, rx) = mpsc::channel();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<Ready, String>>();
    let thread = std::thread::Builder::new()
        .name("tt-serve engine".into())
        .spawn(move || {
            let served = with_decoder(&config, |g, ready| {
                // The receiver waits for this; if it is gone, so is the server.
                let _ = ready_tx.send(Ok(ready));
                engine::run(g, rx);
            });
            if let Err(e) = served {
                let _ = ready_tx.send(Err(e));
            }
        })
        .map_err(|e| format!("starting the engine thread: {e}"))?;
    let ready = ready_rx
        .recv()
        .map_err(|_| "the engine thread ended before it was ready".to_string())??;
    Ok(Engine {
        jobs,
        ready,
        thread,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
            cards: Topology::single(0).into(),
            max_len: 512,
            chunks: None,
            experts: Format::Bfp8,
        };
        assert!(config.check().unwrap_err().contains("two cards"));
        let two = EngineConfig {
            cards: Topology::TensorParallel { cards: [0, 1] }.into(),
            ..config
        };
        assert!(two.check().is_ok());
    }

    #[test]
    fn a_context_is_whole_chunks_and_within_the_model_s() {
        let config = |model: Model, max_len, chunks: Option<Vec<usize>>| {
            let cards = model.default_cards();
            EngineConfig {
                model,
                cards,
                max_len,
                chunks,
                experts: Format::Bfp4,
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
        let small = config(Model::Smollm2_1_7bInstruct, 5000, None);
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
    fn a_pipeline_is_qwen4_s_and_qwen4_a_pipeline_s() {
        let pipeline = Cards::parse("pipeline:1,0").unwrap();
        assert_eq!(pipeline, Cards::Pipeline([1, 0]));
        assert_eq!(
            Cards::parse("tp:0,1").unwrap(),
            Cards::Device(Topology::TensorParallel { cards: [0, 1] })
        );
        for bad in [
            "pipeline:0",
            "pipeline:0,0",
            "pipeline:0,1,2",
            "pipeline:",
            "x",
        ] {
            assert!(Cards::parse(bad).is_err(), "{bad}");
        }
        for model in Model::ALL {
            let config = |cards: Cards| EngineConfig {
                model,
                chunks: model.default_chunks(&cards, model.default_max_len()),
                cards,
                max_len: model.default_max_len(),
                experts: Format::Bfp8,
            };
            let staged = model == Model::Qwen4_35bA3b;
            assert_eq!(config(pipeline.clone()).check().is_ok(), staged);
            let tp = Cards::parse("tp:0,1").unwrap();
            assert_eq!(config(tp).check().is_ok(), !staged);
        }
    }
}
