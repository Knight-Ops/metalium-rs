//! The models served, how each is loaded and traced, and the thread that owns the card.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use burn_tt::{Numerics, Topology, TtConfig, TtDevice};
use tt_models::generate::{FixedShapeDecoder, Shapes, TracedGenerator};
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::quant::Format;
use tt_models::qwen35::{Qwen35, QWEN3_5_4B};

use crate::engine::{self, Decoder, Job};
use crate::text::Family;

/// A model this server can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Smollm2_1_7bInstruct,
    Qwen3_5_4b,
    Inkling2Mini,
}

impl Model {
    pub const ALL: [Model; 3] = [
        Model::Smollm2_1_7bInstruct,
        Model::Qwen3_5_4b,
        Model::Inkling2Mini,
    ];

    /// The name a request gives in `model`, and the checkpoint's directory under
    /// `vendor/weights/` (`cargo xtask fetch-weights --model <name>`).
    pub fn name(self) -> &'static str {
        match self {
            Model::Smollm2_1_7bInstruct => "smollm2-1.7b-instruct",
            Model::Qwen3_5_4b => "qwen3.5-4b",
            Model::Inkling2Mini => "inkling-2-mini",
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
        }
    }

    /// The prompt chunk sizes on `topology` when `--chunks` is not given: `None` for
    /// `Shapes::for_cache`'s.
    pub fn default_chunks(self, topology: &Topology) -> Option<Vec<usize>> {
        let two_cards = matches!(topology, Topology::TensorParallel { .. });
        match self {
            // On two cards a row-parallel weight (`o`, `down`) is read by at most 32 rows of `A`
            // (`TT_ROW_PARALLEL=halves`, its one-card oracle, refuses more by name); the
            // tensor-parallel gates and benches use 32.
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b if two_cards => Some(vec![32]),
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => None,
            // Measured as `default_max_len`: chunks of 16, 32 and 64 make a trace whose cross-card
            // exchanges outgrow one loaded list; 8 builds (the gates' size).
            Model::Inkling2Mini => Some(vec![8]),
        }
    }

    /// The checkpoint's directory: `vendor/weights/<name>/`.
    pub fn dir(self) -> PathBuf {
        let file = tt_models::load::weights_path(self.name());
        file.parent().map_or(file.clone(), |d| d.to_path_buf())
    }
}

/// How the engine is built.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model: Model,
    /// The cards: one (`Topology::single`), or two computing as one
    /// (`Topology::TensorParallel`).
    pub topology: Topology,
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
        }
    }

    /// The configurations that cannot work, refused by name before anything is loaded.
    pub fn check(&self) -> Result<(), String> {
        if self.model == Model::Inkling2Mini
            && matches!(self.topology, Topology::Single { .. })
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

/// On this thread: attach `config`'s cards, load its model as the server does, build its traced
/// generator, and run `f` on it (the server's engine loop, or a gate). The cards are detached
/// when `f` returns.
pub fn with_decoder<R>(
    config: &EngineConfig,
    f: impl FnOnce(&dyn Decoder, Ready) -> R,
) -> Result<R, String> {
    config.check()?;
    let d = TtDevice::new(0);
    let _attached = burn_tt::attach_with(d, TtConfig::default().topology(config.topology.clone()))
        .map_err(|e| format!("attaching {:?}: {e}", config.topology))?;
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
            topology: Topology::single(0),
            max_len: 512,
            chunks: None,
            experts: Format::Bfp8,
        };
        assert!(config.check().unwrap_err().contains("two cards"));
        let two = EngineConfig {
            topology: Topology::TensorParallel { cards: [0, 1] },
            ..config
        };
        assert!(two.check().is_ok());
    }
}
