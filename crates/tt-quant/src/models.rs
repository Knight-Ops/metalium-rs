//! The models the program knows.

use burn_flex::{Flex, FlexDevice};
use tt_models::llama::{Llama, LlamaConfig, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::prompt_sets::{muse_glimmer_1_5, smollm2_1_7b, Case};
use tt_quant::stages::{llama_matrices, Matrix, Whole};

/// `--model`.
#[derive(Clone, Copy)]
pub(crate) enum Model {
    /// One the host holds whole.
    Host(&'static HostModel),
    /// Muse Glimmer 1.5, read a layer at a time and scored on two cards.
    Glimmer,
}

/// A Llama the host holds whole in F32.
pub(crate) struct HostModel {
    /// Its weights' (`cargo xtask fetch-weights --model`), and in what is written about it.
    pub(crate) name: &'static str,
    pub(crate) config: LlamaConfig,
    /// The prompt set its answers are known for.
    pub(crate) cases: &'static [Case],
}

pub(crate) static SMOLLM2: HostModel = HostModel {
    name: "smollm2-1.7b-instruct",
    config: SMOLLM2_1_7B_INSTRUCT,
    cases: &smollm2_1_7b::CASES,
};

impl Model {
    const ALL: [Model; 2] = [Model::Host(&SMOLLM2), Model::Glimmer];

    pub(crate) fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Model::Host(m) => m.name,
            Model::Glimmer => "muse-glimmer-1.5",
        }
    }

    pub(crate) fn cases(self) -> &'static [Case] {
        match self {
            Model::Host(m) => m.cases,
            Model::Glimmer => &muse_glimmer_1_5::CASES,
        }
    }

    /// Held-out texts scored unless `--held-out` says: some 4,000 positions of a host's model, 2,000
    /// of Glimmer's.
    pub(crate) fn held_out(self) -> usize {
        match self {
            Model::Host(_) => 16,
            Model::Glimmer => 32,
        }
    }
}

impl HostModel {
    pub(crate) fn load(&self, equalized: bool) -> Result<Llama<Flex>, String> {
        let model = self.read(self.name)?;
        Ok(if equalized { model.equalized() } else { model })
    }

    /// The model with the weights of `from`: a name, or the directory of a checkpoint.
    pub(crate) fn read(&self, from: &str) -> Result<Llama<Flex>, String> {
        Llama::<Flex>::pretrained(&self.config, from, Precision::F32, &FlexDevice)
            .map(|(model, _)| model)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn matrices(&self) -> Vec<Matrix> {
        llama_matrices(self.config.layers)
    }
}
