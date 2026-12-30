//! Loading the checkpoint onto the module, whole or a prelude of its layers.

use std::path::PathBuf;
use std::sync::Arc;

use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

use super::config::InklingConfig;
use super::expert_bank::ExpertBank;
use super::Inkling;
use crate::load::{
    decode_par, load_mapped_shards, weights_files, LoadError, Loaded, MappedFile, Source,
};

/// The checkpoint: its directory under `vendor/weights/` and its file.
pub(super) const INKLING_FILES: (&str, &str) =
    ("inkling-2-mini", "model-00001-of-00001.safetensors");

// ---------------------------------------------------------------------------------------------
// Construction and loading.

impl<B: Backend> Inkling<B> {
    /// The pretrained checkpoint (`cargo xtask fetch-weights --model inkling-2-mini`) with the shape
    /// `config` gives (the whole model, or a [`InklingConfig::prelude`]), in F32, its experts in an
    /// [`ExpertBank`]. Every tensor of the file is consumed but the vision tower's and the experts'
    /// (the bank reads those), and those of layers a prelude drops.
    pub fn pretrained(
        config: &InklingConfig,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = ExpertBank::open(&path[0], config)?;
        let (mut model, loaded) = Self::load(config, device, &path, false, 1)?;
        model.bank = Some(Arc::new(bank));
        Ok((model, loaded))
    }

    /// The model at `path` without its experts, every parameter F32 but the embedding table and the
    /// head where `bf16_tables`: those as the file's BF16, in `parts` pieces of the vocabulary (1:
    /// whole).
    pub(super) fn load(
        config: &InklingConfig,
        device: &B::Device,
        path: &[PathBuf],
        bf16_tables: bool,
        parts: usize,
    ) -> Result<(Self, Loaded), LoadError> {
        let source = |path: &str| {
            let name = checkpoint_name(path);
            match name.as_str() {
                _ if path.starts_with("ones_") => Source::Model, // the unit norms' constants
                EMBED | UNEMBED if parts > 1 => Source::Model,   // made in pieces below
                EMBED | UNEMBED if bf16_tables => Source::File(name),
                _ => Source::Widened(name),
            }
        };
        let ignore = |name: &str| {
            name.starts_with("model.visual.")
                || name.contains(".mlp.experts.")
                || parts > 1 && matches!(name, EMBED | UNEMBED)
                || dropped(config, name)
        };
        let skeleton = Self::skeleton(config, device);
        let (model, mut loaded) = load_mapped_shards(skeleton, path, &source, &ignore)?;
        let mut model = model.prepared();
        model.files = burn_tt::snapshot::files(path).unwrap_or_default();
        if parts > 1 {
            let file = MappedFile::open(&path[0])?;
            // Each piece `width` rows of the vocabulary (whole tiles), the last the rest.
            let width = config.vocab.div_ceil(parts).div_ceil(32) * 32;
            model.embed_parts = table_pieces(&file, EMBED, config, width, device)?;
            model.unembed_parts = table_pieces(&file, UNEMBED, config, width, device)?;
            loaded
                .ignored
                .retain(|name| !matches!(name.as_str(), EMBED | UNEMBED));
            loaded.applied += 2;
        }
        if bf16_tables {
            model.tables_are_bf16()?;
        }
        Ok((model, loaded))
    }

    /// Refuses, by name, a table that reached the device as anything but the BF16 asked for: a
    /// widened table costs its bytes twice in GDDR on every card and in every head read.
    pub(super) fn tables_are_bf16(&self) -> Result<(), LoadError> {
        // Only the tables in use: a whole table beside its pieces is a skeleton parameter never
        // made, and its `val` would make it.
        let mut tables = Vec::new();
        if self.embed_parts.is_empty() {
            tables.push(("embed", self.embed.weight.val().dtype()));
        }
        if self.unembed_parts.is_empty() {
            tables.push(("unembed", self.unembed.weight.val().dtype()));
        }
        tables.extend(
            self.embed_parts
                .iter()
                .map(|p| ("an embed piece", p.val().dtype())),
        );
        tables.extend(
            self.unembed_parts
                .iter()
                .map(|p| ("an unembed piece", p.val().dtype())),
        );
        let wrong: Vec<String> = tables
            .into_iter()
            .filter(|&(_, d)| d != DType::BF16)
            .map(|(name, d)| format!("{name} is {d:?} on the device, not the BF16 table asked for"))
            .collect();
        if wrong.is_empty() {
            Ok(())
        } else {
            Err(LoadError::Mismatch(wrong))
        }
    }
}

/// The embedding table's name in the checkpoint, `[vocab, hidden]`.
const EMBED: &str = "model.llm.embed.weight";
/// The head's, `[vocab, hidden]` too: the module holds it transposed, as a `Linear`'s weight.
const UNEMBED: &str = "model.llm.unembed.weight";

/// The checkpoint's name of the module's parameter at `path`.
fn checkpoint_name(path: &str) -> String {
    let fields: Vec<&str> = path.split('.').collect();
    let name = match fields[..] {
        ["layers", i, "attn_query" | "attn_queries", ..] => match i.parse::<usize>() {
            // The first layer has none.
            Ok(i) if i > 0 => format!("attn_res.attn_queries.{}", i - 1),
            _ => path.to_string(),
        },
        ["layers", i, "mlp_query", ..] => format!("attn_res.mlp_queries.{i}"),
        ["layers", i, "mlp", "gate_bias", ..] => format!("layers.{i}.mlp.gate.bias"),
        // `controllers.attn.down.weight` is the file's `controllers.attn.down_weight`.
        ["layers", i, "controllers", of, which, ..] => {
            format!("layers.{i}.controllers.{of}.{which}_weight")
        }
        ["layers", i, "attn", of, "weight_proj", "weight", ..] => {
            format!("layers.{i}.attn.{of}.weight_proj")
        }
        ["output_query", ..] => "attn_res.output_query".into(),
        ["message_queries", ..] => "middle_cycle_cross_pass_queries".into(),
        ["message_kv_queries", ..] => "middle_cycle_cross_pass_kv_queries".into(),
        _ => path.to_string(),
    };
    format!("model.llm.{name}")
}

/// Whether the file's tensor `name` belongs to a layer past `config`'s last, or to the loop a prelude
/// does not reach.
fn dropped(config: &InklingConfig, name: &str) -> bool {
    let layer_of = |prefix: &str| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.split('.').next())
            .and_then(|i| i.parse::<usize>().ok())
    };
    let layers = config.layers;
    layer_of("model.llm.layers.").is_some_and(|i| i >= layers)
        || layer_of("model.llm.attn_res.attn_queries.").is_some_and(|i| i + 1 >= layers)
        || layer_of("model.llm.attn_res.mlp_queries.").is_some_and(|i| i >= layers)
        || config.loop_len() == 0 && name.starts_with("model.llm.middle_cycle_cross_pass_")
}

/// The table `name` of `file` in pieces of `width` rows of the vocabulary, the file's BF16 values:
/// [`EMBED`]'s `[rows, hidden]`, [`UNEMBED`]'s `[hidden, rows]`. A piece is all that is made of it on
/// the host at a time.
fn table_pieces<B: Backend>(
    file: &MappedFile,
    name: &str,
    config: &InklingConfig,
    width: usize,
    device: &B::Device,
) -> Result<Vec<Param<Tensor<B, 2>>>, LoadError> {
    let (vocab, hidden) = (config.vocab, config.hidden);
    let tensors = file.tensors()?;
    let table = match tensors.tensor(name) {
        Ok(t) if t.dtype() == safetensors::Dtype::BF16 && t.shape() == [vocab, hidden] => t,
        other => {
            let found = other.map(|t| (t.dtype(), t.shape().to_vec()));
            return Err(LoadError::Mismatch(vec![format!(
                "'{name}' is {found:?}, not BF16 [{vocab}, {hidden}]"
            )]));
        }
    };
    let bytes = table.data();
    let value = |token: usize, i: usize| {
        let at = 2 * (token * hidden + i);
        burn::tensor::bf16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
    };
    let piece = |first: usize| {
        let rows = width.min(vocab - first);
        let data = match name == UNEMBED {
            true => {
                let v = decode_par(hidden * rows, rows, |k| value(first + k % rows, k / rows));
                TensorData::new(v, [hidden, rows])
            }
            false => {
                let v = decode_par(rows * hidden, hidden, |k| {
                    value(first + k / hidden, k % hidden)
                });
                TensorData::new(v, [rows, hidden])
            }
        };
        // BF16 named: `from_data` with a bare device converts to the default float dtype.
        Param::from_tensor(Tensor::from_data(data, (device, DType::BF16)))
    };
    Ok((0..vocab).step_by(width).map(piece).collect())
}
