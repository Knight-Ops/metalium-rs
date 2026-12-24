//! Muse Glimmer's weights read a shard at a time from the memory-mapped checkpoint
//! ([`Checkpoint`]), so a host that cannot hold the model in F32 can load a card's part of it.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use rayon::prelude::*;

use super::dflash::{DFlashConfig, MUSE_GLIMMER_1_5_DFLASH};
use super::sharded::Weights;
use super::{GlimmerConfig, MUSE_GLIMMER_1_5, MUSE_GLIMMER_1_5_FILES};
use crate::load::{weights_files, weights_path, LoadError};

/// Input rows transposed together: a run of the file's columns read once for all of them.
const ROWS: usize = 32;

struct Entry {
    file: usize,
    offset: usize,
    shape: Vec<usize>,
}

/// The text model's tensors of a checkpoint, by name without `model.language_model.` and `.weight`.
pub struct Checkpoint {
    maps: Vec<memmap2::Mmap>,
    entries: HashMap<String, Entry>,
}

impl Checkpoint {
    /// Every tensor of `files` the first `depth` layers of `config` need, each BF16 and of the shape
    /// `config` gives it.
    pub fn open<P: AsRef<Path>>(
        files: &[P],
        config: &GlimmerConfig,
        depth: usize,
    ) -> Result<Self, LoadError> {
        let (h, d) = (config.hidden, config.head_dim);
        let (q, kv) = (config.heads * d, config.kv_heads * d);
        let mut wanted = vec![
            ("embed_tokens".to_string(), vec![config.vocab, h]),
            ("norm".to_string(), vec![h]),
            ("lm_head".to_string(), vec![config.vocab, h]),
        ];
        for l in 0..depth {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("pre_feedforward_layernorm", vec![h]),
                ("post_feedforward_layernorm", vec![h]),
                ("self_attn.q_proj", vec![q, h]),
                ("self_attn.k_proj", vec![kv, h]),
                ("self_attn.v_proj", vec![kv, h]),
                ("self_attn.gate_proj", vec![q, h]),
                ("self_attn.o_proj", vec![h, q]),
                ("mlp.gate_proj", vec![config.ff, h]),
                ("mlp.up_proj", vec![config.ff, h]),
                ("mlp.down_proj", vec![h, config.ff]),
            ] {
                wanted.push((format!("layers.{l}.{name}"), shape));
            }
        }
        Self::holding(files, wanted)
    }

    /// Every tensor of `file` that `config`'s draft needs, likewise.
    pub fn open_draft(file: &Path, config: &DFlashConfig) -> Result<Self, LoadError> {
        let (h, d) = (config.hidden, config.head_dim);
        let (q, kv) = (config.heads * d, config.kv_heads * d);
        let filters = 2 * config.conv_taps * (h / config.conv_group);
        let book = vec![config.vocab, config.rank];
        let selector = |name: &str| format!("candidate_selector.{name}");
        let mut wanted = vec![
            ("fc".to_string(), vec![h, config.taps.len() * h]),
            ("hidden_norm".to_string(), vec![h]),
            ("norm".to_string(), vec![h]),
            (selector("hidden_projection"), vec![config.rank, h]),
            (selector("predecessor_codebook"), book.clone()),
            (selector("successor_codebook"), book),
        ];
        for l in 0..config.layers {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("self_attn.q_norm", vec![d]),
                ("self_attn.k_norm", vec![d]),
                ("self_attn.q_proj", vec![q, h]),
                ("self_attn.k_proj", vec![kv, h]),
                ("self_attn.v_proj", vec![kv, h]),
                ("self_attn.o_proj", vec![h, q]),
                ("attention_conv.base_kernel", vec![2, config.conv_taps, h]),
                ("attention_conv.kernel_projection", vec![filters, h]),
                ("mlp_conv.base_kernel", vec![2, config.conv_taps, h]),
                ("mlp_conv.kernel_projection", vec![filters, h]),
                ("mlp.gate_proj", vec![config.ff, h]),
                ("mlp.up_proj", vec![config.ff, h]),
                ("mlp.down_proj", vec![h, config.ff]),
            ] {
                wanted.push((format!("layers.{l}.{name}"), shape));
            }
        }
        Self::holding(&[file], wanted)
    }

    /// The tensors of `files`, `wanted` among them, each BF16 and of its shape.
    fn holding<P: AsRef<Path>>(
        files: &[P],
        wanted: Vec<(String, Vec<usize>)>,
    ) -> Result<Self, LoadError> {
        let mut maps = Vec::with_capacity(files.len());
        let mut entries = HashMap::new();
        let mut problems = Vec::new();
        for (file, path) in files.iter().enumerate() {
            let path = path.as_ref();
            if !path.exists() {
                return Err(LoadError::NotFetched(path.to_path_buf()));
            }
            let store = |e: String| LoadError::Store(format!("{}: {e}", path.display()));
            let f = std::fs::File::open(path).map_err(|e| store(e.to_string()))?;
            // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
            let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| store(e.to_string()))?;
            let tensors =
                safetensors::SafeTensors::deserialize(&map).map_err(|e| store(e.to_string()))?;
            let base = map.as_ptr() as usize;
            for (name, t) in tensors.tensors() {
                let short = name.strip_prefix("model.language_model.").unwrap_or(&name);
                let short = short.strip_suffix(".weight").unwrap_or(short);
                if t.dtype() != safetensors::Dtype::BF16 {
                    if !name.starts_with("model.vision_") {
                        problems.push(format!("'{name}' is {:?}, not BF16", t.dtype()));
                    }
                    continue;
                }
                let entry = Entry {
                    file,
                    offset: t.data().as_ptr() as usize - base,
                    shape: t.shape().to_vec(),
                };
                entries.insert(short.to_string(), entry);
            }
            maps.push(map);
        }
        for (name, shape) in wanted {
            match entries.get(&name) {
                Some(e) if e.shape == shape => {}
                other => problems.push(format!(
                    "'{name}': {:?}, not {shape:?}",
                    other.map(|e| &e.shape)
                )),
            }
        }
        if problems.is_empty() {
            Ok(Self { maps, entries })
        } else {
            Err(LoadError::Mismatch(problems))
        }
    }

    /// Muse Glimmer 1.5's (`cargo xtask fetch-weights --model muse-glimmer-1.5`).
    pub fn muse_glimmer_1_5(depth: usize) -> Result<Self, LoadError> {
        let files = weights_files("muse-glimmer-1.5", &MUSE_GLIMMER_1_5_FILES);
        Self::open(&files, &MUSE_GLIMMER_1_5, depth)
    }

    /// Muse Glimmer 1.5's draft (`cargo xtask fetch-weights --model muse-glimmer-1.5-assistant`).
    pub fn muse_glimmer_1_5_draft() -> Result<Self, LoadError> {
        let file = weights_path("muse-glimmer-1.5-assistant");
        Self::open_draft(&file, &MUSE_GLIMMER_1_5_DFLASH)
    }

    /// A tensor's BF16 words, little-endian, and its shape.
    fn words(&self, name: &str) -> (&[u8], &[usize]) {
        let e = &self.entries[name];
        let bytes = 2 * e.shape.iter().product::<usize>();
        (&self.maps[e.file][e.offset..e.offset + bytes], &e.shape)
    }
}

fn widen(words: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([words[2 * i], words[2 * i + 1]]) as u32) << 16)
}

impl Weights for Checkpoint {
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Vec<f32> {
        let cols: usize = parts.iter().map(|(_, r)| r.len()).sum();
        let mut out = vec![0f32; inputs.len() * cols];
        // A projection is `[outputs, inputs]` in the file; a table by token lies as Burn wants it.
        let by_token = |name: &str| name == "embed_tokens" || name.ends_with("_codebook");
        let parts: Vec<_> = parts
            .iter()
            .map(|(name, r)| {
                let (words, shape) = self.words(name);
                (words, shape[1], by_token(name), r.clone())
            })
            .collect();
        out.par_chunks_mut(ROWS * cols)
            .enumerate()
            .for_each(|(b, block)| {
                let first = inputs.start + b * ROWS;
                let mut at = 0;
                for (words, width, as_is, outputs) in &parts {
                    for (j, o) in outputs.clone().enumerate() {
                        for (r, row) in block.chunks_mut(cols).enumerate() {
                            let i = first + r;
                            let from = if *as_is { i * width + o } else { o * width + i };
                            row[at + j] = widen(words, from);
                        }
                    }
                    at += outputs.len();
                }
            });
        out
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        let (words, shape) = self.words(name);
        let n = shape.iter().product();
        (0..n).map(|i| widen(words, i)).collect()
    }
}
