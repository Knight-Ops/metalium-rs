//! Qwen4's routed experts as the FP8 checkpoint stores them: one tensor per expert and projection,
//! `layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight` (F8_E4M3, `[out, in]`), each with F32
//! `weight_scale_inv` blocks of `[128, 128]`. They stay in the memory-mapped shards, and an expert
//! is dequantised (`e4m3 * scale`, one F32 rounding: [`crate::fp8::dequantize_blocks`]) only when a
//! token is routed to it. 256 experts a layer, 40 layers: 31 GB as FP8, 129 GB as F32.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::Qwen4Config;
use crate::fp8::dequantize_blocks;
use crate::load::LoadError;
use crate::moe::ExpertWeights;
use crate::quant::{bfp_round_trip, Format};

/// FP8 weights' block of rows and columns per scale.
const BLOCK: [usize; 2] = [128, 128];

/// The dequantised experts kept, by `(layer, expert)`, and their order of first use.
type Lru = (
    HashMap<(usize, usize), Arc<ExpertWeights>>,
    VecDeque<(usize, usize)>,
);

/// Where one projection lies: its values' file and offset, and its scales.
#[derive(Clone, Debug)]
struct Packed {
    file: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
}

/// The routed experts of every layer, packed in the memory-mapped checkpoint, each dequantised
/// when asked for; the most recently used are kept.
pub struct ExpertBank {
    paths: Vec<PathBuf>,
    maps: Vec<memmap2::Mmap>,
    /// `[layer][expert]`: gate, up, down.
    experts: Vec<Vec<[Packed; 3]>>,
    hidden: usize,
    ff: usize,
    cache: Mutex<Lru>,
    capacity: usize,
    /// The block format each expert is put through as it is read ([`Self::rounded`]).
    format: Option<Format>,
}

impl std::fmt::Debug for ExpertBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertBank")
            .field("layers", &self.experts.len())
            .field("experts", &self.experts.first().map_or(0, Vec::len))
            .finish()
    }
}

impl ExpertBank {
    /// The experts of the first `cfg.mixer.layers` layers in `files`, every shape checked.
    pub fn open(files: &[PathBuf], cfg: &Qwen4Config) -> Result<Self, LoadError> {
        let (h, ff, e, layers) = (
            cfg.mixer.hidden,
            cfg.expert_ff,
            cfg.experts,
            cfg.mixer.layers,
        );
        let mut maps = Vec::new();
        let mut values: HashMap<String, (usize, usize, Vec<usize>, safetensors::Dtype)> =
            HashMap::new();
        let mut scales: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            if !path.exists() {
                return Err(LoadError::NotFetched(path.clone()));
            }
            let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
            // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
            let map =
                unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
            let tensors = safetensors::SafeTensors::deserialize(&map)
                .map_err(|e| LoadError::Store(format!("{}: {e}", path.display())))?;
            let base = map.as_ptr() as usize;
            for (name, t) in tensors.tensors() {
                if !name.starts_with("model.language_model.layers.")
                    || !name.contains(".mlp.experts.")
                {
                    continue;
                }
                if let Some(stem) = name.strip_suffix("_scale_inv") {
                    let v = t
                        .data()
                        .chunks(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    if t.dtype() == safetensors::Dtype::F32 {
                        scales.insert(stem.to_string(), (t.shape().to_vec(), v));
                    } else {
                        scales.insert(stem.to_string(), (vec![], vec![]));
                    }
                } else {
                    let offset = t.data().as_ptr() as usize - base;
                    values.insert(name.clone(), (fi, offset, t.shape().to_vec(), t.dtype()));
                }
            }
            maps.push(map);
        }
        let mut problems = Vec::new();
        let mut experts = Vec::with_capacity(layers);
        for l in 0..layers {
            let mut row = Vec::with_capacity(e);
            for x in 0..e {
                let mut find = |proj: &str, rows: usize, cols: usize| {
                    let name =
                        format!("model.language_model.layers.{l}.mlp.experts.{x}.{proj}.weight");
                    let grid = vec![rows.div_ceil(BLOCK[0]), cols.div_ceil(BLOCK[1])];
                    match (values.get(&name), scales.get(&name)) {
                        (Some((file, offset, shape, dtype)), Some((sshape, s)))
                            if *dtype == safetensors::Dtype::F8_E4M3
                                && shape == &[rows, cols]
                                && sshape == &grid =>
                        {
                            Some(Packed {
                                file: *file,
                                offset: *offset,
                                rows,
                                cols,
                                scales: s.clone(),
                            })
                        }
                        (v, s) => {
                            problems.push(format!(
                                "'{name}': {:?} with scales {:?}, not F8_E4M3 [{rows}, {cols}] with F32 {grid:?}",
                                v.map(|v| (&v.2, v.3)),
                                s.map(|s| &s.0)
                            ));
                            None
                        }
                    }
                };
                let gate = find("gate_proj", ff, h);
                let up = find("up_proj", ff, h);
                let down = find("down_proj", h, ff);
                if let (Some(g), Some(u), Some(d)) = (gate, up, down) {
                    row.push([g, u, d]);
                }
            }
            experts.push(row);
        }
        if !problems.is_empty() {
            problems.truncate(20);
            return Err(LoadError::Mismatch(problems));
        }
        Ok(Self {
            paths: files.to_vec(),
            maps,
            experts,
            hidden: h,
            ff,
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            // 12.6 MB an expert in F32: 3.2 GB, a token's 8 experts in each of 32 layers.
            capacity: 256,
            format: None,
        })
    }

    /// The same experts put through `format` (a block floating-point format) as they are read,
    /// as the card holds them: blocks of 16 consecutive columns of `gate` and `up` (`[hidden,
    /// ff]`, the card's `[hidden, experts ff]` rows) and of `down` (`[ff, hidden]`) share an
    /// exponent. The host reference of a model whose experts the card stores so.
    pub fn rounded(&self, format: Format) -> Result<Self, LoadError> {
        assert!(
            matches!(format, Format::Bfp8 | Format::Bfp4 | Format::Bfp2),
            "{format:?} is not a block format"
        );
        let maps = self
            .paths
            .iter()
            .map(|path| {
                let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
                // SAFETY: as in `open`.
                unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            paths: self.paths.clone(),
            maps,
            experts: self.experts.clone(),
            hidden: self.hidden,
            ff: self.ff,
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            capacity: self.capacity,
            format: Some(format),
        })
    }

    /// A projection's `[out, in]` FP8 matrix dequantised and transposed to `[in, out]`, the right
    /// operand of `x @ w`.
    fn dequantise(&self, p: &Packed) -> Vec<f32> {
        let bytes = &self.maps[p.file][p.offset..][..p.rows * p.cols];
        let w = dequantize_blocks(bytes, [p.rows, p.cols], &p.scales, BLOCK);
        let mut t = vec![0f32; w.len()];
        for r in 0..p.rows {
            for c in 0..p.cols {
                t[c * p.rows + r] = w[r * p.cols + c];
            }
        }
        t
    }

    /// Expert `expert` of layer `layer`, dequantised.
    pub fn expert(&self, layer: usize, expert: usize) -> Arc<ExpertWeights> {
        if let Some(hit) = self.cache.lock().unwrap().0.get(&(layer, expert)) {
            return hit.clone();
        }
        let [g, u, d] = &self.experts[layer][expert];
        let round = |v: Vec<f32>, cols: usize| match self.format {
            Some(format) => bfp_round_trip(&v, cols, format),
            None => v,
        };
        let weights = Arc::new(ExpertWeights {
            gate: round(self.dequantise(g), self.ff),
            up: round(self.dequantise(u), self.ff),
            down: round(self.dequantise(d), self.hidden),
        });
        debug_assert_eq!(weights.down.len(), self.ff * self.hidden);
        let mut cache = self.cache.lock().unwrap();
        let (map, order) = &mut *cache;
        if map.insert((layer, expert), weights.clone()).is_none() {
            order.push_back((layer, expert));
            while order.len() > self.capacity {
                let old = order.pop_front().unwrap();
                map.remove(&old);
            }
        }
        weights
    }

    /// Layer `layer`'s experts as three dense matrices, row-major: `gate` and `up` `[hidden,
    /// experts ff]` (expert `e`'s columns `e ff..`), `down` `[experts ff, hidden]`. Dequantised
    /// in parallel, past the cache.
    pub fn dense(&self, layer: usize) -> [Vec<f32>; 3] {
        use rayon::prelude::*;
        let (h, ff) = (self.hidden, self.ff);
        let e = self.experts[layer].len();
        let experts: Vec<[Vec<f32>; 3]> = self.experts[layer]
            .par_iter()
            .map(|[g, u, d]| [self.dequantise(g), self.dequantise(u), self.dequantise(d)])
            .collect();
        let mut gate = vec![0f32; h * e * ff];
        let mut up = vec![0f32; h * e * ff];
        gate.par_chunks_mut(e * ff)
            .zip(up.par_chunks_mut(e * ff))
            .enumerate()
            .for_each(|(r, (g, u))| {
                for (x, [eg, eu, _]) in experts.iter().enumerate() {
                    g[x * ff..][..ff].copy_from_slice(&eg[r * ff..][..ff]);
                    u[x * ff..][..ff].copy_from_slice(&eu[r * ff..][..ff]);
                }
            });
        let mut down = Vec::with_capacity(e * ff * h);
        for [_, _, d] in &experts {
            down.extend_from_slice(d);
        }
        [gate, up, down]
    }

    /// Layers held.
    pub fn layers(&self) -> usize {
        self.experts.len()
    }
}
