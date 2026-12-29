//! Qwen4's routed experts as the FP8 checkpoint stores them: one tensor per expert and projection,
//! `layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight` (F8_E4M3, `[out, in]`), each with F32
//! `weight_scale_inv` blocks of `[128, 128]`. They stay in the memory-mapped shards, and an expert
//! is dequantised (`e4m3 * scale`, one F32 rounding: [`crate::fp8::dequantize_blocks`]) only when a
//! token is routed to it. 256 experts a layer, 40 layers: 31 GB as FP8, 129 GB as F32.

use std::collections::{HashMap, VecDeque};
use std::ops::{Deref, Range};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use burn_tt::storage::RowSource;

use super::Qwen4Config;
use crate::fp8::{dequantize_blocks, dequantize_blocks_transposed, whole};
use crate::load::{LoadError, MappedFile};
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
    maps: Arc<Vec<MappedFile>>,
    /// The layer `experts` begin with.
    first: usize,
    /// `[layer][expert]`: gate, up, down.
    experts: Vec<Vec<[Packed; 3]>>,
    hidden: usize,
    ff: usize,
    cache: Mutex<Lru>,
    capacity: usize,
    /// The block format each expert is put through as it is read ([`Self::rounded`]).
    format: Option<Format>,
}

/// One of [`ExpertBank::dense`]'s three matrices of a layer (0 `gate`, 1 `up`, 2 `down`), dequantised by the block from
/// the mapped file: what the card's tiles are packed from.
pub struct Projection<B> {
    pub bank: B,
    pub layer: usize,
    pub which: usize,
}

impl<B: Deref<Target = ExpertBank> + Send + Sync> RowSource for Projection<B> {
    fn shape(&self) -> [usize; 2] {
        let bank = &*self.bank;
        let wide = bank.experts[self.layer - bank.first].len() * bank.ff;
        match self.which {
            2 => [wide, bank.hidden],
            _ => [bank.hidden, wide],
        }
    }

    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize) {
        let bank = &*self.bank;
        let ff = bank.ff;
        // The experts lie along `gate` and `up`'s columns and `down`'s rows, `ff` each.
        let down = self.which == 2;
        let along = if down { rows.clone() } else { cols.clone() };
        let experts = &bank.experts[self.layer - bank.first];
        let mut at = along.start;
        while at < along.end {
            let x = at / ff;
            let until = ((x + 1) * ff).min(along.end);
            let own = at - x * ff..until - x * ff;
            let p = &experts[x][self.which];
            // The file's `[out, in]` transposed: its columns are the block's rows.
            let (cs, rs, to) = match down {
                true => (own, cols.clone(), (at - along.start) * stride),
                false => (rows.clone(), own, at - along.start),
            };
            dequantize_blocks_transposed(
                &bank.maps[p.file][p.offset..][..p.rows * p.cols],
                [p.rows, p.cols],
                &p.scales,
                BLOCK,
                cs,
                rs,
                &mut out[to..],
                stride,
                0,
            );
            at = until;
        }
    }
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
        Self::open_layers(files, cfg, 0..cfg.mixer.layers, &|l| {
            format!("model.language_model.layers.{l}.")
        })
    }

    /// The experts of `layers`, layer `l`'s tensors named from `stem(l)` on.
    pub(crate) fn open_layers(
        files: &[PathBuf],
        cfg: &Qwen4Config,
        layers: std::ops::Range<usize>,
        stem: &dyn Fn(usize) -> String,
    ) -> Result<Self, LoadError> {
        let (h, ff, e) = (cfg.mixer.hidden, cfg.expert_ff, cfg.experts);
        let stems: Vec<String> = layers.clone().map(stem).collect();
        let mut maps = Vec::new();
        let mut values: HashMap<String, (usize, usize, Vec<usize>, safetensors::Dtype)> =
            HashMap::new();
        let mut scales: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            let map = MappedFile::open(path)?;
            for (name, t) in map.tensors()?.tensors() {
                if !name.contains(".mlp.experts.") || !stems.iter().any(|s| name.starts_with(s)) {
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
                    values.insert(
                        name.clone(),
                        (fi, map.offset(&t), t.shape().to_vec(), t.dtype()),
                    );
                }
            }
            maps.push(map);
        }
        let mut problems = Vec::new();
        let mut experts = Vec::with_capacity(stems.len());
        for stem in &stems {
            let mut row = Vec::with_capacity(e);
            for x in 0..e {
                let mut find = |proj: &str, rows: usize, cols: usize| {
                    let name = format!("{stem}mlp.experts.{x}.{proj}.weight");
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
            maps: Arc::new(maps),
            first: layers.start,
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
        Ok(Self {
            maps: self.maps.clone(),
            first: self.first,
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
        let [g, u, d] = &self.experts[layer - self.first][expert];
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
    /// in parallel, past the cache, and rounded where the bank rounds ([`Self::rounded`]).
    pub fn dense(&self, layer: usize) -> [Vec<f32>; 3] {
        let (h, ff) = (self.hidden, self.ff);
        let e = self.experts[layer - self.first].len();
        let span = burn_tt::startup::span(burn_tt::startup::Stage::Decode);
        span.bytes((3 * h * e * ff * 4) as u64);
        [(0, e * ff), (1, e * ff), (2, h)].map(|(which, cols)| {
            let values = whole(&Projection {
                bank: self,
                layer,
                which,
            });
            match self.format {
                Some(format) => bfp_round_trip(&values, cols, format),
                None => values,
            }
        })
    }

    /// [`ExpertBank::dense`] as it was assembled before the fused transpose: each expert
    /// dequantised and transposed on its own, then copied into place. The oracle of the fused one.
    #[cfg(test)]
    fn dense_by_expert(&self, layer: usize) -> [Vec<f32>; 3] {
        let (h, ff) = (self.hidden, self.ff);
        let e = self.experts[layer - self.first].len();
        let experts: Vec<[Vec<f32>; 3]> = self.experts[layer - self.first]
            .iter()
            .map(|[g, u, d]| [self.dequantise(g), self.dequantise(u), self.dequantise(d)])
            .collect();
        let mut gate = vec![0f32; h * e * ff];
        let mut up = vec![0f32; h * e * ff];
        for r in 0..h {
            for (x, [eg, eu, _]) in experts.iter().enumerate() {
                gate[r * e * ff + x * ff..][..ff].copy_from_slice(&eg[r * ff..][..ff]);
                up[r * e * ff + x * ff..][..ff].copy_from_slice(&eu[r * ff..][..ff]);
            }
        }
        let mut down = Vec::with_capacity(e * ff * h);
        for [_, _, d] in &experts {
            down.extend_from_slice(d);
        }
        [gate, up, down]
    }

    /// The block format each expert is put through, for a bank that rounds.
    pub fn format(&self) -> Option<Format> {
        self.format
    }

    /// Layers held.
    pub fn layers(&self) -> usize {
        self.experts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checkpoint of `layers` layers' FP8 experts (every byte value, or every `finite` one, scales
    /// with low bits set) written to a temporary file, and a bank over it.
    fn bank(
        hidden: usize,
        ff: usize,
        experts: usize,
        layers: usize,
        finite: bool,
    ) -> (ExpertBank, PathBuf) {
        let mut cfg = super::super::QWEN4_TOY;
        (
            cfg.mixer.hidden,
            cfg.expert_ff,
            cfg.experts,
            cfg.mixer.layers,
        ) = (hidden, ff, experts, layers);
        let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut k = 0u32;
        for l in 0..layers {
            for x in 0..experts {
                for (proj, rows, cols) in [
                    ("gate_proj", ff, hidden),
                    ("up_proj", ff, hidden),
                    ("down_proj", hidden, ff),
                ] {
                    let name =
                        format!("model.language_model.layers.{l}.mlp.experts.{x}.{proj}.weight");
                    let values = (0..rows * cols)
                        .map(|i| (i as u32 * 31 + k * 7 + i as u32 / 5) as u8)
                        .map(|b| if finite && b & 0x7f == 0x7f { b ^ 1 } else { b })
                        .collect();
                    let grid = [rows.div_ceil(BLOCK[0]), cols.div_ceil(BLOCK[1])];
                    let scales: Vec<u8> = (0..grid[0] * grid[1])
                        .flat_map(|i| {
                            f32::from_bits(0x3b80_0001 + (i as u32 + k) * 0x0001_3579).to_le_bytes()
                        })
                        .collect();
                    tensors.push((
                        name.clone(),
                        safetensors::Dtype::F8_E4M3,
                        vec![rows, cols],
                        values,
                    ));
                    tensors.push((
                        format!("{name}_scale_inv"),
                        safetensors::Dtype::F32,
                        grid.to_vec(),
                        scales,
                    ));
                    k += 1;
                }
            }
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*d, s.clone(), b).unwrap(),
                )
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "qwen4-experts-test-{}-{hidden}-{ff}-{layers}.safetensors",
            std::process::id()
        ));
        safetensors::serialize_to_file(views, None, &path).unwrap();
        (
            ExpertBank::open(std::slice::from_ref(&path), &cfg).unwrap(),
            path,
        )
    }

    /// A bank that rounds gives a layer's dense matrices of the experts it gives one at a time.
    #[test]
    fn a_rounding_banks_dense_layer_is_its_rounded_experts() {
        let (h, ff, e) = (300, 96, 4);
        let (bank, path) = bank(h, ff, e, 1, true);
        let rounded = bank.rounded(Format::Bfp4).unwrap();
        let [gate, up, down] = rounded.dense(0);
        for x in 0..e {
            let one = rounded.expert(0, x);
            for r in 0..h {
                let at = r * e * ff + x * ff;
                assert_eq!(
                    gate[at..][..ff],
                    one.gate[r * ff..][..ff],
                    "gate {x}, row {r}"
                );
                assert_eq!(up[at..][..ff], one.up[r * ff..][..ff], "up {x}, row {r}");
            }
            assert_eq!(down[x * ff * h..][..ff * h], one.down[..], "down {x}");
        }
        assert_ne!(gate, bank.dense(0)[0], "control: the format rounds");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_fused_dense_layer_is_the_per_expert_one_bit_for_bit() {
        // Ragged blocks both ways (hidden 300 = 2 blocks + 44, ff 96), two layers of 4 experts.
        let (bank, path) = bank(300, 96, 4, 2, false);
        for layer in 0..2 {
            let (fused, by_expert) = (bank.dense(layer), bank.dense_by_expert(layer));
            for (m, (a, b)) in fused.iter().zip(&by_expert).enumerate() {
                assert_eq!(a.len(), b.len(), "layer {layer} matrix {m}");
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "layer {layer} matrix {m}"
                );
            }
        }
        // By blocks that begin and end inside experts, scales and squares.
        for which in 0..3 {
            let source = Projection {
                bank: &bank,
                layer: 1,
                which,
            };
            let whole = &bank.dense_by_expert(1)[which];
            let [rows, cols] = source.shape();
            for (r, c) in [(5..rows - 7, 30..cols - 1), (rows - 40..rows, 0..200)] {
                let mut out = vec![f32::NAN; r.len() * c.len()];
                source.fill(r.clone(), c.clone(), &mut out, c.len());
                for (k, line) in r.zip(out.chunks(c.len())) {
                    let want = &whole[k * cols..][c.clone()];
                    assert!(line
                        .iter()
                        .zip(want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
        drop(bank);
        let _ = std::fs::remove_file(path);
    }
}
