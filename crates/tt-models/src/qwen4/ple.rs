//! Qwen4's hashed n-gram embedding (PLE). The host side is the hash from token ids to table rows
//! ([`NgramHash`]) and the table itself ([`NgramTable`]). The layer that consumes the rows
//! ([`PleLayer`]) is ordinary Burn and runs on the card. The table stays in the memory-mapped
//! checkpoint on the SSD and is never uploaded whole: 160 million rows of 128 FP8 values, 20.5 GB
//! (ADR 0007).
//!
//! A token's lookup reads 16 rows, one per hash head, decodes them to BF16, and concatenates them
//! to 2048 values ([`NgramTable::lookup`]). That is the only host computation the model has. The
//! projections, gates and convolution that consume it run on the card.
//!
//! The hash, from `transformers`' `Qwen4MoeTextNGramEmbedding` (`modeling_qwen4_moe.py` at
//! `08641c5b43aff7e606734299c606e3a62171bc5f`):
//! - **History.** `s_p(t)` is the token `p` places back, or EOS when an EOS lies between it and
//!   `t` (`_shift_right_ignore_eos`). A sequence starts after two EOS ids.
//! - **Mixing.** For order `n` (2 and 3), `mix_n = s_0 m_0 ^ s_1 m_1 ^ ... ^ s_(n-1) m_(n-1)`. Each
//!   multiplier `m_i` is odd and derived from the seed by splitmix64. It is bounded so every
//!   product is below 2^63, so `mix_n` is non-negative and torch's int64 `remainder` is plain `%`.
//! - **Rows.** Head `h` of order `n` reads row `mix_n % P_h + O_h`. `P_h` is the `(h+1)`th prime
//!   that is at least `ngram_vocab_base`, and `O_h` is the sum of the earlier moduli. The table's
//!   rows are those moduli's sum, padded to a multiple of `ngram_pad`.

use std::path::{Path, PathBuf};

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Int, Tensor};

use super::hyper::GroupedNorm;
use super::Qwen4Config;
use crate::fp8::scaled_bf16;
use crate::load::LoadError;

const MASK63: u64 = (1 << 63) - 1;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
/// The seed's stride between PLE layers.
const LAYER_PRIME: u64 = 10007;

fn splitmix64(value: u64) -> u64 {
    let v = value.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// The hash from token ids to n-gram table rows, for one PLE layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHash {
    /// One multiplier for each history position, `ngram` of them.
    multipliers: Vec<u64>,
    /// Each head's modulus and first row: `(ngram - 1) * heads_per_ngram` of each.
    moduli: Vec<u64>,
    offsets: Vec<u64>,
    /// The table's rows, padded.
    rows: u64,
    heads_per_ngram: usize,
    eos: u32,
    vocab: u32,
}

impl NgramHash {
    /// The hash of the `index`th PLE layer (`ple_layer_ids`' position, 0 for Qwen4-35B-A3B's only
    /// one).
    pub fn new(cfg: &Qwen4Config, index: usize) -> Self {
        let vocab = cfg.mixer.vocab as u64;
        let half = (MASK63 / vocab.max(1) / 2).max(1);
        let base = cfg.seed + LAYER_PRIME * index as u64;
        let multipliers = (0..cfg.ngram as u64)
            .map(|i| {
                2 * (splitmix64(base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1))) % half) + 1
            })
            .collect();
        let heads = cfg.ngram_heads();
        let mut moduli = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        // Global head `g` takes the `(g+1)`th prime at or after the base.
        let mut prime = cfg.ngram_vocab_base - 1;
        for _ in 0..index * heads {
            prime = next_prime(prime);
        }
        let mut total = 0;
        for _ in 0..heads {
            prime = next_prime(prime);
            moduli.push(prime);
            offsets.push(total);
            total += prime;
        }
        Self {
            multipliers,
            moduli,
            offsets,
            rows: total.div_ceil(cfg.ngram_pad) * cfg.ngram_pad,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos,
            vocab: cfg.mixer.vocab as u32,
        }
    }

    /// The table's rows, padded.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn heads(&self) -> usize {
        self.moduli.len()
    }

    pub fn moduli(&self) -> &[u64] {
        &self.moduli
    }

    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    pub fn multipliers(&self) -> &[u64] {
        &self.multipliers
    }

    /// The history after `tokens` (a sequence's from its start): its last `ngram - 1`, behind
    /// EOS ids where it is shorter.
    pub fn context_after(&self, tokens: &[u32]) -> NgramContext {
        let n = self.multipliers.len() - 1;
        let mut previous = vec![self.eos; n];
        previous.extend_from_slice(tokens);
        NgramContext {
            previous: previous.split_off(previous.len() - n),
        }
    }

    /// A fresh sequence's history: `ngram - 1` EOS ids.
    pub fn context(&self) -> NgramContext {
        NgramContext {
            previous: vec![self.eos; self.multipliers.len() - 1],
        }
    }

    /// The table rows of `tokens` that follow `context` (`heads()` rows a token, token-major). The
    /// context then ends at the last of `tokens`. A token outside the vocabulary is refused by
    /// name; the hash's products are bounded only for ids below it.
    pub fn ids(&self, context: &mut NgramContext, tokens: &[u32]) -> Vec<u64> {
        let n = self.multipliers.len();
        let mut out = Vec::with_capacity(tokens.len() * self.heads());
        for &token in tokens {
            assert!(
                token < self.vocab,
                "token {token} is outside the {}-token vocabulary",
                self.vocab
            );
            // `shifted[p]`: the token `p` back, EOS once an EOS lies within `p` back.
            let mut shifted = vec![token as u64; n];
            let mut cut = false;
            for p in 1..n {
                let back = context.previous[n - 1 - p];
                cut |= back == self.eos;
                shifted[p] = if cut { self.eos } else { back } as u64;
            }
            let mut mixed = shifted[0] * self.multipliers[0];
            for order in 2..=n {
                mixed ^= shifted[order - 1] * self.multipliers[order - 1];
                let heads = (order - 2) * self.heads_per_ngram..(order - 1) * self.heads_per_ngram;
                out.extend(heads.map(|h| mixed % self.moduli[h] + self.offsets[h]));
            }
            context.previous.rotate_left(1);
            *context.previous.last_mut().unwrap() = token;
        }
        out
    }
}

fn next_prime(after: u64) -> u64 {
    let mut p = after + 1;
    while !is_prime(p) {
        p += 1;
    }
    p
}

/// One sequence's last `ngram - 1` tokens, the hash's history ([`NgramHash::ids`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramContext {
    previous: Vec<u32>,
}

/// The n-gram table, memory-mapped from the checkpoint's shards. It is stored as parts of equal
/// rows (`ngram_embedding.shard_{i}.weight`, F8_E4M3 `[rows, dim]`), which concatenate on rows,
/// plus one per-tensor BF16 `ngram_embedding.weight_scale`.
pub struct NgramTable {
    maps: Vec<memmap2::Mmap>,
    /// The mapped files, for [`NgramRows::probe_evict`].
    files: Vec<PathBuf>,
    /// Each part's file and byte offset in it.
    parts: Vec<(usize, usize)>,
    part_rows: usize,
    dim: usize,
    scale: u16,
}

impl std::fmt::Debug for NgramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NgramTable")
            .field("parts", &self.parts.len())
            .field("part_rows", &self.part_rows)
            .field("dim", &self.dim)
            .field("scale", &format_args!("{:#06x}", self.scale))
            .finish()
    }
}

impl NgramTable {
    /// The table of PLE layer `cfg.ple_layer` in `files`, every part's shape checked against
    /// `hash` (`rows` and `dim = ple_dim / heads`).
    pub fn open(files: &[PathBuf], cfg: &Qwen4Config, hash: &NgramHash) -> Result<Self, LoadError> {
        let prefix = format!(
            "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.",
            cfg.ple_layer
        );
        let dim = cfg.ple_dim / hash.heads();
        let mut maps = Vec::new();
        let mut found: Vec<(usize, usize, usize, usize)> = Vec::new(); // part, file, offset, rows
        let mut scale = None;
        let mut problems = Vec::new();
        for (fi, path) in files.iter().enumerate() {
            let map = map(path)?;
            let tensors = safetensors::SafeTensors::deserialize(&map)
                .map_err(|e| LoadError::Store(format!("{}: {e}", path.display())))?;
            let base = map.as_ptr() as usize;
            for (name, t) in tensors.tensors() {
                let Some(rest) = name.strip_prefix(&prefix) else {
                    continue;
                };
                if rest == "weight_scale" {
                    if t.dtype() == safetensors::Dtype::BF16 && t.shape() == [1] {
                        scale = Some(u16::from_le_bytes([t.data()[0], t.data()[1]]));
                    } else {
                        problems.push(format!(
                            "'{name}' is {:?} {:?}, not BF16 [1]",
                            t.dtype(),
                            t.shape()
                        ));
                    }
                    continue;
                }
                let part = rest
                    .strip_prefix("shard_")
                    .and_then(|r| r.strip_suffix(".weight"))
                    .and_then(|i| i.parse::<usize>().ok());
                match part {
                    Some(i)
                        if t.dtype() == safetensors::Dtype::F8_E4M3
                            && t.shape().len() == 2
                            && t.shape()[1] == dim =>
                    {
                        found.push((i, fi, t.data().as_ptr() as usize - base, t.shape()[0]));
                    }
                    Some(_) => problems.push(format!(
                        "'{name}' is {:?} {:?}, not F8_E4M3 [rows, {dim}]",
                        t.dtype(),
                        t.shape()
                    )),
                    None => problems.push(format!("'{name}' is not part of the n-gram table")),
                }
            }
            maps.push(map);
        }
        found.sort();
        let part_rows = found.first().map_or(0, |f| f.3);
        if found
            .iter()
            .enumerate()
            .any(|(i, f)| f.0 != i || f.3 != part_rows)
        {
            problems.push(format!(
                "the table's parts are not shard_0.. of equal rows: {:?}",
                found.iter().map(|f| (f.0, f.3)).collect::<Vec<_>>()
            ));
        }
        if (found.len() * part_rows) as u64 != hash.rows() {
            problems.push(format!(
                "{} parts of {part_rows} rows, but the hash addresses {} rows",
                found.len(),
                hash.rows()
            ));
        }
        let Some(scale) = scale else {
            problems.push(format!("'{prefix}weight_scale' is missing"));
            return Err(LoadError::Mismatch(problems));
        };
        if !problems.is_empty() {
            return Err(LoadError::Mismatch(problems));
        }
        let table = Self {
            maps,
            files: files.to_vec(),
            parts: found.iter().map(|f| (f.1, f.2)).collect(),
            part_rows,
            dim,
            scale,
        };
        // Rows are read at random: a fault reads its own page, not the readahead window around
        // it (a cold step's 16 rows 4.5 -> 1.3 ms serial, `qwen4_host`, 2026-12-15).
        for &(file, offset) in &table.parts {
            table.maps[file]
                .advise_range(memmap2::Advice::Random, offset, part_rows * dim)
                .map_err(|e| LoadError::Store(format!("{}: {e}", files[file].display())))?;
        }
        Ok(table)
    }

    /// The table's rows.
    pub fn rows(&self) -> u64 {
        (self.parts.len() * self.part_rows) as u64
    }

    /// The table's per-tensor BF16 scale.
    pub fn scale(&self) -> u16 {
        self.scale
    }

    /// Row `id`'s E4M3 bytes.
    pub fn row(&self, id: u64) -> &[u8] {
        assert!(id < self.rows(), "row {id} of {}", self.rows());
        let (part, local) = (id as usize / self.part_rows, id as usize % self.part_rows);
        let (file, offset) = self.parts[part];
        &self.maps[file][offset + local * self.dim..][..self.dim]
    }

    /// The BF16 bits of rows `ids` (from [`NgramHash::ids`]), concatenated in order: `dim` values
    /// a row, each `e4m3 * scale` rounded to BF16 as `transformers`' `FP8Embedding` computes it.
    ///
    /// Every row's read is issued first (`MADV_WILLNEED` starts it without waiting), so rows
    /// not in the page cache come from the SSD together rather than one fault after another: a
    /// cold step's 16 rows ~1.3 ms -> ~0.18 ms, a warm one ~22 -> ~31 us (`qwen4_host`,
    /// 2026-12-15).
    pub fn lookup(&self, ids: &[u64]) -> Vec<u16> {
        for &id in ids {
            assert!(id < self.rows(), "row {id} of {}", self.rows());
            let (part, local) = (id as usize / self.part_rows, id as usize % self.part_rows);
            let (file, offset) = self.parts[part];
            // Advice only: a refusal leaves the read below to fault the row in itself.
            let _ = self.maps[file].advise_range(
                memmap2::Advice::WillNeed,
                offset + local * self.dim,
                self.dim,
            );
        }
        let mut out = Vec::with_capacity(ids.len() * self.dim);
        for &id in ids {
            out.extend(self.row(id).iter().map(|&b| scaled_bf16(b, self.scale)));
        }
        out
    }

    /// The table's pages resident in the page cache, of all its pages (`mincore`).
    fn resident_pages(&self) -> std::io::Result<(usize, usize)> {
        let page = 4096;
        let (mut resident, mut total) = (0, 0);
        for &(file, offset) in &self.parts {
            let map = &self.maps[file];
            let start = offset / page * page;
            let end = offset + self.part_rows * self.dim;
            let pages = (end - start).div_ceil(page);
            let mut v = vec![0u8; pages];
            // SAFETY: `start..end` lies inside the live mapping and `v` has a byte a page.
            let rc = unsafe {
                libc::mincore(
                    map.as_ptr().add(start) as *mut libc::c_void,
                    end - start,
                    v.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(std::io::Error::last_os_error());
            }
            resident += v.iter().filter(|&&b| b & 1 == 1).count();
            total += pages;
        }
        Ok((resident, total))
    }
}

/// Where a model's n-gram rows come from: the checkpoint's table ([`NgramTable`]), or a
/// synthetic one for a model with random weights ([`SyntheticTable`]).
pub trait NgramRows: Send + Sync + std::fmt::Debug {
    /// The BF16 bits of rows `ids`, concatenated in order.
    fn lookup(&self, ids: &[u64]) -> Vec<u16>;

    /// A probe for cold lookups (`TT_PROBE_NGRAM_COLD`): drop the rows from the host's page cache
    /// so the next lookups read the SSD, as a served sequence's new n-grams do. Returns the
    /// table's resident pages before and after, of its pages; nothing for a table stored nowhere.
    fn probe_evict(&self) -> std::io::Result<Option<[usize; 3]>> {
        Ok(None)
    }

    /// Start bringing rows `ids` into the host's page cache and return at once: a prompt's rows,
    /// all known before its first chunk, read while the cards run its chunks, so each chunk's own
    /// lookup finds them there. Nothing for a table stored nowhere.
    fn prefetch(self: std::sync::Arc<Self>, ids: Vec<u64>) {
        let _ = ids;
    }
}

impl NgramRows for NgramTable {
    fn lookup(&self, ids: &[u64]) -> Vec<u16> {
        NgramTable::lookup(self, ids)
    }

    /// In four threads, each a share of the rows (a 56-token prompt's 896 cold rows: 42-62 ms
    /// chunk by chunk on the host, 13-20 ms in four threads, `qwen4_host`, 2026-12-15).
    fn prefetch(self: std::sync::Arc<Self>, ids: Vec<u64>) {
        const THREADS: usize = 4;
        if ids.is_empty() {
            return;
        }
        let per = ids.len().div_ceil(THREADS);
        let ids = std::sync::Arc::new(ids);
        for t in 0..ids.len().div_ceil(per) {
            let (table, ids) = (self.clone(), ids.clone());
            std::thread::spawn(move || {
                let part = &ids[t * per..((t + 1) * per).min(ids.len())];
                std::hint::black_box(table.lookup(part));
            });
        }
    }

    fn probe_evict(&self) -> std::io::Result<Option<[usize; 3]>> {
        use std::os::fd::AsRawFd;
        let (before, total) = self.resident_pages()?;
        let len = self.part_rows * self.dim;
        // Unmap the pages from this process first: the page cache keeps any page a process maps.
        for &(file, offset) in &self.parts {
            // SAFETY: `MADV_DONTNEED` on a read-only file mapping only drops this process's page
            // table entries; the next access faults the same bytes back in from the file.
            unsafe {
                self.maps[file].unchecked_advise_range(
                    memmap2::UncheckedAdvice::DontNeed,
                    offset,
                    len,
                )
            }?;
        }
        for (file, path) in self.files.iter().enumerate() {
            let f = std::fs::File::open(path)?;
            for &(_, offset) in self.parts.iter().filter(|p| p.0 == file) {
                // SAFETY: a valid descriptor and a range inside the file.
                let rc = unsafe {
                    libc::posix_fadvise(
                        f.as_raw_fd(),
                        offset as libc::off_t,
                        len as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    )
                };
                if rc != 0 {
                    return Err(std::io::Error::from_raw_os_error(rc));
                }
            }
        }
        let (after, _) = self.resident_pages()?;
        Ok(Some([before, after, total]))
    }
}

/// A table of any number of rows of `dim` BF16 values, each a function of its row id and
/// `seed`, in `[-1, 1)`: the rows of a model with random weights, stored nowhere.
#[derive(Clone, Copy, Debug)]
pub struct SyntheticTable {
    pub dim: usize,
    pub seed: u64,
}

impl NgramRows for SyntheticTable {
    fn lookup(&self, ids: &[u64]) -> Vec<u16> {
        let mut out = Vec::with_capacity(ids.len() * self.dim);
        for &id in ids {
            for j in 0..self.dim as u64 {
                let r = splitmix64(self.seed ^ id.wrapping_mul(0x1000_0000_01b3).wrapping_add(j));
                let v = (r >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                out.push(tt_isa::tile::fp32_to_bf16_round(v.to_bits()));
            }
        }
        out
    }
}

/// The PLE layer (`Qwen4MoeTextPLELayer`). It turns a token's looked-up rows `e` (`[n, t,
/// ple_dim]`, from [`NgramTable::lookup`]) into an addition to the streams `x` (`[n, t,
/// streams * hidden]`):
/// - `k_s = norm_key(key_proj(e))_s` and `q_s = norm_query(x)_s`, one per stream;
/// - `v = value_proj(e)`, shared by the streams;
/// - `g_s = sum(k_s q_s) / sqrt(hidden)`, then the signed square root `sign(g) sqrt(max(|g|, 1e-6))`;
/// - `u_s = sigmoid(g_s) v`;
/// - the output is `u + silu(conv(norm_conv(u)))`. The convolution is causal, depthwise over
///   `streams * hidden` channels, with `kernel` taps `dilation` (the n-gram order) apart.
///
/// Everything is computed in F32.
#[derive(Module, Debug)]
pub struct PleLayer<B: Backend> {
    pub(crate) key_proj: Linear<B>,
    pub(crate) value_proj: Linear<B>,
    pub(crate) norm_key: GroupedNorm<B>,
    pub(crate) norm_query: GroupedNorm<B>,
    pub(crate) norm_conv: GroupedNorm<B>,
    /// The convolution's taps as the checkpoint stores them, `[channels, 1, kernel]`.
    pub(crate) conv1d: Param<Tensor<B, 3>>,
    streams: usize,
    hidden: usize,
    dilation: usize,
}

impl<B: Backend> PleLayer<B> {
    pub fn new(cfg: &Qwen4Config, device: &B::Device) -> Self {
        let (h, w) = (cfg.mixer.hidden, cfg.streams());
        let linear = |i, o| LinearConfig::new(i, o).with_bias(false).init(device);
        Self {
            key_proj: linear(cfg.ple_dim, w),
            value_proj: linear(cfg.ple_dim, h),
            norm_key: GroupedNorm::new(w, h, cfg.mixer.eps, device),
            norm_query: GroupedNorm::new(w, h, cfg.mixer.eps, device),
            norm_conv: GroupedNorm::new(w, h, cfg.mixer.eps, device),
            conv1d: Param::from_tensor(Tensor::random(
                [w, 1, cfg.ple_conv_kernel],
                Distribution::Normal(0.0, 0.1),
                device,
            )),
            streams: cfg.hc_count,
            hidden: h,
            dilation: cfg.ngram,
        }
    }

    /// The inputs the convolution carries between calls: `(kernel - 1) * dilation`.
    pub fn past(&self) -> usize {
        (self.conv1d.dims()[2] - 1) * self.dilation
    }

    /// A fresh sequence's convolution state, `[n, past, streams * hidden]` zeros in F32.
    pub fn state(&self, n: usize, device: &B::Device) -> Tensor<B, 3> {
        Tensor::zeros([n, self.past(), self.streams * self.hidden], device)
    }

    /// The addition to the streams `x` for the rows `rows`. `state` holds the convolution's last
    /// [`Self::past`] inputs, and is advanced past these tokens: to the last `past` of `[state,
    /// x]`'s convolution inputs, or with `ending` to those rows of them (a padded chunk's, which
    /// end at its prompt's last token).
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        rows: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        ending: Option<Tensor<B, 1, Int>>,
    ) -> Tensor<B, 3> {
        let [n, t, width] = x.dims();
        let (s, h) = (self.streams, self.hidden);
        let rows = rows.cast(DType::F32);
        let key = self
            .norm_key
            .forward(self.key_proj.forward(rows.clone()))
            .reshape([n, t, s, h]);
        let value = self.value_proj.forward(rows);
        let query = self.norm_query.forward(x).reshape([n, t, s, h]);
        let g = (key * query).sum_dim(3).div_scalar((h as f64).sqrt());
        let g = g.clone().abs().clamp_min(1e-6).sqrt() * g.sign();
        let gated = (sigmoid(g) * value.unsqueeze_dim::<4>(2)).reshape([n, t, width]);
        let normed = self.norm_conv.forward(gated.clone());
        gated + self.convolve(normed, state, ending)
    }

    /// `silu` of the causal dilated depthwise convolution of `x` after `state`'s inputs:
    /// `out[i] = sum_j taps[j] [state, x][i + j dilation]`.
    fn convolve(
        &self,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        ending: Option<Tensor<B, 1, Int>>,
    ) -> Tensor<B, 3> {
        let [n, t, c] = x.dims();
        let past = self.past();
        let kernel = self.conv1d.dims()[2];
        let taps = self
            .conv1d
            .val()
            .cast(DType::F32)
            .reshape([c, kernel])
            .transpose()
            .unsqueeze::<3>();
        let padded = crate::short_conv::window(&state.clone().cast(DType::F32), x);
        let tap = |j: usize| taps.clone().slice([0..1, j..j + 1, 0..c]);
        let at = |j: usize| {
            padded
                .clone()
                .slice([0..n, j * self.dilation..j * self.dilation + t, 0..c])
        };
        let mut out = at(0) * tap(0);
        for j in 1..kernel {
            out = out + at(j) * tap(j);
        }
        let y = silu(out);
        // The next state after the window's last reader: in place on the card where it can be.
        match ending {
            Some(rows) => *state = padded.select(1, rows),
            None => {
                debug_assert_eq!(state.dims()[1], past);
                crate::short_conv::advance(state, &padded, t)
            }
        }
        y
    }
}

fn map(path: &Path) -> Result<memmap2::Mmap, LoadError> {
    if !path.exists() {
        return Err(LoadError::NotFetched(path.to_path_buf()));
    }
    let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
    // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
    unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::super::QWEN4_35B_A3B;
    use super::*;

    #[test]
    fn splitmix64_matches_its_reference_values() {
        // splitmix64's published sequence from state 0: the first outputs of `next()`, which adds
        // the gamma first, as this function does.
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(SPLITMIX_GAMMA), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn the_moduli_are_the_sixteen_primes_from_ten_million_and_fill_the_padded_table() {
        let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
        assert_eq!(hash.heads(), 16);
        assert_eq!(&hash.moduli()[..3], &[10_000_019, 10_000_079, 10_000_103]);
        assert_eq!(hash.moduli()[15], 10_000_339);
        assert!(hash.moduli().iter().all(|&p| is_prime(p)));
        assert_eq!(hash.offsets()[1], 10_000_019);
        let sum: u64 = hash.moduli().iter().sum();
        assert_eq!(sum, 160_003_086);
        // The checkpoint's 128 parts of 1,250,028 rows.
        assert_eq!(hash.rows(), 128 * 1_250_028);
    }

    #[test]
    fn every_product_stays_below_2_63() {
        let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
        let top = QWEN4_35B_A3B.mixer.vocab as u64 - 1;
        for &m in hash.multipliers() {
            assert!(m % 2 == 1);
            assert!(top.checked_mul(m).is_some_and(|p| p <= MASK63));
        }
    }

    #[test]
    fn an_eos_cuts_the_history() {
        let cfg = QWEN4_35B_A3B;
        let hash = NgramHash::new(&cfg, 0);
        let eos = cfg.eos;
        let row = |history: [u32; 3]| {
            let mut c = hash.context();
            c.previous = history[..2].to_vec();
            hash.ids(&mut c, &history[2..])
        };
        // Behind an EOS, the order-3 context is EOS, whatever lies before it.
        assert_eq!(row([7, eos, 9]), row([8, eos, 9]));
        // Without one, it is the token.
        assert_ne!(row([7, 5, 9]), row([8, 5, 9]));
        // A fresh context is two EOS ids: the first token of a sequence after an EOS hashes as a
        // sequence's first.
        let mut fresh = hash.context();
        assert_eq!(hash.ids(&mut fresh, &[9]), row([eos, eos, 9]));
        assert_eq!(row([7, eos, 9]), row([eos, eos, 9]));
    }

    #[test]
    fn the_context_carries_across_calls() {
        let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
        let tokens = [11, 22, 33, 44, 55];
        let whole = hash.ids(&mut hash.context(), &tokens);
        let mut c = hash.context();
        let mut parts = hash.ids(&mut c, &tokens[..2]);
        parts.extend(hash.ids(&mut c, &tokens[2..3]));
        parts.extend(hash.ids(&mut c, &tokens[3..]));
        assert_eq!(whole, parts);
        assert!(whole.iter().all(|&id| id < hash.rows()));
        // Each head lands in its own range.
        for (i, &id) in whole.iter().enumerate() {
            let h = i % hash.heads();
            assert!(id >= hash.offsets()[h] && id < hash.offsets()[h] + hash.moduli()[h]);
        }
    }

    /// The layer against its formula in f64, and a prompt split into calls equal to it whole.
    #[test]
    fn the_ple_layer_is_its_formula_and_carries_its_convolution() {
        use burn_flex::{Flex, FlexDevice};
        let dev = FlexDevice;
        let mut cfg = QWEN4_35B_A3B;
        cfg.mixer.hidden = 4;
        cfg.hc_count = 2;
        cfg.ple_dim = 6;
        let mut layer = PleLayer::<Flex>::new(&cfg, &dev);
        let rand = |shape: [usize; 2], sd| {
            Tensor::<Flex, 2>::random(shape, Distribution::Normal(0.0, sd), &dev)
        };
        layer.key_proj.weight = Param::from_tensor(rand([6, 8], 0.5));
        layer.value_proj.weight = Param::from_tensor(rand([6, 4], 0.5));
        for norm in [
            &mut layer.norm_key,
            &mut layer.norm_query,
            &mut layer.norm_conv,
        ] {
            norm.weight =
                Param::from_tensor(Tensor::random([8], Distribution::Normal(0.0, 0.2), &dev));
        }
        let t = 11; // past the convolution's reach (9)
        let x = Tensor::<Flex, 3>::random([1, t, 8], Distribution::Normal(0.0, 1.0), &dev);
        let e = Tensor::<Flex, 3>::random([1, t, 6], Distribution::Normal(0.0, 1.0), &dev);

        let mut state = layer.state(1, &dev);
        let whole = layer.forward(x.clone(), e.clone(), &mut state, None);
        let mut split_state = layer.state(1, &dev);
        let mut parts = Vec::new();
        for (a, b) in [(0, 1), (1, 5), (5, 6), (6, t)] {
            parts.push(layer.forward(
                x.clone().slice([0..1, a..b, 0..8]),
                e.clone().slice([0..1, a..b, 0..6]),
                &mut split_state,
                None,
            ));
        }
        let flat = |v: Tensor<Flex, 3>| v.into_data().to_vec::<f32>().unwrap();
        let split = flat(Tensor::cat(parts, 1));
        let whole = flat(whole);
        for (a, b) in whole.iter().zip(&split) {
            assert!((a - b).abs() <= 1e-6 * (1.0 + a.abs()), "{a} vs {b}");
        }
        assert_eq!(flat(state), flat(split_state));

        // The formula, in f64.
        let f = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
        let (xv, ev) = (f(flat(x)), f(flat(e)));
        let wk = f(layer
            .key_proj
            .weight
            .val()
            .into_data()
            .to_vec::<f32>()
            .unwrap());
        let wv = f(layer
            .value_proj
            .weight
            .val()
            .into_data()
            .to_vec::<f32>()
            .unwrap());
        let gn = |n: &GroupedNorm<Flex>| f(n.weight.val().into_data().to_vec::<f32>().unwrap());
        let (gk, gq, gc) = (
            gn(&layer.norm_key),
            gn(&layer.norm_query),
            gn(&layer.norm_conv),
        );
        let taps = f(layer.conv1d.val().into_data().to_vec::<f32>().unwrap()); // [8, 1, 4]
        let norm = |v: &[f64], g: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; 8];
            for st in 0..2 {
                let p = &v[st * 4..][..4];
                let r = (p.iter().map(|a| a * a).sum::<f64>() / 4.0 + 1e-6).sqrt();
                for i in 0..4 {
                    out[st * 4 + i] = p[i] / r * (1.0 + g[st * 4 + i]);
                }
            }
            out
        };
        let mm = |v: &[f64], m: &[f64], o: usize| -> Vec<f64> {
            (0..o)
                .map(|j| (0..v.len()).map(|i| v[i] * m[i * o + j]).sum())
                .collect()
        };
        let sig = |a: f64| 1.0 / (1.0 + (-a).exp());
        let mut us = Vec::new();
        let mut normed = Vec::new();
        for tok in 0..t {
            let row = &ev[tok * 6..][..6];
            let k = norm(&mm(row, &wk, 8), &gk);
            let v = mm(row, &wv, 4);
            let q = norm(&xv[tok * 8..][..8], &gq);
            let mut u = vec![0.0; 8];
            for st in 0..2 {
                let g: f64 = (0..4).map(|i| k[st * 4 + i] * q[st * 4 + i]).sum::<f64>() / 2.0;
                let g = g.abs().max(1e-6).sqrt() * g.signum();
                for i in 0..4 {
                    u[st * 4 + i] = sig(g) * v[i];
                }
            }
            normed.push(norm(&u, &gc));
            us.push(u);
        }
        for tok in 0..t {
            for c in 0..8 {
                let mut acc = 0.0;
                for j in 0..4 {
                    // Input `tok - (3 - j) * 3`, zero before the sequence.
                    let back = (3 - j) * 3;
                    if tok >= back {
                        acc += taps[c * 4 + j] * normed[tok - back][c];
                    }
                }
                let want = us[tok][c] + acc * sig(acc);
                let got = whole[tok * 8 + c] as f64;
                assert!(
                    (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "{tok} {c}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "outside the")]
    fn a_token_outside_the_vocabulary_is_refused() {
        let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
        hash.ids(&mut hash.context(), &[248_320]);
    }
}
