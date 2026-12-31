//! The experts as the checkpoint packs them ([`CheckpointExperts`]), and their bank.

use std::ops::Range;
use std::path::Path;

use super::config::InklingConfig;
use crate::expert_bank::{ExpertMatrix, ExpertProj, PackedExperts};
use crate::load::{LoadError, MappedFile};

/// The experts of every layer, each dequantised when asked for (`transformers`'
/// `Inkling2LoopDequantizeExperts`, value for value).
pub type ExpertBank = crate::expert_bank::ExpertBank<CheckpointExperts>;

/// Where a packed expert tensor lies in the file: `[experts, rows, ...]`.
#[derive(Clone, Debug)]
pub(super) enum Packed {
    /// NVFP4: two E2M1 codes a byte (the even element in the low nibble), an E4M3 scale a 16
    /// values, and a factor an expert, `amax / denominator`.
    Nvfp4 {
        codes: usize,
        scales: usize,
        factor: Vec<f32>,
    },
    /// MXFP8: E4M3 values, an E8M0 scale (`2^(s - 127)`) a 32.
    Mxfp8 { values: usize, scales: usize },
}

#[derive(Clone, Debug)]
pub(super) struct PackedLayer {
    /// `[experts, 2 expert_ff, hidden]`, the gate and up rows interleaved (`g0, u0, g1, ...`).
    pub(super) w13: Packed,
    /// `[experts, hidden, expert_ff]`.
    pub(super) w2: Packed,
}

/// The E2M1 values of the 16 codes.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// An E8M0 byte's power of two, `2^(s - 127)`, for the exponents a checkpoint's scales use: the
/// subnormal `2^-127` and the NaN 255 are refused rather than guessed.
pub(super) fn e8m0(s: u8) -> f32 {
    assert!(
        (1..255).contains(&s),
        "an MXFP8 scale of {s}: not a normal power of two"
    );
    f32::from_bits(u32::from(s) << 23)
}

/// The experts packed in the memory-mapped file.
pub struct CheckpointExperts {
    pub(super) file: MappedFile,
    pub(super) layers: Vec<PackedLayer>,
    pub(super) hidden: usize,
    pub(super) ff: usize,
    pub(super) experts: usize,
}

/// Finds the packed experts' tensors in the file, recording what does not match.
struct Lookup<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    file: &'a MappedFile,
    problems: Vec<String>,
}

impl Lookup<'_> {
    /// The offset of `name` in the file, if it is a `dtype` tensor of `shape`.
    fn at(&mut self, name: &str, dtype: safetensors::Dtype, shape: &[usize]) -> Option<usize> {
        match self.tensors.tensor(name) {
            Ok(t) if t.dtype() == dtype && t.shape() == shape => Some(self.file.offset(&t)),
            Ok(t) => {
                self.problems.push(format!(
                    "'{name}' is {:?} {:?}, not {dtype:?} {shape:?}",
                    t.dtype(),
                    t.shape()
                ));
                None
            }
            Err(err) => {
                self.problems.push(format!("'{name}': {err}"));
                None
            }
        }
    }

    /// The F32 values of `name`, a `[len]` tensor.
    fn floats(&mut self, name: &str, len: usize) -> Option<Vec<f32>> {
        self.at(name, safetensors::Dtype::F32, &[len])?;
        let t = self.tensors.tensor(name).ok()?;
        Some(
            t.data()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        )
    }

    /// Expert tensor `w` of the layer whose names start `prefix`, `[experts, rows, cols]` as values:
    /// NVFP4 (`nv`) or MXFP8.
    fn packed(
        &mut self,
        prefix: &str,
        w: &str,
        nv: bool,
        [e, rows, cols]: [usize; 3],
    ) -> Option<Packed> {
        let name = format!("{prefix}{w}");
        if nv {
            let codes = self.at(&name, safetensors::Dtype::U8, &[e, rows, cols / 2]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::F8_E4M3,
                &[e, rows, cols / 16],
            );
            let amax = self.floats(&format!("{name}_amax"), e);
            let denom = self.floats(&format!("{name}_outer_scale_denominator"), 1);
            let denom = denom?[0];
            Some(Packed::Nvfp4 {
                codes: codes?,
                scales: scales?,
                // `amax.float() / denominator.float()`, as the reference divides.
                factor: amax?.iter().map(|a| a / denom).collect(),
            })
        } else {
            let values = self.at(&name, safetensors::Dtype::F8_E4M3, &[e, rows, cols]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::U8,
                &[e, rows, cols / 32],
            );
            Some(Packed::Mxfp8 {
                values: values?,
                scales: scales?,
            })
        }
    }
}

impl ExpertBank {
    /// The experts of `cfg.layers` layers in the checkpoint at `path`, every shape checked.
    pub fn open(path: &Path, cfg: &InklingConfig) -> Result<Self, LoadError> {
        let file = MappedFile::open(path)?;
        let tensors = file.tensors()?;
        let (e, h, ff) = (cfg.experts, cfg.hidden, cfg.expert_ff);
        let mut find = Lookup {
            tensors: &tensors,
            file: &file,
            problems: Vec::new(),
        };
        let mut layers = Vec::new();
        for layer in 0..cfg.layers {
            let p = format!("model.llm.layers.{layer}.mlp.experts.");
            let nv = tensors.tensor(&format!("{p}w13_weight_amax")).is_ok();
            let w13 = find.packed(&p, "w13_weight", nv, [e, 2 * ff, h]);
            let w2 = find.packed(&p, "w2_weight", nv, [e, h, ff]);
            match (w13, w2) {
                (Some(w13), Some(w2)) => layers.push(PackedLayer { w13, w2 }),
                _ => find
                    .problems
                    .push(format!("layer {layer}'s experts are incomplete")),
            }
        }
        let problems = find.problems;
        if !problems.is_empty() {
            return Err(LoadError::Mismatch(problems));
        }
        let packed = CheckpointExperts {
            file,
            layers,
            hidden: h,
            ff,
            experts: e,
        };
        // 128 experts of 32 MB (F32): 4 GB, a token's top 8 at sixteen layers.
        Ok(Self::new(packed, 128))
    }
}

impl CheckpointExperts {
    /// Value `i` (row-major) of `w`'s `rows x cols` matrix of expert `expert`, dequantised.
    fn reader<'a>(
        &'a self,
        w: &'a Packed,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> impl Fn(usize) -> f32 + 'a {
        let bytes = &self.file[..];
        let e4m3 = crate::fp8::e4m3_looked_up;
        let (a, b, factor, nvfp4) = match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => (
                &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2],
                &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16],
                factor[expert],
                true,
            ),
            Packed::Mxfp8 { values, scales } => (
                &bytes[values + expert * rows * cols..][..rows * cols],
                &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32],
                1.0,
                false,
            ),
        };
        move |i| {
            if nvfp4 {
                let pair = a[i / 2];
                let code = if i % 2 == 0 { pair & 0xf } else { pair >> 4 };
                (E2M1[code as usize] * e4m3(b[i / 16])) * factor
            } else {
                e4m3(a[i]) * e8m0(b[i / 32])
            }
        }
    }

    /// `matrix` made whole and then put in order, as the reference does: the oracle of [`Self::fill`].
    #[cfg(test)]
    pub(super) fn by_expert(&self, matrix: ExpertMatrix) -> Vec<f32> {
        let (h, ff) = (self.hidden, self.ff);
        let packed = &self.layers[matrix.layer];
        let transposed = |w: Vec<f32>, rows: usize| -> Vec<f32> {
            let cols = w.len() / rows;
            (0..w.len())
                .map(|i| w[i % rows * cols + i / rows])
                .collect()
        };
        // w13: `[2 ff, h]`, gate row `f` at `2 f`, up row `f` at `2 f + 1` (`Interleave(dim=1)`).
        let interleaved = |nth: usize| {
            let w13 = self.rows(&packed.w13, matrix.expert, 2 * ff, h);
            let own: Vec<f32> = (w13.chunks(h).skip(nth).step_by(2).flatten().copied()).collect();
            transposed(own, ff)
        };
        match matrix.proj {
            ExpertProj::Gate => interleaved(0),
            ExpertProj::Up => interleaved(1),
            ExpertProj::Down => transposed(self.rows(&packed.w2, matrix.expert, h, ff), h),
        }
    }

    #[cfg(test)]
    /// The dequantised rows of `w` (`rows x cols` of expert `expert`), PyTorch's `[out, in]`.
    fn rows(&self, w: &Packed, expert: usize, rows: usize, cols: usize) -> Vec<f32> {
        let bytes = &self.file[..];
        let mut out = vec![0f32; rows * cols];
        match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => {
                let codes = &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2];
                let scales = &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16];
                let factor = factor[expert];
                for (i, (dst, pair)) in out.chunks_mut(2).zip(codes).enumerate() {
                    let scale = crate::fp8::e4m3(scales[i * 2 / 16]);
                    dst[0] = (E2M1[(pair & 0xf) as usize] * scale) * factor;
                    dst[1] = (E2M1[(pair >> 4) as usize] * scale) * factor;
                }
            }
            Packed::Mxfp8 { values, scales } => {
                let values = &bytes[values + expert * rows * cols..][..rows * cols];
                let scales = &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32];
                for (i, (dst, &v)) in out.iter_mut().zip(values).enumerate() {
                    *dst = crate::fp8::e4m3(v) * e8m0(scales[i / 32]);
                }
            }
        }
        out
    }
}

impl PackedExperts for CheckpointExperts {
    fn size(&self) -> [usize; 2] {
        [self.hidden, self.ff]
    }

    fn layers(&self) -> usize {
        self.layers.len()
    }

    fn experts(&self) -> usize {
        self.experts
    }

    fn fill(
        &self,
        matrix: ExpertMatrix,
        rows: Range<usize>,
        cols: Range<usize>,
        out: &mut [f32],
        stride: usize,
    ) {
        let (h, ff) = (self.hidden, self.ff);
        let packed = &self.layers[matrix.layer];
        let nth = match matrix.proj {
            ExpertProj::Gate => 0,
            ExpertProj::Up => 1,
            ExpertProj::Down => {
                // w2 is `[h, ff]`: its columns are the block's rows.
                let w2 = self.reader(&packed.w2, matrix.expert, h, ff);
                for (k, c) in cols.enumerate() {
                    for row in rows.clone() {
                        out[(row - rows.start) * stride + k] = w2(c * ff + row);
                    }
                }
                return;
            }
        };
        // w13 is `[2 ff, h]`, gate's row `f` at `2 f` and up's at `2 f + 1`.
        let w13 = self.reader(&packed.w13, matrix.expert, 2 * ff, h);
        for (k, f) in cols.enumerate() {
            let row = (2 * f + nth) * h;
            for (r, c) in rows.clone().enumerate() {
                out[r * stride + k] = w13(row + c);
            }
        }
    }
}
