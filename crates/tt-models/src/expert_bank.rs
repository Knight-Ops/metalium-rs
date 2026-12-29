//! A checkpoint's routed experts, for any model: left packed in the memory-mapped file, and dequantised
//! when they are needed.
//!
//! [`PackedExperts`] is what a checkpoint's format gives: any block of any expert's matrix. The rest is
//! here: [`ExpertBank::expert`], an expert a token is routed to, the most recent kept;
//! [`ExpertBank::dense`], a layer's experts side by side as the card multiplies them; and
//! [`ExpertBank::source`], the same read by the block, for a store that packs its tiles straight from
//! the file.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use burn_tt::storage::RowSource;

use crate::fp8::whole;
use crate::moe::ExpertWeights;
use crate::quant::{bfp_round_trip, Format};

/// One of an expert's three matrices, each `[in, out]`: `gate` and `up` `[hidden, ff]`, `down`
/// `[ff, hidden]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

impl ExpertProj {
    pub const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    /// The dimension a layer's experts lie along in its dense matrix: `gate` and `up`'s columns,
    /// `down`'s rows.
    pub fn experts_along(self) -> usize {
        match self {
            Self::Gate | Self::Up => 1,
            Self::Down => 0,
        }
    }
}

/// Matrix `proj` of expert `expert` of layer `layer`, as the model counts its layers.
#[derive(Clone, Copy, Debug)]
pub struct ExpertMatrix {
    pub layer: usize,
    pub expert: usize,
    pub proj: ExpertProj,
}

/// How a checkpoint packs its experts.
pub trait PackedExperts: Send + Sync {
    /// `[hidden, ff]` of every expert.
    fn size(&self) -> [usize; 2];

    /// Layers held.
    fn layers(&self) -> usize;

    /// Experts a layer.
    fn experts(&self) -> usize;

    /// Rows `rows` by columns `cols` of `matrix`, dequantised: row `r` written from
    /// `out[(r - rows.start) * stride]` on.
    fn fill(
        &self,
        matrix: ExpertMatrix,
        rows: Range<usize>,
        cols: Range<usize>,
        out: &mut [f32],
        stride: usize,
    );
}

/// The dequantised experts kept, by `(layer, expert)`, and the order they were made in.
type Kept = (
    HashMap<(usize, usize), Arc<ExpertWeights>>,
    VecDeque<(usize, usize)>,
);

/// The experts of a checkpoint's layers, packed as `F` has them, each dequantised when asked for. With
/// [`Self::rounded`] each is also put through a block floating-point format as the card holds it.
pub struct ExpertBank<F> {
    packed: Arc<F>,
    format: Option<Format>,
    kept: Mutex<Kept>,
    capacity: usize,
}

impl<F: PackedExperts> std::fmt::Debug for ExpertBank<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertBank")
            .field("layers", &self.packed.layers())
            .field("experts", &self.packed.experts())
            .field("format", &self.format)
            .finish()
    }
}

impl<F: PackedExperts> ExpertBank<F> {
    /// The experts of `packed`, the last `capacity` made kept in F32.
    pub(crate) fn new(packed: F, capacity: usize) -> Self {
        Self {
            packed: Arc::new(packed),
            format: None,
            kept: Mutex::default(),
            capacity,
        }
    }

    /// The same experts put through `format` (a block floating-point format) as they are read, as the
    /// card holds them: 16 consecutive columns of `gate` and `up` (`[hidden, ff]`, the card's
    /// `[hidden, experts ff]` rows) and of `down` (`[ff, hidden]`) share an exponent. The host
    /// reference of a model whose experts the card stores so.
    pub fn rounded(&self, format: Format) -> Self {
        let ff = self.packed.size()[1];
        assert!(
            format.bfp_width().is_some() && ff % 16 == 0,
            "experts of {ff} columns in {format:?}: not whole blocks of a block format"
        );
        Self {
            packed: self.packed.clone(),
            format: Some(format),
            kept: Mutex::default(),
            capacity: self.capacity,
        }
    }

    #[cfg(test)]
    pub(crate) fn packed(&self) -> &F {
        &self.packed
    }

    /// The format each expert is put through, for a bank that rounds.
    pub fn format(&self) -> Option<Format> {
        self.format
    }

    /// Layers held.
    pub fn layers(&self) -> usize {
        self.packed.layers()
    }

    /// Expert `expert` of layer `layer`, kept or dequantised.
    pub fn expert(&self, layer: usize, expert: usize) -> Arc<ExpertWeights> {
        let key = (layer, expert);
        if let Some(hit) = self.kept.lock().unwrap().0.get(&key) {
            return hit.clone();
        }
        let [gate, up, down] = self.matrices(layer, expert..expert + 1);
        let made = Arc::new(ExpertWeights { gate, up, down });
        let mut kept = self.kept.lock().unwrap();
        let (experts, order) = &mut *kept;
        if experts.insert(key, made.clone()).is_none() {
            order.push_back(key);
        }
        while order.len() > self.capacity {
            if let Some(oldest) = order.pop_front() {
                experts.remove(&oldest);
            }
        }
        made
    }

    /// Layer `layer`'s experts `range` as three dense matrices, row-major: `gate` and `up` `[hidden,
    /// n ff]` (the range's expert `e` in columns `e ff..`) and `down` `[n ff, hidden]`. Dequantised in
    /// parallel, each value straight into its place, and not kept.
    pub fn dense(&self, layer: usize, range: Range<usize>) -> [Vec<f32>; 3] {
        let [hidden, ff] = self.packed.size();
        let span = burn_tt::startup::span(burn_tt::startup::Stage::Decode);
        span.bytes((3 * hidden * range.len() * ff * size_of::<f32>()) as u64);
        self.matrices(layer, range)
    }

    fn matrices(&self, layer: usize, range: Range<usize>) -> [Vec<f32>; 3] {
        ExpertProj::ALL.map(|proj| {
            let source = self.packed_source(layer, range.clone(), proj);
            let values = whole(&source);
            match self.format {
                Some(format) => bfp_round_trip(&values, source.shape()[1], format),
                None => values,
            }
        })
    }

    /// Matrix `proj` of [`Self::dense`], dequantised by the block as it is asked for: what the card's
    /// tiles are packed from. `None` of a bank that rounds, whose values are not the file's.
    pub fn source(
        &self,
        layer: usize,
        range: Range<usize>,
        proj: ExpertProj,
    ) -> Option<Projection<F>> {
        (self.format.is_none()).then(|| self.packed_source(layer, range, proj))
    }

    fn packed_source(&self, layer: usize, range: Range<usize>, proj: ExpertProj) -> Projection<F> {
        Projection {
            packed: self.packed.clone(),
            layer,
            range,
            proj,
        }
    }
}

/// One of a layer's three dense matrices, read from the mapped file ([`ExpertBank::source`]).
pub struct Projection<F> {
    packed: Arc<F>,
    layer: usize,
    range: Range<usize>,
    proj: ExpertProj,
}

impl<F: PackedExperts> RowSource for Projection<F> {
    fn shape(&self) -> [usize; 2] {
        let [hidden, ff] = self.packed.size();
        let wide = self.range.len() * ff;
        match self.proj {
            ExpertProj::Gate | ExpertProj::Up => [hidden, wide],
            ExpertProj::Down => [wide, hidden],
        }
    }

    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize) {
        let ff = self.packed.size()[1];
        let by_column = self.proj.experts_along() == 1;
        let along = if by_column { &cols } else { &rows }.clone();
        let mut at = along.start;
        while at < along.end {
            let nth = at / ff;
            let until = ((nth + 1) * ff).min(along.end);
            let own = at - nth * ff..until - nth * ff;
            let matrix = ExpertMatrix {
                layer: self.layer,
                expert: self.range.start + nth,
                proj: self.proj,
            };
            let (rows, cols, to) = match by_column {
                true => (rows.clone(), own, at - along.start),
                false => (own, cols.clone(), (at - along.start) * stride),
            };
            self.packed.fill(matrix, rows, cols, &mut out[to..], stride);
            at = until;
        }
    }
}

/// Checks that experts `range` of layer `layer` are `one`'s bit for bit, `one` dequantising an expert by
/// itself: read whole, one at a time, side by side, and by blocks that begin and end inside experts.
#[cfg(test)]
pub(crate) fn assert_reads<F: PackedExperts>(
    bank: &ExpertBank<F>,
    layer: usize,
    range: Range<usize>,
    one: &dyn Fn(ExpertMatrix) -> Vec<f32>,
) {
    let [hidden, ff] = bank.packed.size();
    let wide = range.len() * ff;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let dense = bank.dense(layer, range.clone());
    for (proj, dense) in ExpertProj::ALL.into_iter().zip(&dense) {
        let what = format!("layer {layer}, experts {range:?}, {proj:?}");
        let (rows, cols) = match proj {
            ExpertProj::Down => (wide, hidden),
            _ => (hidden, wide),
        };
        let mut want = vec![0f32; rows * cols];
        for (nth, expert) in range.clone().enumerate() {
            let matrix = ExpertMatrix {
                layer,
                expert,
                proj,
            };
            let own = one(matrix);
            let held = bank.expert(layer, expert);
            let held = match proj {
                ExpertProj::Gate => &held.gate,
                ExpertProj::Up => &held.up,
                ExpertProj::Down => &held.down,
            };
            assert!(bits(held) == bits(&own), "{what}: expert {expert}");
            if proj == ExpertProj::Down {
                want[nth * ff * hidden..][..ff * hidden].copy_from_slice(&own);
            } else {
                for (row, own) in own.chunks(ff).enumerate() {
                    want[row * wide + nth * ff..][..ff].copy_from_slice(own);
                }
            }
        }
        assert!(bits(dense) == bits(&want), "{what}");
        let source = bank.source(layer, range.clone(), proj).unwrap();
        assert_eq!(source.shape(), [rows, cols], "{what}");
        for (r, c) in [
            (5..rows - 7, 30..cols - 1),
            (rows - 40..rows, 0..cols.min(200)),
        ] {
            let mut got = vec![f32::NAN; r.len() * c.len()];
            source.fill(r.clone(), c.clone(), &mut got, c.len());
            for (row, got) in r.zip(got.chunks(c.len())) {
                let want = &want[row * cols..][c.clone()];
                assert!(bits(got) == bits(want), "{what}: row {row} of {c:?}");
            }
        }
    }
}
