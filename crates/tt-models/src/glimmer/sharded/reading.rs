//! Texts read whole and kept a layer at a time, so that a changed matrix is judged by the layers from
//! its own on: what a quantizer asks of a model that only the cards hold.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};

use super::{ShardedCache, ShardedGlimmer, Storage, Stream, Weights, BOUNDED_ROWS};

/// What every text of as many tokens is read by, each from position 0.
pub struct Reader<B: Backend> {
    cache: ShardedCache<B>,
    passes: Vec<super::Pass<B>>,
    tokens: usize,
}

/// A text before some layer: each shard's stream.
pub struct Reading<B: Backend> {
    streams: Vec<Stream<B>>,
    layer: usize,
}

impl<B: Backend> Clone for Reading<B> {
    fn clone(&self) -> Self {
        let streams = self.streams.iter().map(|s| Stream {
            x: s.x.clone(),
            normed: s.normed.clone(),
        });
        Self {
            streams: streams.collect(),
            layer: self.layer,
        }
    }
}

/// Logits that others are compared with, each shard's columns on it.
pub struct Likeness<B: Backend> {
    /// Each row less its mean, which no measure here sees: sums of squares then keep their digits.
    logits: Vec<Tensor<B, 2>>,
    means: Vec<Tensor<B, 2>>,
    /// Their exponentials, and each row's sum over the shards.
    weights: Vec<Tensor<B, 2>>,
    sums: Vec<f64>,
    /// Each row's sum (what rounding the mean left) and its sum of squares.
    moments: [Vec<f64>; 2],
    best: Vec<usize>,
    vocab: usize,
}

/// How one row of logits is like another ([`Likeness::compare`]).
#[derive(Clone, Copy, Debug)]
pub struct Like {
    /// The Kullback-Leibler divergence, in nats.
    pub kl: f64,
    /// The logits' correlation.
    pub pcc: f64,
    /// Whether the likeliest token is the same.
    pub top1: bool,
}

/// Each row's sum over every shard.
fn summed<B: Backend>(parts: impl Iterator<Item = Tensor<B, 2>>) -> Vec<f64> {
    let parts = parts.map(|p| p.sum_dim(1).into_data().convert::<f32>());
    let parts: Vec<Vec<f32>> = parts.map(|p| p.to_vec().expect("F32")).collect();
    (0..parts[0].len())
        .map(|row| parts.iter().map(|p| p[row] as f64).sum())
        .collect()
}

/// Each row's first largest column, the shards' side by side.
fn best<B: Backend>(parts: &[Tensor<B, 2>]) -> Vec<usize> {
    let mut before = 0;
    let mut out: Vec<(f32, usize)> = Vec::new();
    for p in parts {
        let values = p.clone().max_dim(1).into_data().convert::<f32>();
        let at = p.clone().argmax(1).into_data().convert::<i32>();
        let (values, at) = (values.to_vec::<f32>(), at.to_vec::<i32>());
        let here = values.expect("F32").into_iter().zip(at.expect("I32"));
        let here = here.map(|(v, i)| (v, before + i as usize));
        out = match out.is_empty() {
            true => here.collect(),
            false => (out.into_iter().zip(here))
                .map(|(a, b)| if b.0 > a.0 { b } else { a })
                .collect(),
        };
        before += p.dims()[1];
    }
    out.into_iter().map(|b| b.1).collect()
}

impl<B: Backend> Likeness<B> {
    pub fn new(logits: Vec<Tensor<B, 2>>) -> Self {
        let vocab = logits.iter().map(|z| z.dims()[1]).sum();
        let means: Vec<f32> = summed(logits.iter().cloned())
            .iter()
            .map(|s| (s / vocab as f64) as f32)
            .collect();
        let means = TensorData::new(means.clone(), [means.len(), 1]);
        let means: Vec<_> = (logits.iter())
            .map(|z| Tensor::<B, 2>::from_data(means.clone(), &z.device()))
            .collect();
        let best = best(&logits);
        let logits: Vec<_> = (logits.into_iter().zip(&means))
            .map(|(z, m)| z - m.clone())
            .collect();
        let weights: Vec<_> = logits.iter().map(|z| z.clone().exp()).collect();
        let sums = summed(weights.iter().cloned());
        let moments = Self::moments(&logits);
        Self {
            logits,
            means,
            weights,
            sums,
            moments,
            best,
            vocab,
        }
    }

    fn moments(rows: &[Tensor<B, 2>]) -> [Vec<f64>; 2] {
        [
            summed(rows.iter().cloned()),
            summed(rows.iter().map(|z| z.clone() * z.clone())),
        ]
    }

    /// `other` less the means here.
    fn moved(&self, other: &[Tensor<B, 2>]) -> Vec<Tensor<B, 2>> {
        let rows = other.iter().zip(&self.means);
        rows.map(|(q, m)| q.clone() - m.clone()).collect()
    }

    /// The Kullback-Leibler divergence of each row of `other` from the row here, in nats. The capped
    /// logits' exponentials are at most `e^40`: no row's sum leaves F32.
    pub fn divergence(&self, other: &[Tensor<B, 2>]) -> Vec<f64> {
        self.divergence_of(&self.moved(other))
    }

    fn divergence_of(&self, moved: &[Tensor<B, 2>]) -> Vec<f64> {
        let apart = self.logits.iter().zip(moved).zip(&self.weights);
        let apart = summed(apart.map(|((p, q), w)| (p.clone() - q.clone()) * w.clone()));
        let others = summed(moved.iter().map(|q| q.clone().exp()));
        let rows = apart.iter().zip(&others).zip(&self.sums);
        rows.map(|((apart, q), p)| apart / p + (q / p).ln())
            .collect()
    }

    /// Each row of `other` against the row here.
    pub fn compare(&self, other: &[Tensor<B, 2>]) -> Vec<Like> {
        let moved = self.moved(other);
        let kl = self.divergence_of(&moved);
        let [sums, squares] = Self::moments(&moved);
        let both = self.logits.iter().zip(&moved);
        let both = summed(both.map(|(p, q)| p.clone() * q.clone()));
        let best = best(other);
        let n = self.vocab as f64;
        (0..kl.len())
            .map(|r| {
                let (p, pp) = (self.moments[0][r], self.moments[1][r]);
                let (q, qq) = (sums[r], squares[r]);
                let spread = (pp - p * p / n) * (qq - q * q / n);
                Like {
                    kl: kl[r],
                    pcc: (both[r] - p * q / n) / spread.sqrt(),
                    top1: best[r] == self.best[r],
                }
            })
            .collect()
    }
}

impl<B: Backend> ShardedGlimmer<B> {
    /// Reads texts of `tokens` tokens.
    pub fn reader(&self, tokens: usize) -> Reader<B> {
        let cache = self.cache(tokens, 1, tokens);
        let whole = tokens >= BOUNDED_ROWS && tokens % 32 == 0;
        let passes = (0..self.shards.len())
            .map(|s| {
                let own = cache.index[s].positions.clone().narrow(0, 0, tokens);
                cache.pass(s, own, tokens, self.bounded(s, whole), false)
            })
            .collect();
        Reader {
            cache,
            passes,
            tokens,
        }
    }

    /// `text` before the first layer.
    pub fn read(&self, reader: &Reader<B>, text: &[i32]) -> Reading<B> {
        assert_eq!(text.len(), reader.tokens, "the reader's tokens");
        let ids = TensorData::new(text.to_vec(), [1, text.len()]);
        let ids = (self.shards.iter())
            .map(|s| Tensor::<B, 2, Int>::from_data(ids.clone(), &s.device))
            .collect::<Vec<_>>();
        Reading {
            streams: self.streams(&ids),
            layer: 0,
        }
    }

    /// `at` moved on to before layer `to`, or past the last one.
    pub fn read_on(&self, reader: &Reader<B>, at: &mut Reading<B>, to: usize) {
        assert!(
            at.layer <= to && to <= self.depth(),
            "from {} to {to}",
            at.layer
        );
        for l in at.layer..to {
            self.layer(l, &mut at.streams, &reader.passes, &reader.cache);
        }
        at.layer = to;
    }

    /// The logits after positions `rows` of a text read through every layer, each shard's columns.
    pub fn read_logits(&self, at: &Reading<B>, rows: &[usize]) -> Vec<Tensor<B, 2>> {
        assert_eq!(at.layer, self.depth(), "a text read through every layer");
        let hidden = self.config.hidden;
        let rows: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let picked = self.shards.iter().zip(&at.streams).map(|(s, stream)| {
            let [_, t, _] = stream.x.dims();
            let ix = TensorData::new(rows.clone(), [rows.len()]);
            let ix = Tensor::<B, 1, Int>::from_data(ix, &s.device);
            let x = stream.x.clone().reshape([t, hidden]).select(0, ix);
            x.reshape([1, rows.len(), hidden])
        });
        self.logits(picked.collect())
    }

    /// Logits a host has (`[rows, vocab]`, row after row) to compare this model's with.
    pub fn likeness(&self, logits: &[f32]) -> Likeness<B> {
        let vocab = self.config.vocab;
        let rows = logits.len() / vocab;
        assert_eq!(logits.len(), rows * vocab, "whole rows of {vocab}");
        let parts = self.shards.iter().enumerate().map(|(i, s)| {
            let own = super::share(vocab, i, self.of);
            let part: Vec<f32> = (logits.chunks(vocab))
                .flat_map(|row| &row[own.clone()])
                .copied()
                .collect();
            Tensor::from_data(TensorData::new(part, [rows, own.len()]), &s.device)
        });
        Likeness::new(parts.collect())
    }

    /// Layer `l`'s matrix `name` ([`super::HELD`]) as `weights` has it, each shard's part on it.
    pub fn matrix(
        &self,
        l: usize,
        name: &str,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
    ) -> Vec<Tensor<B, 2>> {
        let shards = self.shards.iter().enumerate();
        shards
            .map(|(i, s)| {
                let at = [i, self.of];
                super::projection(&self.config, at, l, name, weights, storage, &s.device)
            })
            .collect()
    }

    /// Puts `held` in the place of layer `l`'s matrix `name` and gives what was there. A trace made
    /// before goes on with the old one.
    pub fn swap(&mut self, l: usize, name: &str, held: Vec<Tensor<B, 2>>) -> Vec<Tensor<B, 2>> {
        assert_eq!(held.len(), self.shards.len(), "a part a shard");
        let shards = self.shards.iter_mut().zip(held);
        shards
            .map(|(shard, new)| {
                let layer = &mut shard.layers[l];
                let slot = match name {
                    "self_attn.qkvg" => &mut layer.qkvg,
                    "self_attn.o_proj" => &mut layer.o,
                    "mlp.gate_up" => &mut layer.gate_up,
                    "mlp.down_proj" => &mut layer.down,
                    other => panic!("no matrix '{other}'"),
                };
                assert_eq!(slot.dims(), new.dims(), "layer {l}'s '{name}'");
                std::mem::replace(slot, new)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{model, TINY};
    use super::super::tests::{sharded, InMemory};
    use super::super::{f32s, HELD};
    use super::*;
    use crate::prompt_sets::pearson;
    use burn::tensor::DType;
    use burn_flex::{Flex, FlexDevice};
    use burn_tt::storage::RowSource;
    use std::ops::Range;
    use std::sync::Arc;

    fn values(t: Tensor<Flex, 2>) -> Vec<f32> {
        t.into_data().to_vec().unwrap()
    }

    /// `[row][column]`, the shards' columns side by side.
    fn rows(parts: &[Tensor<Flex, 2>]) -> Vec<Vec<f32>> {
        let whole = Tensor::cat(parts.to_vec(), 1);
        let [_, n] = whole.dims();
        values(whole).chunks(n).map(<[f32]>::to_vec).collect()
    }

    /// KL divergence of `q`'s softmax from `p`'s, in F64.
    fn divergence(p: &[f32], q: &[f32]) -> f64 {
        let soft = |z: &[f32]| {
            let sum: f64 = z.iter().map(|&z| (z as f64).exp()).sum();
            z.iter().map(|&z| z as f64 - sum.ln()).collect::<Vec<_>>()
        };
        let (p, q) = (soft(p), soft(q));
        p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum()
    }

    /// The model's matrices, those of layer 1 it names without their negative values: a matrix
    /// scaled as a whole would change nothing, since a layer norms what it adds.
    struct Clipped<'a>(InMemory<'a>, &'a [&'a str]);

    impl Weights for Clipped<'_> {
        fn joined(
            &self,
            parts: &[(&str, Range<usize>)],
            inputs: Range<usize>,
        ) -> Arc<dyn RowSource> {
            let source = self.0.joined(parts, inputs);
            let mut w = values(f32s::<Flex>(&*source, &FlexDevice));
            if self.1.iter().any(|n| parts[0].0 == format!("layers.1.{n}")) {
                w.iter_mut().for_each(|w| *w = w.max(0.0));
            }
            Arc::new(burn_tt::storage::Rows::new(w, source.shape()))
        }

        fn vector(&self, name: &str) -> Vec<f32> {
            self.0.vector(name)
        }
    }

    /// On one shard and two: a text read a layer at a time ends at the whole model's logits; with a
    /// matrix of layer 1 replaced, read on from before that layer, at those of the model that has it;
    /// and the divergence between the two is the one worked out in F64. Every matrix changes the
    /// logits, and a text that began after the change does not hold it.
    #[test]
    fn a_text_read_on_from_a_changed_layer_is_the_changed_model_s() {
        let whole = model(&TINY);
        let text: Vec<i32> = (0..12).map(|i| (i * i * 5 + 3) % 61).collect();
        let want = |m: &super::super::super::Glimmer<Flex>| {
            let ids = TensorData::new(text.clone(), [1, text.len()]);
            let ids = Tensor::from_data(ids, &FlexDevice);
            let mut cache = m.cache(text.len(), DType::F32, &FlexDevice);
            let x = m.hidden(ids, &mut cache, DType::F32);
            let [_, t, h] = x.dims();
            rows(&[m.logits(x.reshape([t, h]))])
        };
        let close = |got: &[Vec<f32>], want: &[Vec<f32>], at: &[usize]| {
            let far = got
                .iter()
                .zip(at)
                .flat_map(|(g, &r)| g.iter().zip(&want[r]).map(|(g, w)| (g - w).abs()));
            far.fold(0f32, f32::max)
        };
        let at = [1, 5, 11];
        let storage = Storage {
            matrix: &|s, _, d| f32s::<Flex>(&*s, d),
            table: &|s, d| f32s::<Flex>(&*s, d),
            operand: DType::F32,
            kv: DType::F32,
        };
        for shards in [1, 2] {
            let mut m = sharded(&whole, shards);
            let reader = m.reader(text.len());
            let mut before = m.read(&reader, &text);
            m.read_on(&reader, &mut before, 1);
            let end = |m: &ShardedGlimmer<Flex>| {
                let mut on = before.clone();
                m.read_on(&reader, &mut on, m.depth());
                m.read_logits(&on, &at)
            };
            let plain = end(&m);
            let base = want(&whole);
            assert!(close(&rows(&plain), &base, &at) < 1e-4);
            let like = Likeness::new(plain.clone());
            assert!(like.divergence(&plain).iter().all(|d| d.abs() < 1e-6));
            let itself = like.compare(&plain);
            assert!(itself.iter().all(|l| l.top1 && (l.pcc - 1.0).abs() < 1e-6));
            let mut moved = 0;
            for (name, parts) in HELD {
                let clipped = Clipped(InMemory(&whole), parts);
                let changed = m.matrix(1, name, &clipped, &storage);
                let old = m.swap(1, name, changed);
                let got = end(&m);
                let mut fresh = m.read(&reader, &text);
                m.read_on(&reader, &mut fresh, m.depth());
                assert_eq!(rows(&m.read_logits(&fresh, &at)), rows(&got), "{name}");
                assert!(
                    close(&rows(&got), &base, &at) > 1e-3,
                    "{name} changes nothing"
                );
                let (p, q) = (rows(&plain), rows(&got));
                // The same from the host's copy of the logits.
                let copied = m.likeness(&p.concat());
                for (like, by) in [("its own", &like), ("a host's", &copied)] {
                    for ((p, q), got) in p.iter().zip(&q).zip(by.compare(&got)) {
                        let far = (got.pcc - pearson(p, q)).abs();
                        assert!(far < 1e-5, "{name}, {like}: {got:?}, {}", pearson(p, q));
                        let most = |v: &[f32]| {
                            (0..v.len()).fold(0, |m, i| if v[i] > v[m] { i } else { m })
                        };
                        assert_eq!(got.top1, most(p) == most(q), "{name}, {like}");
                        moved += usize::from(!got.top1);
                    }
                }
                for ((p, q), d) in p.iter().zip(&q).zip(like.divergence(&got)) {
                    let exact = divergence(p, q);
                    assert!(
                        (d - exact).abs() < 1e-5 * (1.0 + exact),
                        "{name}: {d}, {exact}"
                    );
                }
                m.swap(1, name, old);
                assert_eq!(rows(&end(&m)), rows(&plain), "{name} put back");
            }
            assert!(moved > 0, "no change moved a likeliest token");
        }
    }
}
