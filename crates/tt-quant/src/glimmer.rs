//! Muse Glimmer as the quantizer sees it: one layer in memory at a time, read from its checkpoint,
//! since the model does not fit a host in F32.

use std::sync::{Arc, Mutex};

use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_models::glimmer::{Glimmer, GlimmerConfig, Layer};
use tt_models::llama::Precision;

use crate::card::Calibrator;
use crate::stages::{find, Matrix, Sites, Stages, Values};

/// Reads a layer.
type Read = dyn Fn(usize) -> Result<Layer<Flex>, String> + Send + Sync;

/// A Glimmer whose layers are read as they are asked for; the last one read is kept.
pub struct Streamed {
    /// The embedding, and no layer.
    model: Glimmer<Flex>,
    depth: usize,
    read: Box<Read>,
    held: Mutex<Option<(usize, Arc<Layer<Flex>>)>>,
}

impl Streamed {
    pub fn new(
        model: Glimmer<Flex>,
        depth: usize,
        read: impl Fn(usize) -> Result<Layer<Flex>, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            model,
            depth,
            read: Box::new(read),
            held: Mutex::new(None),
        }
    }

    /// The first `depth` layers of Muse Glimmer 1.5.
    pub fn muse_glimmer_1_5(depth: usize) -> Result<Self, String> {
        let (model, _) = Glimmer::<Flex>::muse_glimmer_1_5(0, Precision::Bf16, &FlexDevice)
            .map_err(|e| e.to_string())?;
        Ok(Self::new(model, depth, |index| {
            Glimmer::<Flex>::muse_glimmer_1_5_layer(index, Precision::F32, &FlexDevice)
                .map(|(layer, _)| layer)
                .map_err(|e| e.to_string())
        }))
    }

    /// Layer `index`'s parameter `name`, a path within the layer.
    fn values(&self, index: usize, name: &str) -> Values {
        find(&*self.held(index), name)
    }

    fn held(&self, index: usize) -> Arc<Layer<Flex>> {
        let mut held = self.held.lock().unwrap();
        match &*held {
            Some((i, layer)) if *i == index => layer.clone(),
            _ => {
                // The old layer goes before the new one comes: one is 4.6 GB in F32.
                *held = None;
                let layer = (self.read)(index).unwrap_or_else(|e| panic!("layer {index}: {e}"));
                let layer = Arc::new(layer);
                *held = Some((index, layer.clone()));
                layer
            }
        }
    }
}

/// The layers of a Glimmer of shape `cfg` on a card, `batch` sequences at a time and `side` inputs a
/// side of a moment's blocks ([`Calibrator::new`]).
pub fn calibrator<'a>(
    model: &'a Streamed,
    device: TtDevice,
    batch: usize,
    side: usize,
) -> Result<Calibrator<'a, Layer<TtBackend>>, String> {
    let cfg: GlimmerConfig = *model.model.config();
    Calibrator::new(
        Layer::new(&cfg, &device),
        device,
        batch,
        side,
        Box::new(move |index, name| model.values(index, name)),
        // Rotated layers run one graph, the others another.
        Box::new(move |index| usize::from(cfg.rope_theta_of(index).is_some())),
        Box::new(move |layer, index, x, see| layer.whole(&cfg, index, x, see)),
    )
}

impl Stages for Streamed {
    fn depth(&self) -> usize {
        self.depth
    }

    /// The matrices a card fuses share a `stored` name (`tt_models::glimmer::sharded`).
    fn matrices(&self) -> Vec<Matrix> {
        (0..self.depth)
            .flat_map(|layer| {
                [
                    ("self_attn.q_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.k_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.v_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.gate_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.o_proj", "self_attn.o_proj", "attn_ctx"),
                    ("mlp.gate_proj", "mlp.gate_up", "mlp_in"),
                    ("mlp.up_proj", "mlp.gate_up", "mlp_in"),
                    ("mlp.down_proj", "mlp.down_proj", "mlp_hidden"),
                ]
                .map(|(kind, stored, site)| Matrix {
                    name: format!("layers.{layer}.{kind}.weight"),
                    kind,
                    layer,
                    stored: format!("layers.{layer}.{stored}.weight"),
                    site,
                })
            })
            .collect()
    }

    fn embed(&self, tokens: &[i32]) -> Tensor<Flex, 3> {
        let ids = TensorData::new(tokens.to_vec(), [1, tokens.len()]);
        let ids = Tensor::<Flex, 2, Int>::from_data(ids, &FlexDevice);
        self.model.embed(ids, DType::F32)
    }

    fn layer(&self, index: usize, x: Tensor<Flex, 3>) -> (Tensor<Flex, 3>, Sites) {
        let layer = self.held(index);
        let mut seen = Sites::new();
        let y = layer.whole(self.model.config(), index, x, &mut |site, t| {
            seen.insert(site.to_string(), t.clone());
        });
        (y, seen)
    }

    fn weight(&self, name: &str) -> Tensor<Flex, 2> {
        let (index, path) = name
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(i, path)| Some((i.parse().ok()?, path)))
            .unwrap_or_else(|| panic!("no matrix '{name}'"));
        let (dims, values) = self.values(index, path);
        Tensor::from_data(TensorData::new(values, dims), &FlexDevice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::replace;
    use burn::module::Module;
    use std::collections::HashMap;

    const CFG: GlimmerConfig = GlimmerConfig {
        hidden: 32,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        global_every: 2,
        sliding_window: 3,
        rope_theta: 10_000.0,
        global_rope_theta: None,
        ff: 48,
        vocab: 64,
        layers: 2,
        eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 3.87,
        output_multiplier: 0.5,
        logit_cap: 20.0,
    };

    fn flat(t: Tensor<Flex, 3>) -> Vec<f32> {
        t.into_data().to_vec().unwrap()
    }

    /// A direction no row of `x` `[t, k]` has a part in, `t < k` (Gram and Schmidt).
    fn unseen(x: &[f32], k: usize) -> Vec<f32> {
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let clear = |v: &mut Vec<f64>, basis: &[Vec<f64>]| {
            for _ in 0..2 {
                for b in basis {
                    let along: f64 = v.iter().zip(b).map(|(v, b)| v * b).sum();
                    v.iter_mut().zip(b).for_each(|(v, b)| *v -= along * b);
                }
            }
            let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
            v.iter_mut().for_each(|v| *v /= size);
        };
        for row in x.chunks(k) {
            let mut v = row.iter().map(|&v| v as f64).collect();
            clear(&mut v, &basis);
            basis.push(v);
        }
        let mut v = (0..k).map(|i| 1.0 + i as f64).collect();
        clear(&mut v, &basis);
        v.iter().map(|&v| v as f32).collect()
    }

    /// A matrix reads its site and nothing else: moved along an input the site never holds it
    /// leaves the layer's output alone, moved along one the site does hold it does not.
    #[test]
    fn every_matrix_reads_its_site() {
        // Moved to its device a parameter is drawn; a clone of an undrawn one draws its own.
        let model = Glimmer::<Flex>::new(&CFG, 0, &FlexDevice).to_device(&FlexDevice);
        let held: Vec<Layer<Flex>> = (0..2)
            .map(|_| Layer::new(&CFG, &FlexDevice).to_device(&FlexDevice))
            .collect();
        let whole = Streamed::new(model.clone(), 2, {
            let held = held.clone();
            move |i| Ok(held[i].clone())
        });
        let tokens = [3, 17, 42, 5, 9];
        let mut x = whole.embed(&tokens);
        let mut before = Vec::new();
        for _ in 0..2 {
            before.push(x.clone());
            x = whole.layer(before.len() - 1, x).0;
        }
        for m in whole.matrices() {
            let x = before[m.layer].clone();
            let (y, sites) = whole.layer(m.layer, x.clone());
            let (y, seen) = (flat(y), flat(sites[m.site].clone()));
            let w = whole.weight(&m.name);
            let [k, n] = w.dims();
            assert_eq!(seen.len(), tokens.len() * k, "{}", m.name);
            let moved = |direction: &[f32]| {
                let mut w = w.clone().into_data().to_vec::<f32>().unwrap();
                for (row, d) in w.chunks_mut(n).zip(direction) {
                    row.iter_mut().for_each(|v| *v += d);
                }
                let path = m.name.splitn(3, '.').nth(2).unwrap().to_string();
                let layer = replace(
                    held[m.layer].clone(),
                    HashMap::from([(path, (vec![k, n], w))]),
                );
                let other = Streamed::new(model.clone(), 2, move |_| Ok(layer.clone()));
                let far = flat(other.layer(m.layer, x.clone()).0);
                far.iter()
                    .zip(&y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
            };
            let (still, control) = (moved(&unseen(&seen, k)), moved(&seen[4 * k..]));
            eprintln!("{}: {still:e} against {control:e}", m.name);
            assert!(still < 1e-3 * control, "{}", m.name);
        }
    }
}
