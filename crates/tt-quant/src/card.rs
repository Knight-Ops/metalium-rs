//! A Llama layer's products on a card: what [`crate::refine`] spends its time on.
//!
//! Each site's second moments, and the step to the next layer, are one trace each, captured once.
//! The layers have the same shapes, so the next one's weights are written over the last one's where
//! the traces read them (so they are captured as a training step's are: nothing derived from a weight
//! is kept). An eager product would be planned on the host every time, which takes ten
//! times as long as the product. Rounding stays on the host: it is sequential, and small.
//!
//! Everything is F32. The moments' products are [`MatmulMode::Accurate`]: the fast ones round each
//! group of eight terms to the largest, so a position whose activations are a thousand times the
//! others' blurs seven beside it. That is small beside the moment and large beside the damping,
//! which is a share of its *mean* diagonal: the sum is then not positive, and a refit goes astray.

use std::collections::BTreeMap;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{
    with_matmul_mode, InputPayload, MatmulMode, OutputPayload, SharedStateTraces, TracedInference,
};
use burn_tt::{TtBackend, TtDevice, TtError, TtTensor};
use tt_models::llama::{Llama, LlamaConfig};

use crate::refine::{Moment, Products};
use crate::stages::{site_of, Stages, Values};

type Hidden = Tensor<Flex, 3>;

/// One layer's weights on the card, which the traces read.
struct Weights {
    model: Llama<TtBackend>,
    names: Vec<String>,
    held: Vec<TtTensor>,
}

fn on_card(device: &TtDevice, (dims, v): Values) -> TtTensor {
    let columns = *dims.last().expect("a parameter with a dimension");
    let shape = [v.len() / columns, columns];
    let t = Tensor::<TtBackend, 2>::from_data(TensorData::new(v, shape), device);
    let t = match dims.len() {
        1 => t.reshape([columns]).into_primitive().tensor(),
        _ => t.into_primitive().tensor(),
    };
    t.ensure_resident();
    t
}

fn primitive<const D: usize>(t: Tensor<TtBackend, D>) -> TtTensor {
    t.into_primitive().tensor()
}

impl Weights {
    fn new(cfg: &LlamaConfig, device: &TtDevice) -> Self {
        /// Every parameter of layer 0 replaced by a buffer of its own.
        struct Take<'a> {
            path: Vec<String>,
            device: &'a TtDevice,
            names: Vec<String>,
            held: Vec<TtTensor>,
        }
        impl ModuleMapper<TtBackend> for Take<'_> {
            fn enter_module(&mut self, name: &str, _: &str) {
                self.path.push(name.to_string());
            }
            fn exit_module(&mut self, _: &str, _: &str) {
                self.path.pop();
            }
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<TtBackend, D>>,
            ) -> Param<Tensor<TtBackend, D>> {
                let name = self.path.join(".");
                let Some(name) = name.strip_prefix("layers.0.") else {
                    return param;
                };
                param.map(|t| {
                    let dims = t.dims().to_vec();
                    let zeros = vec![0f32; dims.iter().product()];
                    let t = on_card(self.device, (dims, zeros));
                    self.names.push(name.to_string());
                    self.held.push(t.clone());
                    Tensor::from_primitive(TensorPrimitive::Float(t))
                })
            }
        }
        // The table is no part of a layer.
        let one = LlamaConfig {
            layers: 1,
            vocab: 32,
            tied_head: true,
            ..*cfg
        };
        let mut take = Take {
            path: Vec::new(),
            device,
            names: Vec::new(),
            held: Vec::new(),
        };
        let model = Llama::<TtBackend>::new(&one, device).map(&mut take);
        Self {
            model,
            names: take.names,
            held: take.held,
        }
    }

    /// Layer `index` of `from` written over what is held.
    fn load(&self, from: &Llama<Flex>, index: usize, device: &TtDevice) -> Result<(), TtError> {
        let new: Vec<TtTensor> = self
            .names
            .iter()
            .map(|n| on_card(device, from.values(&format!("layers.{index}.{n}"))))
            .collect();
        overwrite(&self.held, &new)
    }
}

/// `new` copied over `held`, on the card, each into its own buffer.
fn overwrite(held: &[TtTensor], new: &[TtTensor]) -> Result<(), TtError> {
    SharedStateTraces::<usize>::new(held.to_vec())?.write_state(new)
}

struct Site {
    trace: TracedInference,
    width: usize,
    /// `X'^T X'` and, where the target is refitted, `X'^T (X - X')`; and zeros to start them from.
    sums: Vec<TtTensor>,
    zeros: Vec<TtTensor>,
}

/// [`Products`] on a card that is attached for as long as this lives.
pub struct Card {
    device: TtDevice,
    align: bool,
    /// Sequences a replay takes.
    batch: usize,
    original: Weights,
    refined: Weights,
    sites: BTreeMap<String, Site>,
    step: Option<TracedInference>,
}

fn fail(what: &str) -> impl Fn(TtError) -> String + '_ {
    move |e| format!("{what}: {e}")
}

impl Card {
    /// For layers of `cfg`, `batch` sequences at a time, on the attached `device`.
    pub fn new(
        cfg: &LlamaConfig,
        device: TtDevice,
        batch: usize,
        align: bool,
    ) -> Result<Self, String> {
        // An accurate product of two 8,192-wide operands makes some 20 GB of intermediates.
        let reused = burn_tt::set_capture_reuse(device, true);
        reused.map_err(fail("reusing a capture's memory"))?;
        Ok(Self {
            device,
            align,
            batch,
            original: Weights::new(cfg, &device),
            refined: Weights::new(cfg, &device),
            sites: BTreeMap::new(),
            step: None,
        })
    }

    /// The sequences `at` of a set side by side.
    fn batch(set: &[Hidden]) -> (Vec<f32>, [usize; 3]) {
        let [_, t, hidden] = set[0].dims();
        let mut out = Vec::with_capacity(set.len() * t * hidden);
        for x in set {
            assert_eq!(x.dims(), [1, t, hidden], "sequences of one length");
            out.extend(x.to_data().to_vec::<f32>().expect("F32 activations"));
        }
        (out, [set.len(), t, hidden])
    }

    /// Both models' hidden states as the inputs of a trace to be captured.
    fn inputs(&self, original: &[Hidden], entering: &[Hidden]) -> [Tensor<TtBackend, 3>; 2] {
        [original, entering].map(|set| {
            let (v, dims) = Self::batch(set);
            let t = Tensor::from_data(TensorData::new(v, dims), &self.device);
            primitive::<3>(t.clone()).ensure_resident();
            t
        })
    }

    fn capture_site(&self, site: &str, x: [Tensor<TtBackend, 3>; 2]) -> Result<Site, String> {
        let (align, device) = (self.align, self.device);
        let width = {
            let seen = site_of(&self.refined.model, 0, x[1].clone(), site);
            seen.dims()[2]
        };
        let zeros = || -> Vec<TtTensor> {
            let some = 1 + usize::from(align);
            let zero = || on_card(&device, (vec![width; 2], vec![0f32; width * width]));
            (0..some).map(|_| zero()).collect()
        };
        let (sums, zeros) = (zeros(), zeros());
        let given = x.clone().map(primitive);
        let (trace, _) = TracedInference::capture_training(&[&given[0], &given[1]], || {
            let flat = |m: &Weights, x: &Tensor<TtBackend, 3>| {
                let t = site_of(&m.model, 0, x.clone(), site);
                let [n, t_, k] = t.dims();
                t.reshape([n * t_, k])
            };
            let sum = |i: usize| {
                Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(sums[i].clone()))
            };
            let own = flat(&self.refined, &x[1]);
            let turned = own.clone().transpose();
            let exact =
                |a: Tensor<TtBackend, 2>, b| with_matmul_mode(MatmulMode::Accurate, || a.matmul(b));
            let mut new = vec![sum(0) + exact(turned.clone(), own.clone())];
            if align {
                let moved = flat(&self.original, &x[0]) - own;
                new.push(sum(1) + exact(turned, moved));
            }
            let new: Vec<TtTensor> = new.into_iter().map(primitive).collect();
            (
                new.clone(),
                new.into_iter().zip(sums.iter().cloned()).collect(),
            )
        })
        .map_err(fail(site))?;
        trace.set_name(site);
        Ok(Site {
            trace,
            width,
            sums,
            zeros,
        })
    }

    fn run(
        &self,
        trace: &TracedInference,
        original: &[Hidden],
        entering: &[Hidden],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        let inputs = [original, entering].map(|s| InputPayload::F32(Self::batch(s).0));
        let done = trace.run_outputs(inputs.into(), outputs);
        let done = done.map_err(fail("a replay"))?;
        done.outputs
            .into_iter()
            .map(|o| match o {
                OutputPayload::F32(v) => Ok(v),
                other => Err(format!("an output as {other:?}")),
            })
            .collect()
    }
}

impl Products<Llama<Flex>> for Card {
    fn load(
        &mut self,
        index: usize,
        original: Option<&Llama<Flex>>,
        refined: &Llama<Flex>,
    ) -> Result<(), String> {
        if let Some(m) = original {
            let done = self.original.load(m, index, &self.device);
            done.map_err(fail("the original's weights"))?;
        }
        let done = self.refined.load(refined, index, &self.device);
        done.map_err(fail("the quantized weights"))
    }

    fn moment(
        &mut self,
        site: &str,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<Moment, String> {
        let n = self.batch;
        if !self.sites.contains_key(site) {
            let x = self.inputs(&original[..n], &entering[..n]);
            let captured = self.capture_site(site, x)?;
            self.sites.insert(site.to_string(), captured);
        }
        let s = &self.sites[site];
        overwrite(&s.sums, &s.zeros).map_err(fail("clearing a sum"))?;
        let batches = original.len() / n;
        let mut sums = Vec::new();
        for (i, (o, e)) in original.chunks(n).zip(entering.chunks(n)).enumerate() {
            let all: Vec<usize> = (0..s.sums.len()).collect();
            let wanted = if i + 1 == batches { &all[..] } else { &[] };
            sums = self.run(&s.trace, o, e, wanted)?;
        }
        let mut sums = sums.into_iter();
        Ok(Moment {
            width: s.width,
            own: sums.next().ok_or("no sequences")?,
            cross: sums.next(),
        })
    }

    fn step(
        &mut self,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<(Vec<Hidden>, Vec<Hidden>), String> {
        let n = self.batch;
        if self.step.is_none() {
            let x = self.inputs(&original[..n], &entering[..n]);
            let given = x.clone().map(primitive);
            let (trace, _) = TracedInference::capture_training(&[&given[0], &given[1]], || {
                let [o, e] = x.clone();
                let run = |m: &Weights, x| {
                    let y = m.model.whole_layer(0, x, None);
                    let [n, t, hidden] = y.dims();
                    primitive(y.reshape([n * t, hidden]))
                };
                (
                    vec![run(&self.original, o), run(&self.refined, e)],
                    Vec::new(),
                )
            })
            .map_err(fail("the step to the next layer"))?;
            trace.set_name("step");
            self.step = Some(trace);
        }
        let trace = self.step.as_ref().expect("just captured");
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (o, e) in original.chunks(n).zip(entering.chunks(n)) {
            let dims = o[0].dims();
            let out = self.run(trace, o, e, &[0, 1])?;
            for (v, to) in out.iter().zip([&mut a, &mut b]) {
                to.extend(
                    v.chunks(dims[1] * dims[2])
                        .map(|v| Hidden::from_data(TensorData::new(v.to_vec(), dims), &FlexDevice)),
                );
            }
        }
        Ok((a, b))
    }
}

/// The most sequences a replay can take of `n`, all of one length: a divisor of `n`, up to 8.
pub fn batch_of(n: usize) -> usize {
    (1..=8).rev().find(|b| n % b == 0).unwrap_or(1)
}
