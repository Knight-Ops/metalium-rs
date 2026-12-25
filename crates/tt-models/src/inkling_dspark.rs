//! DSpark, Inkling 2 Mini's own draft for speculative decoding (`mtp.safetensors` in the
//! checkpoint's repository, `config.json`'s `mtp_config`; `crates/tt-models/src/inkling/README.md`).
//!
//! Transcribed from SGLang, the reference serving implementation (`models/inkling2_mtp.py`,
//! `kernels/ops/speculative/inkling2_mtp.py`, `speculative/dspark_components/dspark_draft.py`,
//! `kernels/ops/speculative/dspark/markov_sample.py`, commit
//! `f78939950d2be702b4bd312e61a76643cd28b25a`), and held to the transcription in
//! `crates/tt-models/reference/inkling_dspark_reference.py`:
//!
//! - **Target features.** The target's residual stream entering visits 5, 23 and 41 and its final
//!   normed state (index 48), one row a committed token ([`Inkling::hidden_with_taps`]).
//! - **Context keys and values.** Each draft layer mixes a token's four features with its row of
//!   `softmax(fuse_weight)`, RMS-normalises the mix (`dflare_norm`), and projects it to keys and
//!   values only (`k_proj_ctx`, `v_proj_ctx`; the keys head-normalised by `k_norm_ctx` and rotated at
//!   the token's position). The draft keeps them as its own cache: only committed tokens enter.
//! - **The block.** Eight rows at the positions after the committed ones: the anchor's embedding
//!   (the target's normed embedding) and seven copies of `mask_embed`. Three Qwen3-style pre-norm
//!   layers (query and key head norms, rotary, SiLU MLP); attention is bidirectional over the block
//!   and the context. Layers 0 and 2 see the last `window + 1` context positions (FA4's
//!   block-anchored window), layer 1 all of them.
//! - **The walk.** The final norm's rows 1..8 are seven hidden rows `h_s`. A rank-256 recurrent
//!   head turns, at step `s`, the previous token (the anchor first), `h_s` and the mixed feature of
//!   the last committed token (`f_rnn`, normed by the head's `dflare_norm`) into a latent; the step's
//!   logits are the target head's of `h_s + hidden_out(latent)` (SGLang folds `hidden_out` into the
//!   head; the same linear map), soft-capped as the target's, and the step's token is their
//!   argmax. Seven tokens, one at a time.
//!
//! The draft shares the target's embedding and head, so [`DSparkDrafter`] borrows the target.

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Int, Tensor, TensorData};

use crate::generate::argmax;
use crate::inkling::{Inkling, State};
use crate::llama::repeat_kv;
use crate::load::{load_safetensors, weights_files, Layout, LoadError, Loaded};
use crate::rope::Rope;
use crate::speculative::{Drafter, Extended, Verifier};

/// The draft's shape (`mtp_config`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DSparkConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub eps: f64,
    pub rope_theta: f64,
    /// Layers whose attention sees only the last `window + 1` context positions.
    pub local_layers: &'static [usize],
    pub window: usize,
    /// The anchor and the drafts: a block of `block`, `block - 1` drafts.
    pub block: usize,
    /// The recurrent head's width.
    pub rank: usize,
    /// The target visits whose input stream the draft reads, then the final-norm sentinel (the
    /// target's visit count).
    pub taps: &'static [usize],
    /// The recurrent head's token table's rows: the target's padded vocabulary.
    pub vocab: usize,
}

impl DSparkConfig {
    pub fn drafts(&self) -> usize {
        self.block - 1
    }
}

/// `thinkingmachines/Inkling-2-Mini`'s `mtp_config`.
pub const INKLING_2_MINI_DSPARK: DSparkConfig = DSparkConfig {
    hidden: 2304,
    layers: 3,
    heads: 24,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 9216,
    eps: 1e-6,
    rope_theta: 1_000_000.0,
    local_layers: &[0, 2],
    window: 1024,
    block: 8,
    rank: 256,
    taps: &[5, 23, 41, 48],
    vocab: 201024,
};

/// The draft for [`crate::inkling::TOY`]: its window short enough for a short prompt to pass it.
pub const TOY_DSPARK: DSparkConfig = DSparkConfig {
    hidden: 64,
    layers: 3,
    heads: 4,
    kv_heads: 2,
    head_dim: 16,
    intermediate: 96,
    eps: 1e-6,
    rope_theta: 10_000.0,
    local_layers: &[0, 2],
    window: 4,
    block: 8,
    rank: 16,
    taps: &[5, 23, 41, 48],
    vocab: 96,
};

#[derive(Module, Debug)]
pub struct Attn<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    o_proj: Linear<B>,
    q_norm: RmsNorm<B>,
    k_norm: RmsNorm<B>,
    k_proj_ctx: Linear<B>,
    v_proj_ctx: Linear<B>,
    k_norm_ctx: RmsNorm<B>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    gate_proj: Linear<B>,
    up_proj: Linear<B>,
    down_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    input_layernorm: RmsNorm<B>,
    post_attention_layernorm: RmsNorm<B>,
    dflare_norm: RmsNorm<B>,
    self_attn: Attn<B>,
    mlp: Mlp<B>,
}

#[derive(Module, Debug)]
pub struct MarkovHead<B: Backend> {
    markov_w1: Embedding<B>,
    rnn_proj: Linear<B>,
    hidden_out: Linear<B>,
    dflare_norm: RmsNorm<B>,
}

/// The draft's weights, named as `mtp.safetensors` names them.
#[derive(Module, Debug)]
pub struct DSpark<B: Backend> {
    layers: Vec<Layer<B>>,
    norm: RmsNorm<B>,
    markov_head: MarkovHead<B>,
    fuse_weight: Param<Tensor<B, 2>>,
    mask_embed: Param<Tensor<B, 1>>,
}

struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

fn linear<B: Backend>(inp: usize, out: usize, bias: bool, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(bias).init(device)
}

fn rms<B: Backend>(width: usize, eps: f64, device: &B::Device) -> RmsNorm<B> {
    RmsNormConfig::new(width).with_epsilon(eps).init(device)
}

impl<B: Backend> DSpark<B> {
    /// `cfg`'s draft with random weights (a model to test the code with).
    pub fn new(cfg: &DSparkConfig, device: &B::Device) -> Self {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let (q, kv) = (cfg.heads * d, cfg.kv_heads * d);
        let layer = || Layer {
            input_layernorm: rms(h, cfg.eps, device),
            post_attention_layernorm: rms(h, cfg.eps, device),
            dflare_norm: rms(h, cfg.eps, device),
            self_attn: Attn {
                q_proj: linear(h, q, false, device),
                k_proj: linear(h, kv, false, device),
                v_proj: linear(h, kv, false, device),
                o_proj: linear(q, h, false, device),
                q_norm: rms(d, cfg.eps, device),
                k_norm: rms(d, cfg.eps, device),
                k_proj_ctx: linear(h, kv, false, device),
                v_proj_ctx: linear(h, kv, false, device),
                k_norm_ctx: rms(d, cfg.eps, device),
            },
            mlp: Mlp {
                gate_proj: linear(h, cfg.intermediate, false, device),
                up_proj: linear(h, cfg.intermediate, false, device),
                down_proj: linear(cfg.intermediate, h, false, device),
            },
        };
        let r = cfg.rank;
        Self {
            layers: (0..cfg.layers).map(|_| layer()).collect(),
            norm: rms(h, cfg.eps, device),
            markov_head: MarkovHead {
                markov_w1: EmbeddingConfig::new(cfg.vocab, r).init(device),
                rnn_proj: linear(2 * r + 2 * h, 3 * r, true, device),
                hidden_out: linear(r, h, true, device),
                dflare_norm: rms(h, cfg.eps, device),
            },
            fuse_weight: Param::from_tensor(Tensor::random(
                [cfg.layers + 1, cfg.taps.len()],
                Distribution::Normal(0.0, 1.0),
                device,
            )),
            mask_embed: Param::from_tensor(Tensor::random(
                [h],
                Distribution::Normal(0.0, 1.0),
                device,
            )),
        }
    }

    /// The pinned draft (`cargo xtask fetch-weights --model inkling-2-mini`), F32, strictly: every
    /// parameter from the file and every file tensor consumed.
    pub fn pretrained(cfg: &DSparkConfig, device: &B::Device) -> Result<(Self, Loaded), LoadError> {
        let mut model = Self::new(cfg, device);
        let path = &weights_files("inkling-2-mini", &["mtp.safetensors"])[0];
        let loaded = load_safetensors(
            &mut model,
            path,
            &Layout {
                remaps: &[(r"^(.*norm(?:_ctx)?)\.weight$", "$1.gamma")],
                pytorch: true,
                ignore: &|_| false,
            },
        )?;
        Ok((model.map(&mut ToF32), loaded))
    }

    /// `softmax(fuse_weight)` row `row`, `[1, taps, 1]`.
    fn alpha(&self, row: usize) -> Tensor<B, 3> {
        let w = self.fuse_weight.val().cast(DType::F32);
        let [rows, taps] = w.dims();
        assert!(row < rows);
        softmax(w, 1).narrow(0, row, 1).reshape([1, taps, 1])
    }

    /// Row `row`'s mix of `features` (`[n, taps, hidden]`), normed by `norm`: `[n, hidden]`.
    fn mix(&self, features: &Tensor<B, 3>, row: usize, norm: &RmsNorm<B>) -> Tensor<B, 2> {
        let [n, _, h] = features.dims();
        let mixed = (features.clone() * self.alpha(row))
            .sum_dim(1)
            .reshape([n, h]);
        norm.forward(mixed)
    }
}

/// `[n, t, heads * d]` as `[n, heads, t, d]`, each head normed by `norm`.
fn heads<B: Backend>(
    x: Tensor<B, 3>,
    heads: usize,
    d: usize,
    norm: Option<&RmsNorm<B>>,
) -> Tensor<B, 4> {
    let [n, t, _] = x.dims();
    let x = x.reshape([n, t, heads, d]);
    let x = match norm {
        Some(norm) => norm.forward(x),
        None => x,
    };
    x.swap_dims(1, 2)
}

/// The draft's state: each layer's context keys and values (rotated keys, `[1, kv_heads, len, d]`),
/// and the recurrent head's feature of the last committed token.
pub struct DSparkState<B: Backend> {
    k: Vec<Option<Tensor<B, 4>>>,
    v: Vec<Option<Tensor<B, 4>>>,
    len: usize,
    f_rnn: Option<Tensor<B, 2>>,
}

/// DSpark beside its target: a [`Drafter`] over the target's features.
pub struct DSparkDrafter<'a, B: Backend> {
    pub cfg: DSparkConfig,
    pub draft: &'a DSpark<B>,
    pub target: &'a Inkling<B>,
    pub state: DSparkState<B>,
}

impl<'a, B: Backend> DSparkDrafter<'a, B> {
    pub fn new(cfg: DSparkConfig, draft: &'a DSpark<B>, target: &'a Inkling<B>) -> Self {
        assert_eq!(
            cfg.hidden,
            target.config().hidden,
            "the draft's width is the target's"
        );
        assert_eq!(
            *cfg.taps.last().expect("taps"),
            target.config().visits().len(),
            "the last tap is the final-norm sentinel"
        );
        let n = cfg.layers;
        Self {
            cfg,
            draft,
            target,
            state: DSparkState {
                k: vec![None; n],
                v: vec![None; n],
                len: 0,
                f_rnn: None,
            },
        }
    }

    /// Tokens whose context the draft holds.
    pub fn len(&self) -> usize {
        self.state.len
    }

    pub fn is_empty(&self) -> bool {
        self.state.len == 0
    }

    /// Append the context of `features` (`[n, taps, hidden]`), the target's for the next `n`
    /// positions.
    pub fn inject(&mut self, features: Tensor<B, 3>) {
        let cfg = &self.cfg;
        let [n, taps, h] = features.dims();
        assert!(n > 0 && taps == cfg.taps.len() && h == cfg.hidden);
        let device = features.device();
        let start = self.state.len;
        let rope = Rope::<B>::new(start, n, cfg.head_dim, cfg.rope_theta, DType::F32, &device);
        for (i, layer) in self.draft.layers.iter().enumerate() {
            let a = &layer.self_attn;
            let ctx = self
                .draft
                .mix(&features, i, &layer.dflare_norm)
                .reshape([1, n, h]);
            let k = heads(
                a.k_proj_ctx.forward(ctx.clone()),
                cfg.kv_heads,
                cfg.head_dim,
                Some(&a.k_norm_ctx),
            );
            let k = rope.apply(k);
            let v = heads(a.v_proj_ctx.forward(ctx), cfg.kv_heads, cfg.head_dim, None);
            let grow = |old: &Option<Tensor<B, 4>>, new: Tensor<B, 4>| match old {
                Some(old) => Tensor::cat(vec![old.clone(), new], 2),
                None => new,
            };
            self.state.k[i] = Some(grow(&self.state.k[i], k));
            self.state.v[i] = Some(grow(&self.state.v[i], v));
        }
        let last = features.narrow(0, n - 1, 1);
        self.state.f_rnn = Some(self.draft.mix(
            &last,
            cfg.layers,
            &self.draft.markov_head.dflare_norm,
        ));
        self.state.len = start + n;
    }

    /// The block's final normed rows `[block, hidden]` for `anchor` at the committed length.
    pub fn block_hidden(&self, anchor: i32) -> Tensor<B, 2> {
        let cfg = &self.cfg;
        let (h, b, d) = (cfg.hidden, cfg.block, cfg.head_dim);
        let device = self.draft.mask_embed.val().device();
        let len = self.state.len;
        assert!(len > 0, "the draft holds the prompt's context first");
        let ids = Tensor::<B, 2, Int>::from_data(TensorData::new(vec![anchor], [1, 1]), &device);
        let first = self.target.embed(ids);
        let masks = self
            .draft
            .mask_embed
            .val()
            .cast(DType::F32)
            .reshape([1, 1, h])
            .expand([1, b - 1, h]);
        let mut x = Tensor::cat(vec![first, masks], 1);
        let rope = Rope::<B>::new(len, b, d, cfg.rope_theta, DType::F32, &device);
        let scale = (d as f64).powf(-0.5);
        let groups = cfg.heads / cfg.kv_heads;
        for (i, layer) in self.draft.layers.iter().enumerate() {
            let a = &layer.self_attn;
            let xn = layer.input_layernorm.forward(x.clone());
            let q = rope.apply(heads(
                a.q_proj.forward(xn.clone()),
                cfg.heads,
                d,
                Some(&a.q_norm),
            ));
            let k = rope.apply(heads(
                a.k_proj.forward(xn.clone()),
                cfg.kv_heads,
                d,
                Some(&a.k_norm),
            ));
            let v = heads(a.v_proj.forward(xn), cfg.kv_heads, d, None);
            let from = if cfg.local_layers.contains(&i) {
                len.saturating_sub(cfg.window + 1)
            } else {
                0
            };
            let ctx = |c: &Option<Tensor<B, 4>>| {
                c.as_ref()
                    .expect("context")
                    .clone()
                    .narrow(2, from, len - from)
            };
            let keys = repeat_kv(Tensor::cat(vec![ctx(&self.state.k[i]), k], 2), groups);
            let values = repeat_kv(Tensor::cat(vec![ctx(&self.state.v[i]), v], 2), groups);
            let scores = q.matmul(keys.swap_dims(2, 3)).mul_scalar(scale);
            let o = softmax(scores, 3).matmul(values);
            let o = o.swap_dims(1, 2).reshape([1, b, cfg.heads * d]);
            x = x + a.o_proj.forward(o);
            let xn = layer.post_attention_layernorm.forward(x.clone());
            let m = &layer.mlp;
            let y = silu(m.gate_proj.forward(xn.clone())) * m.up_proj.forward(xn);
            x = x + m.down_proj.forward(y);
        }
        self.draft.norm.forward(x).reshape([b, h])
    }

    /// The walk's step logits, soft-capped, and tokens for `anchor`: `k` of each.
    pub fn walk(&self, anchor: i32, k: usize) -> (Vec<Vec<f32>>, Vec<i32>) {
        let cfg = &self.cfg;
        assert!(k <= cfg.drafts());
        let (h, r) = (cfg.hidden, cfg.rank);
        let hidden = self.block_hidden(anchor);
        let device = hidden.device();
        let mh = &self.draft.markov_head;
        let f_rnn = self.state.f_rnn.clone().expect("a committed token");
        let mut state = Tensor::<B, 2>::zeros([1, r], &device);
        let mut prev = anchor;
        let cap = self.target.config().logit_softcap;
        let mut logits_out = Vec::with_capacity(k);
        let mut tokens = Vec::with_capacity(k);
        for s in 0..k {
            let hs = hidden.clone().narrow(0, s + 1, 1);
            let ids = Tensor::<B, 2, Int>::from_data(TensorData::new(vec![prev], [1, 1]), &device);
            let e = mh.markov_w1.forward(ids).reshape([1, r]);
            let inputs = Tensor::cat(vec![state.clone(), e, hs.clone(), f_rnn.clone()], 1);
            let proj = mh.rnn_proj.forward(inputs);
            let gate = sigmoid(proj.clone().narrow(1, 0, r));
            let cand = proj.clone().narrow(1, r, r).tanh();
            let latent = proj.narrow(1, 2 * r, r).tanh();
            state = gate.clone() * state + (gate.neg().add_scalar(1.0)) * cand;
            let z = hs + mh.hidden_out.forward(latent).reshape([1, h]);
            let logits = self.target.unembed_rows(z);
            let logits = logits.div_scalar(cap).tanh().mul_scalar(cap);
            let row: Vec<f32> = logits
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32 logits");
            let t = argmax(&row) as i32;
            logits_out.push(row);
            tokens.push(t);
            prev = t;
        }
        (logits_out, tokens)
    }
}

impl<B: Backend> Drafter<Tensor<B, 3>> for DSparkDrafter<'_, B> {
    fn commit(&mut self, features: &Tensor<B, 3>, rows: usize) {
        self.inject(features.clone().narrow(0, 0, rows));
    }

    fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32> {
        assert_eq!(
            position, self.state.len,
            "the draft holds every committed token"
        );
        self.walk(anchor, k).1
    }
}

/// Inkling as a [`Verifier`], eagerly: its greedy choices and its draft features, rolled back by
/// returning to the state before the last pass and running the kept tokens again (its convolution
/// states move with every token, so they cannot simply be cut).
pub struct InklingVerifier<'a, B: Backend> {
    pub model: &'a Inkling<B>,
    pub state: State<B>,
    taps: &'static [usize],
    before: Option<State<B>>,
    last: Vec<i32>,
    device: B::Device,
}

impl<'a, B: Backend> InklingVerifier<'a, B> {
    pub fn new(model: &'a Inkling<B>, taps: &'static [usize], device: &B::Device) -> Self {
        Self {
            model,
            state: model.state(device),
            taps,
            before: None,
            last: Vec::new(),
            device: device.clone(),
        }
    }

    fn ids(&self, tokens: &[i32]) -> Tensor<B, 2, Int> {
        Tensor::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            &self.device,
        )
    }
}

impl<B: Backend> Verifier for InklingVerifier<'_, B> {
    type Features = Tensor<B, 3>;

    fn len(&self) -> usize {
        self.state.len()
    }

    fn extend(&mut self, tokens: &[i32]) -> Extended<Tensor<B, 3>> {
        self.before = Some(self.state.clone());
        self.last = tokens.to_vec();
        let ids = self.ids(tokens);
        let (out, taps) = self.model.hidden_with_taps(ids, &mut self.state, self.taps);
        let logits = self.model.logits_of(out);
        let [t, vocab] = logits.dims();
        let all: Vec<f32> = logits
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32 logits");
        let next = (0..t)
            .map(|i| argmax(&all[i * vocab..(i + 1) * vocab]) as i32)
            .collect();
        let [_, _, n, h] = taps.dims();
        Extended {
            next,
            features: taps.reshape([t, n, h]),
        }
    }

    fn rollback(&mut self, len: usize) {
        if len == self.state.len() {
            return;
        }
        let before = self.before.take().expect("a pass to roll back into");
        let kept = len
            .checked_sub(before.len())
            .expect("a rollback within the last pass");
        assert!(kept <= self.last.len());
        self.state = before;
        if kept > 0 {
            let ids = self.ids(&self.last[..kept]);
            let _ = self.model.hidden(ids, &mut self.state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::EagerDecoder;
    use crate::inkling::TOY;
    use crate::llama::Precision;
    use crate::speculative::speculate;
    use burn_flex::{Flex, FlexDevice};

    type B = Flex;

    fn toy() -> (Inkling<B>, DSpark<B>) {
        let device = FlexDevice;
        <B as Backend>::seed(&device, 7);
        (
            Inkling::<B>::new(&TOY, &device),
            DSpark::<B>::new(&TOY_DSPARK, &device),
        )
    }

    fn prompt() -> Vec<i32> {
        vec![3, 17, 42, 8, 61, 5, 29, 77, 12, 40]
    }

    /// The drafter after the toy target's prompt.
    fn primed<'a>(
        target: &'a Inkling<B>,
        draft: &'a DSpark<B>,
        prompt: &[i32],
    ) -> DSparkDrafter<'a, B> {
        let mut v = InklingVerifier::new(target, TOY_DSPARK.taps, &FlexDevice);
        let first = v.extend(prompt);
        let mut d = DSparkDrafter::new(TOY_DSPARK, draft, target);
        d.commit(&first.features, prompt.len());
        d
    }

    /// The taps are the streams entering the named visits, and the last the final normed state
    /// the head reads.
    #[test]
    fn the_last_tap_is_what_the_head_reads() {
        let (target, _) = toy();
        let p = prompt();
        let mut s = target.state(&FlexDevice);
        let ids =
            Tensor::<B, 2, Int>::from_data(TensorData::new(p.clone(), [1, p.len()]), &FlexDevice);
        let (out, taps) = target.hidden_with_taps(ids, &mut s, TOY_DSPARK.taps);
        assert_eq!(taps.dims(), [1, p.len(), 4, TOY.hidden]);
        let last = taps
            .clone()
            .narrow(2, 3, 1)
            .reshape([1, p.len(), TOY.hidden]);
        last.into_data().assert_eq(&out.into_data(), true);
        // Earlier taps differ from one another (a tap of the wrong visit would repeat one).
        let t0 = taps.clone().narrow(2, 0, 1).into_data();
        let t1 = taps.narrow(2, 1, 1).into_data();
        assert_ne!(t0, t1);
    }

    /// The block's rows see one another: changing the last mask row's input changes the first
    /// row's output. A causal mask would not let it.
    #[test]
    fn the_block_attends_both_ways() {
        let (target, mut draft) = toy();
        let p = prompt();
        let before = primed(&target, &draft, &p).block_hidden(4);
        draft.mask_embed = draft.mask_embed.clone().map(|m| m.mul_scalar(3.0));
        let after = primed(&target, &draft, &p).block_hidden(4);
        // Row 0 is the anchor's: only attention to the masks can change it.
        let r0 = |x: &Tensor<B, 2>| x.clone().narrow(0, 0, 1).into_data();
        assert_ne!(r0(&before), r0(&after), "the anchor's row reads the masks");
    }

    /// Committing context in pieces is committing it at once.
    #[test]
    fn context_in_pieces_is_context_at_once() {
        let (target, draft) = toy();
        let p = prompt();
        let mut v = InklingVerifier::new(&target, TOY_DSPARK.taps, &FlexDevice);
        let all = v.extend(&p).features;
        let mut once = DSparkDrafter::new(TOY_DSPARK, &draft, &target);
        once.commit(&all, p.len());
        let mut pieces = DSparkDrafter::new(TOY_DSPARK, &draft, &target);
        pieces.inject(all.clone().narrow(0, 0, 3));
        pieces.inject(all.clone().narrow(0, 3, 6));
        pieces.inject(all.narrow(0, 9, 1));
        let a = once.walk(11, 7);
        let b = pieces.walk(11, 7);
        assert_eq!(a.1, b.1);
        for (x, y) in a.0.iter().zip(&b.0) {
            for (u, w) in x.iter().zip(y) {
                assert!((u - w).abs() <= 1e-4 * (1.0 + u.abs()), "{u} {w}");
            }
        }
    }

    /// The window: a local layer past `window + 1` context positions forgets the oldest.
    #[test]
    fn local_layers_forget_past_the_window() {
        let (target, draft) = toy();
        let p = prompt();
        let mut v = InklingVerifier::new(&target, TOY_DSPARK.taps, &FlexDevice);
        let all = v.extend(&p).features;
        let mut a = DSparkDrafter::new(TOY_DSPARK, &draft, &target);
        a.inject(all.clone());
        // The same context but the first row, which every layer but layer 1 no longer sees.
        let mut b = DSparkDrafter::new(TOY_DSPARK, &draft, &target);
        b.inject(all.clone());
        let mut full = TOY_DSPARK;
        full.local_layers = &[0, 1, 2];
        a.cfg = full;
        b.cfg = full;
        let poke = |d: &mut DSparkDrafter<'_, B>| {
            for slot in d.state.k.iter_mut() {
                let k = slot.take().unwrap();
                let len = k.dims()[2];
                let first = k.clone().narrow(2, 0, 1).mul_scalar(5.0);
                *slot = Some(Tensor::cat(vec![first, k.narrow(2, 1, len - 1)], 2));
            }
        };
        poke(&mut b);
        // Ten positions, window 4: only positions 5..10 are read, so the first row's keys do not
        // matter when every layer is local.
        a.block_hidden(4)
            .into_data()
            .assert_eq(&b.block_hidden(4).into_data(), true);
        // With layer 1 full again they do.
        a.cfg = TOY_DSPARK;
        b.cfg = TOY_DSPARK;
        assert_ne!(a.block_hidden(4).into_data(), b.block_hidden(4).into_data());
    }

    /// Speculative greedy decoding with the (random) draft gives the target's own greedy tokens,
    /// whatever it accepts, for every draft length.
    #[test]
    fn speculation_is_greedy_decoding() {
        let (target, draft) = toy();
        let p = prompt();
        let steps = 24;
        let plain = target
            .generate(&p, steps, Precision::F32, &FlexDevice)
            .tokens;
        for k in [1, 3, 7] {
            let mut v = InklingVerifier::new(&target, TOY_DSPARK.taps, &FlexDevice);
            let mut d = DSparkDrafter::new(TOY_DSPARK, &draft, &target);
            let s = speculate(&mut v, &mut d, &p, steps, k);
            assert_eq!(s.tokens, plain, "k {k}");
        }
    }

    /// An oracle draft (the greedy continuation) is accepted whole, and the rollback path (every
    /// draft wrong) still gives the greedy tokens: the verifier's two extremes.
    #[test]
    fn the_verifier_takes_all_or_nothing() {
        let (target, _) = toy();
        let p = prompt();
        let steps = 20;
        let plain = target
            .generate(&p, steps, Precision::F32, &FlexDevice)
            .tokens;
        struct Fixed {
            prompt: usize,
            tokens: Vec<i32>,
            wrong: bool,
        }
        impl Drafter<Tensor<B, 3>> for Fixed {
            fn commit(&mut self, _: &Tensor<B, 3>, _: usize) {}
            fn propose(&mut self, _: i32, position: usize, k: usize) -> Vec<i32> {
                // `position` holds the prompt and the tokens before the anchor; the anchor is the
                // token at `position - prompt`, the drafts follow it.
                let at = position - self.prompt + 1;
                // A wrong draft is a real token, the greedy one's neighbour.
                (0..k)
                    .map(|i| {
                        let right = *self.tokens.get(at + i).unwrap_or(&0);
                        if self.wrong {
                            (right + 1) % TOY.unpadded_vocab as i32
                        } else {
                            right
                        }
                    })
                    .collect()
            }
        }
        for wrong in [false, true] {
            let mut v = InklingVerifier::new(&target, TOY_DSPARK.taps, &FlexDevice);
            let mut d = Fixed {
                prompt: p.len(),
                tokens: plain.clone(),
                wrong,
            };
            let s = speculate(&mut v, &mut d, &p, steps, 4);
            assert_eq!(s.tokens, plain, "wrong {wrong}");
            let full = s.accepted[..s.accepted.len() - 1].iter().all(|&a| a == 4);
            if wrong {
                assert!(s.accepted.iter().all(|&a| a == 0));
            } else {
                assert!(full, "{:?}", s.accepted);
            }
        }
    }
}
