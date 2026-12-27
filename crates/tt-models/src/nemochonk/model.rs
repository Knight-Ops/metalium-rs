//! The NemoChonk text decoder assembled from the validated layer plan, `kernel-specs.md`
//! §7.9: per token, every stream of the wide residual starts as the token embedding,
//! each Megatron slot runs mixer then FFN as read / op(norm) / write, and the logits
//! are `output @ rmsnorm(wide.readout(), norm)` with the untied `output` head.
//!
//! This is the L1 forward: F32 on any burn backend (burn-flex on the host), one token
//! at a time, so prefill and decode are the same code path by construction. Routed
//! experts stay MXFP4-packed in the checkpoint and are dequantized only when routed to.

use std::path::Path;

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::config::NemoChonkConfig;
use super::dsa::{load_attn, AttnState, AttnW, IndexerState, IndexerW};
use super::gdp::{load_gdp, random_gdp, GdpState, GdpW};
use super::inventory::{LayerPlan, SlotKind};
use super::moe::{load_dense_ffn, load_moe, random_moe, DenseFfnW, MoeW};
use super::mtp::{load_mtp, random_mtp, MtpState, MtpW};
use super::ops::rms_norm;
use super::residual::WideResidual;
use super::runtime::Runtime;
use super::weights::Checkpoint;
use super::CheckpointError;

/// One sublayer's wide-residual connection tensors, `[streams]` each:
/// `reader.read_logit`, `writer.write_logit`, `writer.discount.retention_logit`.
#[derive(Debug, Clone)]
pub struct Connection<B: Backend> {
    pub read: Tensor<B, 1>,
    pub write: Tensor<B, 1>,
    pub retention: Tensor<B, 1>,
}

/// A slot's mixer: the GDP mixer, or attention with its DSA indexer when the slot is sparse.
#[derive(Debug, Clone)]
pub enum Mixer<B: Backend> {
    Gdp(GdpW<B>),
    Attn {
        w: AttnW<B>,
        indexer: Option<IndexerW<B>>,
    },
}

/// A slot's FFN: the latent MoE or the dense squared-ReLU FFN.
#[derive(Debug, Clone)]
pub enum Ffn<B: Backend> {
    Moe(MoeW<B>),
    Dense(DenseFfnW<B>),
}

/// One Megatron tensor slot: mixer (optional) and FFN (optional), each with its
/// pre-norm and wide-residual connection when present.
#[derive(Debug, Clone)]
pub struct Block<B: Backend> {
    pub mixer: Option<Mixer<B>>,
    pub mixer_norm: Option<Tensor<B, 1>>,
    pub mixer_conn: Option<Connection<B>>,
    pub ffn: Option<Ffn<B>>,
    pub ffn_norm: Option<Tensor<B, 1>>,
    pub ffn_conn: Option<Connection<B>>,
}

/// The per-slot caches of one sequence.
#[derive(Debug, Clone)]
pub enum BlockState<B: Backend> {
    Empty,
    Gdp(GdpState<B>),
    Attn(AttnState<B>, IndexerState<B>),
}

/// The assembled decoder. `ckpt` is kept for the packed MXFP4 routed experts.
pub struct NemoModel<B: Backend> {
    pub rt: Runtime,
    pub plan: LayerPlan,
    pub embed: Tensor<B, 2>,        // [vocab, dim] (`tok_embeddings`)
    pub head: Tensor<B, 2>,         // [vocab, dim] (`output`, untied)
    pub norm: Tensor<B, 1>,         // [dim] (`norm`)
    pub wide_readout: Tensor<B, 1>, // [streams] (`wide_residual_readout.read_logit`)
    pub blocks: Vec<Block<B>>,
    pub mtp: Option<MtpW<B>>,
    pub ckpt: Option<Checkpoint>,
}

/// The decode state of one sequence: per-slot caches plus the wide residual.
#[derive(Debug, Clone)]
pub struct NemoState<B: Backend> {
    pub pos: usize,
    pub blocks: Vec<BlockState<B>>,
    pub wide: WideResidual<B>,
}

impl<B: Backend> NemoModel<B> {
    /// Load and validate a checkpoint directory, then materialize the decoder.
    /// Routed experts stay packed in the mmap'd checkpoint (`Experts::Packed`).
    pub fn load(dir: &Path, device: &B::Device) -> Result<Self, CheckpointError> {
        let (ckpt, plan) = Checkpoint::open(dir)?;
        let params = NemoChonkConfig::from_path(&dir.join("params.json"))?;
        let rt = Runtime::from_params(&params, &plan)?;
        let f = |name: &str| Ok(Tensor::<B, 2>::from_data(ckpt.tensor_f32(name)?, device));
        let f1 = |name: &str| {
            let d = ckpt.tensor_f32(name)?;
            let n = d.shape.dims::<1>()[0];
            Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
        };
        let conn = |prefix: &str, name: &str| -> Result<Connection<B>, CheckpointError> {
            Ok(Connection {
                read: f1(&format!("{prefix}{name}_connection.reader.read_logit"))?,
                write: f1(&format!("{prefix}{name}_connection.writer.write_logit"))?,
                retention: f1(&format!(
                    "{prefix}{name}_connection.writer.discount.retention_logit"
                ))?,
            })
        };
        let mut blocks = Vec::with_capacity(plan.len());
        for (i, slot) in plan.slots().iter().enumerate() {
            let prefix = format!("layers.{i}.");
            let mixer = match slot.mixer() {
                Some(SlotKind::Gdp) => Some(Mixer::Gdp(load_gdp(&ckpt, i, device)?)),
                Some(SlotKind::Attn { dsa }) => {
                    let (w, indexer) = load_attn(&ckpt, &prefix, device)?;
                    Some(Mixer::Attn {
                        w,
                        indexer: if dsa { Some(indexer) } else { None },
                    })
                }
                _ => None,
            };
            let ffn = if slot.has(SlotKind::Moe) {
                Some(Ffn::Moe(load_moe(&ckpt, &prefix, true, device)?))
            } else if slot.has(SlotKind::DenseFfn) {
                Some(Ffn::Dense(load_dense_ffn(&ckpt, i, device)?))
            } else {
                None
            };
            blocks.push(Block {
                mixer_norm: if mixer.is_some() {
                    Some(f1(&format!("{prefix}attention_norm.weight"))?)
                } else {
                    None
                },
                mixer_conn: if mixer.is_some() {
                    Some(conn(&prefix, "attention")?)
                } else {
                    None
                },
                mixer,
                ffn_norm: if ffn.is_some() {
                    Some(f1(&format!("{prefix}ffn_norm.weight"))?)
                } else {
                    None
                },
                ffn_conn: if ffn.is_some() {
                    Some(conn(&prefix, "ffn")?)
                } else {
                    None
                },
                ffn,
            });
        }
        let mtp = if rt.mtp_layers > 0 {
            Some(load_mtp(&ckpt, device)?)
        } else {
            None
        };
        let embed = f("tok_embeddings.weight")?;
        let head = if params.tied_embeddings {
            embed.clone()
        } else {
            f("output.weight")?
        };
        Ok(NemoModel {
            rt,
            plan,
            embed,
            head,
            norm: f1("norm.weight")?,
            wide_readout: f1("wide_residual_readout.read_logit")?,
            blocks,
            mtp,
            ckpt: Some(ckpt),
        })
    }

    /// A synthetic decoder with random weights, for tests. `plan` comes from
    /// `LayerPlan::from_index` over a seed index (see the tests).
    pub fn random(rt: &Runtime, plan: &LayerPlan, device: &B::Device) -> Self {
        use burn::tensor::Distribution;
        let n = Distribution::Normal(0.0, 0.02_f64);
        let r = |shape: [usize; 2]| Tensor::<B, 2>::random(shape, n, device);
        let r1 = |d: usize| Tensor::<B, 1>::random([d], n, device);
        let conn = || Connection {
            read: r1(rt.wide_streams),
            write: r1(rt.wide_streams),
            retention: r1(rt.wide_streams),
        };
        let mut blocks = Vec::with_capacity(plan.len());
        for slot in plan.slots() {
            let mixer = match slot.mixer() {
                Some(SlotKind::Gdp) => Some(Mixer::Gdp(random_gdp(rt, 0.02, device))),
                Some(SlotKind::Attn { dsa }) => Some(Mixer::Attn {
                    w: super::dsa::random_attn(rt, device),
                    indexer: if dsa {
                        Some(super::dsa::random_indexer(rt, device))
                    } else {
                        None
                    },
                }),
                _ => None,
            };
            let ffn = if slot.has(SlotKind::Moe) {
                Some(Ffn::Moe(random_moe(rt, true, device)))
            } else if slot.has(SlotKind::DenseFfn) {
                Some(Ffn::Dense(DenseFfnW {
                    w1: r([rt.ffn_hidden, rt.dim]),
                    w2: r([rt.dim, rt.ffn_hidden]),
                }))
            } else {
                None
            };
            blocks.push(Block {
                mixer_norm: mixer.as_ref().map(|_| r1(rt.dim)),
                mixer_conn: mixer.as_ref().map(|_| conn()),
                mixer,
                ffn_norm: ffn.as_ref().map(|_| r1(rt.dim)),
                ffn_conn: ffn.as_ref().map(|_| conn()),
                ffn,
            });
        }
        NemoModel {
            rt: rt.clone(),
            plan: plan.clone(),
            embed: r([rt.vocab, rt.dim]),
            head: r([rt.vocab, rt.dim]),
            norm: r1(rt.dim),
            wide_readout: r1(rt.wide_streams),
            blocks,
            mtp: if rt.mtp_layers > 0 {
                Some(random_mtp(rt, device))
            } else {
                None
            },
            ckpt: None,
        }
    }

    /// A fresh decode state.
    pub fn new_state(&self, device: &B::Device) -> NemoState<B> {
        let rt = &self.rt;
        let blocks = self
            .plan
            .slots()
            .iter()
            .map(|slot| match slot.mixer() {
                Some(SlotKind::Gdp) => BlockState::Gdp(GdpState::new(rt, device)),
                Some(SlotKind::Attn { .. }) => {
                    BlockState::Attn(AttnState::new(rt, device), IndexerState::new(rt, device))
                }
                _ => BlockState::Empty,
            })
            .collect();
        NemoState {
            pos: 0,
            blocks,
            wide: WideResidual::new(rt, device),
        }
    }

    /// A fresh MTP state, for speculative decoding.
    pub fn new_mtp_state(&self, device: &B::Device) -> Option<MtpState<B>> {
        self.mtp.as_ref().map(|_| MtpState::new(&self.rt, device))
    }

    /// Logits from a hidden state: `head @ rmsnorm(hidden, norm)`.
    pub fn logits(&self, hidden: Tensor<B, 2>) -> Tensor<B, 2> {
        let xn = rms_norm(hidden, &self.norm, self.rt.norm_eps);
        super::ops::project(xn, &self.head)
    }

    /// One token: returns `(hidden [1, dim], logits [1, vocab])` after feeding `tok`.
    pub fn step_full(&self, st: &mut NemoState<B>, tok: u32) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let rt = &self.rt;
        let device = st.wide.streams.device();
        let pos = st.pos;
        assert!(
            (tok as usize) < rt.vocab,
            "token {tok} outside the vocabulary of {}",
            rt.vocab
        );
        assert!(
            pos < rt.max_pos,
            "position {pos} beyond max_position_embeddings {}",
            rt.max_pos
        );

        let emb = self
            .embed
            .clone()
            .slice([tok as usize..tok as usize + 1, 0..rt.dim]);
        st.wide.init_embedding(emb.squeeze_dim::<1>(0));

        for (i, block) in self.blocks.iter().enumerate() {
            if let (Some(mixer), Some(norm), Some(conn)) =
                (&block.mixer, &block.mixer_norm, &block.mixer_conn)
            {
                st.wide.read_logit = conn.read.clone();
                let h = st.wide.read();
                let xn = rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps); // [1, dim]
                let y = match mixer {
                    Mixer::Gdp(w) => match &mut st.blocks[i] {
                        BlockState::Gdp(gs) => w.forward(rt, &xn, gs),
                        _ => unreachable!("plan and state disagree at slot {i}"),
                    },
                    Mixer::Attn { w, indexer } => match &mut st.blocks[i] {
                        BlockState::Attn(attn, idx) => {
                            let sel = indexer.as_ref().map(|iw| {
                                let key = iw.key(rt, &xn);
                                idx.keys =
                                    Tensor::cat(vec![idx.keys.clone(), key.unsqueeze::<2>()], 0);
                                iw.select(rt, &xn, &idx.keys, pos)
                            });
                            w.forward(rt, &xn, attn, pos, sel.as_ref())
                        }
                        _ => unreachable!("plan and state disagree at slot {i}"),
                    },
                };
                st.wide.write_logit = conn.write.clone();
                st.wide.retention_logit = conn.retention.clone();
                st.wide.write(y.squeeze_dim::<1>(0));
            }
            if let (Some(ffn), Some(norm), Some(conn)) =
                (&block.ffn, &block.ffn_norm, &block.ffn_conn)
            {
                st.wide.read_logit = conn.read.clone();
                let h = st.wide.read();
                let y = match ffn {
                    Ffn::Moe(w) => {
                        let routed = w.shortcut_input(rt, &st.wide.streams);
                        let shared = rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps);
                        w.forward_split(rt, self.ckpt.as_ref(), &routed, &shared, &device)
                    }
                    Ffn::Dense(w) => {
                        w.forward(rt, &rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps))
                    }
                };
                st.wide.write_logit = conn.write.clone();
                st.wide.retention_logit = conn.retention.clone();
                st.wide.write(y.squeeze_dim::<1>(0));
            }
        }

        st.pos = pos + 1;
        let hidden = st.wide.readout(&self.wide_readout).unsqueeze::<2>(); // [1, dim]
        let logits = self.logits(hidden.clone());
        (hidden, logits)
    }

    /// One token's logits `[1, vocab]`.
    pub fn step(&self, st: &mut NemoState<B>, tok: u32) -> Tensor<B, 2> {
        self.step_full(st, tok).1
    }

    /// Feed `tokens` in order; returns each token's logits (prefill == decode: the
    /// same per-token path serves both).
    pub fn forward(&self, st: &mut NemoState<B>, tokens: &[u32]) -> Vec<Tensor<B, 2>> {
        assert!(!tokens.is_empty(), "forward needs at least one token");
        tokens.iter().map(|&t| self.step(st, t)).collect()
    }

    /// The greedy token of a logits row.
    pub fn greedy(logits: &Tensor<B, 2>) -> u32 {
        logits
            .clone()
            .squeeze_dim::<1>(0)
            .argmax(0)
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("argmax")[0] as u32
    }
}

/// Build a `LayerPlan` from a pattern string for tests: `M` gdp+moe, `*` dsa+moe,
/// `-` dense FFN, `E` empty — driven through `LayerPlan::from_index` with a seed
/// index holding one marker tensor per populated slot.
#[cfg(test)]
pub(crate) fn plan_for_test(pattern: &str) -> LayerPlan {
    let mut map = String::new();
    for (i, c) in pattern.chars().enumerate() {
        let name = match c {
            'M' => vec![
                format!("layers.{i}.attention.q_conv1d.weight"),
                format!("layers.{i}.gate.weight"),
            ],
            '*' => vec![
                format!("layers.{i}.attention.indexer.wk.weight"),
                format!("layers.{i}.gate.weight"),
            ],
            '-' => vec![format!("layers.{i}.ffn.ffn.w1.weight")],
            'E' => vec![],
            other => panic!("bad pattern char {other}"),
        };
        for n in name {
            map.push_str(&format!("\"{n}\":\"s\","));
        }
    }
    let json = format!(
        "{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{}}}}}",
        map.trim_end_matches(',')
    );
    let seed = super::inventory::TensorIndex::from_json_str(&json).unwrap();
    LayerPlan::from_index(&seed, pattern.len()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::{
        DsaConfig, GdpConfig, MoeConfig, MtpConfig, NemoChonkConfig, ResidualConfig, WideConfig,
    };
    use burn_flex::{Flex, FlexDevice};

    type B = Flex;

    /// A tiny but structurally complete config: one GDP+MoE slot, one DSA+MoE slot,
    /// one dense-FFN slot, one empty slot, and an MTP block of depth 3.
    fn tiny_params() -> NemoChonkConfig {
        NemoChonkConfig {
            dim: 32,
            n_layers: 4,
            head_dim: 8,
            hidden_dim: 48,
            n_heads: 4,
            n_kv_heads: 2,
            vocab_size: 64,
            tied_embeddings: false,
            rope_theta: 1e4,
            norm_eps: 1e-5,
            max_position_embeddings: 256,
            hybrid_layer_pattern: "M*-E".to_owned(),
            ffn_type: "squared_relu".to_owned(),
            squared_relu_tanh_clamp_scale: 16.0,
            dsa: DsaConfig {
                sharing: None,
                topk: 4,
                n_heads: 2,
                head_dim: 8,
                norm_eps: 1e-6,
            },
            moe: MoeConfig {
                num_experts: 4,
                num_shared_experts: 1,
                num_experts_per_tok: 2,
                routed_scale: 3.16,
                expert_hidden_dim: 16,
                expert_latent_dim: 8,
            },
            gdp: GdpConfig {
                n_qk_heads: 4,
                n_v_heads: 4,
                qk_head_dim: 8,
                v_head_dim: 4,
                conv_kernel_size: 4,
                num_householder: 2,
            },
            residual: ResidualConfig {
                wide_residual: WideConfig {
                    num_residuals: 3,
                    retention_init: 0.999,
                    max_forget: 0.1,
                },
            },
            vision_encoder: Default::default(),
            mtp: MtpConfig {
                n_layers: 1,
                depth: 3,
            },
        }
    }

    fn tiny_model() -> (NemoModel<B>, Runtime, LayerPlan) {
        let p = tiny_params();
        let plan = plan_for_test(&p.hybrid_layer_pattern);
        let rt = Runtime::from_params(&p, &plan).unwrap();
        let model = NemoModel::random(&rt, &plan, &FlexDevice);
        (model, rt, plan)
    }

    fn logits_f32(logits: &Tensor<B, 2>) -> Vec<f32> {
        logits.clone().into_data().to_vec::<f32>().unwrap()
    }

    #[test]
    fn forward_is_deterministic_and_finite() {
        let (model, _rt, _plan) = tiny_model();
        let toks = [3u32, 17, 42, 9, 55];
        let a = model.forward(&mut model.new_state(&FlexDevice), &toks);
        let b = model.forward(&mut model.new_state(&FlexDevice), &toks);
        assert_eq!(a.len(), toks.len());
        for (la, lb) in a.iter().zip(b.iter()) {
            let va = logits_f32(la);
            let vb = logits_f32(lb);
            assert!(va.iter().all(|v| v.is_finite()), "non-finite logits");
            assert_eq!(va, vb, "two runs of the same tokens differ");
        }
    }

    #[test]
    fn prefill_equals_step_by_step_bit_exact() {
        let (model, _rt, _plan) = tiny_model();
        let toks = [5u32, 11, 23, 7, 61, 2];
        // One prefill pass.
        let pre = model.forward(&mut model.new_state(&FlexDevice), &toks);
        // The same tokens one at a time, fresh state.
        let mut st = model.new_state(&FlexDevice);
        let mut stepwise = Vec::new();
        for &t in &toks {
            stepwise.push(model.step(&mut st, t));
        }
        for (i, (a, b)) in pre.iter().zip(stepwise.iter()).enumerate() {
            assert_eq!(logits_f32(a), logits_f32(b), "token {i}: prefill != decode");
        }
    }

    /// Plain greedy over `n` tokens after a prompt.
    fn plain_greedy(model: &NemoModel<B>, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut st = model.new_state(&FlexDevice);
        let mut pending = 0u32;
        for &t in prompt {
            pending = NemoModel::<B>::greedy(&model.step(&mut st, t));
        }
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            out.push(pending);
            pending = NemoModel::<B>::greedy(&model.step(&mut st, pending));
        }
        out
    }

    /// Snapshots indexed by main position: `snaps[pos]` is the state (and hidden)
    /// after feeding `pos` tokens.
    type Snaps<B> = Vec<Option<(NemoState<B>, Tensor<B, 2>)>>;

    fn push_snap<B: Backend>(snaps: &mut Snaps<B>, st: &NemoState<B>, h: Tensor<B, 2>) {
        if snaps.len() <= st.pos {
            snaps.resize(st.pos + 1, None);
        }
        snaps[st.pos] = Some((st.clone(), h));
    }

    /// One speculative cycle: draft from `pending`, verify on the main model,
    /// accept the matching prefix, rewind both states. Mirrors burn-vllm's
    /// `mtp::spec_cycle`; the invariant is `mtp` caches == main pos - 1.
    fn spec_cycle(
        model: &NemoModel<B>,
        st: &mut NemoState<B>,
        mtp_st: &mut MtpState<B>,
        pending: u32,
        snaps: &mut Snaps<B>,
    ) -> Vec<u32> {
        let cx = super::super::mtp::Ctx {
            rt: &model.rt,
            ckpt: None,
            embed: &model.embed,
            head: &model.head,
            device: &FlexDevice,
        };
        let p = st.pos;
        let mtp = model.mtp.as_ref().expect("tiny model has mtp");
        let hidden = snaps[p - 1].as_ref().unwrap().1.clone();
        mtp_st.anchor(p - 1);
        let drafts = mtp.draft(&cx, &hidden, pending, mtp_st);
        let k = drafts.len();

        // Verify: feed [pending, drafts...] one token at a time, snapshotting by position.
        let mut batch = vec![pending];
        batch.extend_from_slice(&drafts);
        let mut greedy = Vec::with_capacity(batch.len());
        let mut hiddens = Vec::with_capacity(batch.len());
        for &t in &batch {
            let (h, l) = model.step_full(st, t);
            greedy.push(NemoModel::<B>::greedy(&l));
            push_snap(snaps, st, h.clone());
            hiddens.push(h);
        }

        let mut accepted = 0;
        while accepted < k && greedy[accepted] == drafts[accepted] {
            accepted += 1;
        }

        // Rewind the MTP to p and rewrite the accepted rows from the true hiddens.
        mtp_st.rewind(p, cx.rt);
        if accepted > 0 {
            mtp.catch_up(&cx, &hiddens[..accepted], &drafts[..accepted], mtp_st);
        }
        // Rewind the main state to p + accepted + 1 (all but the last emitted token fed).
        *st = snaps[p + accepted + 1].as_ref().unwrap().0.clone();

        let mut tokens = Vec::with_capacity(accepted + 2);
        tokens.push(pending);
        tokens.extend_from_slice(&drafts[..accepted]);
        tokens.push(greedy[accepted]);
        tokens
    }

    #[test]
    fn mtp_speculative_greedy_equals_plain_greedy() {
        let (model, rt, _plan) = tiny_model();
        let prompt = [3u32, 17, 42];
        let n = 32;

        // Plain greedy reference.
        let plain = plain_greedy(&model, &prompt, n);

        // Speculative greedy: prefill, catch the MTP caches up, then cycle.
        let mut st = model.new_state(&FlexDevice);
        let mut mtp_st = model.new_mtp_state(&FlexDevice).unwrap();
        let mut snaps: Snaps<B> = Vec::new();
        let mut pending = 0u32;
        for &t in &prompt {
            let (h, l) = model.step_full(&mut st, t);
            pending = NemoModel::<B>::greedy(&l);
            push_snap(&mut snaps, &st, h);
        }
        // Fill the MTP caches for the prompt: rows 0..prompt.len()-1 from the true hiddens.
        let mtp = model.mtp.as_ref().unwrap();
        let cx = super::super::mtp::Ctx {
            rt: &rt,
            ckpt: None,
            embed: &model.embed,
            head: &model.head,
            device: &FlexDevice,
        };
        let hiddens: Vec<Tensor<B, 2>> = (1..=prompt.len())
            .map(|i| snaps[i].as_ref().unwrap().1.clone())
            .collect();
        mtp.catch_up(&cx, &hiddens[..prompt.len() - 1], &prompt[1..], &mut mtp_st);

        let mut out: Vec<u32> = Vec::new();
        while out.len() < n {
            let cycle = spec_cycle(&model, &mut st, &mut mtp_st, pending, &mut snaps);
            let last = cycle.len() - 1;
            pending = cycle[last];
            for &tok in &cycle[..last] {
                if out.len() < n {
                    out.push(tok);
                }
            }
        }
        assert_eq!(out, plain, "speculative greedy diverged from plain greedy");
    }

    /// Against the real release, when `NEMOCHONK_CHECKPOINT` names its directory.
    /// Ignored by default: the 63 GB checkpoint is not fetched by `fetch-weights`.
    #[test]
    #[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
    fn the_real_checkpoint_runs_a_finite_deterministic_forward() {
        let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
            return;
        };
        let dir = Path::new(&dir);
        let model = NemoModel::<B>::load(dir, &FlexDevice).unwrap();
        let toks = [1u32, 2, 3, 4];
        let a = model.forward(&mut model.new_state(&FlexDevice), &toks);
        let b = model.forward(&mut model.new_state(&FlexDevice), &toks);
        for (la, lb) in a.iter().zip(b.iter()) {
            let va = logits_f32(la);
            assert!(
                va.iter().all(|v| v.is_finite()),
                "non-finite logits on the real checkpoint"
            );
            assert_eq!(
                va,
                logits_f32(lb),
                "real-checkpoint forward is not deterministic"
            );
        }
        // Prefill == decode on the real checkpoint too.
        let mut st = model.new_state(&FlexDevice);
        let mut stepwise = Vec::new();
        for &t in &toks {
            stepwise.push(model.step(&mut st, t));
        }
        for (i, (x, y)) in a.iter().zip(stepwise.iter()).enumerate() {
            assert_eq!(
                logits_f32(x),
                logits_f32(y),
                "token {i}: prefill != decode on the real checkpoint"
            );
        }
    }
}
