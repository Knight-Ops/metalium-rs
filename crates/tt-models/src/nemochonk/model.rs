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
    /// `2 sigmoid(write_logit)`, computed once from the constant connection weight.
    pub write_scale: Tensor<B, 1>,
    /// `1 - max_forget * sigmoid(-retention_logit)`, computed once.
    pub keep: Tensor<B, 1>,
}

impl<B: Backend> Connection<B> {
    /// A connection with its write and retention scales computed once.
    pub fn new(
        read: Tensor<B, 1>,
        write: Tensor<B, 1>,
        retention: Tensor<B, 1>,
        max_forget: f32,
    ) -> Self {
        let (write_scale, keep) = WideResidual::scales(&write, &retention, max_forget);
        Self {
            read,
            write,
            retention,
            write_scale,
            keep,
        }
    }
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

/// Default capacity of a fresh state's caches (`new_state`), small enough to fit one card's
/// GDDR next to the packed model; `new_state_with` asks for more.
pub const DEFAULT_STATE_CAPACITY: usize = 4096;

/// The decode state of one sequence: per-slot caches plus the wide residual.
#[derive(Debug, Clone)]
pub struct NemoState<B: Backend> {
    pub pos: usize,
    pub blocks: Vec<BlockState<B>>,
    pub wide: WideResidual<B>,
}

/// Runtime inputs of a traced step that make one capture serve every position: `pos` is the
/// token's position (`[1, 1]` I32) and `valid` is `[1, capacity]` F32 with `0.0` for the
/// positions `0..len` attention may read and a large negative value (`-1e30`) after,
/// `capacity` the fixed KV width.
#[derive(Clone)]
pub struct TraceStep<B: Backend> {
    pub pos: Tensor<B, 2, burn::tensor::Int>,
    pub valid: Tensor<B, 2>,
    pub capacity: usize,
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
            Ok(Connection::new(
                f1(&format!("{prefix}{name}_connection.reader.read_logit"))?,
                f1(&format!("{prefix}{name}_connection.writer.write_logit"))?,
                f1(&format!(
                    "{prefix}{name}_connection.writer.discount.retention_logit"
                ))?,
                rt.max_forget,
            ))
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
        let conn = || {
            Connection::new(
                r1(rt.wide_streams),
                r1(rt.wide_streams),
                r1(rt.wide_streams),
                rt.max_forget,
            )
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
        self.new_state_with(device, DEFAULT_STATE_CAPACITY.min(self.rt.max_pos))
    }

    /// A fresh state whose KV/indexer caches hold `max_len` positions.
    pub fn new_state_with(&self, device: &B::Device, max_len: usize) -> NemoState<B> {
        let rt = &self.rt;
        let blocks = self
            .plan
            .slots()
            .iter()
            .map(|slot| match slot.mixer() {
                Some(SlotKind::Gdp) => BlockState::Gdp(GdpState::new(rt, device)),
                Some(SlotKind::Attn { .. }) => BlockState::Attn(
                    AttnState::with_capacity(rt, max_len, device),
                    IndexerState::with_capacity(rt, max_len, device),
                ),
                _ => BlockState::Empty,
            })
            .collect();
        NemoState {
            pos: 0,
            blocks,
            wide: WideResidual::new(rt, device),
        }
    }

    /// A fresh state whose attention KV rows and indexer keys are paged to NVMe under
    /// `kv_dir` (`nemochonk::kv_page`): one `attn-{slot}.kv` (rows of `2 * kv_dim` F32)
    /// and one `idx-{slot}.kv` (rows of `dsa_head_dim` F32) per attention slot, so the
    /// context is bounded by the disk, not by GDDR. Existing files are resumed.
    pub fn new_state_paged(&self, device: &B::Device, kv_dir: &std::path::Path) -> NemoState<B> {
        use super::kv_page::KvPager;
        let env = super::config::Env::get();
        let cache_blocks = env.kv_cache_blocks;
        let depth = env.kv_uring_depth;
        self.new_state_paged_with(device, kv_dir, |path, cols| {
            let p = if path.exists() {
                KvPager::open_uring(path, cols, cache_blocks, depth)
            } else {
                KvPager::create_uring(path, cols, cache_blocks, depth)
            };
            p.expect("the KV pager").into_boxed()
        })
    }

    /// [`Self::new_state_paged`] with the pager factory given: `make(path, cols)` builds
    /// the pager for one history file (io_uring on silicon, a plain file in tests).
    pub fn new_state_paged_with(
        &self,
        device: &B::Device,
        kv_dir: &std::path::Path,
        make: impl Fn(&std::path::Path, usize) -> super::dsa::DynPager,
    ) -> NemoState<B> {
        use super::dsa::{AttnState, IndexerState};
        let rt = &self.rt;
        std::fs::create_dir_all(kv_dir).expect("the KV directory");
        let pager =
            |name: &str, cols: usize| -> super::dsa::DynPager { make(&kv_dir.join(name), cols) };
        let blocks = self
            .plan
            .slots()
            .iter()
            .enumerate()
            .map(|(i, slot)| match slot.mixer() {
                Some(SlotKind::Gdp) => BlockState::Gdp(GdpState::new(rt, device)),
                Some(SlotKind::Attn { dsa }) => {
                    let attn = AttnState::paged(
                        rt,
                        pager(&format!("attn-{i}.kv"), 2 * rt.n_kv_heads * rt.head_dim),
                        device,
                    );
                    // Only DSA slots score an indexer key; the others keep an empty cache.
                    let idx = if dsa {
                        IndexerState::paged(
                            rt,
                            pager(&format!("idx-{i}.kv"), rt.dsa_head_dim),
                            device,
                        )
                    } else {
                        IndexerState::with_capacity(rt, 1, device)
                    };
                    BlockState::Attn(attn, idx)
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
        self.mtp.as_ref().map(|_| {
            MtpState::with_capacity(
                &self.rt,
                DEFAULT_STATE_CAPACITY.min(self.rt.max_pos),
                device,
            )
        })
    }

    /// Logits from a hidden state: `head @ rmsnorm(hidden, norm)`.
    pub fn logits(&self, hidden: Tensor<B, 2>) -> Tensor<B, 2> {
        let xn = rms_norm(hidden, &self.norm, self.rt.norm_eps);
        super::ops::project(xn, &self.head)
    }

    /// One token: returns `(hidden [1, dim], logits [1, vocab])` after feeding `tok`.
    pub fn step_full(&self, st: &mut NemoState<B>, tok: u32) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let rt = &self.rt;
        let pos = st.pos;
        assert!(
            (tok as usize) < rt.vocab,
            "token {tok} outside the vocabulary of {}",
            rt.vocab
        );
        let emb = self
            .embed
            .clone()
            .slice([tok as usize..tok as usize + 1, 0..rt.dim])
            .squeeze_dim::<1>(0)
            .cast(burn::tensor::DType::F32);
        self.run_blocks(st, emb, pos, pos + 1)
    }

    /// One token at `position` (`[1, 1]` Int tensor, so a traced step takes it as an input),
    /// attending only to the cache's first `len` rows: the same `(hidden, logits)` as
    /// [`Self::step_full`] at `position == len - 1`, with shapes that depend on neither.
    /// The KV row is written at `position`; attention reads rows `0..len`.
    pub fn fixed_step_within(
        &self,
        st: &mut NemoState<B>,
        token: &Tensor<B, 2, burn::tensor::Int>,
        position: usize,
        len: usize,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let rt = &self.rt;
        assert!(position < len && len <= rt.max_pos);
        let emb = self
            .embed
            .clone()
            .select(0, token.clone().reshape([1]))
            .squeeze_dim::<1>(0) // [dim]
            .cast(burn::tensor::DType::F32);
        self.run_blocks(st, emb, position, len)
    }

    /// One token for a traced step whose position and attention prefix are device inputs
    /// ([`TraceStep`]): the KV/indexer rows are written at `step.pos` on the card, and
    /// attention reads the fixed `0..step.capacity` buffer masked by `step.valid`. Shapes do
    /// not depend on the position or sequence length, so one capture serves every length up to
    /// the state's capacity.
    pub fn traced_step(
        &self,
        st: &mut NemoState<B>,
        token: &Tensor<B, 2, burn::tensor::Int>,
        step: &TraceStep<B>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let emb = self
            .embed
            .clone()
            .select(0, token.clone().reshape([1]))
            .squeeze_dim::<1>(0) // [dim]
            .cast(burn::tensor::DType::F32);
        st.wide.init_embedding(emb);
        for i in 0..self.blocks.len() {
            self.run_block_mixer_step(st, i, 0, step.capacity, Some(step));
            self.run_block_ffn(st, i, 0, step.capacity);
        }
        let hidden = st.wide.readout(&self.wide_readout).unsqueeze::<2>(); // [1, dim]
        let logits = self.logits(hidden.clone());
        (hidden, logits)
    }

    /// The block loop of one token: `emb` `[dim]`, KV written at `pos`, attention reading
    /// rows `0..read_len`.
    fn run_blocks(
        &self,
        st: &mut NemoState<B>,
        emb: Tensor<B, 1>,
        pos: usize,
        read_len: usize,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let rt = &self.rt;
        assert!(
            pos < rt.max_pos,
            "position {pos} beyond max_position_embeddings {}",
            rt.max_pos
        );
        st.wide.init_embedding(emb);
        let trace = super::config::Env::get().step_trace;
        let t_all = std::time::Instant::now();
        for i in 0..self.blocks.len() {
            let t0 = std::time::Instant::now();
            self.run_block(st, i, pos, read_len);
            if trace {
                eprintln!("  block {i}: {:?}", t0.elapsed());
            }
        }
        if trace {
            eprintln!("  blocks total: {:?}", t_all.elapsed());
        }
        st.pos = pos + 1;
        let hidden = st.wide.readout(&self.wide_readout).unsqueeze::<2>(); // [1, dim]
        let logits = self.logits(hidden.clone());
        (hidden, logits)
    }

    /// Block `i`'s mixer then FFN, at `pos` / `read_len` (the eager one-shot form).
    pub fn run_block(&self, st: &mut NemoState<B>, i: usize, pos: usize, read_len: usize) {
        self.run_block_mixer(st, i, pos, read_len);
        self.run_block_ffn(st, i, pos, read_len);
    }

    /// Block `i`'s mixer, if any: read / norm / mixer / write on the wide residual.
    pub fn run_block_mixer(&self, st: &mut NemoState<B>, i: usize, pos: usize, read_len: usize) {
        self.run_block_mixer_step(st, i, pos, read_len, None);
    }

    /// [`NemoModel::run_block_mixer`] with the runtime position/prefix of a traced step
    /// ([`TraceStep`]) when `step` is given.
    pub fn run_block_mixer_step(
        &self,
        st: &mut NemoState<B>,
        i: usize,
        pos: usize,
        read_len: usize,
        step: Option<&TraceStep<B>>,
    ) {
        let rt = &self.rt;
        let device = st.wide.streams.device();
        let block = &self.blocks[i];
        let (Some(mixer), Some(norm), Some(conn)) =
            (&block.mixer, &block.mixer_norm, &block.mixer_conn)
        else {
            return;
        };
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
                        match step {
                            Some(s) => {
                                let keys = idx.write_and_rows_at(&s.pos, key.unsqueeze::<2>());
                                iw.select_at(rt, &xn, &keys, &s.valid)
                            }
                            None => {
                                // In a paged state this also assembles the key prefix from NVMe.
                                let keys = idx.write_and_rows(
                                    pos,
                                    key.unsqueeze::<2>(),
                                    read_len,
                                    &device,
                                );
                                iw.select(rt, &xn, &keys, read_len - 1)
                            }
                        }
                    });
                    match step {
                        Some(s) => w.forward_at(rt, &xn, attn, s, sel.as_ref()),
                        None => w.forward(rt, &xn, attn, pos, read_len, sel.as_ref()),
                    }
                }
                _ => unreachable!("plan and state disagree at slot {i}"),
            },
        };
        st.wide
            .write(y.squeeze_dim::<1>(0), &conn.write_scale, &conn.keep);
    }

    /// Block `i`'s FFN, if any, the eager one-shot form (routing included).
    pub fn run_block_ffn(&self, st: &mut NemoState<B>, i: usize, pos: usize, read_len: usize) {
        let _ = (pos, read_len);
        let rt = &self.rt;
        let device = st.wide.streams.device();
        let block = &self.blocks[i];
        let (Some(ffn), Some(norm), Some(conn)) = (&block.ffn, &block.ffn_norm, &block.ffn_conn)
        else {
            return;
        };
        st.wide.read_logit = conn.read.clone();
        let h = st.wide.read();
        let y = match ffn {
            Ffn::Moe(w) => {
                let routed = w.shortcut_input(rt, &st.wide.streams);
                let shared = rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps);
                w.forward_split(rt, self.ckpt.as_ref(), &routed, &shared, &device)
            }
            Ffn::Dense(w) => w.forward(rt, &rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps)),
        };
        st.wide
            .write(y.squeeze_dim::<1>(0), &conn.write_scale, &conn.keep);
    }

    /// Block `i`'s FFN up to the routing: read, norm, the MoE's shortcut input and
    /// `route`. Returns `(routed, shared, routing)` for [`Self::run_block_ffn_serve`].
    /// The dense-FFN form runs whole here.
    pub fn run_block_ffn_route(
        &self,
        st: &mut NemoState<B>,
        i: usize,
    ) -> Option<(Tensor<B, 2>, Tensor<B, 2>, crate::moe::Routing<B>)> {
        let rt = &self.rt;
        let block = &self.blocks[i];
        let (Some(ffn), Some(norm), Some(conn)) = (&block.ffn, &block.ffn_norm, &block.ffn_conn)
        else {
            return None;
        };
        st.wide.read_logit = conn.read.clone();
        let h = st.wide.read();
        match ffn {
            Ffn::Moe(w) => {
                let routed = w.shortcut_input(rt, &st.wide.streams);
                let shared = rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps);
                let routing = w.route(rt, &routed);
                Some((routed, shared, routing))
            }
            Ffn::Dense(w) => {
                let y = w.forward(rt, &rms_norm(h.unsqueeze::<2>(), norm, rt.norm_eps));
                st.wide
                    .write(y.squeeze_dim::<1>(0), &conn.write_scale, &conn.keep);
                None
            }
        }
    }

    /// Block `i`'s MoE serve after the host read the routing ids: `serve_paged` (or the
    /// dense path), `finish`, and the residual write. `ids_v` are the picks the trace's
    /// routing output named.
    pub fn run_block_ffn_serve(
        &self,
        st: &mut NemoState<B>,
        i: usize,
        routed: &Tensor<B, 2>,
        shared: &Tensor<B, 2>,
        routing: &crate::moe::Routing<B>,
        ids_v: &[usize],
    ) {
        let rt = &self.rt;
        let device = st.wide.streams.device();
        let block = &self.blocks[i];
        let (Some(Ffn::Moe(w)), Some(_norm), Some(conn)) =
            (&block.ffn, &block.ffn_norm, &block.ffn_conn)
        else {
            unreachable!("run_block_ffn_serve on a non-MoE block {i}")
        };
        let y = w.serve_paged(super::moe::PagedServe {
            rt,
            ckpt: self.ckpt.as_ref(),
            routing,
            ids_v,
            routed,
            device: &device,
            trace: false,
            t_ids: std::time::Duration::ZERO,
        });
        let y = match y {
            Some(y) => y,
            None => {
                // The reference loop over the picks (the ring could not serve them).
                let k = rt.experts_per_tok;
                let w_v: Vec<f32> = routing
                    .weights
                    .clone()
                    .squeeze_dim::<1>(0)
                    .into_data()
                    .to_vec::<f32>()
                    .expect("weights");
                let xl = crate::nemochonk::ops::project(routed.clone(), &w.down); // [1, latent]
                let mut y = Tensor::zeros([1, rt.expert_latent], &device);
                for (j, &e) in ids_v.iter().enumerate() {
                    if w_v[j] == 0.0 {
                        continue;
                    }
                    let (w1, w2) = w.experts.pair(self.ckpt.as_ref(), e, rt, &device);
                    let h = super::ops::srelu(
                        crate::nemochonk::ops::project(xl.clone(), &w1),
                        rt.srelu_clamp,
                    );
                    let yk = crate::nemochonk::ops::project(h, &w2);
                    y = y + yk * w_v[j];
                }
                let _ = k;
                y
            }
        };
        let out = w.finish(rt, y, shared);
        st.wide
            .write(out.squeeze_dim::<1>(0), &conn.write_scale, &conn.keep);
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

/// On the card: store every weight as BF16 (`StorageFormat::Bf16`, logical F32).
/// The checkpoint's native precision — plain BF16 tensors, and the FP8-block
/// values (E4M3 mantissas times a UE8M0 scale), both exactly representable in
/// BF16 — so the storage change is value-exact and a product reads the same bits
/// as an F32 load. Halves the weights' GDDR (63 GB of checkpoint -> ~13 GB),
/// which is what lets multi-token decode fit one card with KV and the expert
/// transients.
impl<B: burn_tt::storage::StorageBackend> NemoModel<B> {
    /// Store every weight BF16 (logical F32 or BF16 kept BF16 on the device), so
    /// multi-token decode fits one card's GDDR. The 1-D weights (norms, biases, the
    /// connections' read/write/retention scales) stay F32: they are a few MB in all,
    /// and they are element-wise operands every layer — a BF16-stored one would be
    /// dequanted on the card per use (a `with_storage` cast job each, ~5.5 ms of server
    /// time apiece on the real model; runs `1798495133`+server report).
    pub fn pack_bf16(&mut self) {
        use burn_tt::storage::{StorageFormat, TensorStorageExt};
        let c2 = |t: &mut Tensor<B, 2>| *t = t.clone().with_storage(StorageFormat::Bf16);
        let c2f = |t: &mut Tensor<B, 2>| *t = t.clone().with_storage(StorageFormat::F32);
        let c1 = |t: &mut Tensor<B, 1>| *t = t.clone().with_storage(StorageFormat::F32);
        // The embedding table is a BF16 tensor, so its lookup gathers one row where it
        // lies instead of widening the whole table to F32.
        self.embed = self.embed.clone().cast(burn::tensor::DType::BF16);
        c2(&mut self.head);
        c1(&mut self.norm);
        c1(&mut self.wide_readout);
        for b in &mut self.blocks {
            if let Some(t) = &mut b.mixer_norm {
                c1(t);
            }
            if let Some(c) = &mut b.mixer_conn {
                c1(&mut c.read);
                c1(&mut c.write);
                c1(&mut c.retention);
            }
            if let Some(t) = &mut b.ffn_norm {
                c1(t);
            }
            if let Some(c) = &mut b.ffn_conn {
                c1(&mut c.read);
                c1(&mut c.write);
                c1(&mut c.retention);
            }
            match &mut b.mixer {
                Some(Mixer::Gdp(w)) => {
                    c2(&mut w.wq);
                    c2(&mut w.wk);
                    c2(&mut w.wv);
                    // The conv taps are small and read element-wise; keeping them F32
                    // avoids widening them on every token.
                    c2f(&mut w.conv_q);
                    c2f(&mut w.conv_k);
                    c2f(&mut w.conv_v);
                    c2(&mut w.w_decay);
                    c1(&mut w.a_log);
                    c1(&mut w.dt_bias);
                    c2(&mut w.w_beta);
                    c1(&mut w.o_norm);
                    c2(&mut w.wo_gate);
                    c2(&mut w.wo);
                }
                Some(Mixer::Attn { w, indexer }) => {
                    c2(&mut w.wq);
                    c2(&mut w.wk);
                    c2(&mut w.wv);
                    c2(&mut w.wo);
                    if let Some(i) = indexer {
                        c2(&mut i.wq_b);
                        c2(&mut i.wk);
                        c2(&mut i.weights_proj);
                        c1(&mut i.q_norm);
                        c1(&mut i.q_norm_bias);
                        c1(&mut i.k_norm);
                        c1(&mut i.k_norm_bias);
                    }
                }
                None => {}
            }
            match &mut b.ffn {
                Some(Ffn::Moe(w)) => {
                    c2(&mut w.gate);
                    c1(&mut w.router_biases);
                    c2(&mut w.down);
                    c2(&mut w.up);
                    c1(&mut w.norm);
                    c2(&mut w.shared_w1);
                    c2(&mut w.shared_w2);
                    // The packed expert ring: resident BFP4, served read-where-they-lie.
                    if w.packed.is_none() {
                        w.enable_packed_ring(&self.rt, &self.embed.device());
                    }
                    if let Some(t) = &mut w.shortcut_reader {
                        c1(t);
                    }
                    if let Some(t) = &mut w.shortcut_pre_norm {
                        c1(t);
                    }
                    if let Some(boxed) = &mut w.dense {
                        let (layout, d) = &**boxed;
                        let [g, u, dn] = d.matrices();
                        let packed = crate::moe::DenseExperts::new(
                            g.val().with_storage(StorageFormat::Bf16),
                            u.val().with_storage(StorageFormat::Bf16),
                            dn.val().with_storage(StorageFormat::Bf16),
                        );
                        **boxed = (*layout, packed);
                    }
                }
                Some(Ffn::Dense(w)) => {
                    c2(&mut w.w1);
                    c2(&mut w.w2);
                }
                None => {}
            }
        }
        if let Some(m) = &mut self.mtp {
            c2(&mut m.linear);
            c1(&mut m.norm_e);
            c1(&mut m.norm_h);
            c1(&mut m.norm);
            c1(&mut m.attn_norm);
            c1(&mut m.ffn_norm);
            c2(&mut m.attn.wq);
            c2(&mut m.attn.wk);
            c2(&mut m.attn.wv);
            c2(&mut m.attn.wo);
            c2(&mut m.indexer.wq_b);
            c2(&mut m.indexer.wk);
            c2(&mut m.indexer.weights_proj);
            c1(&mut m.indexer.q_norm);
            c1(&mut m.indexer.q_norm_bias);
            c1(&mut m.indexer.k_norm);
            c1(&mut m.indexer.k_norm_bias);
            c2(&mut m.moe.gate);
            c1(&mut m.moe.router_biases);
            c2(&mut m.moe.down);
            c2(&mut m.moe.up);
            c1(&mut m.moe.norm);
            c2(&mut m.moe.shared_w1);
            c2(&mut m.moe.shared_w2);
        }
    }
}

impl<B: Backend> NemoModel<B> {
    /// Stage every MoE layer's experts in read-only host memory: for each MoE block in
    /// order, `pin(bytes)` returns a host buffer of at least `bytes` bytes (for example
    /// `tt_kmd::Kmd::pin_host_read_only` on silicon) and the layer is packed into two of
    /// them, `gate` then `down`. The buffers stay pinned for as long as this model lives.
    /// Returns how many layers were staged, or why it could not.
    pub fn stage_host_experts(
        &mut self,
        mut pin: impl FnMut(usize, &mut dyn FnMut(&mut [u8])) -> Box<dyn tt_device::HostMemory>,
    ) -> Result<usize, String> {
        let NemoModel {
            rt, blocks, ckpt, ..
        } = self;
        let mut staged = 0;
        for (i, b) in blocks.iter_mut().enumerate() {
            let Some(Ffn::Moe(w)) = &mut b.ffn else {
                continue;
            };
            if w.host.is_none() {
                let layer =
                    super::host_experts::HostLayer::pack(rt, &w.experts, ckpt.as_ref(), &mut pin)
                        .ok_or_else(|| {
                        format!("layer {i}: routed experts are not packed MXFP4 in the checkpoint")
                    })?;
                w.host = Some(std::sync::Arc::new(layer));
            }
            staged += 1;
        }
        Ok(staged)
    }
}

/// Build a `LayerPlan` from a pattern string for tests: `M` gdp+moe, `*` dsa+moe,
/// `-` dense FFN, `E` empty — driven through `LayerPlan::from_index` with a seed
/// index holding one marker tensor per populated slot.
#[doc(hidden)]
pub fn plan_for_test(pattern: &str) -> LayerPlan {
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
    let seed =
        super::inventory::TensorIndex::from_json_str(&json).expect("the test index is well formed");
    LayerPlan::from_index(&seed, pattern.len()).expect("the test plan is well formed")
}

/// A tiny but structurally complete config for backend probes (tt-tests): one GDP+MoE
/// slot, one DSA+MoE slot, one dense-FFN slot, one empty slot, and an MTP block of
/// depth 3. Exposed for cross-backend gates; the weights come from
/// [`NemoModel::random`], so two backends compare only via data copies of one build.
#[doc(hidden)]
pub fn tiny_probe_params() -> NemoChonkConfig {
    use super::config::{DsaConfig, GdpConfig, MoeConfig, MtpConfig, ResidualConfig, WideConfig};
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
            // multiples of 32, what the card's routed-expert form requires
            // (the expert input's K and the expert width are whole tiles)
            expert_hidden_dim: 32,
            expert_latent_dim: 32,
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

/// A tiny random decoder under [`tiny_probe_params`], for backend probes (tt-tests).
#[doc(hidden)]
pub fn tiny_probe_model<B: Backend>(device: &B::Device) -> (NemoModel<B>, Runtime, LayerPlan) {
    let p = tiny_probe_params();
    let plan = plan_for_test(&p.hybrid_layer_pattern);
    let rt = Runtime::from_params(&p, &plan).expect("the tiny config is valid");
    let model = NemoModel::random(&rt, &plan, device);
    (model, rt, plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    type B = Flex;

    fn tiny_model() -> (NemoModel<B>, Runtime, LayerPlan) {
        tiny_probe_model(&FlexDevice)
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
