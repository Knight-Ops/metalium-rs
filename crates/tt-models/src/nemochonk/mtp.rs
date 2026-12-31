//! The MTP draft head, `kernel-specs.md` §7.8: one DSA-attention + MoE block over the
//! concatenation of the normed embedding of the next token and the normed last hidden
//! state, on a plain residual (no wide residual, no connection tensors).
//!
//! The correctness contract is that speculative greedy decoding driven by these
//! drafts emits exactly the plain greedy tokens (§7.8); the model tests assert that.
//! The MTP block's caches are anchored one position behind the main model
//! (`anchor(p - 1)` when the main state sits at `p`) and are rewound/caught up around
//! every verification pass (`rewind` / `catch_up`).

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::dsa::{load_attn, AttnState, AttnW, IndexerState, IndexerW};
use super::moe::{load_moe, MoeW};
use super::ops::{project, rms_norm};
use super::runtime::Runtime;
use super::weights::Checkpoint;
use super::CheckpointError;

/// The MTP block's weights (`mtp_layers.0.*` plus the global `mtp_*` tensors).
/// The embedding and output head are the main model's tables, passed to `draft`.
#[derive(Debug, Clone)]
pub struct MtpW<B: Backend> {
    pub linear: Tensor<B, 2>, // [dim, 2*dim] FP8-block (`mtp_linear`)
    pub norm_e: Tensor<B, 1>, // [dim] (`mtp_norm_e`)
    pub norm_h: Tensor<B, 1>, // [dim] (`mtp_norm_h`)
    pub norm: Tensor<B, 1>,   // [dim] (`mtp_norm`, applied before the head)
    pub attn_norm: Tensor<B, 1>,
    pub ffn_norm: Tensor<B, 1>,
    pub attn: AttnW<B>,
    pub indexer: IndexerW<B>,
    pub moe: MoeW<B>,
}

/// Everything the MTP block's steps need besides the state: the runtime view, the
/// checkpoint (for packed experts), and the main model's embedding/head tables.
pub struct Ctx<'a, B: Backend> {
    pub rt: &'a Runtime,
    pub ckpt: Option<&'a Checkpoint>,
    pub embed: &'a Tensor<B, 2>,
    pub head: &'a Tensor<B, 2>,
    pub device: &'a B::Device,
}

/// The MTP block's own caches plus its anchor position.
#[derive(Debug, Clone)]
pub struct MtpState<B: Backend> {
    /// The next MTP cache position to write; the main model position minus one.
    pub pos: usize,
    pub attn: AttnState<B>,
    pub idx: IndexerState<B>,
}

impl<B: Backend> MtpState<B> {
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        Self::with_capacity(rt, rt.max_pos, device)
    }

    /// A state whose caches hold `capacity` positions.
    pub fn with_capacity(rt: &Runtime, capacity: usize, device: &B::Device) -> Self {
        Self {
            pos: 0,
            attn: AttnState::with_capacity(rt, capacity, device),
            idx: IndexerState::with_capacity(rt, capacity, device),
        }
    }

    /// Anchor the drafts at main position `p`: the caches must hold exactly `p` rows.
    pub fn anchor(&mut self, p: usize) {
        assert_eq!(
            self.attn.len(),
            p,
            "mtp anchor {p} but kv holds {} rows",
            self.attn.len()
        );
        assert_eq!(self.idx.len(), p);
        self.pos = p;
    }

    /// Drop every cache entry after `pos` (after a rejected speculative window).
    pub fn rewind(&mut self, pos: usize, rt: &Runtime) {
        assert!(pos <= self.pos);
        let kv_dim = rt.n_kv_heads * rt.head_dim;
        self.attn.truncate(pos, kv_dim);
        self.idx.truncate(pos, rt.dsa_head_dim);
        self.pos = pos;
    }
}

impl<B: Backend> MtpW<B> {
    /// One MTP block step at `st.pos`: `mtp_linear` over `[rmsnorm(embed[tok]); rmsnorm(h)]`,
    /// then DSA attention and (optionally) the MoE, each on a plain residual.
    /// Returns the block output before `mtp_norm`. `h: [1, dim]`, `tok`: the next token.
    pub fn step(
        &self,
        cx: &Ctx<'_, B>,
        h: &Tensor<B, 2>,
        tok: u32,
        st: &mut MtpState<B>,
        with_moe: bool,
    ) -> Tensor<B, 2> {
        let rt = cx.rt;
        let dim = rt.dim;
        let pos = st.pos;
        let e_row = cx
            .embed
            .clone()
            .slice([tok as usize..tok as usize + 1, 0..dim]);
        let e = rms_norm(e_row, &self.norm_e, rt.norm_eps);
        let hn = rms_norm(h.clone(), &self.norm_h, rt.norm_eps);
        let cat = Tensor::cat(vec![e, hn], 1); // [1, 2*dim]
        let mut z = project(cat, &self.linear); // [1, dim]

        let xn = rms_norm(z.clone(), &self.attn_norm, rt.norm_eps);
        let key = self.indexer.key(rt, &xn); // [dsa_head_dim]
        st.idx.write_row(pos, key.unsqueeze::<2>(), cx.device);
        let sel = self.indexer.select(rt, &xn, &st.idx.rows(), pos);
        let attn = self
            .attn
            .forward(rt, &xn, &mut st.attn, pos, pos + 1, Some(&sel));
        z = z + attn;

        if with_moe {
            let mn = rms_norm(z.clone(), &self.ffn_norm, rt.norm_eps);
            let y = self.moe.forward(rt, cx.ckpt, &mn, cx.device);
            z = z + y;
        }
        st.pos = pos + 1;
        z
    }

    /// Draft up to `rt.mtp_depth` tokens from the main hidden `h` and the pending
    /// token. The next draft's input is the *normed* previous draft output.
    pub fn draft(
        &self,
        cx: &Ctx<'_, B>,
        h: &Tensor<B, 2>,
        next_tok: u32,
        st: &mut MtpState<B>,
    ) -> Vec<u32> {
        let rt = cx.rt;
        let mut out = Vec::with_capacity(rt.mtp_depth);
        let mut cur = h.clone();
        let mut tok = next_tok;
        for _ in 0..rt.mtp_depth {
            let z = self.step(cx, &cur, tok, st, true);
            let zn = rms_norm(z, &self.norm, rt.norm_eps);
            let logits = project(zn.clone(), cx.head); // [1, vocab]
            let next = logits.squeeze_dim::<1>(0).argmax(0); // [1] Int
            tok = next
                .into_data()
                .convert::<i64>()
                .to_vec::<i64>()
                .expect("argmax")[0] as u32;
            out.push(tok);
            cur = zn;
        }
        out
    }

    /// Rewrite the caches for committed positions from the true hidden states
    /// (`hidden[i]` is the main hidden at `st.pos + i`, `next_toks[i]` the token at
    /// `st.pos + i + 1`); the block output is discarded, so the MoE does not run.
    pub fn catch_up(
        &self,
        cx: &Ctx<'_, B>,
        hidden: &[Tensor<B, 2>],
        next_toks: &[u32],
        st: &mut MtpState<B>,
    ) {
        for (i, &tok) in next_toks.iter().enumerate() {
            let _ = self.step(cx, &hidden[i], tok, st, false);
        }
    }
}

/// Load the MTP block (`mtp_layers.0.*`, global `mtp_*` tensors).
pub fn load_mtp<B: Backend>(
    ckpt: &Checkpoint,
    device: &B::Device,
) -> Result<MtpW<B>, CheckpointError> {
    let p = "mtp_layers.0.";
    let f1 = |name: &str| -> Result<Tensor<B, 1>, CheckpointError> {
        let d = ckpt.tensor_f32(name)?;
        let n = d.shape.dims::<1>()[0];
        Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
    };
    let (attn, indexer) = load_attn(ckpt, p, device)?;
    let moe = load_moe(ckpt, p, false, device)?;
    let linear = Tensor::from_data(
        ckpt.fp8_dequant("mtp_linear.weight", "mtp_linear.qscale_weight")?,
        device,
    );
    Ok(MtpW {
        linear,
        norm_e: f1("mtp_norm_e.weight")?,
        norm_h: f1("mtp_norm_h.weight")?,
        norm: f1("mtp_norm.weight")?,
        attn_norm: f1(&format!("{p}attention_norm.weight"))?,
        ffn_norm: f1(&format!("{p}ffn_norm.weight"))?,
        attn,
        indexer,
        moe,
    })
}

/// A synthetic MTP block for tests.
pub fn random_mtp<B: Backend>(rt: &Runtime, device: &B::Device) -> MtpW<B> {
    use super::dsa::{random_attn, random_indexer};
    use super::moe::random_moe;
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    let r = |shape: [usize; 2]| Tensor::<B, 2>::random(shape, n, device);
    let r1 = |d: usize| Tensor::<B, 1>::random([d], n, device);
    MtpW {
        linear: r([rt.dim, 2 * rt.dim]),
        norm_e: r1(rt.dim),
        norm_h: r1(rt.dim),
        norm: r1(rt.dim),
        attn_norm: r1(rt.dim),
        ffn_norm: r1(rt.dim),
        attn: random_attn(rt, device),
        indexer: random_indexer(rt, device),
        moe: random_moe(rt, false, device),
    }
}
